//! (`--kelp-forest`) A bull-kelp forest on the exposed Pacific reefs (Mile
//! Rocks, Lands End): Nereocystis luetkeana as it grows there, a holdfast on
//! rock, one long stipe to a single float and a bunch of strap blades that
//! lie at the surface as a canopy, many plants in clumps and patches with
//! clearings between them. It replaces the habitat's older kelp forms (the
//! reef's kelp column and the crowns, field kinds `REPLACED`).
//!
//! The plants are generated per 6 m tile (`plants`), stable in the world,
//! over a ring of tiles out to `FAR_RING` round the eye, so the forest
//! continues past the habitat's 5 x 5 tile window. Every frame the plants in
//! view take one of three templates from `kelp-forest.glb` by distance
//! (`LOD_M`), crossing between them with a screen dither, and the largest reef
//! rocks of the far ring stand beyond the window as cheap copies that fill in
//! exactly where the window's rocks dissolve (habitat.wgsl's 10-15 m dither).
//! The shader (`kelp_forest.wgsl`) bends each template per plant: the stipe
//! leans down the tidal current and sways with the swell's surge, the float
//! and the blades of a plant that reaches the surface lie in the canopy, and
//! every plant moves on its own phase from a holdfast that never moves.
use super::Vertex;
use super::field::{self, Instance, Sampler, SEA, TILE};
use crate::{GpuContext, camera};
use anyhow::{Context, Result, ensure};
use glam::{IVec2, Vec2, Vec3};
use std::{collections::HashMap, ops::Range, path::Path, sync::Mutex};
use wgpu::util::DeviceExt;

/// The plants' instance kinds (habitat.wgsl hands them to `kf_vs`/`kf_fs`):
/// the near, mid and far templates. Above every field kind and the piles.
pub const KIND_NEAR: u32 = 40;
pub const KIND_MID: u32 = 41;
pub const KIND_FAR: u32 = 42;
/// The habitat's older kelp the forest replaces: the bull-kelp crown (11),
/// the reef's kelp column (19) and the three reef crowns (21-23).
pub const REPLACED: [usize; 5] = [11, 19, 21, 22, 23];
/// The reef rocks that get far copies (field kinds), and the near meshes the
/// far copies use (14 and 15: the window's cheapest rock meshes).
pub const ROCK_KINDS: [usize; 4] = [14, 15, field::LEDGE, field::BOULDER];

/// Depth of the bed below mean sea level where plants hold (m): from none to
/// all at the first two, from all to none at the last two. Bull kelp attaches
/// to rock from the low intertidal, typically to 17 m and at most 40 m
/// (California Department of Fish and Wildlife, "Kelp and other marine
/// algae", wildlife.ca.gov/Conservation/Marine/Kelp). INFERRED tapers.
pub const DEPTH_M: [f32; 4] = [2.0, 4.0, 15.0, 19.0];
/// Plants per square metre in a bed's core: 2.7 (SD 4.5) in May and 5.2
/// (SD 3.0) in July along benthic transects, 2.2 (SD 1.5) and 2.7 (SD 1.3)
/// floats per square metre at the surface in June and July, at 6-12 m in Van
/// Damme Bay, Mendocino, 1990 (Barns and Kalvass 1993, California Department
/// of Fish and Game Marine Resources Administrative Report 93-6). The core
/// takes the surface count, the plants of a late-summer canopy.
pub const CORE_DENSITY: f32 = 2.7;
/// The bed's state. Northern California's bull-kelp canopy fell by more than
/// 90 % over 350 km of coast after 2014, to remnant patches (Rogers-Bennett and
/// Catton 2019, "Marine heat wave and multiple stressors tip bull kelp forest
/// to sea urchin barrens", Scientific Reports 9, 15050). This models a
/// healthy bed (the owner's "rich Pacific", before 2014 or a recovered
/// year): `BED_SHARE` of the rocky bottom under kelp, the rest clearings and
/// barren rock. INFERRED share; a post-2014 bed would be about a tenth of it.
pub const BED_SHARE: f32 = 0.55;
/// The size of the beds' patches and of the clearings between them (m). INFERRED.
pub const PATCH_M: f32 = 26.0;
/// Plants grow in clumps (spores settle near the parent): plants per clump
/// (mean), and the clump's radius (m). INFERRED.
pub const CLUMP_PLANTS: f32 = 4.5;
pub const CLUMP_RADIUS_M: f32 = 0.8;
/// The longest blade (m): blades grow to 4 m (UNH PhycoKey, Nereocystis, after
/// Abbott and Hollenberg 1976, Marine Algae of California).
pub const BLADE_MAX_M: f32 = 4.0;
/// The canopy's blades and floats lie this far under the mean surface (m).
/// A real canopy floats at the surface and rides the waves; the habitat
/// cannot read the drawn sea's wave field, and the clear day's swell (Hs
/// 1.8 m, eo-water `waves::SWELL_HS`: a surface elevation of 0.45 m rms)
/// would lift a canopy at the mean surface into the air in every trough.
/// INFERRED: under all but about one trough in twenty.
pub const CANOPY_DEPTH_M: f32 = 0.8;
/// Life stages of a late-summer bed (shares): plants in the canopy, plants
/// below it (young, or broken back by storms; bull kelp is an annual whose
/// stipes lengthen from spring: Springer et al. 2007, "Ecology and management
/// of the bull kelp, Nereocystis luetkeana", Lenfest Ocean Program), and
/// juveniles under 2 m. INFERRED shares.
pub const STAGES: [f32; 3] = [0.70, 0.17, 0.13];
/// The distance bands (m) between the templates: near to mid across the first
/// pair, mid to far across the second, the far plants fading out across the
/// third. Measured from the eye to the plant's column (horizontal radius in
/// midwater: 8 m keeps a 16 m diameter around the diver in near LOD while
/// 10-haptera mid LOD smoothly covers 8-21.5 m).
pub const LOD_M: [f32; 6] = [8.0, 10.5, 18.0, 21.5, 36.0, 42.0];
/// Tiles each way round the eye's tile with plants (and far rocks): the far
/// layer reaches `FAR_RING` x 6 m (42 m) at least.
pub const FAR_RING: i32 = 7;
/// Far copies of the reef rocks stand from this distance (m): the window draws
/// its own rocks fully nearer than 10 m (habitat.wgsl).
const FAR_ROCK_FROM_M: f32 = 8.5;
/// New tiles generated per frame beyond the window (keeps streaming frames under 0.4 ms).
const TILES_PER_FRAME: usize = 1;
pub const MAX_INSTANCES: usize = 16384;

pub(super) fn hash(x: i32, z: i32) -> u32 {
    let mut n = (x as u32).wrapping_mul(0x9e37_79b1) ^ (z as u32).wrapping_mul(0x85eb_ca77) ^ 0x6b3a_91c5;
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
}
fn value_noise(p: Vec2, salt: u32) -> f32 {
    let c = p.floor().as_ivec2();
    let u = p - p.floor();
    let t = u * u * (3. - 2. * u);
    let v = |x: i32, z: i32| (hash(x ^ salt as i32, z) >> 8) as f32 / 16777216.;
    let south = v(c.x, c.y) * (1. - t.x) + v(c.x + 1, c.y) * t.x;
    let north = v(c.x, c.y + 1) * (1. - t.x) + v(c.x + 1, c.y + 1) * t.x;
    south * (1. - t.y) + north * t.y
}
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// How much of the bed at `p` is under kelp (0 a clearing, 1 a bed's core):
/// two octaves of value noise cut at the share `BED_SHARE` covers.
pub fn bed(p: Vec2) -> f32 {
    let n = 0.68 * value_noise(p / PATCH_M, 0x51) + 0.32 * value_noise(p / (PATCH_M * 0.38), 0x2c7);
    // About `BED_SHARE` of two-octave value noise lies above 0.47 (INFERRED from its histogram).
    smoothstep(0.43, 0.55, n)
}

/// One plant: its holdfast, the stipe's length, the water column from the
/// holdfast to the canopy (m), its size (1 a mature plant), the share of the
/// longest blade's 4 m its longest blade has, a seed for its phases and blade
/// set, the turn of its blade fan, and its pigment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plant {
    pub root: Vec3,
    pub length: f32,
    pub column: f32,
    pub size: f32,
    pub blade: f32,
    pub seed: f32,
    pub yaw: f32,
    pub pigment: f32,
}

impl Plant {
    /// The box the plant can sweep: its column, its sway and its blades' reach.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let spread = 1.5 + BLADE_MAX_M * self.blade + 0.5 * (self.length - self.column).max(0.);
        let top = (self.root.y + self.length).min(SEA);
        (Vec3::new(self.root.x - spread, self.root.y - 0.3, self.root.z - spread), Vec3::new(self.root.x + spread, top + 0.5, self.root.z + spread))
    }
    /// Whether the stipe reaches the canopy (its float and blades at the surface).
    pub fn in_canopy(&self) -> bool {
        self.length >= self.column
    }
    /// The plant's instance (kelp_forest.wgsl `kf_vs` reads it) for `kind`,
    /// kept where the screen dither lies in [lo, hi). `traits.w` packs the
    /// longest blade's share (integer part, thousandths) and the pigment
    /// (fraction: the pigment less 0.5).
    fn instance(&self, kind: u32, lo: f32, hi: f32) -> Instance {
        Instance {
            at: [self.root.x, self.root.y, self.root.z, self.yaw],
            shape: [self.length, self.column, self.size, self.seed],
            traits: [kind as f32, lo, hi, (self.blade.clamp(0., 0.999) * 1000.).floor() + (self.pigment - 0.5).clamp(0., 0.999)],
        }
    }
}

/// The rock a holdfast at `p` stands on, if any: the top of the rock's
/// ellipsoid (its mesh bounds at the instance's place, yaw and scale), sunk a
/// little so the haptera grip it. INFERRED shape.
fn rock_top(p: Vec2, rocks: &[Instance], bounds: &[(Vec3, Vec3); 4]) -> Option<f32> {
    let mut top: Option<f32> = None;
    for r in rocks {
        let Some(k) = ROCK_KINDS.iter().position(|&k| k as f32 == r.traits[0]) else { continue };
        let (lo, hi) = bounds[k];
        if lo == hi {
            continue;
        }
        let (s, c) = r.at[3].sin_cos();
        let d = p - Vec2::new(r.at[0], r.at[2]);
        // habitat.wgsl rotate_xz: world = (c x - s z, s x + c z); invert it.
        let local = Vec2::new(c * d.x + s * d.y, -s * d.x + c * d.y) / Vec2::new(r.shape[0], r.shape[2]);
        let centre = (lo + hi) * 0.5;
        let radius = (hi - lo) * 0.5;
        let q = (local - Vec2::new(centre.x, centre.z)) / Vec2::new(radius.x, radius.z);
        let inside = 1. - q.length_squared();
        if inside <= 0.04 {
            continue;
        }
        let y = r.at[1] + r.shape[1] * (centre.y + radius.y * inside.sqrt() * 0.88);
        top = Some(top.map_or(y, |t: f32| t.max(y)));
    }
    top
}

/// Surface lookup across Franciscan `reef_life::Rock` meshes at `p`: returns
/// the highest hit `(y, normal)` on a flat-enough upper rock crown (`normal.y >= 0.72`).
fn reef_rock_top(p: Vec2, rocks: &[&super::reef_life::Rock], tris: &[Vec<[Vec3; 3]>]) -> Option<(f32, Vec3)> {
    let mut best: Option<(f32, Vec3)> = None;
    for r in rocks {
        let Some(mesh_tris) = tris.get(r.mesh) else { continue };
        let Some((y, n)) = super::reef_life::rock_surface(r, mesh_tris, p) else { continue };
        if best.is_none_or(|(by, _)| y > by) {
            best = Some((y, n));
        }
    }
    best.filter(|(_, n)| n.y >= 0.72)
}

/// Check that the full holdfast footprint (`radius` around `p`) rests on solid rock
/// without overhanging a cliff dropoff, returning the lowest supporting rim height.
fn reef_rock_seat(p: Vec2, center_y: f32, radius: f32, rocks: &[&super::reef_life::Rock], tris: &[Vec<[Vec3; 3]>]) -> Option<f32> {
    let mut low = center_y;
    for off in [Vec2::new(radius, 0.0), Vec2::new(-radius, 0.0), Vec2::new(0.0, radius), Vec2::new(0.0, -radius)] {
        let mut hit: Option<f32> = None;
        for r in rocks {
            let Some(mesh_tris) = tris.get(r.mesh) else { continue };
            if let Some((y, _)) = super::reef_life::rock_surface(r, mesh_tris, p + off) {
                hit = Some(hit.map_or(y, |h| h.max(y)));
            }
        }
        let y = hit?;
        if (center_y - y).abs() > 0.14 {
            return None;
        }
        low = low.min(y);
    }
    Some(low)
}

/// The plants of tile `(x, z)` anchored strictly to `reef_life` rocks (both
/// claimed stones and added Pacific outcrops): every clump picks a real rock
/// in or overlapping the tile, and every holdfast seats on an upper rock
/// triangle (`normal.y >= 0.58`), never on bare sand or vertical cliff sides.
pub fn plants_on_reef(
    x: i32,
    z: i32,
    sample: &Sampler,
    rocks: &[super::reef_life::Rock],
    tris: &[Vec<[Vec3; 3]>],
) -> Vec<Plant> {
    let mut rng = Rng(hash(x, z));
    let origin = Vec2::new(x as f32, z as f32) * TILE;
    let mut floor = [[f32::NAN; 3]; 3];
    let mut exposed = false;
    let mut sandy = 0.;
    for (j, row) in floor.iter_mut().enumerate() {
        for (i, f) in row.iter_mut().enumerate() {
            if let Some(s) = sample(origin + Vec2::new(i as f32, j as f32) * (TILE * 0.5)).filter(|s| s.shore > 1.5) {
                *f = s.floor;
                exposed |= s.pacific > 0.55;
                sandy += s.beach / 9.;
            }
        }
    }
    if !exposed || sandy > 0.42 {
        return Vec::new();
    }
    let tile_rocks: Vec<&super::reef_life::Rock> = rocks
        .iter()
        .filter(|r| {
            r.mesh < super::reef_life::FAMILIES
                && r.base.x >= origin.x - 1.5
                && r.base.x <= origin.x + TILE + 1.5
                && r.base.z >= origin.y - 1.5
                && r.base.z <= origin.y + TILE + 1.5
        })
        .collect();
    if tile_rocks.is_empty() {
        return Vec::new();
    }
    // Include any neighbouring rock whose footprint can reach inside `[origin, origin + TILE]`.
    let surface_rocks: Vec<&super::reef_life::Rock> = rocks
        .iter()
        .filter(|r| {
            let reach = r.size.x.max(r.size.z) * 1.15 + 0.35;
            r.base.x >= origin.x - reach
                && r.base.x <= origin.x + TILE + reach
                && r.base.z >= origin.y - reach
                && r.base.z <= origin.y + TILE + reach
        })
        .collect();
    let floor_at = |p: Vec2| -> Option<f32> {
        let g = ((p - origin) / (TILE * 0.5)).clamp(Vec2::ZERO, Vec2::splat(1.999));
        let c = g.floor();
        let (i, j) = (c.x as usize, c.y as usize);
        let t = g - c;
        let v = [floor[j][i], floor[j][i + 1], floor[j + 1][i], floor[j + 1][i + 1]];
        if v.iter().any(|f| f.is_nan()) {
            return None;
        }
        Some((v[0] * (1. - t.x) + v[1] * t.x) * (1. - t.y) + (v[2] * (1. - t.x) + v[3] * t.x) * t.y)
    };
    let mut out = Vec::new();
    let clumps = (TILE * TILE * CORE_DENSITY / CLUMP_PLANTS).ceil() as usize;
    for _ in 0..clumps {
        let pick_centre = origin + Vec2::new(rng.unit(), rng.unit()) * TILE;
        let count = 1 + (rng.unit() * (2. * CLUMP_PLANTS - 2.)).round() as usize;
        let keep = rng.unit();
        let weight = floor_at(pick_centre).map_or(0., |f| {
            let depth = SEA - f;
            bed(pick_centre) * smoothstep(DEPTH_M[0], DEPTH_M[1], depth) * (1. - smoothstep(DEPTH_M[2], DEPTH_M[3], depth))
        });
        if keep >= weight {
            for _ in 0..count * 10 {
                rng.unit();
            }
            continue;
        }
        // Anchor this clump onto the nearest substantial rock within reach (never bare sand).
        let Some(&anchor) = tile_rocks
            .iter()
            .filter(|r| Vec2::new(r.base.x, r.base.z).distance(pick_centre) <= r.size.x.max(r.size.z) + 2.4)
            .min_by(|a, b| {
                let da = Vec2::new(a.base.x, a.base.z).distance_squared(pick_centre);
                let db = Vec2::new(b.base.x, b.base.z).distance_squared(pick_centre);
                da.total_cmp(&db)
            })
        else {
            for _ in 0..count * 10 {
                rng.unit();
            }
            continue;
        };
        let rock_c = Vec2::new(anchor.base.x, anchor.base.z);
        let rock_r = (anchor.size.x.min(anchor.size.z) * 0.72).clamp(0.25, CLUMP_RADIUS_M);
        for _ in 0..count {
            let a = rng.unit() * std::f32::consts::TAU;
            let r = rock_r * rng.unit().sqrt();
            let p = rock_c + Vec2::new(a.cos(), a.sin()) * r;
            let stage = rng.unit();
            let (u1, u2, u3, u4, u5, u6, u7) = (rng.unit(), rng.unit(), rng.unit(), rng.unit(), rng.unit(), rng.unit(), rng.unit());
            // Keep ownership unique to the tile containing `p`.
            if p.x < origin.x || p.x >= origin.x + TILE || p.y < origin.y || p.y >= origin.y + TILE {
                continue;
            }
            let Some(bed_y) = floor_at(p) else { continue };
            let mut near_p = Vec::with_capacity(4);
            for &r in &surface_rocks {
                let reach = r.size.x.max(r.size.z) * 1.15 + 0.25;
                if (r.base.x - p.x).abs() <= reach && (r.base.z - p.y).abs() <= reach {
                    near_p.push(r);
                }
            }
            if near_p.is_empty() {
                continue;
            }
            let Some((rock_y, _n)) = reef_rock_top(p, &near_p, tris) else { continue };
            if rock_y < bed_y + 0.04 {
                continue;
            }
            let (length, size, blade) = {
                let prelim_col = SEA - CANOPY_DEPTH_M - rock_y;
                if prelim_col < 1.2 {
                    continue;
                }
                if stage < STAGES[0] {
                    (prelim_col * (1.06 + 0.4 * u1), 0.85 + 0.3 * u2, 0.62 + 0.3 * u3)
                } else if stage < STAGES[0] + STAGES[1] {
                    (prelim_col * (0.45 + 0.47 * u1), 0.7 + 0.3 * u2, 0.45 + 0.3 * u3)
                } else {
                    ((0.3 + 1.7 * u1).min(prelim_col * 0.9), 0.32 + 0.28 * u2, 0.1 + 0.2 * u3)
                }
            };
            // Seat gnarled haptera root knot proudly on the rock crown while its -8.5 cm
            // downward root skirt clasps convex boulders cleanly with zero air gap.
            let Some(seat_y) = reef_rock_seat(p, rock_y, 0.16 * size, &near_p, tris) else { continue };
            let root_y = rock_y.min(seat_y + 0.045 * size) - 0.015 * size;
            let column = SEA - CANOPY_DEPTH_M - root_y;
            out.push(Plant {
                root: Vec3::new(p.x, root_y, p.y),
                length,
                column,
                size,
                blade,
                seed: u4 * 997.,
                yaw: u5 * std::f32::consts::TAU,
                pigment: 0.82 + 0.18 * u6 + 0.18 * u7,
            });
        }
    }
    out
}

/// The plants of tile (x, z), stable for the tile whatever the window does.
/// `rocks` are the reef rocks round the tile (its own and its neighbours').
pub fn plants(x: i32, z: i32, sample: &Sampler, rocks: &[Instance], bounds: &[(Vec3, Vec3); 4]) -> Vec<Plant> {
    let mut rng = Rng(hash(x, z));
    let origin = Vec2::new(x as f32, z as f32) * TILE;
    // The bed on a 3 x 3 lattice over the tile, interpolated for each plant.
    let mut floor = [[f32::NAN; 3]; 3];
    let mut exposed = false;
    let mut sandy = 0.;
    for (j, row) in floor.iter_mut().enumerate() {
        for (i, f) in row.iter_mut().enumerate() {
            if let Some(s) = sample(origin + Vec2::new(i as f32, j as f32) * (TILE * 0.5)).filter(|s| s.shore > 1.5) {
                *f = s.floor;
                exposed |= s.pacific > 0.55;
                sandy += s.beach / 9.;
            }
        }
    }
    // Bull kelp holds to rock on the open coast; the Ocean Beach sand stays bare.
    if !exposed || sandy > 0.42 {
        return Vec::new();
    }
    let floor_at = |p: Vec2| -> Option<f32> {
        let g = ((p - origin) / (TILE * 0.5)).clamp(Vec2::ZERO, Vec2::splat(1.999));
        let c = g.floor();
        let (i, j) = (c.x as usize, c.y as usize);
        let t = g - c;
        let v = [floor[j][i], floor[j][i + 1], floor[j + 1][i], floor[j + 1][i + 1]];
        if v.iter().any(|f| f.is_nan()) {
            return None;
        }
        Some((v[0] * (1. - t.x) + v[1] * t.x) * (1. - t.y) + (v[2] * (1. - t.x) + v[3] * t.x) * t.y)
    };
    let mut out = Vec::new();
    let clumps = (TILE * TILE * CORE_DENSITY / CLUMP_PLANTS).ceil() as usize;
    for _ in 0..clumps {
        let centre = origin + Vec2::new(rng.unit(), rng.unit()) * TILE;
        let count = 1 + (rng.unit() * (2. * CLUMP_PLANTS - 2.)).round() as usize;
        let keep = rng.unit();
        let weight = floor_at(centre).map_or(0., |f| {
            let depth = SEA - f;
            bed(centre) * smoothstep(DEPTH_M[0], DEPTH_M[1], depth) * (1. - smoothstep(DEPTH_M[2], DEPTH_M[3], depth))
        });
        if keep >= weight {
            for _ in 0..count * 10 {
                rng.unit(); // the same draws either way, so a neighbour's change leaves the rest in place
            }
            continue;
        }
        for _ in 0..count {
            let a = rng.unit() * std::f32::consts::TAU;
            let r = CLUMP_RADIUS_M * rng.unit().sqrt();
            let p = centre + Vec2::new(a.cos(), a.sin()) * r;
            let stage = rng.unit();
            let (u1, u2, u3, u4, u5, u6, u7) = (rng.unit(), rng.unit(), rng.unit(), rng.unit(), rng.unit(), rng.unit(), rng.unit());
            let Some(bed_y) = floor_at(p) else { continue };
            let root_y = if rocks.is_empty() {
                bed_y
            } else {
                let Some(t) = rock_top(p, rocks, bounds) else { continue };
                t.max(bed_y)
            };
            let column = SEA - CANOPY_DEPTH_M - root_y;
            if column < 1.2 {
                continue;
            }
            // Stipe length, size and longest blade by stage (INFERRED within the cited ranges).
            let (length, size, blade) = if stage < STAGES[0] {
                (column * (1.06 + 0.4 * u1), 0.85 + 0.3 * u2, 0.62 + 0.3 * u3)
            } else if stage < STAGES[0] + STAGES[1] {
                (column * (0.45 + 0.47 * u1), 0.7 + 0.3 * u2, 0.45 + 0.3 * u3)
            } else {
                ((0.3 + 1.7 * u1).min(column * 0.9), 0.32 + 0.28 * u2, 0.1 + 0.2 * u3)
            };
            out.push(Plant {
                root: Vec3::new(p.x, root_y, p.y),
                length,
                column,
                size,
                blade,
                seed: u4 * 997.,
                yaw: u5 * std::f32::consts::TAU,
                pigment: 0.82 + 0.18 * u6 + 0.18 * u7,
            });
        }
    }
    out
}

/// A tile of the far ring: its plants and its reef rocks, the box round
/// the plants (their sway and blades' reach) and their far instances, which
/// a tile wholly inside the far band and the view hands over as they are.
struct Tile {
    plants: Vec<Plant>,
    rocks: Vec<Instance>,
    lo: Vec3,
    hi: Vec3,
    far: Vec<Instance>,
}

impl Tile {
    fn new(plants: Vec<Plant>, rocks: Vec<Instance>) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in &plants {
            let (a, b) = p.bounds();
            (lo, hi) = (lo.min(a), hi.max(b));
        }
        let far = plants.iter().map(|p| p.instance(KIND_FAR, 0., 1.)).collect();
        Self { plants, rocks, lo, hi, far }
    }
}

/// The draws of a frame: index ranges and instance ranges.
#[derive(Default, Clone)]
struct Frame {
    plants: [Range<u32>; 3],
    rocks: [Range<u32>; 2],
}

struct State {
    cell: Option<IVec2>,
    tiles: HashMap<(i32, i32), Tile>,
    /// Reef rocks per tile (a tile's plants read its neighbours' too).
    rocks: HashMap<(i32, i32), Vec<Instance>>,
    /// (`--reef-life` + `--kelp-forest`) Franciscan rocks per tile (claimed + outcrops).
    reef_rocks: HashMap<(i32, i32), Vec<super::reef_life::Rock>>,
    pending: Vec<(i32, i32)>,
    frame: Frame,
    /// This frame's instance lists (near, mid, far, the two rock meshes), kept for their allocations.
    lists: [Vec<(f32, Instance)>; 5],
    all: Vec<Instance>,
}

/// Optional link to `reef_life` when both `--kelp-forest` and `--reef-life`
/// are active: provides Franciscan rock placement and LOD1 mesh triangles for
/// holdfast anchoring, while `ReefLife` takes over far-ring rock rendering.
pub struct ReefAnchor {
    pub original: [(Vec3, Vec3); field::KINDS.len()],
    pub regions: u32,
    pub tris: std::sync::Arc<Vec<Vec<[Vec3; 3]>>>,
}

pub struct KelpForest {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    instances: wgpu::Buffer,
    meshes: [Range<u32>; 3],
    /// The window's rock meshes (index ranges into the habitat's buffers) and
    /// every rock kind's mesh bounds.
    rock_meshes: [Range<u32>; 2],
    rock_bounds: [(Vec3, Vec3); 4],
    reef: bool,
    rock_aprons: bool,
    reef_anchor: Option<ReefAnchor>,
    state: Mutex<State>,
}

/// One template's vertices and triangles from the GLB.
fn template(glb: &gltf::Gltf, name: &str, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>) -> Result<Range<u32>> {
    let mesh = glb.meshes().find(|m| m.name() == Some(name)).with_context(|| format!("missing kelp template {name}"))?;
    let start = indices.len() as u32;
    for p in mesh.primitives() {
        let reader = p.reader(|_| glb.blob.as_deref());
        let pos: Vec<[f32; 3]> = reader.read_positions().context("kelp positions")?.collect();
        let norm: Vec<[f32; 3]> = reader.read_normals().context("kelp normals")?.collect();
        let rgba: Vec<[u8; 4]> = reader.read_colors(0).context("kelp pigment")?.into_rgba_u8().collect();
        let uv0: Vec<[f32; 2]> = reader.read_tex_coords(0).context("kelp parts")?.into_f32().collect();
        let uv1: Vec<[f32; 2]> = reader.read_tex_coords(1).context("kelp part numbers")?.into_f32().collect();
        ensure!(
            [norm.len(), rgba.len(), uv0.len(), uv1.len()].iter().all(|&n| n == pos.len()),
            "invalid kelp vertex attributes"
        );
        let base = vertices.len() as u32;
        for i in 0..pos.len() {
            vertices.push(Vertex { pos: pos[i], normal: norm[i], color: rgba[i], blade: [uv0[i][0], uv0[i][1], uv1[i][0], uv1[i][1]] });
        }
        for id in reader.read_indices().context("kelp indices")?.into_u32() {
            ensure!(id < pos.len() as u32, "invalid kelp index");
            indices.push(base + id);
        }
    }
    Ok(start..indices.len() as u32)
}

impl KelpForest {
    /// `rock_meshes`: the habitat's index ranges of kinds 14 and 15;
    /// `rock_bounds`: the mesh bounds of `ROCK_KINDS`.
    pub fn new(
        ctx: &GpuContext,
        root: &Path,
        rock_meshes: [Range<u32>; 2],
        rock_bounds: [(Vec3, Vec3); 4],
        reef: bool,
        rock_aprons: bool,
        reef_anchor: Option<ReefAnchor>,
    ) -> Result<Self> {
        let dir = root.join("public/assets/ocean");
        let source: eo_assets::AssetRef = serde_json::from_slice(&std::fs::read(dir.join("kelp-forest.provenance.json"))?)?;
        let bytes = eo_assets::glb::read_verified(&source.path(root), &source)?;
        let glb = gltf::Gltf::from_slice(&bytes)?;
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        let meshes = [
            template(&glb, "nereo-near", &mut vertices, &mut indices)?,
            template(&glb, "nereo-mid", &mut vertices, &mut indices)?,
            template(&glb, "nereo-far", &mut vertices, &mut indices)?,
        ];
        let d = &ctx.device;
        let fixed = |label, contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
        Ok(Self {
            vertices: fixed("kelp forest templates", bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX),
            indices: fixed("kelp forest triangles", bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
            instances: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kelp forest plants in view"),
                size: (MAX_INSTANCES * size_of::<Instance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            meshes,
            rock_meshes,
            rock_bounds,
            reef,
            rock_aprons,
            reef_anchor,
            state: Mutex::new(State {
                cell: None,
                tiles: HashMap::new(),
                rocks: HashMap::new(),
                reef_rocks: HashMap::new(),
                pending: Vec::new(),
                frame: Frame::default(),
                lists: Default::default(),
                all: Vec::new(),
            }),
        })
    }

    /// The reef rocks of tile (x, z), as the window places them.
    fn rocks_of(&self, st: &mut State, x: i32, z: i32, sample: &Sampler) -> Vec<Instance> {
        if let Some(r) = st.rocks.get(&(x, z)) {
            return r.clone();
        }
        let mut groups: [Vec<Instance>; field::KINDS.len()] = Default::default();
        if self.reef {
            field::reef(x, z, sample, &mut groups);
            if self.rock_aprons {
                field::rock_aprons(x, z, sample, &mut groups);
            }
        }
        let rocks: Vec<Instance> = ROCK_KINDS.iter().flat_map(|&k| groups[k].iter().copied()).collect();
        st.rocks.insert((x, z), rocks.clone());
        rocks
    }

    /// The Franciscan rocks of tile `(x, z)` (claimed stones + outcrops) when `--reef-life` is on.
    fn reef_rocks_of(&self, st: &mut State, x: i32, z: i32, sample: &Sampler, anchor: &ReefAnchor) -> Vec<super::reef_life::Rock> {
        if let Some(r) = st.reef_rocks.get(&(x, z)) {
            return r.clone();
        }
        let mut groups: [Vec<Instance>; field::KINDS.len()] = Default::default();
        if self.reef {
            field::reef(x, z, sample, &mut groups);
            if self.rock_aprons {
                field::rock_aprons(x, z, sample, &mut groups);
            }
        }
        let forms = super::reef_life::Forms { sites: Vec::new(), original: anchor.original, regions: anchor.regions };
        let rocks = super::reef_life::tile_rocks(x, z, &groups, sample, &forms);
        st.reef_rocks.insert((x, z), rocks.clone());
        rocks
    }

    fn generate(&self, st: &mut State, x: i32, z: i32, sample: &Sampler) {
        if let Some(anchor) = &self.reef_anchor {
            let mut near_rocks = Vec::new();
            for dz in -1..=1 {
                for dx in -1..=1 {
                    near_rocks.extend(self.reef_rocks_of(st, x + dx, z + dz, sample, anchor));
                }
            }
            let plants = plants_on_reef(x, z, sample, &near_rocks, &anchor.tris);
            // ReefLife draws Franciscan LOD1 far rocks cleanly, so no old blob copies here.
            st.tiles.insert((x, z), Tile::new(plants, Vec::new()));
            return;
        }
        let mut near_rocks = Vec::new();
        for dz in -1..=1 {
            for dx in -1..=1 {
                near_rocks.extend(self.rocks_of(st, x + dx, z + dz, sample));
            }
        }
        let rocks = self.rocks_of(st, x, z, sample);
        let plants = plants(x, z, sample, &near_rocks, &self.rock_bounds);
        st.tiles.insert((x, z), Tile::new(plants, rocks));
    }

    /// A new window cell: keep the ring's tiles, make the window's own tiles
    /// now and queue the rest nearest first. On a live 1-tile step, only the
    /// immediate 3x3 ring builds synchronously so crossing frames stay under 10 ms.
    pub fn enter(&self, cell: IVec2, sample: &Sampler) {
        let mut st = self.state.lock().unwrap();
        if st.cell == Some(cell) {
            return;
        }
        let smooth_step = st.cell.is_some_and(|old| (old.x - cell.x).abs().max((old.y - cell.y).abs()) == 1);
        st.cell = Some(cell);
        let inside = |&(x, z): &(i32, i32), ring: i32| (x - cell.x).abs() <= ring && (z - cell.y).abs() <= ring;
        st.tiles.retain(|k, _| inside(k, FAR_RING));
        st.rocks.retain(|k, _| inside(k, FAR_RING + 1));
        st.reef_rocks.retain(|k, _| inside(k, FAR_RING + 1));
        let mut missing = Vec::new();
        for z in cell.y - FAR_RING..=cell.y + FAR_RING {
            for x in cell.x - FAR_RING..=cell.x + FAR_RING {
                if !st.tiles.contains_key(&(x, z)) {
                    missing.push((x, z));
                }
            }
        }
        // Farthest first in the list: `pop` takes the nearest.
        missing.sort_by_key(|&(x, z)| std::cmp::Reverse((x - cell.x).pow(2) + (z - cell.y).pow(2)));
        st.pending = missing;
        let sync_ring = if smooth_step { 1 } else { field::RING };
        while st.pending.last().is_some_and(|k| inside(k, sync_ring)) {
            let (x, z) = st.pending.pop().unwrap();
            self.generate(&mut st, x, z, sample);
        }
    }

    /// The canopy over the window's square (`canopy::write`): per plant its
    /// blade area (m2), where it lies (x, z), its depth under the mean
    /// surface and the radius its blades spread over (m).
    pub fn canopy(&self, centre: Vec2) -> Vec<super::canopy::Disc> {
        let st = self.state.lock().unwrap();
        let half = TILE * (field::RING as f32 + 0.5) + 2.;
        let mut out = Vec::new();
        for tile in st.tiles.values() {
            for p in &tile.plants {
                let at = Vec2::new(p.root.x, p.root.z);
                if (at - centre).abs().max_element() > half {
                    continue;
                }
                let blades = 48. * blade_share(p);
                let longest = BLADE_MAX_M * p.blade;
                // The fan's blades average 0.75 of the longest and 6.5 cm across (the
                // template's); a streaming bunch covers about 0.4 of its blades' area
                // (they overlap; INFERRED).
                let area = blades * longest * 0.75 * 0.065 * p.size * 0.4;
                let (depth, reach) = if p.in_canopy() {
                    // The slack stipe and the blades spread across the surface down the plant's rest drift.
                    (CANOPY_DEPTH_M, 0.5 * (p.length - p.column) + 0.55 * longest)
                } else {
                    (SEA - p.root.y - p.length, 0.4 * longest)
                };
                let drift = rest_dir(p.seed) * (0.5 * (p.length - p.column).max(0.) + 0.3 * longest);
                out.push(super::canopy::Disc { at: at + drift, depth, area, radius: reach.max(0.5) });
            }
        }
        out
    }

    /// Choose the plants and far rocks in view this frame and upload them.
    /// `defer_gen`: skip background far-tile generation on a live tile-crossing frame
    /// so `rebuild` and `kelp` never stack CPU work on the same frame.
    pub fn update(&self, q: &wgpu::Queue, cam: &camera::Camera, sample: &Sampler, defer_gen: bool) {
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        let Some(cell) = st.cell else { return };
        if !defer_gen {
            let budget = if st.pending.len() > 80 { 8 } else { TILES_PER_FRAME };
            for _ in 0..budget {
                let Some((x, z)) = st.pending.pop() else { break };
                self.generate(st, x, z, sample);
            }
        }
        let planes = camera::frustum_planes(cam.view_proj());
        let eye = cam.eye;
        // Distance from the eye to a plant's column (its holdfast up to the surface).
        let column_distance = |root: Vec3| -> f32 {
            let h = Vec2::new(root.x - eye.x, root.z - eye.z).length();
            let dy = if eye.y < root.y { root.y - eye.y } else { (eye.y - SEA).max(0.) };
            (h * h + dy * dy).sqrt()
        };
        let mut lists = std::mem::take(&mut st.lists);
        for l in &mut lists {
            l.clear();
        }
        for (&(tx, tz), tile) in &st.tiles {
            if !tile.plants.is_empty() {
                // The box's nearest and farthest points bound every plant's column distance.
                let near = tile.lo.max(eye.min(tile.hi)).distance(eye);
                let far = (eye - tile.lo).abs().max((eye - tile.hi).abs()).length();
                if near <= LOD_M[5] && camera::aabb_visible(&planes, tile.lo, tile.hi) {
                    if near >= LOD_M[3] && far <= LOD_M[4] {
                        // Wholly in the far band and at least partly in view: the tile's far
                        // instances as they are (the few out of view cost only their vertices).
                        lists[2].extend(tile.far.iter().map(|&i| (0., i)));
                    } else {
                        for p in &tile.plants {
                            let d = column_distance(p.root);
                            if d > LOD_M[5] {
                                continue;
                            }
                            let (lo, hi) = p.bounds();
                            if !camera::aabb_visible(&planes, lo, hi) {
                                continue;
                            }
                            for (t, lo, hi) in templates(d).into_iter().flatten() {
                                lists[t].push((d, p.instance(KIND_NEAR + t as u32, lo, hi)));
                            }
                        }
                    }
                }
            }
            // The far copies of the window's reef rocks (`fade.x` 1: none in the window, 2: the window's own dissolves 10-15 m).
            let in_window = (tx - cell.x).abs() <= field::RING && (tz - cell.y).abs() <= field::RING;
            for r in &tile.rocks {
                let at = Vec3::new(r.at[0], r.at[1], r.at[2]);
                let size = r.shape[0].max(r.shape[2]) * 1.2;
                let d = at.distance(eye);
                if d - size < FAR_ROCK_FROM_M && in_window || d - size > LOD_M[5] {
                    continue;
                }
                if !camera::aabb_visible(&planes, at - Vec3::splat(size), at + Vec3::splat(size)) {
                    continue;
                }
                let (mesh, copy) = far_rock(r, &self.rock_bounds, in_window);
                lists[3 + mesh].push((d, copy));
            }
        }
        // Near first, nearest first: the depth test then rejects what the near
        // plants hide (the far ones are thin and left in tile order).
        let mut all = std::mem::take(&mut st.all);
        all.clear();
        let mut ranges: [Range<u32>; 5] = Default::default();
        for (i, list) in lists.iter_mut().enumerate() {
            if i < 2 {
                list.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            }
            let start = all.len() as u32;
            let room = MAX_INSTANCES - all.len();
            all.extend(list.iter().take(room).map(|e| e.1));
            ranges[i] = start..all.len() as u32;
        }
        if !all.is_empty() {
            q.write_buffer(&self.instances, 0, bytemuck::cast_slice(&all));
        }
        st.lists = lists;
        st.all = all;
        st.frame = Frame { plants: [ranges[0].clone(), ranges[1].clone(), ranges[2].clone()], rocks: [ranges[3].clone(), ranges[4].clone()] };
        // `EO_KELP_DEBUG=1`: every 240th frame, what the forest holds and draws.
        static FRAMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if std::env::var_os("EO_KELP_DEBUG").is_some() && FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 240 == 0 {
            let held: usize = st.tiles.values().map(|t| t.plants.len()).sum();
            eprintln!(
                "kelp forest: {} tiles ({} pending), {held} plants; drawn near {} mid {} far {}, far rocks {} + {}",
                st.tiles.len(), st.pending.len(), ranges[0].len(), ranges[1].len(), ranges[2].len(), ranges[3].len(), ranges[4].len()
            );
        }
    }

    /// Draw this frame's plants and far rocks (after the habitat's own draws,
    /// with its pipeline and bind groups set; `habitat` its vertex and index buffers).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, habitat: (&wgpu::Buffer, &wgpu::Buffer)) {
        let st = self.state.lock().unwrap();
        let f = &st.frame;
        pass.set_vertex_buffer(1, self.instances.slice(..));
        if f.rocks.iter().any(|r| !r.is_empty()) {
            pass.set_vertex_buffer(0, habitat.0.slice(..));
            pass.set_index_buffer(habitat.1.slice(..), wgpu::IndexFormat::Uint32);
            for (mesh, inst) in self.rock_meshes.iter().zip(&f.rocks) {
                if !inst.is_empty() && !mesh.is_empty() {
                    pass.draw_indexed(mesh.clone(), 0, inst.clone());
                }
            }
        }
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        for (mesh, inst) in self.meshes.iter().zip(&f.plants) {
            if !inst.is_empty() {
                pass.draw_indexed(mesh.clone(), 0, inst.clone());
            }
        }
    }
}

/// The templates (0 near, 1 mid, 2 far) a plant at column distance `d`
/// draws with and the screen-dither band [lo, hi) each keeps: one template
/// outside the hand-over bands, two inside one, their bands side by side, so
/// a hand-over neither doubles nor drops a pixel; the far one thins out at
/// the far end.
pub fn templates(d: f32) -> [Option<(usize, f32, f32)>; 2] {
    let near_mid = smoothstep(LOD_M[0], LOD_M[1], d);
    let mid_far = smoothstep(LOD_M[2], LOD_M[3], d);
    let gone = smoothstep(LOD_M[4], LOD_M[5], d);
    let mut out = [None; 2];
    let mut n = 0;
    let mut push = |t: usize, lo: f32, hi: f32| {
        if hi > lo {
            out[n] = Some((t, lo, hi));
            n += 1;
        }
    };
    push(0, near_mid, 1.);
    if near_mid < 1. {
        push(1, 0., near_mid);
    } else {
        push(1, mid_far, 1.);
    }
    push(2, 0., mid_far.min(1. - gone));
    out
}

/// A reef rock's far copy: the mesh it is drawn with (0: kind 14's, 1:
/// 15's) and its instance. A ledge or boulder becomes a block or outcrop of
/// its own extent; `traits.y` 2 where the window draws the rock itself (the
/// copy fills in where the window's dissolves), 1 where it does not.
fn far_rock(r: &Instance, bounds: &[(Vec3, Vec3); 4], in_window: bool) -> (usize, Instance) {
    let k = ROCK_KINDS.iter().position(|&k| k as f32 == r.traits[0]).unwrap_or(0);
    let mesh = if k == 0 || k == 2 { 0 } else { 1 };
    let mut copy = *r;
    if k >= 2 {
        let (lo, hi) = bounds[k];
        let (blo, bhi) = bounds[mesh];
        let s = (hi - lo) / (bhi - blo).max(Vec3::splat(1e-3));
        let offset = ((hi + lo) - (bhi + blo) * s) * 0.5;
        copy.shape[0] *= s.x;
        copy.shape[1] *= s.y;
        copy.shape[2] *= s.z;
        // habitat.wgsl rotate_xz.
        let (sn, cs) = r.at[3].sin_cos();
        let o = Vec3::new(offset.x * r.shape[0], offset.y * r.shape[1], offset.z * r.shape[2]);
        copy.at[0] += cs * o.x - sn * o.z;
        copy.at[1] += o.y;
        copy.at[2] += sn * o.x + cs * o.z;
    }
    copy.traits[0] = ROCK_KINDS[mesh] as f32;
    copy.traits[1] = if in_window { 2. } else { 1. };
    (mesh, copy)
}

/// The share of the near template's 48 blades a plant keeps (kelp_forest.wgsl's
/// `keep`): 62-100 % for a grown plant, fewer for a young one.
fn blade_share(p: &Plant) -> f32 {
    (0.62 + 0.38 * frac(p.seed * 0.618)) * (0.12 + 0.88 * smoothstep(0.35, 0.85, p.size))
}

fn frac(x: f32) -> f32 {
    x - x.floor()
}

/// The direction a plant's canopy drifts in still water (its seed's; the
/// shader's `kf_rest`).
fn rest_dir(seed: f32) -> Vec2 {
    let a = frac(seed * 0.381966) * std::f32::consts::TAU;
    Vec2::new(a.cos(), a.sin())
}

/// The forest's WGSL constants (kelp_forest.wgsl reads them).
pub fn constants(on: bool) -> String {
    let hrms = eo_water::waves::SWELL_HS[0] / std::f64::consts::SQRT_2;
    format!(
        "const KELP_FOREST: bool = {on};\nconst KF_NEAR: u32 = {KIND_NEAR}u;\nconst KF_MID: u32 = {KIND_MID}u;\nconst KF_FAR: u32 = {KIND_FAR}u;\n\
         const KF_BLADE_MAX: f32 = {BLADE_MAX_M:.3};\nconst KF_CANOPY_Y: f32 = {:.4};\n\
         const KF_HRMS: f32 = {hrms:.4};\nconst KF_FAR_FADE: vec2f = vec2f({:.2}, {:.2});\n",
        SEA - CANOPY_DEPTH_M,
        LOD_M[4],
        LOD_M[5],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn reef_sampler(floor: f32, pacific: f32, beach: f32) -> Sampler {
        Arc::new(move |p: Vec2| Some(field::Site { floor: floor + 0.02 * (p.x * 0.3).sin(), shore: 80., beach, pacific, offshore: false }))
    }

    fn census(sample: &Sampler, n: i32) -> Vec<Plant> {
        let none = [(Vec3::ZERO, Vec3::ZERO); 4];
        let mut all = Vec::new();
        for z in -n..n {
            for x in -n..n {
                all.extend(plants(x, z, sample, &[], &none));
            }
        }
        all
    }

    #[test]
    fn a_tile_always_grows_the_same_plants() {
        let s = reef_sampler(SEA - 9., 0.9, 0.);
        let none = [(Vec3::ZERO, Vec3::ZERO); 4];
        let mut compared = 0;
        for x in -20..20 {
            let (a, b) = (plants(x, -7, &s, &[], &none), plants(x + 1, -7, &s, &[], &none));
            assert_eq!(a, plants(x, -7, &s, &[], &none));
            if !a.is_empty() && !b.is_empty() {
                assert_ne!(a, b);
                compared += 1;
            }
        }
        assert!(compared > 5);
    }

    #[test]
    fn the_bed_holds_its_cited_density_with_clearings() {
        let s = reef_sampler(SEA - 9., 0.9, 0.);
        let n = 40;
        let all = census(&s, n);
        let area = (2 * n) as f32 * TILE * (2 * n) as f32 * TILE;
        let mean = all.len() as f32 / area;
        // The core's density times the bed's share, within sampling error.
        let expected = CORE_DENSITY * BED_SHARE;
        assert!((mean / expected - 1.).abs() < 0.25, "mean {mean} plants/m2, expected about {expected}");
        // Clearings: a good share of 6 m tiles hold no plant.
        let mut empty = 0;
        for z in -n..n {
            for x in -n..n {
                empty += usize::from(plants(x, z, &s, &[], &[(Vec3::ZERO, Vec3::ZERO); 4]).is_empty());
            }
        }
        let share = empty as f32 / ((2 * n) * (2 * n)) as f32;
        eprintln!("kelp bed census: {mean:.3} plants/m2 (expected {expected:.3}), {share:.3} of tiles empty");
        assert!(share > 0.2 && share < 0.6, "{share} of tiles are clearings");
    }

    #[test]
    fn plants_keep_to_rocky_exposed_coast_and_their_depths() {
        assert!(census(&reef_sampler(SEA - 9., 0.2, 0.), 6).is_empty(), "the Bay grows no bull kelp here");
        assert!(census(&reef_sampler(SEA - 9., 0.9, 0.9), 6).is_empty(), "sand beach");
        assert!(census(&reef_sampler(SEA - 30., 0.9, 0.), 6).is_empty(), "too deep");
        assert!(census(&reef_sampler(SEA - 1.0, 0.9, 0.), 6).is_empty(), "too shallow");
        for p in census(&reef_sampler(SEA - 9., 0.9, 0.), 10) {
            assert!(p.length > 0.25 && p.length < 36., "stipe {}", p.length);
            assert!(p.column > 1.2 && p.root.y < SEA - 1.);
            assert!(p.blade > 0. && p.blade <= 0.92);
        }
    }

    #[test]
    fn most_plants_reach_the_canopy_and_some_stand_below_it() {
        let all = census(&reef_sampler(SEA - 9., 0.9, 0.), 20);
        let canopy = all.iter().filter(|p| p.in_canopy()).count() as f32 / all.len() as f32;
        assert!((canopy - STAGES[0]).abs() < 0.05, "{canopy}");
    }

    #[test]
    fn holdfasts_stand_on_the_rock_under_them() {
        let s = reef_sampler(SEA - 9., 0.9, 0.);
        let mut bounds = [(Vec3::ZERO, Vec3::ZERO); 4];
        bounds[0] = (Vec3::new(-1., -0.9, -1.), Vec3::new(1., 0.9, 1.));
        // A wide flat rock over the whole tile, 1.5 m high at its crown.
        let rock = Instance { at: [3., SEA - 9., 3., 0.4], shape: [8., 1.5 / 0.9, 8., 0.], traits: [14., 0., 0., 1.] };
        let ps = plants(0, 0, &s, &[rock], &bounds);
        assert!(!ps.is_empty());
        for p in ps {
            assert!(p.root.y > SEA - 9. + 0.5, "{:?}", p.root);
            assert!(p.root.y < SEA - 9. + 1.5);
        }
    }

    #[test]
    fn template_hand_overs_neither_double_nor_drop_a_pixel() {
        for i in 0..=4600 {
            let d = i as f32 * 0.01;
            let bands: Vec<_> = templates(d).into_iter().flatten().collect();
            assert!(!bands.is_empty() || d >= LOD_M[5], "{d}");
            // Side by side from 0: the kept share of the screen is one less the far end's fade.
            let mut sorted = bands.clone();
            sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut at = 0.;
            for (_, lo, hi) in &sorted {
                assert!((lo - at).abs() < 1e-6, "{d}: gap or overlap at {at} ({bands:?})");
                at = *hi;
            }
            let kept = 1. - smoothstep(LOD_M[4], LOD_M[5], d);
            assert!((at - kept).abs() < 1e-6 || bands.is_empty(), "{d}: {at} kept, {kept} expected");
            // Only neighbouring templates meet.
            if bands.len() == 2 {
                assert_eq!(bands[0].0.abs_diff(bands[1].0), 1, "{d}");
            }
        }
    }

    #[test]
    fn a_far_rock_copy_spans_its_rock() {
        let mut bounds = [(Vec3::ZERO, Vec3::ZERO); 4];
        bounds[0] = (Vec3::new(-1.06, -0.92, -1.07), Vec3::new(1.04, 0.86, 1.12));
        bounds[1] = (Vec3::new(-1.09, -0.76, -0.97), Vec3::new(1.06, 0.93, 1.11));
        bounds[2] = (Vec3::new(-0.88, -0.37, -0.61), Vec3::new(0.98, 0.56, 0.65));
        bounds[3] = (Vec3::new(-0.70, -0.71, -0.60), Vec3::new(1.10, 0.60, 0.65));
        let world = |i: &Instance, p: Vec3| {
            let q = p * Vec3::new(i.shape[0], i.shape[1], i.shape[2]);
            let (s, c) = i.at[3].sin_cos();
            Vec3::new(c * q.x - s * q.z + i.at[0], q.y + i.at[1], s * q.x + c * q.z + i.at[2])
        };
        for (kind, k) in [(field::LEDGE, 2), (field::BOULDER, 3), (14, 0)] {
            let r = Instance { at: [10., -9., 4., 0.7], shape: [1.3, 0.8, 1.1, 0.], traits: [kind as f32, 0., 0., 1.] };
            let (mesh, copy) = far_rock(&r, &bounds, true);
            assert_eq!(copy.traits[0], ROCK_KINDS[mesh] as f32);
            assert_eq!(copy.traits[1], 2.);
            let (lo, hi) = bounds[k];
            let (blo, bhi) = bounds[mesh];
            for (a, b) in [(lo, blo), (hi, bhi)] {
                assert!(world(&r, a).distance(world(&copy, b)) < 1e-4, "{kind}");
            }
        }
    }

    #[test]
    fn holdfasts_on_reef_life_rocks_never_sit_on_bare_sand() {
        let s = reef_sampler(SEA - 9., 0.9, 0.);
        // A 2 m x 2 m flat-topped Franciscan rock sitting at (3, 3) inside tile (0, 0).
        let rock = super::super::reef_life::Rock {
            base: Vec3::new(3., SEA - 9. - 0.02, 3.),
            size: Vec3::new(1.2, 0.9, 1.2),
            yaw: 0.3,
            mesh: 0,
            mirror: false,
        };
        let top_tris = vec![vec![
            [Vec3::new(-1., 1., -1.), Vec3::new(1., 1., -1.), Vec3::new(1., 1., 1.)],
            [Vec3::new(-1., 1., -1.), Vec3::new(1., 1., 1.), Vec3::new(-1., 1., 1.)],
        ]];
        // Tile with no rocks produces zero plants (bare sand stays bare).
        assert!(plants_on_reef(0, 0, &s, &[], &top_tris).is_empty());
        // Over several tiles with a rock present, every placed holdfast sits on the rock crown.
        let mut total = 0;
        for tx in -6..6 {
            let mut r = rock;
            r.base.x = tx as f32 * TILE + 3.;
            for p in plants_on_reef(tx, 0, &s, &[r], &top_tris) {
                assert!(p.root.y > SEA - 9. + 0.6, "holdfast not on rock: {:?}", p.root);
                total += 1;
            }
        }
        assert!(total > 0, "rock-anchored bed grew plants");
    }

    #[test]
    fn the_shader_constants_parse() {
        let src = format!("{}fn f()->f32{{return KF_BLADE_MAX+KF_CANOPY_Y+KF_HRMS+KF_FAR_FADE.x+f32(KF_NEAR+KF_MID+KF_FAR)+select(0.,1.,KELP_FOREST);}}", constants(true));
        wgpu::naga::front::wgsl::parse_str(&src).unwrap();
    }
}
