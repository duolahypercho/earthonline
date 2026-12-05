//! (`--reef-life`, `--bay-bed-life`) Rock with real shapes and the life on it.
//!
//! The habitat's stones (`materials::STONE_KINDS`) keep their places, sizes
//! and collision; where a region's switch is on this module takes them over
//! (`claim`) and draws Franciscan Complex rock families from
//! `public/assets/ocean/reef-life.glb` (scripts/blender-ocean/export_reef_life.py)
//! fitted to the same footprint, with the kelp holdfasts and short algae of
//! the habitat still standing on the stone's crown. It adds outcrops where
//! the Pacific bottom is rocky reef (solid to the swimmer through
//! `ocean_life::stones`), cobble and shell aprons round them, and the life
//! attached to the rock by orientation and depth: crusts, turf, anemone
//! carpets and sponges in the shader (`reef_life.wgsl`), and urchins, sea
//! stars, plumose and strawberry anemones, sponges, coralline and red algal
//! tufts, Pterygophora and Laminaria as instances. In the Bay the stones
//! carry barnacles, mussels and silt, and shell lies on the bed.
//!
//! Life sits on the surface sampled from the rock meshes, so it never floats.
//! Small life is drawn only in the window's inner 3 x 3 tiles and fades out
//! (dithered) between 4.5 and 6 m, nearer than the ring it is dropped from;
//! the outer ring draws each rock family's coarse level.
use super::field::{Instance, KINDS, RING, SEA, Sampler, TILE};
use super::materials::STONE_KINDS;
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec2, Vec3};
use std::{collections::HashMap, ops::Range, sync::Mutex};
use wgpu::util::DeviceExt;

/// Pacific rock and its life (`--reef-life`).
pub const REGION_PACIFIC: u32 = 1;
/// The Bay's near-shore rock and bed (`--bay-bed-life`).
pub const REGION_BAY: u32 = 2;

/// The library's meshes in the builder's order (export_reef_life.py).
pub const MESHES: [&str; 36] = [
    "greenstone-block",
    "greenstone-split",
    "pillow-mound",
    "greywacke-ledge",
    "greywacke-tilted",
    "chert-ribs",
    "boulder-pile",
    "slab-overhang",
    "greenstone-block-lod1",
    "greenstone-split-lod1",
    "pillow-mound-lod1",
    "greywacke-ledge-lod1",
    "greywacke-tilted-lod1",
    "chert-ribs-lod1",
    "boulder-pile-lod1",
    "slab-overhang-lod1",
    "cobble-round",
    "cobble-angular",
    "cobble-slab",
    "urchin-purple",
    "urchin-red",
    "bat-star",
    "ochre-star",
    "plumose-anemone",
    "strawberry-anemones",
    "sponge-cushion",
    "coralline-tuft",
    "red-tuft",
    "pterygophora",
    "laminaria",
    "mussel-clump",
    "barnacle-cluster",
    "shell-clam",
    "shell-mussel",
    "urchin-purple-lod1",
    "urchin-red-lod1",
];
/// Rock families 0..8; each one's coarse level is `FAMILIES` further on.
pub const FAMILIES: usize = 8;
pub const COBBLE: usize = 16;
pub const URCHIN_PURPLE: usize = 19;
pub const URCHIN_RED: usize = 20;
pub const BAT_STAR: usize = 21;
pub const OCHRE_STAR: usize = 22;
pub const METRIDIUM: usize = 23;
pub const CORYNACTIS: usize = 24;
pub const SPONGE: usize = 25;
pub const CORALLINE: usize = 26;
pub const RED_TUFT: usize = 27;
pub const PTERYGOPHORA: usize = 28;
pub const LAMINARIA: usize = 29;
pub const MUSSELS: usize = 30;
pub const BARNACLES: usize = 31;
pub const SHELL_CLAM: usize = 32;
pub const SHELL_MUSSEL: usize = 33;
/// The urchins' coarse levels (`URCHIN_PURPLE`, `URCHIN_RED` + `URCHIN_COARSE`).
pub const URCHIN_COARSE: usize = 15;
/// The rock families' highest point (normalised; export_reef_life.py writes
/// each family's in the provenance, `rockTops`; a test holds the library to it).
pub const ROCK_TOP: f32 = 1.3;
/// The skirt below the bed (normalised).
pub const ROCK_SKIRT: f32 = -0.35;

/// The drawn bed stands this far over the sampled floor (`ocean_life::sediment`);
/// whatever lies on the bed sits on the drawn one.
const BED_LIFT: f32 = 0.012;

/// Instance flags (`Life::traits[3]`).
pub const SMALL: u32 = 1;
/// Far-ring rock copy (`--kelp-forest` + `--reef-life`): fades across `KF_FAR_FADE` instead of 10-15 m.
pub const FAR_ROCK: u32 = 2;

/// One drawn form: place and Bay/Pacific barren share, rotation, size (metres
/// per mesh unit; x < 0 mirrors) and sway phase, and mesh id, palette pick,
/// region code (0 Pacific, 1 sand-scoured Pacific, 2 Bay) and flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Life {
    pub at: [f32; 4],
    pub rot: [f32; 4],
    pub size: [f32; 4],
    pub traits: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 3],
    normal: [f32; 3],
    color: [u8; 4],
}

/// A point on a rock mesh where life may attach (mesh units).
#[derive(Clone, Copy, Debug)]
pub struct RockSite {
    pub pos: Vec3,
    pub normal: Vec3,
    /// Mesh-unit area this site stands for.
    pub area: f32,
    /// Ambient occlusion baked in the mesh (1 open, 0 shut).
    pub ao: f32,
}

/// What placement needs from the library and the habitat.
pub struct Forms {
    /// Per mesh id: attachment sites (rock families and cobbles; else empty).
    pub sites: Vec<Vec<RockSite>>,
    /// The habitat's own stone meshes' bounds (`OceanLife::stone_bounds`).
    pub original: [(Vec3, Vec3); KINDS.len()],
    pub regions: u32,
}

/// One tile's take: the stones claimed from the habitat, the placed Franciscan
/// rocks (claimed + outcrops, reused by kelp holdfasts and resting fish), and
/// what is drawn.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct TileLife {
    pub claimed: Vec<(usize, Instance)>,
    pub rocks: Vec<Rock>,
    pub life: Vec<Life>,
}

// ---------------------------------------------------------------------------
// Deterministic randomness: its own streams, so the habitat's stay as before.
// ---------------------------------------------------------------------------
fn hash(x: i32, z: i32, salt: u32) -> u32 {
    let mut n = (x as u32).wrapping_mul(0x9e37_79b1) ^ (z as u32).wrapping_mul(0x85eb_ca77) ^ salt;
    n ^= n >> 16;
    n = n.wrapping_mul(0x7feb_352d);
    n ^= n >> 15;
    n = n.wrapping_mul(0x846c_a68b);
    n ^ (n >> 16)
}
struct Rng(u32);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 16_777_216.
    }
    fn between(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
    fn chance(&mut self, p: f32) -> bool {
        self.unit() < p
    }
    /// Poisson-ish count with this mean (one draw per unit, then the remainder).
    fn count(&mut self, mean: f32) -> usize {
        let whole = mean.floor();
        whole as usize + usize::from(self.chance(mean - whole))
    }
    fn pick(&mut self, weights: &[(usize, f32)]) -> usize {
        let total: f32 = weights.iter().map(|w| w.1).sum();
        let mut u = self.unit() * total;
        for &(id, w) in weights {
            if u < w {
                return id;
            }
            u -= w;
        }
        weights[weights.len() - 1].0
    }
}

/// The habitat shader's `grain` and `stone_noise` (habitat.wgsl), so a clump
/// placed here lands on the carpet the shader paints there.
fn fract(x: f32) -> f32 {
    x - x.floor()
}
fn grain(p: Vec3) -> f32 {
    let mut a = Vec3::new(fract(p.x * 0.1081), fract(p.y * 0.1037), fract(p.z * 0.0953));
    let d = a.dot(Vec3::new(a.y, a.z, a.x) + 19.31);
    a += d;
    fract((a.x + a.y) * a.z)
}
pub fn stone_noise(p: Vec3) -> f32 {
    let cell = p.floor();
    let v = p - cell;
    let u = v * v * (3. - 2. * v);
    let g = |x: f32, y: f32, z: f32| grain(cell + Vec3::new(x, y, z));
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let a = mix(g(0., 0., 0.), g(1., 0., 0.), u.x);
    let b = mix(g(0., 1., 0.), g(1., 1., 0.), u.x);
    let c = mix(g(0., 0., 1.), g(1., 0., 1.), u.x);
    let e = mix(g(0., 1., 1.), g(1., 1., 1.), u.x);
    mix(mix(a, b, u.y), mix(c, e, u.y), u.z)
}
/// reef_life.wgsl's `rl_patch_id`: the clone (or sponge) patch around p.
pub fn patch_id(p: Vec3, cell: f32, salt: f32) -> f32 {
    let w = Vec3::new(stone_noise(p * 0.9 + salt), stone_noise(p * 0.9 + (salt + 13.)), stone_noise(p * 0.9 + (salt + 29.))) - 0.5;
    grain((p / cell + 2.2 * w).floor() + salt)
}
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// The sampled sea floor memoised on the drawn bed's 1 m lattice (the
/// sediment's vertices stand on whole metres, `ocean_life::sediment`): the
/// floor between nodes bilinear, as drawn to within millimetres, the rest
/// from the nearest node. One placement asks for the same few hundred
/// points again and again, and in the city's grid each sample measures the
/// exact distance to the shore.
pub struct Bed<'a> {
    sample: &'a Sampler,
    nodes: std::cell::RefCell<HashMap<(i32, i32), Option<super::field::Site>>>,
}
impl<'a> Bed<'a> {
    pub fn new(sample: &'a Sampler) -> Self {
        Self { sample, nodes: Default::default() }
    }
    fn node(&self, x: i32, z: i32) -> Option<super::field::Site> {
        *self.nodes.borrow_mut().entry((x, z)).or_insert_with(|| (self.sample)(Vec2::new(x as f32, z as f32)))
    }
    pub fn get(&self, p: Vec2) -> Option<super::field::Site> {
        let f = p.floor();
        let t = p - f;
        let (x, z) = (f.x as i32, f.y as i32);
        let [a, b, c, d] = [self.node(x, z)?, self.node(x + 1, z)?, self.node(x, z + 1)?, self.node(x + 1, z + 1)?];
        let floor = (a.floor * (1. - t.x) + b.floor * t.x) * (1. - t.y) + (c.floor * (1. - t.x) + d.floor * t.x) * t.y;
        let near = match (t.x > 0.5, t.y > 0.5) {
            (false, false) => a,
            (true, false) => b,
            (false, true) => c,
            (true, true) => d,
        };
        Some(super::field::Site { floor, ..near })
    }
    /// Nodes sampled so far (tests).
    pub fn sampled(&self) -> usize {
        self.nodes.borrow().len()
    }
}

/// The habitat's rotation about y by its heading (`rotate_xz` in habitat.wgsl).
fn heading(yaw: f32) -> Quat {
    Quat::from_rotation_y(-yaw)
}

// ---------------------------------------------------------------------------
// Placement.
// ---------------------------------------------------------------------------

/// Where a vertical ray at world `(x, z)` meets a rock's mesh triangles:
/// returns the highest surface `(world_y, upward_world_normal)`.
pub fn rock_surface(rock: &Rock, tris: &[[Vec3; 3]], p: Vec2) -> Option<(f32, Vec3)> {
    let reach = rock.size.x.max(rock.size.z) * 1.12;
    let d = p - Vec2::new(rock.base.x, rock.base.z);
    if d.length_squared() > reach * reach {
        return None;
    }
    let s = rock.scale();
    let (sn, cs) = rock.yaw.sin_cos();
    // Inverse of rotate_xz (Quat::from_rotation_y(-yaw)) then signed scale.
    let local = Vec2::new((cs * d.x + sn * d.y) / s.x, (-sn * d.x + cs * d.y) / s.z);
    if local.x.abs() > 1.12 || local.y.abs() > 1.12 {
        return None;
    }
    let mut best: Option<(f32, Vec3)> = None;
    for t in tris {
        let (a, b, c) = (t[0], t[1], t[2]);
        let v0 = Vec2::new(b.x - a.x, b.z - a.z);
        let v1 = Vec2::new(c.x - a.x, c.z - a.z);
        let v2 = local - Vec2::new(a.x, a.z);
        let den = v0.x * v1.y - v1.x * v0.y;
        if den.abs() < 1e-9 {
            continue;
        }
        let u = (v2.x * v1.y - v1.x * v2.y) / den;
        let v = (v0.x * v2.y - v2.x * v0.y) / den;
        if u < 0. || v < 0. || u + v > 1. {
            continue;
        }
        let y = rock.base.y + (a.y + u * (b.y - a.y) + v * (c.y - a.y)) * s.y;
        if best.is_none_or(|(by, _)| y > by) {
            let nl = (b - a).cross(c - a) / s;
            let nw = Vec3::new(cs * nl.x - sn * nl.z, nl.y, sn * nl.x + cs * nl.z).normalize_or(Vec3::Y);
            best = Some((y, if nw.y < 0. { -nw } else { nw }));
        }
    }
    best
}

/// Where a claimed or added stone stands: its bed point, size and heading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rock {
    pub base: Vec3,
    /// Half-width (x, z) and height to the crown over its origin (m).
    pub size: Vec3,
    pub yaw: f32,
    pub mesh: usize,
    pub mirror: bool,
}

impl Rock {
    fn rotation(&self) -> Quat {
        heading(self.yaw)
    }
    fn scale(&self) -> Vec3 {
        Vec3::new(if self.mirror { -self.size.x } else { self.size.x }, self.size.y, self.size.z)
    }
    /// A mesh-unit point and normal on the world rock.
    fn world(&self, site: &RockSite) -> (Vec3, Vec3, f32) {
        let s = self.scale();
        let q = self.rotation();
        let p = self.base + q * (site.pos * s);
        let n_local = site.normal / s;
        let area = site.area * (s.x * s.y * s.z).abs() * n_local.length();
        (p, (q * n_local).normalize_or(Vec3::Y), area)
    }
}

/// How far over the stone's origin the habitat attaches a plant to it
/// (field.rs: reef blocks' and outcrops' crowns, the seabed stones' plants),
/// as a share of its height scale.
fn crown_share(kind: usize, top: f32) -> f32 {
    match kind {
        14 => 0.83528,
        15 => 0.79038,
        7..=9 => 0.71,
        _ => top * 0.9,
    }
}

fn region_of(site: &super::field::Site) -> u32 {
    if site.pacific > 0.5 { REGION_PACIFIC } else { REGION_BAY }
}

/// The lowest bed under a footprint (with its centre).
fn lowest_bed(centre: Vec2, half: Vec2, yaw: f32, sample: &Bed) -> Option<f32> {
    let (s, c) = yaw.sin_cos();
    let mut floor = f32::MAX;
    for (a, b) in [(0., 0.), (1., 0.), (-1., 0.), (0., 1.), (0., -1.), (0.7, 0.7), (-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7)] {
        let (lx, lz) = (a * half.x, b * half.y);
        let q = centre + Vec2::new(c * lx - s * lz, s * lx + c * lz);
        if let Some(site) = sample.get(q).filter(|s| s.shore > 0.) {
            floor = floor.min(site.floor);
        }
    }
    (floor < f32::MAX).then_some(floor)
}

/// Fit a rock family into a habitat stone's footprint, its crown at the
/// stone's (so the kelp and algae on it stay attached).
fn fit(kind: usize, stone: &Instance, bounds: (Vec3, Vec3), sample: &Bed) -> Option<(Vec3, Vec3)> {
    let (lo, hi) = bounds;
    if lo == hi {
        return None;
    }
    let s = Vec3::new(stone.shape[0], stone.shape[1], stone.shape[2]);
    let half = Vec2::new((hi.x - lo.x) * 0.5 * s.x, (hi.z - lo.z) * 0.5 * s.z) * 0.93;
    let centre = Vec2::new(stone.at[0], stone.at[2]);
    let crown = stone.at[1] + s.y * crown_share(kind, hi.y);
    let floor = lowest_bed(centre, half, stone.at[3], sample).unwrap_or(stone.at[1] - 0.1 * s.y);
    let base = floor.min(crown - 0.05) - 0.02;
    Some((Vec3::new(centre.x, base, centre.y), Vec3::new(half.x, crown + 0.02 - base, half.y)))
}

/// The families a stone of this kind and size may be drawn as.
fn family(kind: usize, half: f32, region: u32, rng: &mut Rng, previous: Option<usize>) -> usize {
    let weights: &[(usize, f32)] = if half < 0.3 {
        &[(COBBLE, 1.), (COBBLE + 1, 1.2), (COBBLE + 2, 0.8)]
    } else if region == REGION_BAY {
        // Riprap and Franciscan sandstone at Aquatic Park and Black Point.
        &[(0, 1.), (3, 1.), (6, 1.2), (7, 0.6), (4, 0.6)]
    } else {
        match kind {
            14 | 15 => &[(0, 2.), (1, 1.5), (2, 1.5), (3, 1.), (4, 1.), (5, 1.), (6, 1.5), (7, 1.)],
            24 => &[(3, 2.), (4, 2.), (0, 1.), (5, 1.), (7, 1.)],
            _ => &[(0, 1.), (1, 0.5), (2, 1.), (6, 1.5), (5, 0.6)],
        }
    };
    let mut m = rng.pick(weights);
    if Some(m) == previous {
        m = rng.pick(weights);
    }
    m
}

/// Where the Pacific bottom is rocky reef, the share of it that is rock
/// (INFERRED: the USGS habitat map of the Mile Rocks and Lands End shelf
/// (Cochrane et al. 2015, OFR 2015-1068, sheet 7) shows rugose rock outcrop
/// cut by sand channels; patches of about 20 m, about half rock).
fn reef_patch(p: Vec2) -> f32 {
    stone_noise(Vec3::new(p.x / 17., 4.7, p.y / 17.))
}

/// The outcrops added where the Pacific bottom is rocky reef: stable per tile
/// and the same for drawing and for the swimmer's collision.
pub fn outcrops(x: i32, z: i32, sample: &Sampler, anchors: &[Instance]) -> Vec<Rock> {
    let bed = Bed::new(sample);
    let sample = &bed;
    let mut rng = Rng(hash(x, z, 0x51f1_c0de));
    let centre = (Vec2::new(x as f32, z as f32) + 0.5) * TILE;
    let mut out = Vec::new();
    let Some(site) = sample.get(centre).filter(|s| s.shore > 1.5 && s.floor < SEA - 2.5) else {
        return out;
    };
    let depth = SEA - site.floor;
    if site.pacific < 0.55 || site.beach > 0.42 || depth > 40. {
        return out;
    }
    let relief = [Vec2::new(2.4, 0.), Vec2::new(0., 2.4)]
        .iter()
        .map(|d| sample.get(centre + *d).map_or(0., |s| (s.floor - site.floor).abs()))
        .fold(0., f32::max);
    let patch = reef_patch(centre);
    let rocky = (patch > 0.34 && (site.shore < 400. || relief > 0.12)) || relief > 0.3;
    if !rocky {
        return out;
    }
    let count = 1 + usize::from(patch > 0.45) + usize::from(patch > 0.56) + usize::from(rng.chance(0.6 * smoothstep(0.4, 0.7, patch)));
    let mut previous = None;
    for _ in 0..count {
        let half = Vec2::new(rng.between(0.7, 1.9), rng.between(0.6, 1.6));
        let height = rng.between(0.45, 1.0) * half.max_element().sqrt() * (0.8 + 0.5 * smoothstep(0.4, 0.8, patch));
        let p = centre + Vec2::new(rng.between(-2.6, 2.6), rng.between(-2.6, 2.6));
        let yaw = rng.between(0., std::f32::consts::TAU);
        let mesh = family(14, half.max_element(), REGION_PACIFIC, &mut rng, previous);
        let mirror = rng.chance(0.5);
        // Keep clear of the habitat's own reef blocks (their kelp stands on them).
        let crowded = anchors.iter().any(|a| Vec2::new(a.at[0], a.at[2]).distance(p) < half.max_element() + a.shape[0] * 0.8)
            || out.iter().any(|r: &Rock| Vec2::new(r.base.x, r.base.z).distance(p) < half.max_element() + r.size.x.max(r.size.z) * 0.6);
        if crowded {
            continue;
        }
        let Some(floor) = lowest_bed(p, half, yaw, sample) else {
            continue;
        };
        if SEA - floor < height + 1.0 {
            continue;
        }
        out.push(Rock { base: Vec3::new(p.x, floor - 0.03, p.y), size: Vec3::new(half.x, height, half.y), yaw, mesh, mirror });
        previous = Some(mesh);
    }
    out
}

/// One species' density on rock (per square metre of that surface), by the
/// surface's facing, its crevice shelter and the patch's urchin-barren share.
struct Rule {
    mesh: usize,
    /// Facing: the surface normal's up component must lie in this range.
    up: (f32, f32),
    /// Depth range (m).
    depth: (f32, f32),
    /// Per square metre where the reef keeps its algae, and in a barren.
    kelp: f32,
    barren: f32,
    /// Extra per square metre in a crevice (baked occlusion under 0.6).
    crevice: f32,
    /// Size factor range (times the mesh's own metres).
    size: (f32, f32),
    /// How far the attached form leans from the surface normal toward up (0 normal, 1 up).
    lift: f32,
    small: bool,
}

// Cover and densities at 5-15 m on a Northern California rocky reef. The
// community follows the PISCO / MBON subtidal surveys (uniform point contact
// and swath counts, Partnership for Interdisciplinary Studies of Coastal
// Oceans, kelp forest monitoring north of Point Conception) and CDFW and
// Reef Check California surveys of the north coast; the numbers below are
// INFERRED within their reported ranges for one surface class at a time:
// - Purple urchins (Strongylocentrotus purpuratus): 0-1.7 per square metre
//   subtidally on the north coast before 2014, mostly in small dense
//   patches; 8.2-12.9 in 2015 (a 60-fold rise) and 9.2-24.1 by 2018 as bull
//   kelp fell by more than 90 % (Rogers-Bennett and Catton 2019, Sci. Rep. 9:
//   15050; McPherson et al. 2021, Commun. Biol. 4: 298). Here the barren
//   patches hold about 7-12 per square metre of rock and the rest about 1-2,
//   most of them sheltering in crevices.
// - Red urchins (Mesocentrotus franciscanus): about 1 per square metre,
//   under ledges and in cracks (CDFW Enhanced Status Report, red sea urchin).
// - Bat stars (Patiria miniata): about 0.5-2 per square metre on rock and
//   sand (PISCO swath counts, central coast); ochre stars (Pisaster
//   ochraceus) scarce subtidally since the 2013-2015 wasting disease
//   (Menge et al. 2016, PLoS ONE 11: e0153994).
// - Plumose anemones (Metridium farcimen) on vertical and shaded rock below
//   about 6 m; strawberry anemone (Corynactis californica) clones carpet
//   vertical walls; encrusting sponges on shaded walls and overhangs.
// - Articulated coralline and foliose red algae on lit upper faces, thinned
//   in barrens to crustose coralline (pink, grazed).
// - Understory kelps Pterygophora californica and Laminaria setchellii on
//   lit rock tops, about 1-5 per square metre where present (Reed 1990,
//   Ecology 71: 776-787; Dayton et al. 1984, Ecol. Monogr. 54: 253-289).
const PACIFIC: &[Rule] = &[
    Rule { mesh: URCHIN_PURPLE, up: (-0.35, 1.0), depth: (2.0, 30.), kelp: 0.7, barren: 7.0, crevice: 5.0, size: (0.6, 1.2), lift: 0.1, small: true },
    Rule { mesh: URCHIN_RED, up: (-0.6, 0.7), depth: (3.0, 30.), kelp: 0.15, barren: 0.3, crevice: 0.8, size: (0.6, 1.25), lift: 0.0, small: true },
    Rule { mesh: BAT_STAR, up: (0.15, 1.0), depth: (1.0, 40.), kelp: 0.35, barren: 0.5, crevice: 0.0, size: (0.6, 1.3), lift: 0.0, small: true },
    Rule { mesh: OCHRE_STAR, up: (-0.4, 0.7), depth: (0.5, 20.), kelp: 0.05, barren: 0.05, crevice: 0.0, size: (0.7, 1.3), lift: 0.0, small: true },
    Rule { mesh: METRIDIUM, up: (-1.0, 0.45), depth: (6.0, 40.), kelp: 0.35, barren: 0.35, crevice: 0.3, size: (0.12, 0.30), lift: 0.7, small: false },
    Rule { mesh: CORYNACTIS, up: (-1.0, 0.55), depth: (3.0, 40.), kelp: 1.2, barren: 1.2, crevice: 0.0, size: (0.8, 1.3), lift: 0.0, small: true },
    Rule { mesh: SPONGE, up: (-1.0, 0.5), depth: (3.0, 40.), kelp: 0.6, barren: 0.6, crevice: 0.6, size: (0.6, 1.5), lift: 0.0, small: true },
    Rule { mesh: CORALLINE, up: (0.35, 1.0), depth: (0.5, 25.), kelp: 1.6, barren: 0.2, crevice: 0.0, size: (0.7, 1.4), lift: 0.6, small: true },
    Rule { mesh: RED_TUFT, up: (0.25, 1.0), depth: (0.5, 25.), kelp: 1.6, barren: 0.15, crevice: 0.0, size: (0.6, 1.3), lift: 0.7, small: true },
    Rule { mesh: PTERYGOPHORA, up: (0.76, 1.0), depth: (4.0, 22.), kelp: 0.5, barren: 0.04, crevice: 0.0, size: (0.55, 1.35), lift: 0.85, small: false },
    Rule { mesh: LAMINARIA, up: (0.76, 1.0), depth: (2.0, 16.), kelp: 0.45, barren: 0.04, crevice: 0.0, size: (0.6, 1.25), lift: 0.8, small: false },
];
// Ocean Beach's surf-scoured stones: sand-tolerant turf and crust only.
const SCOURED: &[Rule] = &[
    Rule { mesh: RED_TUFT, up: (0.3, 1.0), depth: (0.3, 30.), kelp: 1.0, barren: 1.0, crevice: 0.0, size: (0.5, 1.0), lift: 0.7, small: true },
    Rule { mesh: CORALLINE, up: (0.4, 1.0), depth: (0.3, 30.), kelp: 0.6, barren: 0.6, crevice: 0.0, size: (0.5, 1.0), lift: 0.6, small: true },
];
// The Bay's subtidal rock: acorn barnacles and bay mussels near the surface,
// sparse sponges and plumose anemones deeper, silt on the upper faces
// (Cohen and Carlton 1995; NOAA tidal datums as ocean_life/piles.rs).
const BAY: &[Rule] = &[
    Rule { mesh: BARNACLES, up: (-0.7, 1.0), depth: (0.0, 12.), kelp: 4.0, barren: 4.0, crevice: 0.0, size: (0.7, 1.3), lift: 0.0, small: true },
    Rule { mesh: MUSSELS, up: (-0.3, 1.0), depth: (0.0, 3.5), kelp: 3.0, barren: 3.0, crevice: 1.0, size: (0.7, 1.3), lift: 0.3, small: true },
    Rule { mesh: SPONGE, up: (-1.0, 0.4), depth: (1.0, 20.), kelp: 0.25, barren: 0.25, crevice: 0.3, size: (0.5, 1.1), lift: 0.0, small: true },
    Rule { mesh: METRIDIUM, up: (-1.0, 0.4), depth: (2.5, 30.), kelp: 0.12, barren: 0.12, crevice: 0.1, size: (0.08, 0.16), lift: 0.3, small: true },
    Rule { mesh: RED_TUFT, up: (0.3, 1.0), depth: (0.5, 6.), kelp: 0.4, barren: 0.4, crevice: 0.0, size: (0.5, 1.0), lift: 0.7, small: true },
];

/// The urchin-barren share of the reef at p: slowly varying patches
/// (INFERRED about a third of the rock barren, after the north-coast shift).
pub fn barren(p: Vec2) -> f32 {
    smoothstep(0.52, 0.68, stone_noise(Vec3::new(p.x / 9., 11.3, p.y / 9.)))
}

fn attach(out: &mut Vec<Life>, mesh: usize, at: Vec3, normal: Vec3, lift: f32, scale: f32, region: u32, barren: f32, small: bool, rng: &mut Rng) {
    let up = normal.lerp(Vec3::Y, lift).normalize_or(Vec3::Y);
    let q = Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(rng.between(0., std::f32::consts::TAU));
    // Settle the base a little into the surface so nothing hangs off an edge.
    let p = at - normal * 0.004 * scale.max(0.5);
    out.push(Life {
        at: [p.x, p.y, p.z, barren],
        rot: q.to_array(),
        size: [scale, scale, scale, rng.between(0., std::f32::consts::TAU)],
        traits: [mesh as f32, rng.unit(), region as f32, f32::from(u8::from(small))],
    });
}

fn rock_instance(rock: &Rock, region: u32, barren: f32, palette: f32) -> Life {
    let s = rock.scale();
    Life {
        at: [rock.base.x, rock.base.y, rock.base.z, barren],
        rot: rock.rotation().to_array(),
        size: [s.x, s.y, s.z, 0.],
        traits: [rock.mesh as f32, palette, region as f32, 0.],
    }
}

/// Dress one rock: its instance, the life on it and the apron round its foot.
fn dress(rock: &Rock, forms: &Forms, sample: &Bed, rng: &mut Rng, out: &mut Vec<Life>) {
    let centre = Vec2::new(rock.base.x, rock.base.z);
    let Some(site) = sample.get(centre) else {
        return;
    };
    // 0: Pacific reef; 1: the Pacific's sand-scoured shallows; 2: the Bay.
    let code = if region_of(&site) == REGION_BAY {
        2
    } else if site.beach > 0.4 || SEA - site.floor < 2.5 {
        1
    } else {
        0
    };
    let barren = if code == 0 { barren(centre) } else { 0. };
    out.push(rock_instance(rock, code, barren, rng.unit()));
    let rules = match code {
        0 => PACIFIC,
        1 => SCOURED,
        _ => BAY,
    };
    let half = rock.size.x.max(rock.size.z);
    let big = half > 0.45 && rock.size.y > 0.3;
    // About 40 sites per square metre of rock (a box's surface as the
    // estimate), each standing for its share: a cobble needs a handful, not
    // the mesh's 420, and a new tile's placement stays well under a millisecond.
    let box_area = 4. * rock.size.x * rock.size.z + 4. * rock.size.y * (rock.size.x + rock.size.z);
    let stride = ((SITES as f32 / (40. * box_area)).round() as usize).clamp(1, 64);
    let sites = &forms.sites[rock.mesh];
    let n_sites = sites.len();
    let take = n_sites.div_ceil(stride);
    let start = if n_sites > 0 { (rng.unit() * n_sites as f32) as usize % n_sites } else { 0 };
    // Coprime walk (73 is prime and coprime to SITES=420) scatters site picks
    // across the rock so urchins never cluster in sequential vertex-order rows.
    for k in 0..take {
        let s = &sites[(start + k * 73) % n_sites];
        if s.pos.y < 0.04 {
            continue;
        }
        let (p, n, area) = rock.world(s);
        let area = area * stride as f32;
        let depth = SEA - p.y;
        for r in rules {
            if !(r.up.0..=r.up.1).contains(&n.y) || !(r.depth.0..r.depth.1).contains(&depth) {
                continue;
            }
            if !big && matches!(r.mesh, PTERYGOPHORA | METRIDIUM) {
                continue;
            }
            let mut density = r.kelp + (r.barren - r.kelp) * barren;
            if s.ao < 0.6 {
                density += r.crevice;
            }
            if r.mesh == CORYNACTIS {
                // Clumps stand where the shader paints the carpet (reef_life.wgsl `rl_carpet`).
                let q = s.pos * rock.scale() + Vec3::splat(palette_offset(rock));
                density *= 2.5 * smoothstep(0.5, 0.62, stone_noise(q * 1.6 + Vec3::splat(41.)));
            }
            if rng.chance(density * area) {
                attach(out, r.mesh, p, n, r.lift, rng.between(r.size.0, r.size.1), code, barren, r.small, rng);
                if r.mesh == CORYNACTIS {
                    // The clump is the clone the carpet under it shows.
                    let q = s.pos * rock.scale() + Vec3::splat(palette_offset(rock));
                    out.last_mut().unwrap().traits[1] = patch_id(q, 0.55, 41.);
                }
            }
        }
    }
    // The apron at the foot & adjacent sand channel: weathered cobble clusters,
    // broken shell, sea stars, coralline rubble and rock-edge urchins breaking up bare sand.
    {
        let foot = half + 0.2;
        let cobbles = rng.count((half * 3.8).clamp(1.5, 11.));
        let shells = rng.count((half * 3.5).clamp(1., 9.));
        for k in 0..cobbles + shells {
            let a = rng.between(0., std::f32::consts::TAU);
            let r = foot * rng.between(0.92, if k < cobbles { 2.35 } else { 1.85 }) + rng.between(0., 0.55);
            let q = centre + Vec2::new(a.cos(), a.sin()) * r;
            let Some(bed) = sample.get(q).filter(|s| s.shore > 0.05 && s.floor < SEA - 0.3) else {
                continue;
            };
            let yaw = rng.between(0., std::f32::consts::TAU);
            if k < cobbles {
                let h = rng.between(0.045, 0.19);
                let mesh = COBBLE + (rng.unit() * 3.) as usize % 3;
                let size = Vec3::new(h * rng.between(1.0, 1.65), h, h * rng.between(0.9, 1.45));
                let rot = heading(yaw);
                out.push(Life {
                    at: [q.x, bed.floor - 0.25 * h, q.y, 0.],
                    rot: rot.to_array(),
                    size: [size.x, size.y, size.z, 0.],
                    traits: [mesh as f32, rng.unit(), code as f32, SMALL as f32],
                });
                // Dress larger Pacific sand-channel cobbles with occasional red algae or urchin
                if code == 0 && h > 0.10 && rng.chance(0.38) {
                    let life_m = if rng.chance(0.55) { RED_TUFT } else { URCHIN_PURPLE };
                    attach(out, life_m, Vec3::new(q.x, bed.floor + 0.72 * h, q.y), Vec3::Y, 0.5, rng.between(0.65, 1.05), code, barren, true, rng);
                }
            } else {
                let mesh = if code == 2 || rng.chance(0.35) { SHELL_MUSSEL } else { SHELL_CLAM };
                let tilt = Vec3::new(rng.between(-0.25, 0.25), 1., rng.between(-0.25, 0.25));
                attach(out, mesh, Vec3::new(q.x, bed.floor + BED_LIFT, q.y), tilt.normalize(), 0., rng.between(0.6, 1.3), code, 0., true, rng);
            }
        }
        if code == 0 {
            for (mesh, mean) in [(BAT_STAR, 0.45), (URCHIN_PURPLE, 0.5 + 2.5 * barren)] {
                for _ in 0..rng.count(mean * half.min(2.2)) {
                    let a = rng.between(0., std::f32::consts::TAU);
                    let q = centre + Vec2::new(a.cos(), a.sin()) * (foot * rng.between(0.9, 1.55));
                    if let Some(bed) = sample.get(q).filter(|s| s.floor < SEA - 1.) {
                        attach(out, mesh, Vec3::new(q.x, bed.floor + BED_LIFT, q.y), Vec3::Y, 0., rng.between(0.75, 1.25), code, barren, true, rng);
                    }
                }
            }
        }
    }
}

fn palette_offset(rock: &Rock) -> f32 {
    fract(rock.base.x * 0.137 + rock.base.z * 0.071) * 50.
}

/// The Franciscan rocks of tile `(x, z)` (outcrops + claimed stones) without
/// dressing small life: identical rock placement to `tile()`, used by
/// `kelp_forest` holdfast anchoring, `fish` halo tiles, and far-ring LOD1 rocks.
pub fn tile_rocks(x: i32, z: i32, groups: &[Vec<Instance>; KINDS.len()], sampler: &Sampler, forms: &Forms) -> Vec<Rock> {
    let mut rng = Rng(hash(x, z, 0x7ee1_1fe5));
    let mut rocks = Vec::new();
    if forms.regions & REGION_PACIFIC != 0 {
        let anchors: Vec<Instance> = groups[14].iter().chain(&groups[15]).copied().collect();
        rocks.extend(outcrops(x, z, sampler, &anchors));
    }
    let bed = Bed::new(sampler);
    let sample = &bed;
    let mut previous = None;
    for kind in STONE_KINDS {
        for &stone in &groups[kind] {
            let p = Vec2::new(stone.at[0], stone.at[2]);
            let region = sample.get(p).map_or(0, |s| region_of(&s));
            let fitted = (forms.regions & region != 0)
                .then(|| fit(kind, &stone, forms.original[kind], sample))
                .flatten();
            let Some((base, size)) = fitted else {
                continue;
            };
            let mesh = family(kind, size.x.max(size.z), region, &mut rng, previous);
            previous = Some(mesh);
            rocks.push(Rock { base, size, yaw: stone.at[3], mesh, mirror: rng.chance(0.5) });
        }
    }
    rocks
}

/// One tile's reef life: claim the stones of the enabled regions from the
/// habitat's groups, fit a family to each, add the reef's outcrops and the
/// Bay's bed scatter, and dress them.
pub fn tile(x: i32, z: i32, groups: &mut [Vec<Instance>; KINDS.len()], sampler: &Sampler, forms: &Forms) -> TileLife {
    let mut rng = Rng(hash(x, z, 0x7ee1_1fe5));
    let mut take = TileLife::default();
    let mut rocks = Vec::new();
    if forms.regions & REGION_PACIFIC != 0 {
        let anchors: Vec<Instance> = groups[14].iter().chain(&groups[15]).copied().collect();
        rocks.extend(outcrops(x, z, sampler, &anchors));
    }
    let bed = Bed::new(sampler);
    let sample = &bed;
    let mut previous = None;
    for kind in STONE_KINDS {
        let stones = std::mem::take(&mut groups[kind]);
        for stone in stones {
            let p = Vec2::new(stone.at[0], stone.at[2]);
            let region = sample.get(p).map_or(0, |s| region_of(&s));
            let fitted = (forms.regions & region != 0)
                .then(|| fit(kind, &stone, forms.original[kind], sample))
                .flatten();
            let Some((base, size)) = fitted else {
                groups[kind].push(stone);
                continue;
            };
            let mesh = family(kind, size.x.max(size.z), region, &mut rng, previous);
            previous = Some(mesh);
            rocks.push(Rock { base, size, yaw: stone.at[3], mesh, mirror: rng.chance(0.5) });
            take.claimed.push((kind, stone));
        }
    }
    for rock in &rocks {
        dress(rock, forms, sample, &mut rng, &mut take.life);
    }
    take.rocks = rocks;
    if forms.regions & REGION_BAY != 0 {
        bay_bed(x, z, sample, &mut rng, &mut take.life);
    }
    take
}

/// Shell and the odd cobble on the Bay's muddy bed near the shore, where
/// the diver's light reaches (about 1.3 m of visibility, eo-water
/// `optics::BAY`). Shell lag of bay mussel, clam and oyster valves is common
/// on the Central Bay's sandy mud (Cohen and Carlton 1995). INFERRED counts.
fn bay_bed(x: i32, z: i32, sample: &Bed, rng: &mut Rng, out: &mut Vec<Life>) {
    let centre = (Vec2::new(x as f32, z as f32) + 0.5) * TILE;
    if sample.get(centre).filter(|s| s.pacific < 0.5 && s.shore > 0.3 && s.shore < 900. && s.floor < SEA - 0.4).is_none() {
        return;
    }
    // Patches of shell lag about 7 m across: 1-4 valves per square metre
    // in them, a few between (INFERRED).
    let patchy = stone_noise(Vec3::new(centre.x / 7., 2.1, centre.y / 7.));
    let count = rng.count(40. + 180. * smoothstep(0.35, 0.75, patchy));
    for _ in 0..count {
        let q = centre + Vec2::new(rng.between(-3., 3.), rng.between(-3., 3.));
        let Some(bed) = sample.get(q).filter(|s| s.shore > 0.1 && s.floor < SEA - 0.3) else {
            continue;
        };
        let tilt = Vec3::new(rng.between(-0.3, 0.3), 1., rng.between(-0.3, 0.3)).normalize();
        if rng.chance(0.1) {
            // Cobbles and broken riprap, barnacled and silted by the shader's Bay cover.
            let h = rng.between(0.05, 0.16);
            let mesh = COBBLE + 1 + usize::from(rng.chance(0.5));
            out.push(Life {
                at: [q.x, bed.floor - 0.3 * h, q.y, 0.],
                rot: heading(rng.between(0., 6.28)).to_array(),
                size: [h * 1.3, h, h * 1.1, 0.],
                traits: [mesh as f32, rng.unit(), 2., SMALL as f32],
            });
        } else {
            let mesh = if rng.chance(0.6) { SHELL_MUSSEL } else { SHELL_CLAM };
            // Valves 3-8 cm: bay mussel, softshell and bent-nose clams, native oyster.
            attach(out, mesh, Vec3::new(q.x, bed.floor + BED_LIFT, q.y), tilt, 0., rng.between(0.7, 1.6), 2, 0., true, rng);
        }
    }
}

/// Attachment sites over a mesh, area-weighted and stratified (deterministic).
pub fn sample_sites(pos: &[Vec3], normal: &[Vec3], ao: &[f32], tris: &[[u32; 3]], count: usize) -> Vec<RockSite> {
    let mut cdf = Vec::with_capacity(tris.len());
    let mut total = 0.;
    for t in tris {
        let [a, b, c] = t.map(|i| pos[i as usize]);
        total += (b - a).cross(c - a).length() * 0.5;
        cdf.push(total);
    }
    if total <= 0. {
        return vec![];
    }
    let mut rng = Rng(0x5eed_51e5);
    (0..count)
        .map(|k| {
            let u = (k as f32 + rng.unit()) / count as f32 * total;
            let i = cdf.partition_point(|&c| c < u).min(tris.len() - 1);
            let t = tris[i].map(|j| j as usize);
            let (mut r1, mut r2) = (rng.unit(), rng.unit());
            if r1 + r2 > 1. {
                (r1, r2) = (1. - r1, 1. - r2);
            }
            let w = [1. - r1 - r2, r1, r2];
            RockSite {
                pos: pos[t[0]] * w[0] + pos[t[1]] * w[1] + pos[t[2]] * w[2],
                normal: (normal[t[0]] * w[0] + normal[t[1]] * w[1] + normal[t[2]] * w[2]).normalize_or(Vec3::Y),
                area: total / count as f32,
                ao: ao[t[0]] * w[0] + ao[t[1]] * w[1] + ao[t[2]] * w[2],
            }
        })
        .collect()
}

/// Whether a mesh is small life (drawn in the inner tiles only).
fn small(life: &Life) -> bool {
    (life.traits[3] as u32) & SMALL != 0
}

// ---------------------------------------------------------------------------
// The GPU side.
// ---------------------------------------------------------------------------
struct LifeWindow {
    tiles: HashMap<(i32, i32), TileLife>,
    draws: Vec<Range<u32>>,
    cell: Option<(i32, i32)>,
    /// (`--kelp-forest` + `--reef-life`) coarse LOD1 Franciscan rocks beyond the
    /// 5x5 window out to `kelp_forest::FAR_RING`, replacing old blob far rocks.
    far_tiles: HashMap<(i32, i32), Vec<Life>>,
    far_pending: Vec<(i32, i32)>,
    far_draws: Vec<Range<u32>>,
    far_dirty: bool,
}

pub struct ReefLife {
    pub forms: Forms,
    /// Coarse LOD1 triangles per rock family (`0..FAMILIES`) and cobbles (`COBBLE..COBBLE+3`)
    /// for fast exact rock surface queries (kelp holdfast anchoring and resting fish).
    rock_tris: std::sync::Arc<Vec<Vec<[Vec3; 3]>>>,
    pipeline: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    instances: wgpu::Buffer,
    far_instances: wgpu::Buffer,
    ranges: Vec<Range<u32>>,
    window: Mutex<LifeWindow>,
}
const MAX_LIFE: usize = 24_576;
const MAX_FAR_ROCKS: usize = 4_096;
/// How far a rock's nearest edge is from the window's centre before it draws
/// its coarse level (m).
const LOD_FAR: f32 = 7.5;
/// Attachment sites sampled per rock mesh.
const SITES: usize = 420;

/// The WGSL constants and entry points this module adds to the habitat shader.
pub fn shader() -> String {
    format!(
        "const RL_FAMILIES: u32 = {FAMILIES}u;\nconst RL_COBBLE: u32 = {COBBLE}u;\nconst RL_URCHIN_PURPLE: u32 = {URCHIN_PURPLE}u;\nconst RL_URCHIN_RED: u32 = {URCHIN_RED}u;\n\
         const RL_BAT_STAR: u32 = {BAT_STAR}u;\nconst RL_OCHRE_STAR: u32 = {OCHRE_STAR}u;\nconst RL_METRIDIUM: u32 = {METRIDIUM}u;\nconst RL_CORYNACTIS: u32 = {CORYNACTIS}u;\n\
         const RL_SPONGE: u32 = {SPONGE}u;\nconst RL_CORALLINE: u32 = {CORALLINE}u;\nconst RL_RED_TUFT: u32 = {RED_TUFT}u;\nconst RL_PTERYGOPHORA: u32 = {PTERYGOPHORA}u;\n\
         const RL_URCHIN_COARSE: u32 = {URCHIN_COARSE}u;\nconst RL_LAMINARIA: u32 = {LAMINARIA}u;\nconst RL_MUSSELS: u32 = {MUSSELS}u;\nconst RL_BARNACLES: u32 = {BARNACLES}u;\nconst RL_SHELL_CLAM: u32 = {SHELL_CLAM}u;\nconst RL_SHELL_MUSSEL: u32 = {SHELL_MUSSEL}u;\n\
         const RL_FAR_ROCK: u32 = {FAR_ROCK}u;\n{}",
        include_str!("reef_life.wgsl")
    )
}

impl ReefLife {
    pub fn new(
        ctx: &crate::GpuContext,
        glb: &gltf::Gltf,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        samples: u32,
        regions: u32,
        original: [(Vec3, Vec3); KINDS.len()],
    ) -> Result<Self> {
        let mut vertices: Vec<Vertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut ranges = Vec::new();
        let mut sites = Vec::new();
        let mut rock_tris: Vec<Vec<[Vec3; 3]>> = vec![Vec::new(); COBBLE + 3];
        for (id, name) in MESHES.iter().enumerate() {
            let mesh = glb.meshes().find(|m| m.name() == Some(name)).with_context(|| format!("missing reef-life mesh {name}"))?;
            let start = indices.len() as u32;
            let (mut pos, mut nrm, mut ao, mut tris) = (vec![], vec![], vec![], vec![]);
            for p in mesh.primitives() {
                let reader = p.reader(|_| glb.blob.as_deref());
                let positions: Vec<[f32; 3]> = reader.read_positions().context("reef-life positions")?.collect();
                let normals: Vec<[f32; 3]> = reader.read_normals().context("reef-life normals")?.collect();
                let colors: Vec<[u8; 4]> = reader.read_colors(0).context("reef-life pigment")?.into_rgba_u8().collect();
                ensure!(positions.len() == normals.len() && normals.len() == colors.len(), "invalid reef-life vertex attributes");
                let base = vertices.len() as u32;
                let local: Vec<u32> = reader.read_indices().context("reef-life indices")?.into_u32().collect();
                ensure!(local.iter().all(|&i| (i as usize) < positions.len()), "invalid reef-life index");
                for ((&p, &n), &c) in positions.iter().zip(&normals).zip(&colors) {
                    vertices.push(Vertex { pos: p, normal: n, color: c });
                    pos.push(Vec3::from(p));
                    nrm.push(Vec3::from(n));
                    ao.push(f32::from(c[3]) / 255.);
                }
                indices.extend(local.iter().map(|&i| base + i));
                tris.extend(local.chunks_exact(3).map(|t| [t[0] + (pos.len() - positions.len()) as u32, t[1] + (pos.len() - positions.len()) as u32, t[2] + (pos.len() - positions.len()) as u32]));
            }
            ranges.push(start..indices.len() as u32);
            let rock = id < FAMILIES || (COBBLE..COBBLE + 3).contains(&id);
            sites.push(if rock { sample_sites(&pos, &nrm, &ao, &tris, SITES) } else { vec![] });
            // Keep LOD1 triangles for the 8 rock families (id in FAMILIES..2*FAMILIES) and cobbles.
            if (FAMILIES..2 * FAMILIES).contains(&id) {
                rock_tris[id - FAMILIES] = tris.iter().map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect();
            } else if (COBBLE..COBBLE + 3).contains(&id) {
                rock_tris[id] = tris.iter().map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect();
            }
        }
        let d = &ctx.device;
        let fixed = |label, contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("reef rock and life in the opaque underwater scene"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_life"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Life>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_life"),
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
        Ok(Self {
            forms: Forms { sites, original, regions },
            rock_tris: std::sync::Arc::new(rock_tris),
            pipeline,
            vertices: fixed("reef-life vertices", bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX),
            indices: fixed("reef-life indices", bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
            instances: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nearby reef life"),
                size: (MAX_LIFE * size_of::<Life>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            far_instances: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("far reef rocks"),
                size: (MAX_FAR_ROCKS * size_of::<Life>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            ranges,
            window: Mutex::new(LifeWindow {
                tiles: HashMap::new(),
                draws: vec![0..0; MESHES.len()],
                cell: None,
                far_tiles: HashMap::new(),
                far_pending: Vec::new(),
                far_draws: vec![0..0; MESHES.len()],
                far_dirty: false,
            }),
        })
    }

    /// Coarse LOD1 triangles per rock family (`0..FAMILIES`) and cobbles.
    pub fn rock_tris(&self) -> std::sync::Arc<Vec<Vec<[Vec3; 3]>>> {
        self.rock_tris.clone()
    }

    /// Cached rocks placed in window tile `(x, z)` (claimed + outcrops).
    pub fn window_rocks(&self, x: i32, z: i32) -> Option<Vec<Rock>> {
        self.window.lock().unwrap().tiles.get(&(x, z)).map(|t| t.rocks.clone())
    }

    /// Take a new tile's stones (the habitat's tile closure calls this once per tile).
    pub fn claim(&self, x: i32, z: i32, groups: &mut [Vec<Instance>; KINDS.len()], sample: &Sampler) {
        let t = tile(x, z, groups, sample, &self.forms);
        self.window.lock().unwrap().tiles.insert((x, z), t);
    }

    /// The window moved to `cell`: drop far tiles, choose the levels and upload.
    /// When `kelp_far` is true (`--kelp-forest` + `--reef-life`), window rocks
    /// carry `FAR_ROCK` so they fade at `KF_FAR_FADE` seamlessly into the far ring.
    pub fn upload(&self, q: &wgpu::Queue, cell: glam::IVec2, kelp_far: bool) {
        let mut w = self.window.lock().unwrap();
        w.tiles.retain(|&(x, z), _| (x - cell.x).abs() <= RING && (z - cell.y).abs() <= RING);
        let mut by_mesh: Vec<Vec<Life>> = vec![Vec::new(); MESHES.len()];
        let centre = (cell.as_vec2() + 0.5) * TILE;
        for z in cell.y - RING..=cell.y + RING {
            for x in cell.x - RING..=cell.x + RING {
                let ring = (x - cell.x).abs().max((z - cell.y).abs());
                let Some(t) = w.tiles.get(&(x, z)) else {
                    continue;
                };
                for life in &t.life {
                    let mut mesh = life.traits[0] as usize;
                    if ring >= RING && small(life) {
                        continue;
                    }
                    // A rock whose nearest edge is over LOD_FAR from the window's
                    // centre draws its coarse level: at least LOD_FAR - 4.2 m from
                    // the eye, which stays in the centre tile.
                    let reach = Vec2::new(life.at[0], life.at[2]).distance(centre) - life.size[0].abs().max(life.size[2].abs());
                    if mesh < FAMILIES && reach > LOD_FAR {
                        mesh += FAMILIES;
                    }
                    let mut l = *life;
                    l.traits[0] = mesh as f32;
                    if kelp_far && mesh < 2 * FAMILIES {
                        l.traits[3] = ((l.traits[3] as u32) | FAR_ROCK) as f32;
                    }
                    by_mesh[mesh].push(l);
                    if matches!(mesh, URCHIN_PURPLE | URCHIN_RED) {
                        // Both levels: the vertex shader keeps each on its side of 2.5 m.
                        l.traits[0] = (mesh + URCHIN_COARSE) as f32;
                        by_mesh[mesh + URCHIN_COARSE].push(l);
                    }
                }
            }
        }
        let mut all = Vec::new();
        for (m, list) in by_mesh.iter().enumerate() {
            let start = all.len().min(MAX_LIFE) as u32;
            all.extend_from_slice(&list[..list.len().min(MAX_LIFE.saturating_sub(all.len()))]);
            w.draws[m] = start..all.len() as u32;
        }
        if !all.is_empty() {
            q.write_buffer(&self.instances, 0, bytemuck::cast_slice(&all));
        }
        if kelp_far {
            let far_ring = super::kelp_forest::FAR_RING;
            w.far_tiles.retain(|&(x, z), _| {
                let d = (x - cell.x).abs().max((z - cell.y).abs());
                d > RING && d <= far_ring
            });
            let mut missing = Vec::new();
            for z in cell.y - far_ring..=cell.y + far_ring {
                for x in cell.x - far_ring..=cell.x + far_ring {
                    let d = (x - cell.x).abs().max((z - cell.y).abs());
                    if d > RING && !w.far_tiles.contains_key(&(x, z)) {
                        missing.push((x, z));
                    }
                }
            }
            missing.sort_by_key(|&(x, z)| std::cmp::Reverse((x - cell.x).pow(2) + (z - cell.y).pow(2)));
            w.far_pending = missing;
            w.far_dirty = true;
        } else {
            w.far_tiles.clear();
            w.far_pending.clear();
            for r in &mut w.far_draws {
                *r = 0..0;
            }
            w.far_dirty = false;
        }
        w.cell = Some((cell.x, cell.y));
    }

    /// Incrementally populate far-ring Franciscan LOD1 rocks (when `--kelp-forest`
    /// and `--reef-life` are both active) and upload when changed.
    pub fn step_far(&self, q: &wgpu::Queue, sample: &Sampler, reef: bool, rock_aprons: bool, limit: usize) {
        let mut w = self.window.lock().unwrap();
        let mut built = 0;
        let cap = if limit == 0 { 0 } else if w.far_pending.len() > 80 { 8 } else { limit };
        while built < cap {
            let Some((x, z)) = w.far_pending.pop() else { break };
            let mut groups: [Vec<Instance>; KINDS.len()] = Default::default();
            if reef {
                super::field::reef(x, z, sample, &mut groups);
                if rock_aprons {
                    super::field::rock_aprons(x, z, sample, &mut groups);
                }
            }
            let rocks = tile_rocks(x, z, &groups, sample, &self.forms);
            let bed = Bed::new(sample);
            let mut rng = Rng(hash(x, z, 0xfa12_10c5));
            let mut life = Vec::with_capacity(rocks.len());
            for r in &rocks {
                if r.mesh >= FAMILIES {
                    continue;
                }
                let centre = Vec2::new(r.base.x, r.base.z);
                let Some(site) = bed.get(centre) else { continue };
                let code = if region_of(&site) == REGION_BAY {
                    2
                } else if site.beach > 0.4 || SEA - site.floor < 2.5 {
                    1
                } else {
                    0
                };
                let b = if code == 0 { barren(centre) } else { 0. };
                let mut inst = rock_instance(r, code, b, rng.unit());
                inst.traits[0] = (r.mesh + FAMILIES) as f32;
                inst.traits[3] = FAR_ROCK as f32;
                life.push(inst);
            }
            w.far_tiles.insert((x, z), life);
            w.far_dirty = true;
            built += 1;
        }
        if !w.far_dirty {
            return;
        }
        w.far_dirty = false;
        let mut by_mesh: Vec<Vec<Life>> = vec![Vec::new(); MESHES.len()];
        for list in w.far_tiles.values() {
            for &l in list {
                by_mesh[l.traits[0] as usize].push(l);
            }
        }
        let mut all = Vec::new();
        for (m, list) in by_mesh.iter().enumerate() {
            let start = all.len().min(MAX_FAR_ROCKS) as u32;
            all.extend_from_slice(&list[..list.len().min(MAX_FAR_ROCKS.saturating_sub(all.len()))]);
            w.far_draws[m] = start..all.len() as u32;
        }
        if !all.is_empty() {
            q.write_buffer(&self.far_instances, 0, bytemuck::cast_slice(&all));
        }
    }

    /// All placed Franciscan rocks in the window as contact-shade footprints
    /// (so added Pacific outcrops cast grounded bed contact AO too).
    pub fn rock_contacts(&self) -> Vec<Instance> {
        let w = self.window.lock().unwrap();
        let mut out = Vec::new();
        for t in w.tiles.values() {
            for r in &t.rocks {
                if r.mesh < FAMILIES {
                    out.push(Instance {
                        at: [r.base.x, r.base.y, r.base.z, r.yaw],
                        shape: [r.size.x, r.size.y, r.size.z, 0.],
                        traits: [super::field::BOULDER as f32, 0., 0., 1.],
                    });
                }
            }
        }
        out
    }

    /// The stones of `kind` claimed in the window (for the bed's contact shade).
    pub fn claimed(&self, kind: usize) -> Vec<Instance> {
        let w = self.window.lock().unwrap();
        w.tiles.values().flat_map(|t| t.claimed.iter().filter(|c| c.0 == kind).map(|c| c.1)).collect()
    }

    /// Instances drawn now (the bench's and tests' count).
    pub fn drawn(&self) -> usize {
        let w = self.window.lock().unwrap();
        w.draws.iter().chain(&w.far_draws).map(|r| r.len()).sum()
    }

    /// Draw after the habitat (its bind groups stay bound: the same layout).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let w = self.window.lock().unwrap();
        let has_near = w.draws.iter().any(|r| !r.is_empty());
        let has_far = w.far_draws.iter().any(|r| !r.is_empty());
        if !has_near && !has_far {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        if has_near {
            pass.set_vertex_buffer(1, self.instances.slice(..));
            for (m, r) in w.draws.iter().enumerate() {
                if !r.is_empty() && !self.ranges[m].is_empty() {
                    pass.draw_indexed(self.ranges[m].clone(), 0, r.clone());
                }
            }
        }
        if has_far {
            pass.set_vertex_buffer(1, self.far_instances.slice(..));
            for (m, r) in w.far_draws.iter().enumerate() {
                if !r.is_empty() && !self.ranges[m].is_empty() {
                    pass.draw_indexed(self.ranges[m].clone(), 0, r.clone());
                }
            }
        }
    }
}

/// The outcrops as the swimmer meets them (`ocean_life::stones`): each one's
/// placement in the habitat's convention and its mesh bounds.
pub fn outcrop_stones(x: i32, z: i32, sample: &Sampler, anchors: &[Instance]) -> Vec<(Instance, Vec3, Vec3)> {
    outcrops(x, z, sample, anchors)
        .into_iter()
        .map(|r| {
            let instance = Instance {
                at: [r.base.x, r.base.y, r.base.z, r.yaw],
                shape: [r.size.x, r.size.y, r.size.z, 0.],
                traits: [super::field::BOULDER as f32, 0., 0., 1.],
            };
            (instance, Vec3::new(-1., ROCK_SKIRT, -1.), Vec3::new(1., ROCK_TOP, 1.))
        })
        .collect()
}

#[cfg(test)]
mod tests_support {
    pub use super::tests::library;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn reef(depth: f32, pacific: f32) -> Sampler {
        Arc::new(move |p: Vec2| {
            Some(super::super::field::Site { floor: SEA - depth + 0.02 * (p.x * 0.3).sin(), shore: 60., beach: 0., pacific, offshore: false })
        })
    }

    pub fn library() -> Forms {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let source: eo_assets::AssetRef =
            serde_json::from_slice(&std::fs::read(root.join("public/assets/ocean/reef-life.provenance.json")).unwrap()).unwrap();
        let bytes = eo_assets::glb::read_verified(&source.path(&root), &source).unwrap();
        let glb = gltf::Gltf::from_slice(&bytes).unwrap();
        let mut sites = Vec::new();
        for (id, name) in MESHES.iter().enumerate() {
            let mesh = glb.meshes().find(|m| m.name() == Some(name)).unwrap_or_else(|| panic!("{name}"));
            let p = mesh.primitives().next().unwrap();
            let r = p.reader(|_| glb.blob.as_deref());
            let pos: Vec<Vec3> = r.read_positions().unwrap().map(Vec3::from).collect();
            let nrm: Vec<Vec3> = r.read_normals().unwrap().map(Vec3::from).collect();
            let ao: Vec<f32> = r.read_colors(0).unwrap().into_rgba_u8().map(|c| f32::from(c[3]) / 255.).collect();
            let idx: Vec<u32> = r.read_indices().unwrap().into_u32().collect();
            let tris: Vec<[u32; 3]> = idx.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
            if id < 2 * FAMILIES + 3 {
                // Every rock: footprint within +-1, the crown over its origin at 1, under the top bound.
                let top = pos.iter().map(|p| p.y).fold(f32::MIN, f32::max);
                assert!(top <= ROCK_TOP && pos.iter().all(|p| p.y >= ROCK_SKIRT - 1e-3), "{name} {top}");
                // (the coarse level may move a vertex a few hundredths out)
                assert!(pos.iter().filter(|p| p.y > 0.05).all(|p| p.x.abs() <= 1.05 && p.z.abs() <= 1.05), "{name}");
            }
            let rock = id < FAMILIES || (COBBLE..COBBLE + 3).contains(&id);
            sites.push(if rock { sample_sites(&pos, &nrm, &ao, &tris, SITES) } else { vec![] });
        }
        let mut original = [(Vec3::ZERO, Vec3::ZERO); KINDS.len()];
        for k in STONE_KINDS {
            original[k] = (Vec3::new(-1., -0.9, -1.), Vec3::new(1., 0.86, 1.));
        }
        Forms { sites, original, regions: REGION_PACIFIC | REGION_BAY }
    }

    #[test]
    fn the_library_holds_every_mesh_in_bounds_with_sites_on_the_rock() {
        let forms = library();
        for id in 0..FAMILIES {
            let s = &forms.sites[id];
            assert_eq!(s.len(), SITES);
            // Every family offers tops, walls and sheltered sites.
            assert!(s.iter().any(|s| s.normal.y > 0.7) && s.iter().any(|s| s.normal.y.abs() < 0.3), "{}", MESHES[id]);
            assert!(s.iter().any(|s| s.ao < 0.6), "{} has no crevice", MESHES[id]);
        }
    }

    #[test]
    fn a_claimed_stone_keeps_its_crown_under_the_plants_and_the_tile_is_stable() {
        let forms = library();
        let sample = reef(9., 0.9);
        let mut life = 0;
        for x in -4..4 {
            for z in -4..4 {
                let mut groups: [Vec<Instance>; KINDS.len()] = Default::default();
                let stone = Instance { at: [x as f32 * TILE + 3., SEA - 9. + 0.1, z as f32 * TILE + 3., 0.7], shape: [1.2, 0.9, 1.1, 0.], traits: [14., 0., 0., 1.] };
                groups[14].push(stone);
                groups[3].push(stone);
                let mut again = groups.clone();
                let a = tile(x, z, &mut groups, &sample, &forms);
                let b = tile(x, z, &mut again, &sample, &forms);
                assert_eq!(a, b);
                assert!(groups[14].is_empty() && groups[3].len() == 1, "the stone is taken, nothing else");
                assert_eq!(a.claimed.len(), 1);
                let rock = a.life.iter().find(|l| (l.traits[0] as usize) < 2 * FAMILIES && l.at[0] == stone.at[0] && l.at[2] == stone.at[2]).unwrap();
                // The crown over the origin (mesh y = 1) is where the habitat's kelp stands.
                let crown = rock.at[1] + rock.size[1];
                assert!((crown - (stone.at[1] + 0.83528 * 0.9 + 0.02)).abs() < 0.01, "{crown}");
                // Nothing floats over the sea or sinks under the bed.
                for l in &a.life {
                    assert!(l.at[1] < SEA - 1. && l.at[1] > SEA - 9.8, "{l:?}");
                }
                life += a.life.len();
            }
        }
        assert!(life > 64 * 3, "{life}");
    }

    #[test]
    fn regions_switch_independently_and_the_bay_gets_its_own_life() {
        let mut forms = library();
        let bay = reef(3., 0.0);
        let stone = Instance { at: [3., SEA - 3. + 0.05, 3., 0.], shape: [0.5, 0.35, 0.45, 0.], traits: [8., 0., 0., 1.] };
        forms.regions = REGION_PACIFIC;
        let mut g: [Vec<Instance>; KINDS.len()] = Default::default();
        g[8].push(stone);
        let t = tile(0, 0, &mut g, &bay, &forms);
        assert!(t.claimed.is_empty() && g[8].len() == 1 && t.life.is_empty());
        forms.regions = REGION_BAY;
        let mut seen = [false; MESHES.len()];
        for x in 0..12 {
            let mut g: [Vec<Instance>; KINDS.len()] = Default::default();
            let mut s = stone;
            s.at[0] += x as f32 * TILE;
            g[8].push(s);
            let t = tile(x, 0, &mut g, &bay, &forms);
            assert_eq!(t.claimed.len(), 1);
            for l in &t.life {
                seen[l.traits[0] as usize] = true;
                assert_eq!(l.traits[2], 2.);
            }
        }
        assert!(seen[BARNACLES] && seen[SHELL_MUSSEL], "{seen:?}");
        assert!(!seen[PTERYGOPHORA] && !seen[URCHIN_PURPLE]);
    }

    #[test]
    fn the_reef_grows_its_species_by_facing_and_depth() {
        let forms = library();
        let sample = reef(10., 0.95);
        let mut seen = [0usize; MESHES.len()];
        for x in -20..20 {
            for z in -20..20 {
                let mut g: [Vec<Instance>; KINDS.len()] = Default::default();
                for l in tile(x, z, &mut g, &sample, &forms).life {
                    seen[l.traits[0] as usize] += 1;
                    let up = Quat::from_array(l.rot) * Vec3::Y;
                    if l.traits[0] as usize == PTERYGOPHORA {
                        assert!(up.y > 0.5, "understory kelp stands up");
                    }
                }
            }
        }
        for m in [URCHIN_PURPLE, URCHIN_RED, BAT_STAR, METRIDIUM, CORYNACTIS, SPONGE, CORALLINE, RED_TUFT, PTERYGOPHORA, LAMINARIA, SHELL_CLAM] {
            assert!(seen[m] > 0, "{} missing: {seen:?}", MESHES[m]);
        }
        assert!(seen[..FAMILIES].iter().filter(|&&n| n > 0).count() >= 6, "{seen:?}");
        // Neither bay mussels nor barnacle clumps on the open coast's reef at 10 m.
        assert_eq!(seen[MUSSELS] + seen[BARNACLES], 0);
    }

    #[test]
    fn outcrops_are_the_same_for_the_swimmer_and_the_eye() {
        let forms = library();
        let sample = reef(9., 0.9);
        let mut n = 0;
        for x in -10..10 {
            for z in -10..10 {
                let rocks = outcrops(x, z, &sample, &[]);
                let solid = outcrop_stones(x, z, &sample, &[]);
                assert_eq!(rocks.len(), solid.len());
                n += rocks.len();
                let mut g: [Vec<Instance>; KINDS.len()] = Default::default();
                let t = tile(x, z, &mut g, &sample, &forms);
                let drawn = t.life.iter().filter(|l| (l.traits[0] as usize) < FAMILIES).count();
                assert_eq!(drawn, rocks.len());
            }
        }
        assert!(n > 20, "{n}");
        assert!(outcrops(0, 0, &reef(9., 0.1), &[]).is_empty(), "no Pacific outcrops in the Bay");
    }

    #[test]
    fn a_tile_samples_the_floor_once_per_metre_node() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let sample: Sampler = Arc::new(move |p: Vec2| {
            count.fetch_add(1, Ordering::Relaxed);
            Some(super::super::field::Site { floor: SEA - 9. + 0.1 * (p.x * 0.3).sin() + 0.05 * p.y, shore: 60., beach: 0., pacific: 0.9, offshore: false })
        });
        let bed = Bed::new(&sample);
        // Whole metres give the sample; between them the floor is bilinear.
        let s = bed.get(Vec2::new(3., -2.)).unwrap();
        assert!((s.floor - (SEA - 9. + 0.1 * 0.9f32.sin() - 0.1)).abs() < 1e-5);
        let mid = bed.get(Vec2::new(3.5, -2.)).unwrap().floor;
        let ends = [bed.get(Vec2::new(3., -2.)).unwrap().floor, bed.get(Vec2::new(4., -2.)).unwrap().floor];
        assert!((mid - 0.5 * (ends[0] + ends[1])).abs() < 1e-5);
        let forms = library();
        calls.store(0, Ordering::Relaxed);
        let mut g: [Vec<Instance>; KINDS.len()] = Default::default();
        for k in 0..12 {
            g[8].push(Instance { at: [k as f32 * 0.5, SEA - 9., 2., 0.], shape: [0.5, 0.35, 0.45, 0.], traits: [8., 0., 0., 1.] });
        }
        let t = tile(0, 0, &mut g, &sample, &forms);
        assert!(!t.life.is_empty());
        // A dense tile's placement touches a few hundred nodes at most, not one sample per question.
        assert!(calls.load(Ordering::Relaxed) < 500, "{}", calls.load(Ordering::Relaxed));
    }

    #[test]
    fn the_rust_noise_matches_the_shader_form() {
        // grain and stone_noise as in habitat.wgsl: in [0, 1], smooth, stable.
        for k in 0..200 {
            let p = Vec3::new(k as f32 * 0.37, -k as f32 * 0.11, k as f32 * 0.23 - 7.);
            let n = stone_noise(p);
            assert!((0. ..=1.).contains(&n));
            assert!((stone_noise(p + Vec3::splat(1e-3)) - n).abs() < 0.01);
        }
    }
}
#[cfg(test)]
mod census {
    use super::*;
    use std::sync::Arc;
    #[test]
    #[ignore]
    fn print_reef_census() {
        let forms = super::tests_support::library();
        let sample: Sampler = Arc::new(move |p: Vec2| Some(super::super::field::Site { floor: SEA - 9. + 0.02 * (p.x * 0.3).sin(), shore: 60., beach: 0., pacific: 0.95, offshore: false }));
        let mut per = [0usize; MESHES.len()];
        let n = 20;
        let t0 = std::time::Instant::now();
        for x in 0..n {
            for z in 0..n {
                // A dense reef tile: a reef block, its apron and the seabed's stones.
                let mut g: [Vec<Instance>; KINDS.len()] = Default::default();
                let c = (Vec2::new(x as f32, z as f32) + 0.5) * TILE;
                let at = |dx: f32, dz: f32, s: f32, k: f32| Instance { at: [c.x + dx, SEA - 9. + 0.1 * s, c.y + dz, dx], shape: [s, 0.7 * s, 0.9 * s, 0.], traits: [k, 0., 0., 1.] };
                g[14].push(at(0., 0., 1.3, 14.));
                for k in 0..10 {
                    g[if k < 2 { 24 } else { 25 }].push(at(-2.5 + 0.5 * k as f32, 2.2, if k < 2 { 1.2 } else { 0.4 }, 25.));
                }
                for k in 0..8 {
                    g[7 + k % 3].push(at(2.4, -2.5 + 0.6 * k as f32, 0.3, 8.));
                }
                for l in tile(x, z, &mut g, &sample, &forms).life {
                    per[l.traits[0] as usize] += 1;
                }
            }
        }
        println!("{:.3} ms per tile", t0.elapsed().as_secs_f64() * 1e3 / (n * n) as f64);
        for (m, c) in per.iter().enumerate() {
            println!("{:24} {:8.2} per tile", MESHES[m], *c as f32 / (n * n) as f32);
        }
    }
}
