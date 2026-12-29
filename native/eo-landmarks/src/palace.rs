//! The Palace of Fine Arts on its lagoon. The rotunda and both peristyles are
//! open at grade. Only their supports replace the five solid building prisms.
//!
//! Plan: OpenStreetMap ways in sf-city.json.gz, with the intersection of paths
//! 515414907/913/917/922 as origin. The 2013 SF Recreation & Park Engineering
//! + Use Study pp. 2, 9 supplies the measured elevation and pier plan.
//! https://sfrecpark.org/DocumentCenter/View/14769/131121-FINAL-Phase-I-Report
//! National Register 04000659 §7 pp. 2–3 describes the rebuilt structure,
//! its red imitation marble and the travertine colour of the sandblasted cast.
//! https://npgallery.nps.gov/pdfhost/docs/NRHP/Text/04000659.pdf
//! Moulding sections, relief and colours are interpretations from reference.

mod approach;
mod bank;
mod cache;
mod colonnades;
mod drift;
mod hall;
mod rotunda;
mod sculpture;
mod trees;

use crate::inland_water::WaterBody;

use crate::geometry::{ALL, Frozen, MeshArrays, Rgb, V3, shade, srgb_hex};
use crate::promenade::Surfaces;
use crate::set::{Structure, plain_material};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const NAME: &str = "Palace of Fine Arts";
pub const SWITCH: &str = "--no-palace-of-fine-arts";
pub const CACHE_SWITCH: &str = "--no-palace-cache";
pub const HALL_RECORD: &str = "288371302";
pub const CLAIMS: &[&str] = &["288371295", "288371306", "288371310", "288371313", "288371314"];
pub const LAGOON_ID: &str = "osm-water-r7471537";
pub const CENTRE: [f64; 2] = [-2552.1, -2755.5];

pub fn enabled() -> bool {
    !std::env::args_os().any(|a| a == SWITCH)
}

pub const CINEMATIC: &str = "--palace-cinematic";
pub const NO_CINEMATIC: &str = "--no-palace-cinematic";

pub const GARDEN: &str = "--palace-garden";
pub const NO_GARDEN: &str = "--no-palace-garden";
pub const VERGE: &str = "--palace-verge";
pub const NO_VERGE: &str = "--no-palace-verge";

/// The east walk uses the garden's PBR, plant and lagoon layers.
pub fn verge() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| verge_args(&std::env::args().collect::<Vec<_>>()))
}

pub fn verge_args(args: &[String]) -> bool {
    garden_args(args) && approach_args(args) && args.iter().any(|s| s == VERGE)
        && !args.iter().any(|s| s == NO_VERGE)
}

pub use approach::verge_edges;
pub use colonnades::lawn_edge_segments;

pub const EVENT_HALL: &str = "--palace-event-hall";
pub const NO_EVENT_HALL: &str = "--no-palace-event-hall";
pub const NO_APPROACH: &str = "--no-palace-approach";
pub const APPROACH_NAME: &str = "palace-of-fine-arts:approach:asphalt";

pub fn approach_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| approach_args(&std::env::args().collect::<Vec<_>>()))
}

pub fn approach_args(args: &[String]) -> bool {
    !args.iter().any(|arg| matches!(arg.as_str(),
        SWITCH | NO_APPROACH | "--no-landmarks" | "--no-landmarks2"))
}

pub fn approach_paved(x: f64, z: f64, width_m: f64) -> bool {
    approach::paved(x, z, width_m)
}

pub fn approach_path(
    ground: &dyn Fn(f64, f64) -> f64,
    paved_at: &dyn Fn(f64, f64) -> Option<f64>,
    width_m: f64,
    water: Option<f64>,
) -> Option<Structure> {
    approach_enabled().then(|| approach::approach(ground, paved_at, width_m, verge(), water)).flatten()
}

pub fn event_hall() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hall_args(std::env::args()))
}

pub fn hall_args(args: impl Iterator<Item = String>) -> bool {
    let mut on = false;
    for arg in args {
        match arg.as_str() {
            EVENT_HALL | "--play" | "--play-look" => on = true,
            SWITCH | NO_EVENT_HALL | "--no-landmarks" | "--no-landmarks2" => return false,
            _ => {}
        }
    }
    on
}

pub fn garden() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| garden_args(&std::env::args().collect::<Vec<_>>()))
}

pub fn garden_args(args: &[String]) -> bool {
    let has = |name| args.iter().any(|s| s == name);
    cinematic_args(args.iter().cloned()) && (has(GARDEN) || (has(VERGE) && !has(NO_VERGE))) && !has(NO_GARDEN)
}

/// One choice for geometry, lake optics and the camera. A kill switch
/// takes precedence regardless of the argument order.
pub fn cinematic() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cinematic_args(std::env::args()))
}

pub fn cinematic_args(args: impl IntoIterator<Item = String>) -> bool {
    let (mut on, mut garden, mut skip_garden, mut verge, mut skip_verge) = (false, false, false, false, false);
    for arg in args {
        match arg.as_str() {
            SWITCH | NO_CINEMATIC | "--no-landmarks" | "--no-landmarks2" => return false,
            CINEMATIC => on = true,
            GARDEN => garden = true,
            VERGE => verge = true,
            NO_VERGE => skip_verge = true,
            NO_GARDEN => skip_garden = true,
            _ => {}
        }
    }
    on || ((garden || (verge && !skip_verge)) && !skip_garden)
}

struct Palace {
    // Signed byte in the packed normal, leaving RGB tint and sky alpha intact.
    shaft_u: Option<Vec<i8>>,
    rocks: MeshArrays,
    bark: MeshArrays,
    leaves: MeshArrays,
    stone: MeshArrays,
    trim: MeshArrays,
    dome: MeshArrays,
    floor: MeshArrays,
    walk: Vec<[[f32; 3]; 3]>,
    barrier: Vec<[[f32; 3]; 3]>,
}

struct Site {
    garden: [Frozen; 4],
    stone: Frozen,
    trim: Frozen,
    dome: Frozen,
    floor: Frozen,
    walk: Vec<[[f32; 3]; 3]>,
    barrier: Vec<[[f32; 3]; 3]>,
}

pub fn build(ground: &dyn Fn(f64, f64) -> f64, lagoon: Option<&WaterBody>) -> (Vec<Structure>, Surfaces) {
    let detail = cinematic();
    let lake = lagoon.filter(|_| detail);
    let site = cache::load_or_build(ground, lake, detail, |g| generate(g, lake, detail));
    // The suffixes select the shared CC0 materials. Keep the vertex tint
    // through the player lighting pass, including on the rose marble.
    let part = |mesh: Frozen, roughness, env: &str, footway: bool| Structure {
        name: mesh.name.clone(),
        cast: !footway && mesh.name != "palace-of-fine-arts:litter:grass",
        footway,
        kit: None,
        material: plain_material(roughness, 0., env),
        mesh,
    };
    let mut parts = vec![
        part(site.stone, 0.81, "facade-masonry", false),
        part(site.trim, 0.74, "facade-masonry", false),
        part(site.dome, 0.56, "painted-metal", false),
        part(site.floor, 0.83, "concrete", true),
    ];
    for (mesh, (roughness, env)) in site.garden.into_iter().zip([
        (0.76, "facade-masonry"),
        (0.87, "facade-masonry"),
        (0.57, "facade-painted"),
        (0.79, "facade-painted"),
    ]) {
        if !mesh.indices.is_empty() {
            parts.push(part(mesh, roughness, env, false));
        }
    }
    // The footway mesh supplies floors. Only the contact planes along
    // the two stair flights need additional walk faces.
    (parts, Surfaces { name: NAME, walk: site.walk, barrier: site.barrier })
}

fn generate(ground: &dyn Fn(f64, f64) -> f64, lake: Option<&WaterBody>, detail: bool) -> Site {
    let mut p = Palace {
        shaft_u: detail.then(Vec::new),
        rocks: MeshArrays::new("palace-of-fine-arts:granite"),
        bark: MeshArrays::new("palace-of-fine-arts:wood"),
        leaves: MeshArrays::new("palace-of-fine-arts:grass"),
        stone: MeshArrays::new("palace-of-fine-arts:precast"),
        trim: MeshArrays::new("palace-of-fine-arts:stucco"),
        dome: MeshArrays::new("palace-of-fine-arts:metal"),
        floor: MeshArrays::new("palace-of-fine-arts:plaza"),
        walk: vec![],
        barrier: vec![],
    };
    let level = rotunda::build(&mut p, ground);
    colonnades::build(&mut p, ground);
    hall::build(&mut p, ground);
    if detail {
        bank::build(&mut p, ground, lake);
        trees::build(&mut p, ground);
    }
    let mut stone = p.stone.freeze();
    let mut trim = p.trim.freeze();
    if let Some(mut tags) = p.shaft_u {
        tags.resize(trim.vertices(), 0);
        trim.tags = Some(tags);
    }
    let leaves = p.leaves.freeze();
    let drift = if detail { drift::build(&leaves, ground) } else { Frozen::default() };
    rotunda::sky_visibility(&mut stone, &mut trim, level);
    Site {
        garden: [p.rocks.freeze(), p.bark.freeze(), leaves, drift],
        stone,
        trim,
        dome: p.dome.freeze(),
        floor: p.floor.freeze(),
        walk: p.walk,
        barrier: p.barrier,
    }
}

// Oriented section. Local +z points out, local +x runs along the facade.
#[derive(Clone, Copy)]
struct Frame {
    base: V3,
    yaw: f64,
}

impl Frame {
    fn at(self, x: f64, y: f64, z: f64) -> V3 {
        let (s, c) = self.yaw.sin_cos();
        [self.base[0] + c * x - s * z, self.base[1] + y, self.base[2] + s * x + c * z]
    }

    fn slab(self, m: &mut MeshArrays, offset: V3, size: V3, color: Rgb) {
        let [x, y, z] = self.at(offset[0], offset[1], offset[2]);
        m.box_(x, z, y, y + size[1], size[0] * 0.5, size[2] * 0.5, self.yaw, color, ALL);
    }
}

impl Palace {
    fn barrier(&mut self, ring: &[[f64; 2]], y0: f64, y1: f64) {
        // Side faces only. Caps on the architectural detail are not decks.
        for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let v = |q: &[f64; 2], y: f64| [q[0] as f32, y as f32, q[1] as f32];
            let (a, b, c, d) = (v(a, y0), v(b, y0), v(b, y1), v(a, y1));
            self.barrier.extend([[a, b, c], [a, c, d]]);
        }
    }

    fn block(&mut self, foot: V3, yaw: f64, width: f64, depth: f64, height: f64, colour: Rgb) {
        let f = Frame { base: foot, yaw };
        f.slab(&mut self.stone, [0.; 3], [width, height, depth], colour);
        let ring = [[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]].map(|[a, b]| {
            let [x, _, z] = f.at(a * width * 0.5, 0., b * depth * 0.5);
            [x, z]
        });
        self.barrier(&ring, foot[1], foot[1] + height);
    }

    /// Attic base, tapered shaft with twenty-four cut flutes, and two
    /// staggered whorls of acanthus beneath the four corner volutes.
    fn column(&mut self, foot: V3, yaw: f64, height: f64, r: f64, colour: Rgb) {
        let [x, y, z] = foot;
        let pale = srgb_hex(0xc5af93);
        let buff = srgb_hex(0xb69978);
        let f = Frame { base: foot, yaw };
        self.block(foot, yaw, 2.8 * r, 2.8 * r, 0.4 * r, shade(buff, 0.89));
        let collar = y + height - 2.25 * r;
        let shaft = y + 1.1 * r;
        let m = &mut self.trim;
        let base =
            [(1.26, 0.4), (1.33, 0.48), (1.32, 0.61), (1.14, 0.73), (1.09, 0.84), (1.2, 0.89), (1.18, 1.), (1.06, 1.05), (1., 1.1)];
        m.lathe(x, z, &base.map(|(a, b)| [r * a, y + b * r]), 24, pale, None, None);

        // Duplicate the arris at the junction between flutes, so the
        // concave sections have smooth normals and a crisp dividing ridge.
        if let Some(tags) = &mut self.shaft_u {
            tags.resize(m.vertex_count() as usize, 0);
        }
        for k in 0..24 {
            let first = m.vertex_count();
            let pigment = 1. + 0.032 * (k as f64 * 2.13 + x + z).cos();
            for (row, (u, scale, tone)) in
                [(0., 1., 0.76), (0.11, 0.999, 0.97), (0.37, 0.982, 1.), (1., 0.855, 0.89)].into_iter().enumerate()
            {
                for j in 0..=3 {
                    let v = j as f64 / 3.;
                    let angle = yaw + (k as f64 + v) * TAU / 24.;
                    let (s, c) = angle.sin_cos();
                    let d = 4. * v * (1. - v);
                    let rad = r * scale * (1. - 0.039 * d);
                    let slope = 0.59 * (1. - 2. * v);
                    let pos = [x + rad * c, shaft + (collar - shaft) * u, z + rad * s];
                    let n = [c - slope * s, 0.012, s + slope * c];
                    let idx = m.vertex(pos, n, shade(colour, pigment * tone * (1. - 0.085 * d)));
                    if let Some(tags) = &mut self.shaft_u {
                        // The two sides of each flute share a coordinate. Only
                        // the final seam splits, at a whole repeat of the scan.
                        debug_assert_eq!(tags.len(), idx as usize);
                        tags.push(-2 - (3 * k + j) as i8);
                    }
                    if row > 0 && j > 0 {
                        m.tri_idx(idx - 5, idx - 1, idx);
                        m.tri_idx(idx - 5, idx, idx - 4);
                    }
                }
            }
            debug_assert_eq!(m.vertex_count(), first + 16);
        }
        let cap = [(0.86, 0.), (0.97, 0.06), (0.97, 0.17), (0.88, 0.22), (0.89, 0.84), (1.11, 1.58), (1.27, 1.86), (1.31, 2.06)];
        m.lathe(x, z, &cap.map(|(a, b)| [r * a, collar + b * r]), 16, buff, None, None);
        for i in 0..16 {
            let upper = i % 2 == 1;
            let a = yaw + i as f64 * TAU / 16.;
            let h = if upper { 0.71 } else { 0.18 };
            let g = Frame { base: [x, collar + h * r, z], yaw: a };
            let leaf = |u, v, w| g.at(u * r, v * r, (w + if upper { 0.12 } else { 0. }) * r);
            let root = leaf(0., 0., 0.85);
            let rib = leaf(0., 0.65, 1.17);
            let curl = leaf(0., 0.8, 1.39);
            for sign in [-1., 1.] {
                let edge = leaf(sign * 0.33, 0.69, 1.04);
                let tip = leaf(sign * 0.24, 1., 1.27);
                let tri = |m: &mut MeshArrays, a, b, c| if sign > 0. { m.tri(a, b, c, pale) } else { m.tri(a, c, b, pale) };
                tri(m, root, edge, rib);
                tri(m, rib, edge, tip);
                tri(m, rib, tip, curl);
            }
        }
        for i in 0..4 {
            let g = Frame { base: [x, collar, z], yaw: yaw + i as f64 * FRAC_PI_2 };
            for sign in [-1., 1.] {
                let mut prev = g.at(sign * 0.46 * r, 1.3 * r, 1.04 * r);
                for (u, v) in [(0.83, 1.76), (1.17, 1.86), (1.26, 1.59), (1.02, 1.51), (0.97, 1.64)] {
                    let next = g.at(u * sign * r, v * r, 1.16 * r);
                    m.beam(prev, next, 0.16 * r, 0.27 * r, pale);
                    prev = next;
                }
            }
        }
        f.slab(m, [0., height - 0.23 * r, 0.], [2.75 * r, 0.23 * r, 2.75 * r], pale);

        let ring = std::array::from_fn::<_, 12, _>(|i| {
            let t = i as f64 * TAU / 12.;
            [x + r * t.cos(), z - r * t.sin()]
        });
        self.barrier(&ring, y + 0.4 * r, collar);
    }

    fn urn(&mut self, [x, y, z]: V3, h: f64) {
        let section = [
            (0.18, 0.),
            (0.18, 0.07),
            (0.11, 0.12),
            (0.09, 0.19),
            (0.16, 0.28),
            (0.21, 0.46),
            (0.22, 0.6),
            (0.20, 0.72),
            (0.15, 0.79),
            (0.17, 0.82),
            (0.16, 0.85),
            (0.09, 0.88),
            (0.045, 0.91),
            (0.056, 0.95),
            (0., 1.),
        ];
        let alabaster = srgb_hex(0xcdb18e);
        self.trim.lathe(
            x,
            z,
            &section.map(|(r, v)| [h * r, y + h * v]),
            32,
            alabaster,
            Some(&|a, r| r + (r - 0.18 * h).max(0.) * 0.28 * (16. * a).cos()),
            Some(&|i, _| shade(alabaster, if matches!(i, 1 | 3 | 8 | 10) { 0.69 } else { 1. })),
        );
    }
}

#[test]
fn palace_detail_requires_opt_in_and_respects_the_site_switch() {
    let active = |args: &[&str]| cinematic_args(args.iter().map(|arg| arg.to_string()));
    assert!(!active(&[]));
    assert!(active(&[CINEMATIC]));
    assert!(active(&[GARDEN]));
    assert!(active(&[VERGE]));
    assert!(!active(&[VERGE, NO_VERGE]));
    assert!(!active(&[VERGE, NO_GARDEN]));
    assert!(active(&[GARDEN, VERGE, NO_VERGE]));
    assert!(!active(&[GARDEN, NO_GARDEN]));
    assert!(!active(&[GARDEN, NO_CINEMATIC]));
    assert!(active(&[CINEMATIC, NO_GARDEN]));
    let hall = |args: &[&str]| hall_args(args.iter().map(|arg| arg.to_string()));
    assert!(hall(&["--play"]));
    assert!(hall(&["--play-look"]));
    assert!(hall(&[EVENT_HALL]));
    assert!(!hall(&[EVENT_HALL, SWITCH]));
    assert!(!hall(&[NO_EVENT_HALL, "--play"]));
    for disable in [SWITCH, NO_CINEMATIC, "--no-landmarks", "--no-landmarks2"] {
        assert!(!active(&[CINEMATIC, disable]));
        assert!(!active(&[disable, CINEMATIC]));
    }
}

#[test]
fn palace_shaft_uvs_cover_each_flute_without_crossing_the_seam() {
    let site = generate(&|_, _| 1.4, None, true);
    let mesh = site.trim;
    let tags = mesh.tags.unwrap();
    assert_eq!(tags.len(), mesh.positions.len() / 3);
    let mut found = [false; 73];
    for tri in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|id| tags[id as usize]);
        if [a, b, c] == [0; 3] {
            continue;
        }
        for tag in [a, b, c] {
            assert!((-74..=-2).contains(&tag));
            found[(-tag - 2) as usize] = true;
        }
        assert_eq!(a.max(b).max(c) - a.min(b).min(c), 1);
    }
    assert!(found.iter().all(|&v| v));
}
