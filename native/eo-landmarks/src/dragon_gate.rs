//! Grant at Bush. Local +x crosses the detailed Grant Avenue centreline
//! between sf-city footprints 260183838 and 260279401. Local +z faces Bush.
//! The three spans, exposed bracket sets, tile rolls and four incised piers
//! follow the SF Public Works photograph and Beyond My Ken's 2017 view.
//! https://sfdhr.org/sites/default/files/documents/DHR-Connection/2022/February.pdf#page=7
//! https://commons.wikimedia.org/wiki/File:2017_Dragon_Gate_San_Francisco.jpg
//! Walker Adventures SF, May 2026, 00:10–00:16, visual reference only
//! https://www.youtube.com/watch?v=PMBxAYyQLdU
//! Dimensions and wear are inferred from the openings against that frontage.
//! The arch follows the same bend that the street builder uses.

use crate::geometry::{ALL, MeshArrays, Rgb, V3, shade, srgb_hex};
use crate::promenade::Surfaces;
use crate::set::{LandmarkSet, Structure, plain_material};

const INNER: f64 = 2.96;
const OUTER: f64 = 5.18;
const INNER_HALF: f64 = 0.18;
const OUTER_HALF: f64 = 0.26;
const PLINTH_FRONT: f64 = 1.17;

struct Site {
    center: [f64; 2],
    axis: [f64; 2],
    y: f64,
    feet: [f64; 4],
}

impl Site {
    fn new(ground: &dyn Fn(f64, f64) -> f64) -> Self {
        use eo_data::street_survey::{GRANT_GATE, GRANT_NORTH};
        let dx = GRANT_GATE[1] - GRANT_NORTH[1];
        let dz = GRANT_NORTH[0] - GRANT_GATE[0];
        let len = dx.hypot(dz);
        let axis = [dx / len, dz / len];
        // The guardians' front edge is at the bend. Keep their plinths and
        // both piers on the straight section north of the Bush curb ramps.
        let [x, z] = eo_data::groundscale::plan(GRANT_GATE);
        let center = [x + PLINTH_FRONT * axis[1], z - PLINTH_FRONT * axis[0]];
        let mut site = Self { center, axis, y: 0., feet: [0.; 4] };
        site.feet = [-OUTER, -INNER, INNER, OUTER].map(|u| {
            let [x, _, z] = site.world([u, 0., 0.]);
            ground(x, z)
        });
        site.y = site.feet.iter().sum::<f64>() / 4.;
        site
    }

    fn world(&self, [x, y, z]: V3) -> V3 {
        let [c, s] = self.axis;
        [self.center[0] + x * c - z * s, self.y + y, self.center[1] + z * c + x * s]
    }

    fn piers(&self) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        [-OUTER, -INNER, INNER, OUTER].into_iter().zip(self.feet).map(|(u, y)| (u, y - self.y, if u.abs() == INNER { 5.24 } else { 3.44 }))
    }

    fn finish(&self, mut m: MeshArrays, kit: Option<&str>, rough: f64, metal: f64) -> Structure {
        m.shade_occlusion(None, 0.30, 0., 0.);
        for p in m.positions.chunks_exact_mut(3) {
            let q = self.world([p[0], p[1], p[2]]);
            p.copy_from_slice(&q);
        }
        m.min_y += self.y;
        m.max_y += self.y;
        let [c, s] = self.axis;
        for n in m.normals.chunks_exact_mut(3) {
            (n[0], n[2]) = (n[0] * c - n[2] * s, n[2] * c + n[0] * s);
        }
        Structure {
            name: m.name.clone(),
            kit: kit.map(str::to_owned),
            cast: true,
            footway: false,
            material: plain_material(rough, metal, "facade-masonry"),
            mesh: m.freeze(),
        }
    }

    /// The three roofs' eaves on both faces (the roofs `add` builds), the lamps
    /// just under the rafters and inside the drip line.
    fn eaves(&self) -> Vec<crate::lights::Eave> {
        let side = (INNER + OUTER) * 0.5;
        // (centre along the gate, eave height, half span, half depth), as `roof`'s own arguments.
        [(-side, 4.18, 1.30, 0.93), (side, 4.18, 1.30, 0.93), (0., 5.98, 4.08, 1.53)]
            .into_iter()
            .flat_map(|(x, y, r, depth): (f64, f64, f64, f64)| {
                [-1.0, 1.0].map(|dir| {
                    let z = dir * (depth - 0.35);
                    crate::lights::Eave {
                        a: self.world([x - (r - 0.3), y - 0.34, z]),
                        b: self.world([x + (r - 0.3), y - 0.34, z]),
                    }
                })
            })
            .collect()
    }

    fn barriers(&self) -> Surfaces {
        let mut barrier = vec![];
        for (x, foot, top) in self.piers() {
            // Extend the outside plinths south under the guardian sculptures.
            let (half, front) = if x.abs() == OUTER { (OUTER_HALF, PLINTH_FRONT) } else { (INNER_HALF, 0.39) };
            let ring = [[x - half, front], [x + half, front], [x + half, -0.39], [x - half, -0.39]];
            let at = |i: usize, y| self.world([ring[i][0], y, ring[i][1]]).map(|v| v as f32);
            for i in 0..4 {
                let j = (i + 1) % 4;
                let (a, b, c, d) = (at(i, foot - 0.24), at(j, foot - 0.24), at(j, top), at(i, top));
                barrier.extend([[a, b, c], [a, c, d]]);
            }
        }
        Surfaces { name: "Dragon Gate", walk: vec![], barrier }
    }
}

pub fn collision(ground: &dyn Fn(f64, f64) -> f64) -> Surfaces {
    Site::new(ground).barriers()
}

pub fn add(set: &mut LandmarkSet, ground: &dyn Fn(f64, f64) -> f64) {
    let site = Site::new(ground);
    let mut stone = MeshArrays::new("dragon-gate:granite");
    let mut wood = MeshArrays::new("dragon-gate:wood");
    let mut tile = MeshArrays::new("dragon-gate:glazed");
    let mut gilt = MeshArrays::new("dragon-gate:metal");
    for (x, foot, top) in site.piers() {
        let half = if x.abs() == OUTER { OUTER_HALF } else { INNER_HALF };
        let pale = srgb_hex(0xcac3b7);
        let wet = srgb_hex(0x978c7f);
        stone.box_(x, 0., foot - 0.24, foot + 0.32, half - 0.01, 0.36, 0., wet, ALL);
        stone.box_(x, 0., foot + 0.32, foot + 0.43, half, 0.39, 0., pale, ALL);
        stone.box_(x, 0., foot + 0.43, top, half - 0.04, 0.255, 0., shade(pale, 0.58), ALL);
        let count = if top > 4. { 8 } else { 5 };
        let height = (top - foot - 0.43) / count as f64;
        for i in 0..count {
            let y = foot + 0.43 + i as f64 * height;
            let tint = shade(pale, 0.85 + 0.04 * ((i * 7) % 5) as f64);
            stone.box_(x, 0., y + 0.008, y + height - 0.008, half - 0.02, 0.28, 0., tint, ALL);
            for dir in [-1., 1.] {
                stone.box_(x, dir * 0.282, y + 0.055, y + height - 0.055, half - 0.05, 0.010, 0., shade(tint, 0.92), ALL);
            }
        }
        if x.abs() == OUTER {
            let begin = stone.positions.len();
            guardian(&mut stone, x, foot);
            // Scale the full carving uniformly to the width of the plinth.
            let scale = half / 0.38;
            for p in stone.positions[begin..].chunks_exact_mut(3) {
                p[0] = x + (p[0] - x) * scale;
                p[1] = foot + (p[1] - foot) * scale;
                p[2] = PLINTH_FRONT + (p[2] - PLINTH_FRONT) * scale;
            }
        }
        brackets(&mut wood, x, top);
    }
    for dir in [-1., 1.] {
        let x = dir * (INNER + OUTER) * 0.5;
        stone.box_(x, 0., 2.89, 3.39, (OUTER - INNER) * 0.5 - 0.15, 0.18, 0., srgb_hex(0xbdb6a8), ALL);
        brackets(&mut wood, dir * (INNER + 0.36), 3.44);
        // Keep the upturned eaves and their outer rolls clear of the tall central span.
        roof(&mut tile, &mut wood, x, 4.18, 1.30, 0.93, 0.72);
    }
    roof(&mut tile, &mut wood, 0., 5.98, 4.08, 1.53, 1.01);
    crest(&mut gilt);
    plaque(&mut wood, &mut gilt);
    set.structures.extend([
        // The joints are modelled. Use fine dressed stone so no additional
        // masonry courses run through the carvings or the moulded plinths.
        site.finish(stone, Some("cast-stone-trim"), 0.81, 0.0),
        site.finish(wood, None, 0.69, 0.0),
        site.finish(tile, Some("glazed-tile"), 0.32, 0.0),
        site.finish(gilt, None, 0.45, 0.44),
    ]);
    set.promenade_surfaces.push(site.barriers());
    if crate::lights::eave_lamps_on() {
        set.lights.extend(crate::lights::eave_lamps(&site.eaves()));
    }
}

fn brackets(m: &mut MeshArrays, x: f64, y: f64) {
    // Interlocking dougong. The lower wings have a short return beside
    // the tall pier and stop inside the last rafter on the outside.
    let wing = y < 4.;
    let outside = x.abs() == OUTER;
    let end_grain = srgb_hex(0x864126);
    let heartwood = srgb_hex(0xa35d35);
    let block = |m: &mut MeshArrays, at: f64, lo: f64, hi: f64, foot: [f64; 2], head: [f64; 2], tint| {
        let ring = |h: f64, [w, d]: [f64; 2]| {
            [[at - w, h, d], [at + w, h, d], [at + w, h, -d], [at - w, h, -d]]
        };
        m.hexahedron(ring(lo, foot), ring(hi, head), tint, ALL);
    };
    if wing && !outside {
        // The inner column continues up to the main span. Its lower
        // bracket seats on the return lintel, just below the pier cap.
        block(m, x + x.signum() * 0.16, y - 0.05, y, [0.11, 0.15], [0.19, 0.19], end_grain);
    }
    for (i, reach) in [0.35, 0.53, 0.72].into_iter().enumerate() {
        let lo = y + i as f64 * 0.17;
        let w = if wing { reach * 0.72 } else { reach };
        let z = reach * if wing { 1.04 } else { 1.28 };
        let at = if outside { x - x.signum() * (w - 0.15) } else if wing { x + x.signum() * (w - 0.075) } else { x };
        block(m, at, lo, lo + 0.095, [w - 0.13, 0.16], [w, 0.16], shade(heartwood, 0.86 + i as f64 * 0.07));
        for side in [-1., 1.] {
            let dx = at + side * (w - 0.105);
            block(m, dx, lo + 0.095, lo + 0.17, [0.083, z - 0.10], [0.095, z], end_grain);
            // Raised tenon ends emerge on both faces under the eaves.
            for d in [-1., 1.] {
                m.box_(dx, d * (z - 0.03), lo + 0.125, lo + 0.165, 0.057, 0.047, 0., srgb_hex(0xc98d57), ALL);
            }
        }
    }
}

// Half-round glazed covers. The section follows the tangent of the pitched
// roof, with shared normals through its bends and a separate lip at the eave.
fn tile_roll(tile: &mut MeshArrays, path: [V3; 5], dir: f64, tint: Rgb) {
    use crate::geometry::{cross, normalise, sub};
    const STEPS: usize = 6;
    let mut previous = [0; STEPS + 1];
    let triangle = |m: &mut MeshArrays, a, b, c| {
        if dir > 0. { m.tri_idx(a, b, c) } else { m.tri_idx(a, c, b) }
    };
    for (i, &p) in path.iter().enumerate() {
        let along = normalise(sub(path[(i + 1).min(4)], path[i.saturating_sub(1)]));
        let up = normalise([0., along[2].abs(), dir * along[1]]);
        let lateral = cross(along, up).map(|v| dir * v);
        let mut ring = [0; STEPS + 1];
        let mut lip = None;
        for j in 0..=STEPS {
            let (s, c) = (std::f64::consts::PI * j as f64 / STEPS as f64).sin_cos();
            let normal: V3 = std::array::from_fn(|k| s * up[k] - c * lateral[k]);
            let at = |radius: f64, lip: f64| -> V3 { std::array::from_fn(|k| p[k] + radius * normal[k] - lip * along[k]) };
            ring[j] = tile.vertex(at(0.054, 0.), normal, shade(tint, 0.78 + 0.22 * s));
            if i == 0 {
                // A porcelain edge and the dark open mouth behind it.
                let face = along.map(|v| -v);
                let outer = tile.vertex(at(0.056, 0.014), face, shade(tint, 1.12));
                let inner = tile.vertex(at(0.039, 0.014), face, tint);
                let back = tile.vertex(at(0.039, -0.04), normal.map(|v| -v), shade(tint, 0.32));
                if let Some((prev_outer, prev_inner, prev_back)) = lip {
                    triangle(tile, prev_outer, prev_inner, outer);
                    triangle(tile, prev_inner, inner, outer);
                    triangle(tile, prev_inner, prev_back, inner);
                    triangle(tile, prev_back, back, inner);
                    triangle(tile, ring[j - 1], prev_outer, ring[j]);
                    triangle(tile, prev_outer, outer, ring[j]);
                }
                lip = Some((outer, inner, back));
            } else if j > 0 {
                triangle(tile, previous[j - 1], previous[j], ring[j]);
                triangle(tile, previous[j - 1], ring[j], ring[j - 1]);
            }
        }
        previous = ring;
    }
}

// Concave slopes with upswept hip tips. Each ridge roll follows the camber
// of the tile bed. The underside has its own rafters and a continuous beam.
fn roof(tile: &mut MeshArrays, wood: &mut MeshArrays, x: f64, y: f64, r: f64, depth: f64, rise: f64) {
    let green = srgb_hex(0x68a994);
    let pine = srgb_hex(0xa86d40);
    wood.box_(x, 0., y - 0.24, y - 0.055, r - 0.32, 0.48, 0., pine, ALL);
    let n = (r * 9.0).round() as usize;
    let point = |i: usize, t: f64, dir: f64| {
        let u = 2. * i as f64 / n as f64 - 1.;
        [x + u * (r - depth * t), y + rise * (0.49 * t + 0.51 * t * t) + 0.21 * u.powi(8) * (1. - t), dir * depth * (1. - t)]
    };
    for i in 0..=n {
        let u = 2. * i as f64 / n as f64 - 1.;
        let h = y + 0.21 * u.powi(8);
        wood.box_(x + u * (r - 0.10), 0., h - 0.13, h, 0.045, depth - 0.05, 0., shade(pine, 0.83), ALL);
        for dir in [-1., 1.] {
            let tint = shade(green, 0.88 + ((i * 13) % 7) as f64 * 0.027);
            for k in 0..4 {
                let t = k as f64 / 4.;
                let a = point(i, t, dir);
                let b = point(i, t + 0.25, dir);
                if i < n {
                    let c = point(i + 1, t + 0.25, dir);
                    let d = point(i + 1, t, dir);
                    let face = if dir > 0. { [a, d, c, b] } else { [a, b, c, d] };
                    let [p, q, r, s] = face;
                    tile.quad(p, q, r, s, shade(tint, 0.74));
                    tile.quad(s, r, q, p, shade(tint, 0.38));
                }
            }
            tile_roll(tile, std::array::from_fn(|k| point(i, k as f64 / 4., dir)), dir, tint);
        }
    }
    for side in [-1., 1.] {
        let i = if side < 0. { 0 } else { n };
        for k in 0..4 {
            let t = k as f64 / 4.;
            let a = point(i, t, -side);
            let b = point(i, t, side);
            let c = point(i, t + 0.25, side);
            let d = point(i, t + 0.25, -side);
            if k == 3 {
                tile.tri(b, a, c, green);
            } else {
                tile.quad(b, a, d, c, green);
            }
        }
        let tip = x + side * (r - depth);
        tile.beam([tip, y + rise + 0.06, 0.], [tip + side * 0.20, y + rise + 0.28, 0.], 0.14, 0.17, green);
    }
    tile.box_(x, 0., y + rise - 0.04, y + rise + 0.14, r - depth + 0.05, 0.105, 0., green, ALL);
}

// Sweep a tapered carving through [distance from pearl, elevation, radius].
// Build each mirrored frame from its own tangent so both dragons face out.
fn ridge_carving(m: &mut MeshArrays, side: f64, z: f64, profile: &[[f64; 3]], gold: Rgb) {
    const N: usize = 8;
    let mut prev = [0; N];
    for (i, &[x, y, r]) in profile.iter().enumerate() {
        let [a, b, r0] = profile[i.saturating_sub(1)];
        let [c, d, r1] = profile[(i + 1).min(profile.len() - 1)];
        let (dx, dy) = (side * (c - a), d - b);
        let len = dx.hypot(dy);
        let (tx, ty, slope) = (dx / len, dy / len, (r1 - r0) / len);
        let ring: [u32; N] = std::array::from_fn(|j| {
            let (s, c) = (std::f64::consts::TAU * j as f64 / N as f64).sin_cos();
            let (nx, ny) = (-ty * c, tx * c);
            // Burnished ridges, darker chased recesses along the belly.
            let tone = 0.78 + 0.22 * ny + ((7 * i + 3 * j) % 5) as f64 * 0.03;
            m.vertex([side * x + r * nx, y + r * ny, z + r * s], [nx - slope * tx, ny - slope * ty, s], shade(gold, tone))
        });
        if i != 0 {
            for j in 0..N {
                let k = (j + 1) % N;
                m.tri_idx(prev[j], prev[k], ring[j]);
                m.tri_idx(ring[j], prev[k], ring[k]);
            }
        }
        if i == 0 || i + 1 == profile.len() {
            for j in 1..N - 1 {
                if i == 0 {
                    m.tri_idx(ring[0], ring[j + 1], ring[j]);
                } else {
                    m.tri_idx(ring[0], ring[j], ring[j + 1]);
                }
            }
        }
        prev = ring;
    }
}

fn crest(m: &mut MeshArrays) {
    let gold = srgb_hex(0xd4a456);
    let bronze = srgb_hex(0x99622e);
    let bright = srgb_hex(0xf0c779);
    m.lathe(0., 0., &[[0.16, 7.10], [0.13, 7.18], [0.072, 7.22], [0.085, 7.30], [0.14, 7.35], [0.08, 7.39]], 12, bronze, None, None);
    let pearl: [[f64; 2]; 10] = std::array::from_fn(|i| {
        let (s, c) = (std::f64::consts::PI * i as f64 / 9.).sin_cos();
        [0.17 * s, 7.49 - 0.17 * c]
    });
    m.lathe(0., 0., &pearl[1..], 16, bright, None, None);
    for d in [-1., 1.] {
        // Two coils touch the ridge roll. The neck lifts toward the pearl,
        // widening at the brow and narrowing again at the open muzzle.
        let spine = [
            [2.42, 7.43, 0.006], [2.39, 7.30, 0.034], [2.32, 7.20, 0.049], [2.21, 7.16, 0.058],
            [2.10, 7.19, 0.063], [1.99, 7.28, 0.071], [1.88, 7.37, 0.078], [1.76, 7.41, 0.082],
            [1.64, 7.39, 0.085], [1.52, 7.31, 0.087], [1.39, 7.23, 0.089], [1.25, 7.20, 0.091],
            [1.11, 7.22, 0.094], [0.99, 7.29, 0.096], [0.88, 7.42, 0.104], [0.78, 7.52, 0.115],
            [0.66, 7.56, 0.135], [0.56, 7.55, 0.115], [0.47, 7.52, 0.065], [0.37, 7.52, 0.062],
            [0.32, 7.54, 0.072], [0.29, 7.54, 0.034],
        ];
        ridge_carving(m, d, 0., &spine, gold);
        ridge_carving(m, d, 0., &[[0.67, 7.50, 0.078], [0.55, 7.42, 0.048], [0.43, 7.39, 0.034], [0.32, 7.41, 0.012]], bronze);
        // A row of swept fins follows the rising back. Each has a dark
        // trailing edge and a worn gold leading edge on both faces.
        for &[x, y, r] in &spine[5..16] {
            let base = y + r * 0.5;
            let a = [d * (x - 0.054), base, 0.];
            let b = [d * (x + 0.078), base, 0.];
            let tip = [d * (x + r * 1.08), base + r * 1.47, 0.];
            for face in [-1., 1.] {
                let p = [d * (x + 0.014), base + r * 0.44, face * 0.041];
                let (a, b) = if d == face { (a, b) } else { (b, a) };
                m.tri(a, b, p, bronze);
                m.tri(b, tip, p, gold);
                m.tri(tip, a, p, bright);
            }
        }
        for face in [-1., 1.] {
            let horn = [[0.62, 7.60, 0.055], [0.73, 7.69, 0.039], [0.88, 7.74, 0.024], [0.93, 7.82, 0.006]];
            ridge_carving(m, d, face * 0.072, &horn, bright);
            let eye = [[0.028, 7.54], [0.047, 7.576], [0.029, 7.607], [0., 7.614]];
            m.lathe(d * 0.58, face * 0.106, &eye, 8, srgb_hex(0x4d351f), None, None);
            let leg = [[0.94, 7.36, 0.055], [0.78, 7.30, 0.044], [0.74, 7.17, 0.036], [0.63, 7.15, 0.031]];
            ridge_carving(m, d, face * 0.07, &leg, gold);
        }
    }
}

fn guardian(m: &mut MeshArrays, x: f64, y: f64) {
    use crate::geometry::chamfered_rect_ring;
    let stone = srgb_hex(0xbab4a8);
    // The outer cheeks of the pedestal are dressed back under the cap.
    let plinth = [(-0.23, 0.35), (0.09, 0.35), (0.13, 0.322), (0.44, 0.322), (0.49, 0.365), (0.51, 0.35), (0.54, 0.38), (0.59, 0.38), (0.61, 0.36)];
    let ring = |w| chamfered_rect_ring(x, 0.74, w, w + 0.05, 0.03, 0.);
    for heights in plinth.windows(2) {
        let [(a, r), (b, s)] = [heights[0], heights[1]];
        m.loft(&ring(r), y + a, &ring(s), y + b, shade(stone, if a < 0.1 { 0.68 } else { 0.89 }), b == 0.61);
    }

    // Interpret the two seated lions in the Bush Street views cited above.
    // Each section is [lateral centre, height, depth centre, half width,
    // half depth]. The broad chest sweeps forward over the planted paws.
    let carve = |m: &mut MeshArrays, sections: &[[f64; 5]], sides, tone| {
        guardian_carving(m, [x, y, 0.], sections, sides, false, shade(stone, tone));
    };
    let relief = |m: &mut MeshArrays, sections: &[[f64; 5]], tone| {
        guardian_carving(m, [x, y, 0.], sections, 6, true, shade(stone, tone));
    };
    carve(m, &[
        [0., 0.604, 0.63, 0.212, 0.19], [0., 0.71, 0.65, 0.25, 0.249], [0., 0.86, 0.65, 0.221, 0.255],
        [0., 0.98, 0.68, 0.194, 0.228], [0., 1.12, 0.71, 0.227, 0.244], [0., 1.24, 0.72, 0.249, 0.237],
        [0., 1.32, 0.71, 0.21, 0.201],
    ], 14, 0.86);
    // A broad skull narrows into the chin. The rear half carries the mane.
    carve(m, &[
        [0., 1.16, 0.715, 0.14, 0.155], [0., 1.235, 0.72, 0.225, 0.207], [0., 1.32, 0.716, 0.282, 0.234],
        [0., 1.415, 0.708, 0.312, 0.257], [0., 1.49, 0.699, 0.303, 0.256], [0., 1.57, 0.693, 0.292, 0.249],
        [0., 1.67, 0.68, 0.235, 0.206], [0., 1.736, 0.685, 0.14, 0.135], [0., 1.762, 0.69, 0.059, 0.052],
    ], 18, 0.84);
    let oval = |m: &mut MeshArrays, [u, v, z]: V3, [w, h, depth]: V3, tone| {
        carve(m, &[
            [u, v - h, z, w * 0.30, depth * 0.30], [u, v - h * 0.62, z, w * 0.81, depth * 0.81],
            [u, v, z, w, depth], [u, v + h * 0.62, z, w * 0.81, depth * 0.81], [u, v + h, z, w * 0.30, depth * 0.30],
        ], 8, tone);
    };

    // Mouth recess, lower lip and flared bridge of the nose.
    oval(m, [0., 1.312, 0.944], [0.165, 0.074, 0.086], 0.22);
    oval(m, [0., 1.252, 0.948], [0.15, 0.051, 0.112], 0.91);
    carve(m, &[
        [0., 1.379, 1.032, 0.038, 0.058], [0., 1.416, 1.045, 0.104, 0.099], [0., 1.455, 1.028, 0.094, 0.087],
        [0., 1.49, 0.973, 0.064, 0.081], [0., 1.574, 0.904, 0.047, 0.056],
    ], 12, 0.77);
    for d in [-1., 1.] {
        // Folded haunches, curved forelegs, pads and individually cut toes.
        carve(m, &[
            [d * 0.192, 0.602, 0.639, 0.093, 0.14], [d * 0.206, 0.69, 0.622, 0.117, 0.197],
            [d * 0.212, 0.81, 0.639, 0.123, 0.189], [d * 0.198, 0.937, 0.675, 0.098, 0.136],
            [d * 0.168, 0.997, 0.679, 0.047, 0.065],
        ], 10, 0.90);
        let paw = d * 0.185;
        let reach = if d == x.signum() { 0.97 } else { 0.943 };
        carve(m, &[
            [paw, 0.607, reach, 0.1, 0.114], [paw, 0.669, reach, 0.114, 0.128],
            [paw, 0.74, reach - 0.025, 0.102, 0.1], [d * 0.167, 0.808, 0.907, 0.069, 0.073],
            [d * 0.162, 0.96, 0.865, 0.079, 0.085], [d * 0.185, 1.067, 0.818, 0.107, 0.114],
            [d * 0.183, 1.191, 0.791, 0.115, 0.132], [d * 0.159, 1.28, 0.74, 0.079, 0.083],
        ], 11, 0.98);
        for i in [-1_f64, 0., 1.] {
            oval(m, [paw + 0.071 * i, 0.652, reach + 0.112 - 0.021 * i.abs()], [0.041, 0.049, 0.064], 1.06);
        }

        // Shadowed eye sockets and rolled brows sweep up at the temples.
        oval(m, [d * 0.108, 1.504, 0.929], [0.082, 0.072, 0.053], 0.32);
        oval(m, [d * 0.108, 1.50, 0.953], [0.054, 0.052, 0.048], 1.14);
        oval(m, [d * 0.101, 1.494, 0.998], [0.022, 0.025, 0.009], 0.26);
        relief(m, &[
            [d * 0.016, 1.525, 0.956, 0.022, 0.042], [d * 0.068, 1.56, 0.96, 0.031, 0.055],
            [d * 0.118, 1.59, 0.937, 0.036, 0.062], [d * 0.18, 1.6, 0.899, 0.035, 0.056],
            [d * 0.216, 1.586, 0.866, 0.021, 0.041], [d * 0.242, 1.611, 0.817, 0.006, 0.015],
        ], 1.08);
        oval(m, [d * 0.159, 1.406, 0.904], [0.087, 0.073, 0.084], 0.99);
        oval(m, [d * 0.079, 1.368, 1.005], [0.099, 0.062, 0.088], 1.08);
        oval(m, [d * 0.057, 1.416, 1.121], [0.025, 0.015, 0.016], 0.28);
        carve(m, &[
            [d * 0.118, 1.284, 1.034, 0.004, 0.005], [d * 0.127, 1.319, 1.045, 0.016, 0.014],
            [d * 0.129, 1.35, 1.024, 0.021, 0.018],
        ], 6, 1.16);
        oval(m, [d * 0.235, 1.644, 0.694], [0.095, 0.092, 0.063], 1.03);
        oval(m, [d * 0.254, 1.654, 0.736], [0.051, 0.051, 0.026], 0.47);

        // Layered volutes run from crown to jowl. The diminishing relief
        // winds back into the stone at its centre, leaving a carved groove.
        for j in 0..6 {
            let a = 0.234 + j as f64 * 0.443;
            let mut path = [[0.; 5]; 12];
            for (i, station) in path.iter_mut().enumerate() {
                let t = i as f64 / 11.;
                let angle = 6.9 * t - a + 0.14 * x.signum();
                let r = 0.081 - t * 0.067;
                let z = 0.727 + 0.09 * a.sin() + 0.021 * t;
                *station = [
                    d * (0.264 * a.sin() + r * angle.cos()), 1.466 + 0.248 * a.cos() + r * angle.sin(), z,
                    0.034 - 0.024 * t, 0.086 - 0.045 * t,
                ];
            }
            relief(m, &path, 0.92 + 0.07 * a.cos());
        }
    }
}

// Indexed rings give continuous normals around each cut. A relief follows
// a curved line in the face plane, a body section stays level as it rises.
fn guardian_carving(m: &mut MeshArrays, origin: V3, sections: &[[f64; 5]], sides: usize, relief: bool, color: Rgb) {
    use crate::geometry::{cross, normalise, sub};
    let last = sections.len() - 1;
    let start = m.vertex_count();
    let mut points = Vec::with_capacity(sections.len() * sides);
    for (i, &[u, v, z, w, depth]) in sections.iter().enumerate() {
        let axis = if relief {
            let a = sections[i.saturating_sub(1)];
            let b = sections[(i + 1).min(last)];
            normalise([b[1] - a[1], a[0] - b[0], 0.])
        } else {
            [1., 0., 0.]
        };
        for j in 0..sides {
            let (s, c) = (std::f64::consts::TAU * j as f64 / sides as f64).sin_cos();
            points.push([origin[0] + u + w * c * axis[0], origin[1] + v + w * c * axis[1], origin[2] + z + depth * s]);
        }
    }
    for row in 0..=last {
        let prev = row.saturating_sub(1) * sides;
        let next = (row + 1).min(last) * sides;
        for j in 0..sides {
            let a = row * sides + j;
            let b = row * sides + (j + 1) % sides;
            let c = row * sides + (j + sides - 1) % sides;
            let n = cross(sub(points[next + j], points[prev + j]), sub(points[b], points[c]));
            m.vertex(points[a], n, color);
            if row > 0 {
                let (i, k, stride) = (start + a as u32, start + b as u32, sides as u32);
                m.tri_idx(i - stride, i, k);
                m.tri_idx(i - stride, k, k - stride);
            }
        }
    }
    for row in [0, last] {
        let [u, v, z, ..] = sections[row];
        let centre = [origin[0] + u, origin[1] + v, origin[2] + z];
        let edge = row * sides;
        let n = cross(sub(points[edge], centre), sub(points[edge + 1], centre));
        let hub = m.vertex(centre, if row == 0 { n } else { n.map(|v| -v) }, color);
        for j in 0..sides {
            let a = start + (edge + j) as u32;
            let b = start + (edge + (j + 1) % sides) as u32;
            if row == 0 { m.tri_idx(hub, a, b) } else { m.tri_idx(hub, b, a) }
        }
    }
}

// Hand-built, raised strokes of 天下為公, read right to left from Bush.
fn plaque(wood: &mut MeshArrays, metal: &mut MeshArrays) {
    wood.box_(0., 0.32, 4.66, 5.77, 1.30, 0.075, 0., srgb_hex(0x953c27), ALL);
    wood.box_(0., 0.40, 4.75, 5.68, 1.21, 0.014, 0., srgb_hex(0x224274), ALL);
    let glyphs: [&[&[(i8, i8)]]; 4] = [
        &[&[(3, 1), (0, 5)], &[(6, 1), (9, 5)], &[(4, 4), (1, 9), (8, 8)], &[(6, 6), (9, 10)]],
        &[
            &[(1, 1), (2, 3)],
            &[(5, 0), (3, 4), (0, 7)],
            &[(1, 2), (6, 2), (5, 4)],
            &[(3, 4), (7, 4), (6, 6)],
            &[(2, 6), (9, 6), (8, 10), (7, 10)],
            &[(2, 7), (1, 10)],
            &[(3, 7), (4, 9)],
            &[(5, 7), (6, 9)],
            &[(7, 7), (8, 8)],
        ],
        &[&[(0, 1), (9, 1)], &[(4, 1), (4, 10)], &[(5, 4), (8, 6)]],
        &[&[(1, 1), (8, 1)], &[(0, 4), (9, 4)], &[(5, 1), (4, 6), (3, 8), (0, 10)], &[(4, 5), (6, 8), (9, 10)]],
    ];
    for (i, glyph) in glyphs.iter().enumerate() {
        let p = |(u, v): (i8, i8)| [-1.07 + i as f64 * 0.57 + u as f64 * 0.048, 5.49 - v as f64 * 0.053, 0.431];
        for line in *glyph {
            for segment in line.windows(2) {
                metal.beam(p(segment[0]), p(segment[1]), 0.041, 0.043, srgb_hex(0xf7ce77));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_gate_hangs_lamps_under_every_eave() {
        let site = Site::new(&|_, _| 8.0);
        let lamps = crate::lights::eave_lamps(&site.eaves());
        assert!((12..=30).contains(&lamps.len()), "{}", lamps.len());
        assert!(lamps.iter().all(|l| l.pos[1] > 8.0 + 3.0 && l.pos[1] < 8.0 + 6.0 && l.intensity > 0.0 && l.base[1] > l.pos[1]), "hidden under the eave");
    }

    #[test]
    fn chinatown_gate_keeps_three_open_passages_on_a_slope() {
        let floor = |x: f64, z: f64| 23.0 - 0.06 * (x - 1214.0) - 0.02 * (z + 1400.);
        let mut set = LandmarkSet::default();
        add(&mut set, &floor);
        let site = Site::new(&floor);
        let faces = &set.promenade_surfaces[0].barrier;
        assert_eq!(faces, &collision(&floor).barrier);
        assert_eq!(faces.len(), 32);
        let local_x = |p: &[f32]| (p[0] as f64 - site.center[0]) * site.axis[0] + (p[2] as f64 - site.center[1]) * site.axis[1];
        for tri in faces {
            for center in [-4., 0., 4.] {
                let offset = tri.map(|p| local_x(&p) - center);
                assert!(offset.iter().all(|&v| v > 0.85) || offset.iter().all(|&v| v < -0.85));
            }
        }
        assert_eq!(set.structures.len(), 4);
        for s in &set.structures {
            let m = &s.mesh;
            assert!(s.cast && !m.is_empty());
            assert!(m.normals.iter().chain(&m.positions).all(|v| v.is_finite()));
            for p in m.positions.chunks_exact(3) {
                let u = local_x(p).abs();
                if u < 2.3 || (3.2..4.9).contains(&u) {
                    assert!(p[1] as f64 - site.y > if u < 2.3 { 4.5 } else { 2.6 }, "{u}: {p:?}");
                }
            }
        }
    }
}
