//! Represent the blade area of the visible kelp in four depth bands. Bin each
//! mesh once at load, then rebuild the world-space cover on habitat tile changes.
use super::{Vertex, field};
use glam::{Vec2, Vec3};
use std::collections::BTreeMap;

pub const SIDE: u32 = 120;
/// 25 cm through 2 m footprints, with even 2x2 reduction at each step.
pub const LEVELS: u32 = 4;
const BANDS: [f32; 4] = [0.85, 2.55, 5.1, 8.2];
const WIDTH: f32 = field::TILE * (field::RING * 2 + 1) as f32;
const METRES: f32 = WIDTH / SIDE as f32;

pub struct LeafArea {
    centre: Vec3,
    area: f32,
}

/// (`--kelp-forest`) A plant's blade area spread over a disc: where it lies
/// (x, z), its depth under the mean surface (m), the area (m2) and the
/// radius it spreads over (m).
#[derive(Clone, Copy, Debug)]
pub struct Disc {
    pub at: Vec2,
    pub depth: f32,
    pub area: f32,
    pub radius: f32,
}

fn band(depth: f32) -> usize {
    BANDS.windows(2).position(|w| depth < (w[0] + w[1]) * 0.5).unwrap_or(3)
}

pub(super) fn measure(vertices: &[Vertex], indices: &[u32]) -> Vec<LeafArea> {
    let mut bins = BTreeMap::new();
    for triangle in indices.chunks_exact(3) {
        let a = vertices[triangle[0] as usize];
        if a.color[3] == 0 {
            continue;
        } // stipes and floats
        let a = Vec3::from(a.pos);
        let b = Vec3::from(vertices[triangle[1] as usize].pos);
        let c = Vec3::from(vertices[triangle[2] as usize].pos);
        let normal = (b - a).cross(c - a) * 0.5;
        let area = 0.72 * normal.y.abs() + 0.28 * normal.length();
        if area <= f32::EPSILON {
            continue;
        }
        let centre = (a + b + c) / 3.;
        let key = (centre * Vec3::new(10., 4., 10.))
            .floor()
            .as_ivec3()
            .to_array();
        let bin = bins.entry(key).or_insert((Vec3::ZERO, 0.));
        bin.0 += centre * area;
        bin.1 += area;
    }
    bins.into_values()
        .map(|(moment, area)| LeafArea {
            centre: moment / area,
            area,
        })
        .collect()
}

/// Texels in one band's plane.
const TEXELS: usize = (SIDE * SIDE) as usize;

pub(super) fn write<'a>(
    q: &wgpu::Queue,
    texture: &wgpu::Texture,
    centre: Vec2,
    stands: impl Iterator<Item = (&'a [LeafArea], &'a [field::Instance])>,
    discs: &[Disc],
) -> u8 {
    // An empty stand cannot intercept light. No texture upload is needed:
    // the camera uniform makes the previous tile's map inaccessible.
    let Some((density, occupied)) = spread(centre, stands, discs) else {
        return 0;
    };
    upload(q, texture, &density);
    occupied
}

/// The window's square: its lower corner (x, z) for a window centred on `centre`.
pub(super) fn origin(centre: Vec2) -> Vec2 {
    centre - WIDTH * 0.5
}

/// (`--kelp-forest`) A map made over `SLICES` frames: the stands at once (the
/// habitat's own crowns, none when the forest replaces them), then a share
/// of the discs a frame, then the cover uploaded. The map in the texture
/// stays in use, at its own origin, until the new one is there. Each texel
/// sums its blades in the order `write` does, so the map is the one `write`
/// makes, bit for bit, `SLICES - 1` frames later.
pub(super) struct Job {
    origin: Vec2,
    density: Vec<f32>,
    occupied: u8,
    discs: Vec<Disc>,
    done: usize,
}

/// The frames a `Job` takes to spread discs, plus one final frame to convert & upload.
pub(super) const SLICES: usize = 4;

impl Job {
    pub(super) fn new<'a>(
        centre: Vec2,
        stands: impl Iterator<Item = (&'a [LeafArea], &'a [field::Instance])>,
        discs: Vec<Disc>,
    ) -> Self {
        let origin = origin(centre);
        let mut density = vec![0f32; 4 * TEXELS];
        let occupied = spread_stands(&mut density, origin, stands);
        Self { origin, density, occupied, discs, done: 0 }
    }

    /// Spread this frame's share; once all slices are spread, convert & upload
    /// on the next frame so `cover` + mip generation never stack onto a spread slice.
    pub(super) fn step(&mut self, q: &wgpu::Queue, texture: &wgpu::Texture) -> Option<(u8, Vec2)> {
        if self.done < self.discs.len() {
            self.advance();
            return None;
        }
        if self.occupied != 0 {
            upload(q, texture, &self.density);
        }
        Some((self.occupied, self.origin))
    }

    /// Spread the next share of the discs; true when all are spread.
    fn advance(&mut self) -> bool {
        let share = self.discs.len().div_ceil(SLICES).max(1);
        let end = (self.done + share).min(self.discs.len());
        self.occupied |= spread_discs(&mut self.density, self.origin, &self.discs[self.done..end]);
        self.done = end;
        end == self.discs.len()
    }
}

/// The cover and its mip levels into the texture.
fn upload(q: &wgpu::Queue, texture: &wgpu::Texture, density: &[f32]) {
    let mut mask = cover(density);
    let mut side = SIDE as usize;
    for level in 0..texture.mip_level_count() {
        let extent = wgpu::Extent3d {
            width: side as u32,
            height: side as u32,
            depth_or_array_layers: 1,
        };
        q.write_texture(
            wgpu::TexelCopyTextureInfo {
                mip_level: level,
                ..texture.as_image_copy()
            },
            bytemuck::cast_slice(&mask),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(extent.width * 4),
                rows_per_image: None,
            },
            extent,
        );
        if level + 1 == texture.mip_level_count() {
            break;
        }
        let next_side = side / 2;
        for z in 0..next_side {
            for x in 0..next_side {
                let i = 2 * z * side + 2 * x;
                mask[z * next_side + x] = std::array::from_fn(|band| {
                    let sum: u16 = [i, i + 1, i + side, i + side + 1]
                        .map(|j| u16::from(mask[j][band]))
                        .into_iter()
                        .sum();
                    ((sum + 2) / 4) as u8
                });
            }
        }
        side = next_side;
        mask.truncate(side * side);
    }
}

/// The blade area over the window's texels, one plane per depth band
/// (band-major, so a row of a disc is contiguous and the loops vectorise),
/// and the bands any blade fell in. None: nothing to spread.
fn spread<'a>(
    centre: Vec2,
    stands: impl Iterator<Item = (&'a [LeafArea], &'a [field::Instance])>,
    discs: &[Disc],
) -> Option<(Vec<f32>, u8)> {
    let mut stands = stands
        .filter(|(leaves, plants)| !leaves.is_empty() && !plants.is_empty())
        .peekable();
    if stands.peek().is_none() && discs.is_empty() {
        return None;
    }
    let mut density = vec![0f32; 4 * TEXELS];
    let origin = origin(centre);
    let occupied = spread_stands(&mut density, origin, stands) | spread_discs(&mut density, origin, discs);
    Some((density, occupied))
}

/// The habitat's crowns: each leaf bin's area as a tent over its footprint.
fn spread_stands<'a>(
    density: &mut [f32],
    origin: Vec2,
    stands: impl Iterator<Item = (&'a [LeafArea], &'a [field::Instance])>,
) -> u8 {
    let side = SIDE as usize;
    let mut occupied = 0;
    for (leaves, plants) in stands {
        for plant in plants {
            let (sin, cos) = plant.at[3].sin_cos();
            let scale = Vec3::from_array([plant.shape[0], plant.shape[1], plant.shape[2]]);
            for leaf in leaves {
                let p = leaf.centre * scale;
                let xz = Vec2::new(
                    plant.at[0] + cos * p.x - sin * p.z,
                    plant.at[2] + sin * p.x + cos * p.z,
                );
                let texel = (xz - origin) / METRES - 0.5;
                let depth = field::SEA - plant.at[1] - p.y;
                let band = band(depth);
                // Spread the sub-cell projection over its footprint; the normalized
                // tent carries the same blade area for a small shoot or a mature crown.
                let radius = (0.075 * scale.x.max(scale.z) / METRES).max(1.);
                let lo = (texel - radius).ceil().as_ivec2().max(glam::IVec2::ZERO);
                let hi = (texel + radius)
                    .floor()
                    .as_ivec2()
                    .min(glam::IVec2::splat(SIDE as i32 - 1));
                let mass = leaf.area * scale.x * scale.z / (METRES * METRES * radius * radius);
                if lo.x <= hi.x && lo.y <= hi.y {
                    occupied |= 1 << band;
                }
                let plane = &mut density[band * TEXELS..][..TEXELS];
                for z in lo.y..=hi.y {
                    let weight_z = 1. - (z as f32 - texel.y).abs() / radius;
                    for x in lo.x..=hi.x {
                        let weight_x = 1. - (x as f32 - texel.x).abs() / radius;
                        plane[z as usize * side + x as usize] += mass * weight_x * weight_z;
                    }
                }
            }
        }
    }
    occupied
}

/// (`--kelp-forest`) Each disc's area spread over its radius.
fn spread_discs(density: &mut [f32], origin: Vec2, discs: &[Disc]) -> u8 {
    let side = SIDE as usize;
    let mut occupied = 0;
    for d in discs {
        let texel = (d.at - origin) / METRES - 0.5;
        let radius = (d.radius / METRES).max(1.);
        let lo = (texel - radius).ceil().as_ivec2().max(glam::IVec2::ZERO);
        let hi = (texel + radius).floor().as_ivec2().min(glam::IVec2::splat(SIDE as i32 - 1));
        if lo.x > hi.x || lo.y > hi.y {
            continue;
        }
        let band = band(d.depth);
        occupied |= 1 << band;
        // Spread as 1 - r^2 over the disc (its volume pi R^2 / 2): no square root per texel.
        let peak = d.area / (METRES * METRES) * 2. / (std::f32::consts::PI * radius * radius);
        let inv = 1. / (radius * radius);
        let plane = &mut density[band * TEXELS..][..TEXELS];
        for z in lo.y..=hi.y {
            let dz = z as f32 - texel.y;
            // The row's span inside the disc, a texel wider each side than the
            // root says (rounding): outside it the weight is zero anyway.
            let half = (1. / inv - dz * dz).max(0.).sqrt() + 1.;
            let x0 = ((texel.x - half).floor() as i32).max(lo.x);
            let x1 = ((texel.x + half).ceil() as i32).min(hi.x);
            if x0 > x1 {
                continue;
            }
            let row = &mut plane[z as usize * side..][x0 as usize..=x1 as usize];
            for (i, cell) in row.iter_mut().enumerate() {
                let dx = (x0 + i as i32) as f32 - texel.x;
                let w = 1. - (dx * dx + dz * dz) * inv;
                // Adding zero where the weight is not positive leaves the sum
                // as skipping the texel would, bit for bit, without a branch.
                *cell += peak * w.max(0.);
            }
        }
    }
    occupied
}

/// The share of each texel the blades cover (1 - e^-area), as bytes, band per channel.
fn cover(density: &[f32]) -> Vec<[u8; 4]> {
    (0..TEXELS)
        .map(|i| {
            std::array::from_fn(|band| {
                let area = density[band * TEXELS + i];
                if area > 0. {
                    (255. * -(-area).exp_m1()).round() as u8
                } else {
                    0
                }
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spreading as it was written first: interleaved bands, a branch per texel.
    fn plain(centre: Vec2, stands: &[(&[LeafArea], &[field::Instance])], discs: &[Disc]) -> (Vec<[f32; 4]>, u8) {
        let mut occupied = 0;
        let mut density = vec![[0f32; 4]; TEXELS];
        let origin = centre - WIDTH * 0.5;
        for (leaves, plants) in stands {
            for plant in plants.iter() {
                let (sin, cos) = plant.at[3].sin_cos();
                let scale = Vec3::from_array([plant.shape[0], plant.shape[1], plant.shape[2]]);
                for leaf in leaves.iter() {
                    let p = leaf.centre * scale;
                    let xz = Vec2::new(plant.at[0] + cos * p.x - sin * p.z, plant.at[2] + sin * p.x + cos * p.z);
                    let texel = (xz - origin) / METRES - 0.5;
                    let band = band(field::SEA - plant.at[1] - p.y);
                    let radius = (0.075 * scale.x.max(scale.z) / METRES).max(1.);
                    let lo = (texel - radius).ceil().as_ivec2().max(glam::IVec2::ZERO);
                    let hi = (texel + radius).floor().as_ivec2().min(glam::IVec2::splat(SIDE as i32 - 1));
                    let mass = leaf.area * scale.x * scale.z / (METRES * METRES * radius * radius);
                    if lo.x <= hi.x && lo.y <= hi.y {
                        occupied |= 1 << band;
                    }
                    for z in lo.y..=hi.y {
                        let weight_z = 1. - (z as f32 - texel.y).abs() / radius;
                        for x in lo.x..=hi.x {
                            let weight_x = 1. - (x as f32 - texel.x).abs() / radius;
                            density[z as usize * SIDE as usize + x as usize][band] += mass * weight_x * weight_z;
                        }
                    }
                }
            }
        }
        for d in discs {
            let texel = (d.at - origin) / METRES - 0.5;
            let radius = (d.radius / METRES).max(1.);
            let lo = (texel - radius).ceil().as_ivec2().max(glam::IVec2::ZERO);
            let hi = (texel + radius).floor().as_ivec2().min(glam::IVec2::splat(SIDE as i32 - 1));
            if lo.x > hi.x || lo.y > hi.y {
                continue;
            }
            let band = band(d.depth);
            occupied |= 1 << band;
            let peak = d.area / (METRES * METRES) * 2. / (std::f32::consts::PI * radius * radius);
            let inv = 1. / (radius * radius);
            for z in lo.y..=hi.y {
                let dz = z as f32 - texel.y;
                let row = &mut density[z as usize * SIDE as usize..][..SIDE as usize];
                for x in lo.x..=hi.x {
                    let dx = x as f32 - texel.x;
                    let w = 1. - (dx * dx + dz * dz) * inv;
                    if w > 0. {
                        row[x as usize][band] += peak * w;
                    }
                }
            }
        }
        (density, occupied)
    }

    struct Lcg(u32);
    impl Lcg {
        fn unit(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.0 >> 8) as f32 / 16777216.
        }
    }

    /// A kelp bed's discs round `centre` (some past the window's edge), as a crossing hands them over.
    fn bed(centre: Vec2, n: usize, seed: u32) -> Vec<Disc> {
        let mut r = Lcg(seed);
        (0..n)
            .map(|_| Disc {
                at: centre + Vec2::new(r.unit() - 0.5, r.unit() - 0.5) * 40.,
                depth: if r.unit() < 0.7 { CANOPY_DEPTH } else { 1. + 8. * r.unit() },
                area: 0.05 + 2.5 * r.unit(),
                radius: 0.1 + 4.2 * r.unit(),
            })
            .collect()
    }
    const CANOPY_DEPTH: f32 = super::super::kelp_forest::CANOPY_DEPTH_M;

    #[test]
    fn the_band_planes_spread_the_same_floats_as_the_plain_loops() {
        // Odd centres too: the window's origin off the texel lattice.
        for (k, centre) in [Vec2::new(-10005., -2043.), Vec2::new(3.3, 7.9), Vec2::new(-0.125, 1e4 + 0.6)].into_iter().enumerate() {
            let discs = bed(centre, 1900, 7 + k as u32);
            let leaves = [LeafArea { centre: Vec3::new(0.3, 0.5, -0.2), area: 0.4 }, LeafArea { centre: Vec3::new(-1.1, 1.5, 0.6), area: 0.9 }];
            let mut r = Lcg(99 + k as u32);
            let crowns: Vec<field::Instance> = (0..300)
                .map(|_| field::Instance {
                    at: [centre.x + 36. * (r.unit() - 0.5), field::SEA - 6. * r.unit(), centre.y + 36. * (r.unit() - 0.5), 6.3 * r.unit()],
                    shape: [0.5 + 2. * r.unit(), 1. + r.unit(), 0.5 + 2. * r.unit(), 0.],
                    traits: [11., 0., 0., 0.],
                })
                .collect();
            let stands: [(&[LeafArea], &[field::Instance]); 1] = [(&leaves, &crowns)];
            let (want, want_bands) = plain(centre, &stands, &discs);
            let (got, bands) = spread(centre, stands.into_iter(), &discs).unwrap();
            assert_eq!(bands, want_bands);
            let mut nonzero = 0;
            for i in 0..TEXELS {
                for b in 0..4 {
                    assert_eq!(got[b * TEXELS + i].to_bits(), want[i][b].to_bits(), "texel {i} band {b} at centre {centre}");
                    nonzero += usize::from(want[i][b] != 0.);
                }
            }
            assert!(nonzero > TEXELS / 2, "the bed covers the window");
            let mut job = Job::new(centre, stands.into_iter(), discs.clone());
            let frames = (1..=SLICES + 1).find(|_| job.advance()).unwrap();
            assert_eq!(frames, SLICES, "the job takes the crossing's frame and two more");
            assert_eq!((job.occupied, job.origin), (bands, origin(centre)));
            assert!(job.density.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "the sliced map is the whole one");
        }
    }
}
