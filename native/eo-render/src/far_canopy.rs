//! (`--far-canopy`, off by default; needs `--hill-cover`) The tree-covered ground past the
//! last tree pictures. The city's far trees (hlod_trees.rs) are clipped at the camera's far
//! plane, and the far terrain (farshore.rs) past it guesses its woods from a land class,
//! slope and aspect. This bakes a map of the trees that really stand there, from the same
//! list the cards draw, and the far terrain reads it (far_canopy.wgsl):
//!
//! - cover: the share of each texel under a crown, seen from above (the union of the crowns,
//!   sampled `SUB` x `SUB` a texel);
//! - lift: the crowns' heights over the ground, averaged over the whole texel (the surface is
//!   raised by it);
//! - crown radius and leaf colour of the trees there (the list's own, the colour the card has).
//!
//! The far terrain then draws the mapped cover with its own crown model (Li, X. and Strahler,
//! A. H., 1992, "Geometric-optical bidirectional reflectance modeling of the discrete crown
//! vegetation canopy", IEEE TGRS 30(2); farshore.wgsl `fs_go`), the crown the card's
//! ellipsoid (hlod_trees.wgsl `ft_crown_card`): from any elevation the covered share is the
//! one the cards would cover (the hand-over test below).
//!
//! Nothing here knows a city: a list of trees and the extent they were gathered over. With no
//! tree in the list there is no canopy, and past the extent the far terrain is as before.
//!
//! Off: no shader text, binding, texture or buffer of this exists.
//!
//! Live (the shared settings, `vegetation/canopy`): `shown` 0 or 1, `lift` the share of the
//! measured crown height the surface is raised by.

use crate::hlod_trees::FarTree;
use std::sync::Mutex;

/// A texel of the map (game m), doubled while a side of the extent would pass `MAX_SIDE`.
pub const TEXEL_M: f32 = 8.0;
/// Texels a side at most.
pub const MAX_SIDE: u32 = 4096;
/// Coverage samples a texel side.
pub const SUB: u32 = 4;
/// The shape map's texels a colour texel side.
pub const COLOUR_DIV: u32 = 4;
/// Mip levels of the shape map (the colour map has two fewer).
pub const MIPS: u32 = 8;
/// The full scale of the lift channel (m).
pub const LIFT_FULL_M: f32 = 64.0;
/// The full scale of the radius channel (m, times cover).
pub const RADIUS_FULL_M: f32 = 16.0;
/// The card crown's half height and centre height over the tree's height
/// (hlod_trees.wgsl `ft_crown_card`).
pub const CROWN_HALF_H: f32 = 0.38;
pub const CROWN_CENTRE_H: f32 = 0.62;

/// The switch on this command line (the last of the pair).
pub fn from_args<S: AsRef<str>>(args: &[S]) -> bool {
    args.iter().fold(false, |on, a| match a.as_ref() {
        "--far-canopy" => true,
        "--no-far-canopy" => false,
        _ => on,
    })
}

/// `from_args` of this process, read once.
pub fn requested() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| from_args(&std::env::args().collect::<Vec<_>>()))
}

/// The map's placing over an extent (game m: min x, min z, max x, max z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub origin: [f32; 2],
    pub texel: f32,
    pub width: u32,
    pub height: u32,
}

pub fn layout(extent: [f32; 4]) -> Layout {
    let (w, h) = ((extent[2] - extent[0]).max(1.0), (extent[3] - extent[1]).max(1.0));
    let mut texel = TEXEL_M;
    while w.max(h) / texel > MAX_SIDE as f32 {
        texel *= 2.0;
    }
    // whole colour texels, and enough of them for every mip
    let side = |m: f32| ((m / texel).ceil() as u32).next_multiple_of(1 << (MIPS - 1));
    Layout { origin: [extent[0], extent[1]], texel, width: side(w), height: side(h) }
}

impl Layout {
    pub fn colour_size(&self) -> (u32, u32) {
        (self.width / COLOUR_DIV, self.height / COLOUR_DIV)
    }

    /// Bytes of both textures with their mips.
    pub fn bytes(&self) -> u64 {
        let chain = |w: u32, h: u32, n: u32| (0..n).map(|m| 4 * ((w >> m).max(1) as u64) * ((h >> m).max(1) as u64)).sum::<u64>();
        let (cw, ch) = self.colour_size();
        chain(self.width, self.height, MIPS) + chain(cw, ch, MIPS - 2)
    }
}

/// The baked map's first levels.
pub struct FarCanopy {
    pub layout: Layout,
    /// R cover, G lift / `LIFT_FULL_M`, B cover x radius / `RADIUS_FULL_M`, A unused.
    pub shape: Vec<[u8; 4]>,
    /// RGB the leaf colour times cover (sRGB coded), A cover; `COLOUR_DIV` times coarser.
    pub colour: Vec<[u8; 4]>,
    /// Trees of the list that stand in the extent.
    pub trees: usize,
}

fn unorm(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn srgb_to_linear(c: u8) -> f32 {
    let v = c as f32 / 255.0;
    if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    unorm(if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 })
}

/// The map of `trees` over `extent` (game m).
pub fn bake(trees: &[FarTree], extent: [f32; 4]) -> FarCanopy {
    let lay = layout(extent);
    let (w, h) = (lay.width as usize, lay.height as usize);
    let (sub, div) = (SUB as usize, COLOUR_DIV as usize);
    let step = lay.texel / SUB as f32;
    let (sw, band_h) = (w * sub, div * sub);
    let bands = h / div;
    let band_m = lay.texel * COLOUR_DIV as f32;
    // the trees of each band of one colour row
    let mut of_band: Vec<Vec<u32>> = vec![Vec::new(); bands];
    let mut used = 0usize;
    for (i, t) in trees.iter().enumerate() {
        let Some((r, _)) = t.crown_disc() else { continue };
        let (x, z) = (t.pos[0] - lay.origin[0], t.pos[2] - lay.origin[1]);
        if x + r < 0.0 || z + r < 0.0 || x - r >= w as f32 * lay.texel || z - r >= h as f32 * lay.texel {
            continue;
        }
        used += 1;
        let first = ((z - r) / band_m).floor().max(0.0) as usize;
        let last = (((z + r) / band_m).floor() as usize).min(bands - 1);
        for b in of_band.iter_mut().take(last + 1).skip(first) {
            b.push(i as u32);
        }
    }
    let (cw, ch) = lay.colour_size();
    let mut shape = vec![[0u8, 0, 0, 255]; w * h];
    let mut colour = vec![[0u8; 4]; cw as usize * ch as usize];
    // a sample's tallest crown: its height and its tree (0 height: open ground)
    let mut top = vec![(0.0f32, 0u32); sw * band_h];
    for (band, list) in of_band.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        top.fill((0.0, 0));
        let row0 = band * band_h;
        for &i in list {
            let t = &trees[i as usize];
            let Some((r, height)) = t.crown_disc() else { continue };
            let (x, z) = (t.pos[0] - lay.origin[0], t.pos[2] - lay.origin[1]);
            let range = |c: f32, n: usize, base: usize| {
                let a = ((c - r) / step - 0.5).ceil().max(base as f32) as usize;
                let b = (((c + r) / step - 0.5).floor() as i64).min((base + n) as i64 - 1);
                a..(b + 1).max(a as i64) as usize
            };
            for sz in range(z, band_h, row0) {
                let dz = (sz as f32 + 0.5) * step - z;
                for sx in range(x, sw, 0) {
                    let dx = (sx as f32 + 0.5) * step - x;
                    if dx * dx + dz * dz <= r * r {
                        let at = &mut top[(sz - row0) * sw + sx];
                        if height > at.0 {
                            *at = (height, i);
                        }
                    }
                }
            }
        }
        for cx in 0..cw as usize {
            let (mut all, mut rgb) = (0u32, [0.0f32; 3]);
            for ty in 0..div {
                for tx in 0..div {
                    let (mut n, mut lift, mut radius) = (0u32, 0.0f32, 0.0f32);
                    for sy in 0..sub {
                        for sx in 0..sub {
                            let (height, i) = top[(ty * sub + sy) * sw + (cx * div + tx) * sub + sx];
                            if height <= 0.0 {
                                continue;
                            }
                            let t = &trees[i as usize];
                            n += 1;
                            lift += height;
                            radius += t.crown_disc().map_or(0.0, |d| d.0);
                            for (k, c) in rgb.iter_mut().enumerate() {
                                *c += srgb_to_linear((t.tint >> (8 * k)) as u8);
                            }
                        }
                    }
                    let samples = (sub * sub) as f32;
                    shape[(band * div + ty) * w + cx * div + tx] = [unorm(n as f32 / samples), unorm(lift / samples / LIFT_FULL_M), unorm(radius / samples / RADIUS_FULL_M), 255];
                    all += n;
                }
            }
            let samples = (div * div * sub * sub) as f32;
            colour[band * cw as usize + cx] = [linear_to_srgb(rgb[0] / samples), linear_to_srgb(rgb[1] / samples), linear_to_srgb(rgb[2] / samples), unorm(all as f32 / samples)];
        }
    }
    FarCanopy { layout: lay, shape, colour, trees: used }
}

/// The next mip of `data` (`w` x `h`): the mean of each four, the colour's in linear light.
pub fn halve(data: &[[u8; 4]], w: usize, h: usize, srgb: bool) -> (usize, usize, Vec<[u8; 4]>) {
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let mut next = vec![[0u8; 4]; nw * nh];
    for j in 0..nh {
        for i in 0..nw {
            let four = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(a, b)| data[(2 * j + b).min(h - 1) * w + (2 * i + a).min(w - 1)]);
            for k in 0..4 {
                next[j * nw + i][k] = if srgb && k < 3 {
                    linear_to_srgb(four.iter().map(|p| srgb_to_linear(p[k])).sum::<f32>() / 4.0)
                } else {
                    ((four.iter().map(|p| p[k] as u32).sum::<u32>() + 2) / 4) as u8
                };
            }
        }
    }
    (nw, nh, next)
}

static PENDING: Mutex<Option<FarCanopy>> = Mutex::new(None);

/// Bake the list's map and leave it for the far terrain's next frame (the list's gather
/// thread, off the render thread). `extent` as the far terrain's city grid.
pub fn publish(trees: &[FarTree], extent: [f32; 4]) {
    let t = std::time::Instant::now();
    let map = bake(trees, extent);
    if map.trees == 0 {
        eprintln!("far canopy: the tree list is empty here: no tree map, so no canopy");
    } else {
        eprintln!(
            "far canopy: {} trees into {} x {} texels of {} m in {:.0} ms ({:.1} MB on the GPU)",
            map.trees,
            map.layout.width,
            map.layout.height,
            map.layout.texel,
            t.elapsed().as_secs_f64() * 1e3,
            map.layout.bytes() as f64 / 1e6
        );
    }
    *PENDING.lock().unwrap() = Some(map);
}

/// The shared settings' record.
pub const RECORD: &str = "vegetation/canopy";

/// (shown, lift share) under the edits so far.
fn settings(s: &eo_data::material_live::LiveRecords) -> (f32, f32) {
    let here = eo_data::scoped::Here::default();
    let value = |name: &str| s.resolve_number(name, &here, 1.0).map_or(1.0, |v| v.clamp(0.0, 1.0) as f32);
    (value("vegetation/canopy.shown").round(), value("vegetation/canopy.lift"))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    /// origin x, z (game m), 1 / width m, 1 / height m.
    rect: [f32; 4],
    /// texel m, map present (1/0), lift share, shown (1/0).
    k: [f32; 4],
}

/// The map on the GPU (the far terrain's bindings 7 to 9).
pub(crate) struct FarCanopyGpu {
    layout: Layout,
    shape: wgpu::Texture,
    colour: wgpu::Texture,
    pub(crate) shape_view: wgpu::TextureView,
    pub(crate) colour_view: wgpu::TextureView,
    pub(crate) uniform: wgpu::Buffer,
    /// (map present, settings revision) as last written.
    state: Mutex<(bool, u64)>,
}

impl FarCanopyGpu {
    pub(crate) fn new(device: &wgpu::Device, extent: [f32; 4]) -> Self {
        let lay = layout(extent);
        let texture = |label, w, h, mips, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let (cw, ch) = lay.colour_size();
        let shape = texture("far-canopy-shape", lay.width, lay.height, MIPS, wgpu::TextureFormat::Rgba8Unorm);
        let colour = texture("far-canopy-colour", cw, ch, MIPS - 2, wgpu::TextureFormat::Rgba8UnormSrgb);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("far-canopy-uniform"),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        eo_data::material_live::store().set_drawn(RECORD);
        Self { layout: lay, shape_view: shape.create_view(&Default::default()), colour_view: colour.create_view(&Default::default()), shape, colour, uniform, state: Mutex::new((false, u64::MAX)) }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.layout.bytes() + std::mem::size_of::<Uniform>() as u64
    }

    fn upload(&self, queue: &wgpu::Queue, texture: &wgpu::Texture, first: Vec<[u8; 4]>, size: (usize, usize), mips: u32, srgb: bool) {
        let mut level = (size.0, size.1, first);
        for mip in 0..mips {
            let (w, h, data) = &level;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture, mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(data),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(*w as u32 * 4), rows_per_image: Some(*h as u32) },
                wgpu::Extent3d { width: *w as u32, height: *h as u32, depth_or_array_layers: 1 },
            );
            if mip + 1 < mips {
                level = halve(data, *w, *h, srgb);
            }
        }
    }

    /// Once a frame: a published map goes up (once), and the uniform is written when the map
    /// or a setting changed.
    pub(crate) fn update(&self, queue: &wgpu::Queue) {
        let pending = PENDING.lock().unwrap().take();
        let mut state = self.state.lock().unwrap();
        let mut changed = false;
        if let Some(map) = pending {
            if map.layout == self.layout {
                let (w, h) = (self.layout.width as usize, self.layout.height as usize);
                let (cw, ch) = self.layout.colour_size();
                self.upload(queue, &self.shape, map.shape, (w, h), MIPS, false);
                self.upload(queue, &self.colour, map.colour, (cw as usize, ch as usize), MIPS - 2, true);
                state.0 = map.trees > 0;
                changed = true;
            } else {
                eprintln!("far canopy: a map of another extent than the far terrain's city grid; not drawn");
            }
        }
        let revision = eo_data::material_live::scoped_revision();
        if !changed && revision == state.1 {
            return;
        }
        state.1 = revision;
        let (shown, lift) = if revision == 0 { (1.0, 1.0) } else { settings(&eo_data::material_live::store()) };
        let l = self.layout;
        let u = Uniform {
            rect: [l.origin[0], l.origin[1], 1.0 / (l.width as f32 * l.texel), 1.0 / (l.height as f32 * l.texel)],
            k: [l.texel, state.0 as u32 as f32, lift, shown],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(x: f32, z: f32, r: f32, h: f32, tint: u32) -> FarTree {
        FarTree { pos: [x, 0.0, z], height: h, crown: r, tint, seed: 0, species: 0 }
    }

    fn mean_cover(m: &FarCanopy, x: [f32; 2], z: [f32; 2]) -> f64 {
        let l = m.layout;
        let (mut sum, mut n) = (0.0, 0u32);
        for j in 0..l.height {
            for i in 0..l.width {
                let (px, pz) = (l.origin[0] + (i as f32 + 0.5) * l.texel, l.origin[1] + (j as f32 + 0.5) * l.texel);
                if px >= x[0] && px < x[1] && pz >= z[0] && pz < z[1] {
                    sum += m.shape[(j * l.width + i) as usize][0] as f64 / 255.0;
                    n += 1;
                }
            }
        }
        sum / n as f64
    }

    #[test]
    fn the_switch_is_off_unless_asked_and_the_last_of_the_pair_wins() {
        assert!(!from_args::<&str>(&[]));
        assert!(from_args(&["--far-canopy"]));
        assert!(!from_args(&["--far-canopy", "--no-far-canopy"]));
    }

    #[test]
    fn a_crown_covers_its_disc_and_lifts_by_its_height() {
        let m = bake(&[tree(100.3, 77.1, 6.0, 12.0, 0xff20_8040)], [0.0, 0.0, 512.0, 512.0]);
        assert_eq!(m.trees, 1);
        let t = (m.layout.texel as f64).powi(2);
        let area: f64 = m.shape.iter().map(|p| p[0] as f64 / 255.0 * t).sum();
        assert!((area - std::f64::consts::PI * 36.0).abs() < 8.0, "{area}");
        let volume: f64 = m.shape.iter().map(|p| p[1] as f64 / 255.0 * LIFT_FULL_M as f64 * t).sum();
        assert!((volume / area - 12.0).abs() < 0.6, "{}", volume / area);
        // the colour: the tree's own, premultiplied by cover
        let c = m.colour.iter().max_by_key(|c| c[3]).unwrap();
        let a = c[3] as f32 / 255.0;
        for (k, want) in [0x40u8, 0x80, 0x20].into_iter().enumerate() {
            assert!((srgb_to_linear(c[k]) / a - srgb_to_linear(want)).abs() < 0.01, "{c:?}");
        }
        // overlapping crowns cover once, and open ground is empty
        let two = bake(&[tree(100.3, 77.1, 6.0, 12.0, 0), tree(100.3, 77.1, 6.0, 9.0, 0)], [0.0, 0.0, 512.0, 512.0]);
        assert_eq!(two.shape, m.shape);
        assert_eq!(bake(&[], [0.0, 0.0, 512.0, 512.0]).shape.iter().filter(|p| p[0] != 0).count(), 0);
    }

    #[test]
    fn mips_keep_the_covered_area_and_the_extent_takes_every_mip() {
        let m = bake(&[tree(60.0, 60.0, 9.0, 10.0, 0), tree(300.0, 411.0, 5.0, 8.0, 0)], [0.0, 0.0, 500.0, 500.0]);
        let l = m.layout;
        assert_eq!((l.width % 128, l.height % 128), (0, 0));
        let sum = |d: &[[u8; 4]]| d.iter().map(|p| p[0] as f64).sum::<f64>();
        let (_, _, one) = halve(&m.shape, l.width as usize, l.height as usize, false);
        assert!((sum(&one) * 4.0 - sum(&m.shape)).abs() / sum(&m.shape) < 0.02);
        let big = layout([-40_000.0, 0.0, 40_000.0, 10_000.0]);
        assert!(big.width <= MAX_SIDE && big.texel > TEXEL_M);
    }

    /// The hand-over: from the elevations a far hill is seen at, the share of the ground the
    /// card crowns (the ellipsoids of `ft_crown_card`) hide is the share the far terrain's
    /// crown model draws from the map's cover (farshore.wgsl `fs_go`: 1 - exp(-lam sec t')).
    #[test]
    fn the_surface_covers_what_the_cards_covered() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        for count in [900, 2600, 6000] {
            let trees: Vec<FarTree> = (0..count).map(|_| tree(rnd() * 512.0, rnd() * 512.0, 3.0 + 2.0 * rnd(), 11.0 + 4.0 * rnd(), 0)).collect();
            let m = bake(&trees, [0.0, 0.0, 512.0, 512.0]);
            let cover = mean_cover(&m, [96.0, 416.0], [96.0, 416.0]);
            let radius: f32 = trees.iter().map(|t| t.crown).sum::<f32>() / count as f32;
            let height: f32 = trees.iter().map(|t| t.height).sum::<f32>() / count as f32;
            let br = CROWN_HALF_H * height / radius;
            for elevation in [90.0f32, 45.0, 25.0] {
                let (sin, cos) = elevation.to_radians().sin_cos();
                let dir = [cos, sin, 0.0];
                // rays toward the eye from ground points, against every crown near their path
                let (mut hit, n) = (0u32, 4000u32);
                for _ in 0..n {
                    let o = [96.0 + rnd() * 250.0, 0.0, 96.0 + rnd() * 320.0];
                    let blocked = trees.iter().any(|t| {
                        if (t.pos[2] - o[2]).abs() > t.crown {
                            return false;
                        }
                        let (a, b) = (t.crown, CROWN_HALF_H * t.height);
                        let p = [(o[0] - t.pos[0]) / a, (o[1] - CROWN_CENTRE_H * t.height) / b, (o[2] - t.pos[2]) / a];
                        let d = [dir[0] / a, dir[1] / b, dir[2] / a];
                        let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                        let (qa, qb, qc) = (dot(d, d), dot(p, d), dot(p, p) - 1.0);
                        qb * qb - qa * qc > 0.0 && qb < 0.0
                    });
                    hit += blocked as u32;
                }
                let cards = hit as f64 / n as f64;
                let tan = (br * cos / sin) as f64;
                let lam = -(1.0 - cover.min(0.98)).ln();
                let surface = 1.0 - (-lam * (1.0 + tan * tan).sqrt()).exp();
                assert!((cards - surface).abs() < 0.04, "{count} trees at {elevation} deg: cards {cards:.3}, surface {surface:.3} (cover {cover:.3})");
            }
        }
    }

    /// Off, the far terrain's shader is the file without its `fc:on` blocks and nothing of
    /// the canopy; on, with the hills' cover, both entry points validate (naga, on the CPU).
    #[test]
    fn the_far_terrain_shader_is_as_before_without_the_switch() {
        use crate::look::{NATURE_HILLS, ShaderFeatures, with_shader_features};
        use crate::look::NATURE_ALL;
        for (cinematic, natural_ground, nature) in [(false, false, 0), (false, false, NATURE_HILLS), (true, false, NATURE_ALL), (false, true, NATURE_ALL)] {
            let features = ShaderFeatures { cinematic, natural_ground, nature, ..ShaderFeatures::NONE };
            let off = with_shader_features(features, || super::super::shader_source_with(false));
            assert!(!off.contains("fc_") && !off.contains("// fc:"));
            if nature == 0 {
                continue;
            }
            assert!(off.contains("let f_oak = clamp(wood * (0.62 + 0.4 * thin), 0.0, 0.95);"));
            assert!(off.contains("let nl = max(dot(n_lit, l), 0.0);"));
            let on = with_shader_features(features, || super::super::shader_source_with(true));
            assert!(on.contains("fc_load(p, fp)") && on.contains("fc_vertex_lift(pm,") && !on.contains("let f_oak ="));
            let module = wgpu::naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
        }
    }

    #[test]
    fn the_settings_are_in_the_shared_catalogue_with_their_bounds() {
        let mut s = eo_data::material_live::LiveRecords::default();
        s.add_settings().unwrap();
        assert_eq!(settings(&s), (1.0, 1.0));
        let at = serde_json::from_str(r#"{"world": {"vegetation/canopy.lift": 0.5, "vegetation/canopy.shown": 0}}"#).unwrap();
        s.set_layer(eo_data::scoped::Layer { at, ..Default::default() }).unwrap();
        assert_eq!(settings(&s), (0.0, 0.5));
    }
}
