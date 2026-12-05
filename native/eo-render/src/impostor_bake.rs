//! (`--tree-impostors`) The distant trees' octahedral impostors: each tree form
//! the near tier draws (the arbor generator's 6 species x 16 variants, the ez
//! street species, the park forms) baked from its near mesh into a
//! hemi-octahedral grid of `GRID` x `GRID` orthographic views, the standard
//! octahedral impostor: view (i, j) looks at the form from the direction
//! `frame_dir(i, j)` (the upper hemisphere folded onto the square: its centre
//! straight down from above, its border the horizon), each a square of the
//! form's bounding sphere (`ImpostorInfo::center`, `radius`).
//!
//! Two texture layers a form (tree_impostors.rs draws them):
//! * albedo and coverage, `FRAME` px a view (BC7 sRGB): the leaf's colour as
//!   the props shade it before the light (the card's texel times the crown's
//!   baked light in its vertex colour; for an arbor leaf seen from behind, its
//!   lower face's colour, props_leaf_pbr.wgsl), premultiplied by the coverage
//!   (the share of the view's pixel the leaves cover after the alpha test, the
//!   leaf pipeline's edge-on rule included), so the mips filter it right;
//! * normal, depth and leaf, `AUX_FRAME` px a view (BC7): the normal in the
//!   view's own frame (right, up, toward the eye; flipped toward the eye on a
//!   leaf, as the props do), xy in RG; the depth toward the eye in units of the
//!   radius in B (for the parallax and the depth the impostor writes); in A
//!   leaf or bark and the coherence of its normals (`code`).
//!
//! Rasterized on the CPU (two raster pixels a view pixel across, four for the
//! aux layer), deterministic: the same inputs give the same bytes. Cached in
//! `<cache>/props/impostors-<key>.bin`; the key covers this file, the bake's
//! constants, every form's mesh and the texture provenance it samples.

use anyhow::{Context, Result, anyhow, bail};
use eo_props::eztree::EzMesh;
use glam::{Vec2, Vec3};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Views a side of the hemi-octahedral grid.
pub const GRID: u32 = 8;
/// Albedo pixels a view side, and the aux layer's.
pub const FRAME: u32 = 64;
pub const AUX_FRAME: u32 = 32;
pub const SIDE: u32 = GRID * FRAME;
pub const AUX_SIDE: u32 = GRID * AUX_FRAME;
/// Mip levels kept: the albedo to 8 px a view, the aux to 8 px a view.
pub const LEVELS: u32 = 4;
pub const AUX_LEVELS: u32 = 3;
/// Raster pixels a view side.
const RASTER: usize = 2 * FRAME as usize;
/// Raster pixels an aux texel side.
const AUX_STEP: usize = RASTER / AUX_FRAME as usize;
/// The view square's half side over the form's bounding radius.
const MARGIN: f32 = 1.02;
/// The aux layer's dilation passes (into the uncovered texels a view, so filtering
/// at the outline reads its neighbours' normal and depth).
const DILATE: usize = 6;
/// The aux alpha of a bark texel whose normals all agree (`code`).
pub const BARK_CODE: f32 = 0.45;
/// The leaf pipeline's edge-on rule (props_leaf_pbr.wgsl `LP_EDGE_FACE`, `LP_EDGE_TEST`).
const EDGE_FACE: [f32; 2] = [0.06, 0.34];
const EDGE_TEST: f32 = 0.92;
pub const BAKE_VERSION: &str = "tree-impostors-v1";

/// The street species the near tier draws a ground cover park tree as (eo-app props.rs `cook`:
/// park-oak as street-oak, park-ash as street-ash, park-pine as street-high), by the far tree's
/// park model (hlod_trees.rs `park_model`: 1 oak, 2 ash, 3 pine; 0, a measured tree, as the oak).
pub const PARK_STREET_FORMS: [&str; 4] = ["street-oak", "street-oak", "street-ash", "street-high"];

/// A set's entries: the street species (the near tier's street tree models in order), then
/// (with arbor) its slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub street: u32,
    pub arbor: u32,
}

impl Layout {
    pub fn street(&self, species: u32) -> Option<u32> {
        (species < self.street).then_some(species)
    }
    pub fn arbor(&self, slot: u32) -> Option<u32> {
        (slot < self.arbor).then(|| self.street + slot)
    }
    /// A far park tree's form (`PARK_STREET_FORMS`), by its park model.
    pub fn park(&self, model: u32) -> Option<u32> {
        let id = PARK_STREET_FORMS.get(model as usize)?;
        let k = eo_props::eztree::street_tree_species().ok()?.iter().position(|s| s == id)?;
        self.street(k as u32)
    }
    pub fn count(&self) -> u32 {
        self.street + self.arbor
    }
}

/// One form's numbers (tree_impostors.wgsl `TiInfo`, 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImpostorInfo {
    /// The views' centre (model metres) and half side (the bounding radius times `MARGIN`).
    pub center: [f32; 3],
    pub radius: f32,
    /// The props model's bounding sphere (model metres; its radius with the cull's pad), whose
    /// distance the props' fade-out reads (props_cull.wgsl `pr_sphere`); w 0: the far cards' range.
    pub fade: [f32; 4],
    /// The mesh's top (m) and its reach from the trunk's axis (m).
    pub top: f32,
    pub reach: f32,
    /// The leaves' light through them over their reflectance (the species' transmission).
    pub transmission: f32,
    /// 1: an arbor form (its leaves in the leaf pipeline's model).
    pub flags: u32,
}

pub const FLAG_ARBOR: u32 = 1;

/// The view direction of grid point (i, j): the unit vector from the form toward the eye.
pub fn frame_dir(i: u32, j: u32) -> Vec3 {
    let n = (GRID - 1) as f32;
    let u = Vec2::new(i as f32 / n, j as f32 / n) * 2.0 - 1.0;
    let (x, z) = ((u.x + u.y) * 0.5, (u.x - u.y) * 0.5);
    let y = 1.0 - x.abs() - z.abs();
    Vec3::new(x, y.max(0.0), z).normalize()
}

/// A view's frame: its right and up (the eye looking back along `-f`).
pub fn frame_basis(f: Vec3) -> (Vec3, Vec3) {
    let r = Vec3::Y.cross(f);
    let right = if r.length_squared() < 1e-8 { Vec3::X } else { r.normalize() };
    (right, f.cross(right))
}

/// The grid coordinates (0 ..= GRID - 1 each way) of a direction toward the eye (below the
/// horizon taken as on it).
pub fn oct_grid(d: Vec3) -> Vec2 {
    let d = Vec3::new(d.x, d.y.max(0.0), d.z);
    let s = d.x.abs() + d.y + d.z.abs();
    let (x, z) = (d.x / s.max(1e-8), d.z / s.max(1e-8));
    (Vec2::new(x + z, x - z) * 0.5 + 0.5) * (GRID - 1) as f32
}

fn srgb_to_linear(c: f32) -> f32 {
    crate::props_lib::srgb_to_linear(c)
}

fn linear_to_srgb8(l: f32) -> u8 {
    crate::props_lib2::to_srgb8(l)
}

/// An RGBA8 image (rows top first) with its box-filtered mips (alpha-weighted colour).
pub struct Image {
    levels: Vec<(usize, usize, Vec<[u8; 4]>)>,
}

impl Image {
    pub fn new(w: usize, h: usize, rgba: &[u8]) -> Self {
        let base: Vec<[u8; 4]> = rgba.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        let mut levels = vec![(w, h, base)];
        while levels.len() < 12 {
            let (w, h, src) = levels.last().unwrap();
            let (w, h) = (*w, *h);
            if w < 2 || h < 2 {
                break;
            }
            let (nw, nh) = (w / 2, h / 2);
            let mut dst = Vec::with_capacity(nw * nh);
            for y in 0..nh {
                for x in 0..nw {
                    let px = [src[2 * y * w + 2 * x], src[2 * y * w + 2 * x + 1], src[(2 * y + 1) * w + 2 * x], src[(2 * y + 1) * w + 2 * x + 1]];
                    let a: u32 = px.iter().map(|p| p[3] as u32).sum();
                    let mut c = [0u8; 4];
                    for k in 0..3 {
                        let s: u32 = if a > 0 { px.iter().map(|p| p[k] as u32 * p[3] as u32).sum::<u32>() / a } else { px.iter().map(|p| p[k] as u32).sum::<u32>() / 4 };
                        c[k] = s as u8;
                    }
                    c[3] = ((a + 2) / 4) as u8;
                    dst.push(c);
                }
            }
            levels.push((nw, nh, dst));
        }
        Image { levels }
    }

    fn size(&self) -> (usize, usize) {
        (self.levels[0].0, self.levels[0].1)
    }

    /// The texel at uv (y up, as the meshes' UVs) of level `lod` (nearest).
    fn at(&self, uv: Vec2, lod: usize) -> [u8; 4] {
        let (w, h, px) = &self.levels[lod.min(self.levels.len() - 1)];
        let x = ((uv.x.clamp(0.0, 1.0) * *w as f32) as usize).min(w - 1);
        let y = (((1.0 - uv.y.clamp(0.0, 1.0)) * *h as f32) as usize).min(h - 1);
        px[y * w + x]
    }
}

/// An arbor species' card maps (its tile of each atlas).
pub struct CardMaps {
    pub albedo: Image,
    pub orm: Image,
    /// The lower face's albedo over the upper's.
    pub lower_ratio: [f32; 3],
}

/// The leaves' maps: the vegetation atlas (atlas UVs), or an arbor species' cards (tile UVs).
pub enum Leaves<'a> {
    Atlas,
    Cards(&'a CardMaps),
}

/// One form to bake.
pub struct Source<'a> {
    pub mesh: &'a EzMesh,
    pub leaves: Leaves<'a>,
    pub transmission: f32,
    pub flags: u32,
}

/// One form's layers: albedo and aux levels (RGBA8 before compression, BC7 after).
pub struct Baked {
    pub info: ImpostorInfo,
    pub albedo: Vec<Vec<u8>>,
    pub aux: Vec<Vec<u8>>,
}

#[derive(Clone, Copy, Default)]
struct Texel {
    albedo: [f32; 3],
    normal: [f32; 3],
    depth: f32,
    /// 1 a leaf, 0 bark
    leaf: f32,
}

/// Bake one form: its views, levels and BC7 blocks.
pub fn bake_form(src: &Source, atlas: &Image, alpha_test: f32) -> Baked {
    let (info, albedo, aux) = bake_form_rgba(src, atlas, alpha_test);
    let albedo = albedo.iter().enumerate().map(|(l, b)| eo_assets::bc::bc7_rgba(b, SIDE >> l, SIDE >> l)).collect();
    let aux = aux.iter().enumerate().map(|(l, b)| eo_assets::bc::bc7_rgba(b, AUX_SIDE >> l, AUX_SIDE >> l)).collect();
    Baked { info, albedo, aux }
}

/// `bake_form` before the block compression: its levels as RGBA8 (rows top first).
pub fn bake_form_rgba(src: &Source, atlas: &Image, alpha_test: f32) -> (ImpostorInfo, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let m = src.mesh;
    // the bounds: the box's centre, the farthest vertex from it
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for p in &m.positions {
        lo = lo.min(Vec3::from(*p));
        hi = hi.max(Vec3::from(*p));
    }
    let c = (lo + hi) * 0.5;
    let r = m.positions.iter().map(|p| (Vec3::from(*p) - c).length()).fold(0.01f32, f32::max) * MARGIN;
    let [top, reach] = form_dims(m);
    let mut alb = vec![[0f32; 4]; (SIDE * SIDE) as usize];
    let mut aux = vec![[0f32; 4]; (AUX_SIDE * AUX_SIDE) as usize];
    let mut aux_w = vec![0f32; (AUX_SIDE * AUX_SIDE) as usize];
    let n = RASTER * RASTER;
    let mut depth = vec![f32::NEG_INFINITY; n];
    let mut tex = vec![Texel::default(); n];
    let mut screen = vec![Vec3::ZERO; m.positions.len()];
    for j in 0..GRID {
        for i in 0..GRID {
            let f = frame_dir(i, j);
            let (right, up) = frame_basis(f);
            depth.fill(f32::NEG_INFINITY);
            for (s, p) in screen.iter_mut().zip(&m.positions) {
                let q = Vec3::from(*p) - c;
                *s = Vec3::new(q.dot(right) / r, q.dot(up) / r, q.dot(f) / r);
            }
            let px = |s: Vec3| Vec2::new((s.x * 0.5 + 0.5) * RASTER as f32, (0.5 - s.y * 0.5) * RASTER as f32);
            for t in m.indices.chunks_exact(3) {
                let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
                let part = ids.map(|k| m.part.get(k).copied().unwrap_or(0));
                if part.contains(&2) {
                    continue; // (a crown core: not on a near form)
                }
                let leaf = part.iter().any(|&p| p != 0);
                let [sa, sb, sc] = ids.map(|k| screen[k]);
                // facing the eye: counter-clockwise in the view's frame (y up), as the props' front faces
                let front = (sb - sa).truncate().perp_dot((sc - sa).truncate()) > 0.0;
                let [a, b, cc] = [px(sa), px(sb), px(sc)];
                let area = (b - a).perp_dot(cc - a);
                if area.abs() < 1e-7 {
                    continue;
                }
                // the leaf pipeline's edge-on rule (an arbor card turning edge-on keeps only its densest leaves)
                let mut cut = alpha_test;
                if leaf && src.flags & FLAG_ARBOR != 0 {
                    let [pa, pb, pc] = ids.map(|k| Vec3::from(m.positions[k]));
                    let face = (pb - pa).cross(pc - pa).normalize_or_zero().dot(f).abs();
                    if face < EDGE_FACE[0] {
                        continue;
                    }
                    let e = 1.0 - smoothstep(EDGE_FACE[0], EDGE_FACE[1], face);
                    cut = alpha_test + (EDGE_TEST - alpha_test) * e;
                }
                let [ua, ub, uc] = ids.map(|k| Vec2::from(m.uvs.get(k).copied().unwrap_or([0.0; 2])));
                // the maps' level: a leaf's its full one (a box-filtered level averages a card's leaves
                // with its gaps under the alpha test, which the props' coverage-keeping levels do not:
                // the raster's own pixels then hit leaf or gap as often as the card holds them, and
                // their average is the coverage); the bark's, a texel about half a raster pixel
                let img = match (&src.leaves, leaf) {
                    (Leaves::Cards(cm), true) => &cm.albedo,
                    _ => atlas,
                };
                let (tw, th) = img.size();
                let uv_area = ((ub - ua).perp_dot(uc - ua)).abs() * (tw * th) as f32;
                let lod = if leaf { 0 } else { (0.5 * (uv_area / area.abs()).max(1e-6).log2() - 1.0).max(0.0) as usize };
                let lo_px = a.min(b).min(cc).floor().max(Vec2::ZERO);
                let hi_px = a.max(b).max(cc).ceil().min(Vec2::splat(RASTER as f32));
                for y in lo_px.y as usize..hi_px.y as usize {
                    for x in lo_px.x as usize..hi_px.x as usize {
                        let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                        let w1 = (q - a).perp_dot(cc - a) / area;
                        let w2 = (b - a).perp_dot(q - a) / area;
                        let w0 = 1.0 - w1 - w2;
                        if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                            continue;
                        }
                        let k = y * RASTER + x;
                        let z = w0 * sa.z + w1 * sb.z + w2 * sc.z;
                        if z <= depth[k] {
                            continue;
                        }
                        let uv = ua * w0 + ub * w1 + uc * w2;
                        let texel = img.at(uv, lod);
                        if leaf && (texel[3] as f32) < cut * 255.0 {
                            continue;
                        }
                        depth[k] = z;
                        let blend = |v: &[[f32; 3]], d: [f32; 3]| {
                            let [x0, x1, x2] = ids.map(|i| Vec3::from(v.get(i).copied().unwrap_or(d)));
                            x0 * w0 + x1 * w1 + x2 * w2
                        };
                        let tint = blend(&m.colors, [1.0; 3]);
                        let mut col = Vec3::new(srgb_to_linear(texel[0] as f32 / 255.0), srgb_to_linear(texel[1] as f32 / 255.0), srgb_to_linear(texel[2] as f32 / 255.0)) * tint;
                        let mut nrm = blend(&m.normals, [0.0, 1.0, 0.0]).normalize_or(Vec3::Y);
                        if leaf {
                            if nrm.dot(f) < 0.0 {
                                nrm = -nrm;
                            }
                            if let Leaves::Cards(cm) = &src.leaves {
                                if !front {
                                    // the other face (props_leaf_pbr.wgsl: the baked face's ratio, either way round)
                                    let under = cm.orm.at(uv, 0)[0] as f32 / 255.0;
                                    let rt = Vec3::from(cm.lower_ratio).max(Vec3::splat(1e-3));
                                    col *= rt + (rt.recip() - rt) * under;
                                }
                            }
                        }
                        tex[k] = Texel { albedo: col.to_array(), normal: [nrm.dot(right), nrm.dot(up), nrm.dot(f)], depth: z, leaf: leaf as u8 as f32 };
                    }
                }
            }
            // the view into its place in the layers: albedo 2 x 2 raster pixels a texel, aux 4 x 4
            let (fx, fy) = ((i * FRAME) as usize, (j * FRAME) as usize);
            for oy in 0..FRAME as usize {
                for ox in 0..FRAME as usize {
                    let mut s = [0f32; 4];
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let k = (2 * oy + dy) * RASTER + 2 * ox + dx;
                        if depth[k] > f32::NEG_INFINITY {
                            for ch in 0..3 {
                                s[ch] += tex[k].albedo[ch] * 0.25;
                            }
                            s[3] += 0.25;
                        }
                    }
                    alb[(fy + oy) * SIDE as usize + fx + ox] = s;
                }
            }
            let (gx, gy) = ((i * AUX_FRAME) as usize, (j * AUX_FRAME) as usize);
            for oy in 0..AUX_FRAME as usize {
                for ox in 0..AUX_FRAME as usize {
                    let (mut nn, mut d, mut leaf, mut w) = (Vec3::ZERO, 0.0, 0.0, 0.0);
                    for dy in 0..AUX_STEP {
                        for dx in 0..AUX_STEP {
                            let k = (AUX_STEP * oy + dy) * RASTER + AUX_STEP * ox + dx;
                            if depth[k] > f32::NEG_INFINITY {
                                nn += Vec3::from(tex[k].normal);
                                d += tex[k].depth;
                                leaf += tex[k].leaf;
                                w += 1.0;
                            }
                        }
                    }
                    let at = (gy + oy) * AUX_SIDE as usize + gx + ox;
                    if w > 0.0 {
                        // the leaves' (or bark's) mean normal and its coherence (its length)
                        let kappa = nn.length() / w;
                        let nn = nn.normalize_or(Vec3::Z);
                        aux[at] = [nn.x, nn.y, d / w, code(leaf / w >= 0.5, kappa)];
                        aux_w[at] = w;
                    }
                }
            }
            dilate(&mut aux, &mut aux_w, gx, gy);
        }
    }
    // the levels: box filters (each view's texels stay its own: a view's side halves with them);
    // the albedo's coverage kept at each level (`keep_coverage`)
    let mut alb_levels = mips(alb, SIDE as usize, LEVELS as usize);
    keep_coverage(&mut alb_levels);
    let aux_levels = aux_mips(aux, AUX_SIDE as usize, AUX_LEVELS as usize);
    let albedo = alb_levels.iter().map(|px| px.iter().flat_map(|p| [linear_to_srgb8(p[0]), linear_to_srgb8(p[1]), linear_to_srgb8(p[2]), (p[3].clamp(0.0, 1.0) * 255.0).round() as u8]).collect()).collect();
    let u = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    let aux = aux_levels.iter().map(|px| px.iter().flat_map(|p| [u(p[0]), u(p[1]), u(p[2]), (p[3].clamp(0.0, 1.0) * 255.0).round() as u8]).collect()).collect();
    let info = ImpostorInfo { center: c.to_array(), radius: r, fade: [0.0; 4], top, reach, transmission: src.transmission, flags: src.flags };
    (info, albedo, aux)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fill a view's uncovered aux texels from their covered neighbours (normal, depth; code 0),
/// `DILATE` rings out; the rest face the eye on the view's centre plane.
fn dilate(aux: &mut [[f32; 4]], w: &mut [f32], gx: usize, gy: usize) {
    let s = AUX_FRAME as usize;
    let at = |x: usize, y: usize| (gy + y) * AUX_SIDE as usize + gx + x;
    for _ in 0..DILATE {
        let mut fill = vec![];
        for y in 0..s {
            for x in 0..s {
                if w[at(x, y)] > 0.0 {
                    continue;
                }
                let (mut acc, mut n) = ([0f32; 3], 0.0);
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= s as i32 || ny >= s as i32 || w[at(nx as usize, ny as usize)] <= 0.0 {
                        continue;
                    }
                    let v = aux[at(nx as usize, ny as usize)];
                    for k in 0..3 {
                        acc[k] += v[k];
                    }
                    n += 1.0;
                }
                if n > 0.0 {
                    fill.push((at(x, y), [acc[0] / n, acc[1] / n, acc[2] / n, 0.0]));
                }
            }
        }
        if fill.is_empty() {
            break;
        }
        for (k, v) in fill {
            aux[k] = v;
            w[k] = -1.0; // filled (not covered): read as a neighbour from the next ring on
        }
        for v in w.iter_mut() {
            if *v < 0.0 {
                *v = 1e-3;
            }
        }
    }
    for y in 0..s {
        for x in 0..s {
            if w[at(x, y)] == 0.0 {
                aux[at(x, y)] = [0.0, 0.0, 0.0, 0.0];
            }
        }
    }
}

/// The alpha test's threshold the coverage is kept at (tree_impostors.wgsl `TI_COVER_TEST`).
pub const COVER_TEST: f32 = 0.5;

/// The share of a crown's footprint (a view's texels with any coverage) the coarsest level fills.
const FAR_FILL: f32 = 0.85;

/// Coverage-keeping levels (the alpha-tested foliage's rule): in each view of each level past the
/// first, the alpha (and the premultiplied colour with it) scaled so that the share of its texels
/// at or over `COVER_TEST` is at least the first level's (box filtering thins it: a crown far away
/// would dissolve into its gaps), rising level by level toward `FAR_FILL` of the level's footprint
/// at the coarsest: as the props' cards fill a crown once a card is a pixel or two (their
/// coverage-keeping maps pass a card's texel whole) and a real crown reads at a distance. The first
/// level, the one the hand-over at 200 m reads, is the bake's own.
fn keep_coverage(levels: &mut [Vec<[f32; 4]>]) {
    let g = GRID as usize;
    let side0 = SIDE as usize;
    let f0 = side0 / g;
    for j in 0..g {
        for i in 0..g {
            let mut c0 = 0usize;
            for y in 0..f0 {
                for x in 0..f0 {
                    c0 += (levels[0][(j * f0 + y) * side0 + i * f0 + x][3] >= COVER_TEST) as usize;
                }
            }
            let target = c0 as f32 / (f0 * f0) as f32;
            for l in 1..levels.len() {
                let side = side0 >> l;
                let f = side / g;
                let at = |x: usize, y: usize| (j * f + y) * side + i * f + x;
                let share = |k: f32, lv: &Vec<[f32; 4]>| {
                    let mut n = 0usize;
                    for y in 0..f {
                        for x in 0..f {
                            n += (lv[at(x, y)][3] * k >= COVER_TEST) as usize;
                        }
                    }
                    n as f32 / (f * f) as f32
                };
                let mut any = 0usize;
                for y in 0..f {
                    for x in 0..f {
                        any += (levels[l][at(x, y)][3] > 0.02) as usize;
                    }
                }
                let reach = (l as f32 / (levels.len() - 1).max(1) as f32).min(1.0);
                let target = target + (FAR_FILL * any as f32 / (f * f) as f32 - target).max(0.0) * reach;
                let (mut lo, mut hi) = (1.0f32, 64.0f32);
                if share(1.0, &levels[l]) >= target {
                    continue;
                }
                for _ in 0..16 {
                    let mid = 0.5 * (lo + hi);
                    if share(mid, &levels[l]) < target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                for y in 0..f {
                    for x in 0..f {
                        let p = &mut levels[l][at(x, y)];
                        let k = if p[3] > 0.0 { (p[3] * hi).min(1.0) / p[3] } else { 1.0 };
                        for c in p.iter_mut() {
                            *c *= k;
                        }
                    }
                }
            }
        }
    }
}

/// The aux alpha: a leaf texel 0.5 + 0.5 kappa, a bark texel `BARK_CODE` kappa, kappa the length of
/// the mean of its unit normals (1 all alike, 0 every way: tree_impostors.wgsl lights a texel's
/// share 1 - kappa as leaves facing every way, as the props' leaves light on average).
pub fn code(leaf: bool, kappa: f32) -> f32 {
    let k = kappa.clamp(0.0, 1.0);
    if leaf { 0.5 + 0.5 * k } else { BARK_CODE * k }
}

/// `code` read back: (leaf, kappa).
pub fn decode(c: f32) -> (bool, f32) {
    if c >= 0.5 * (0.5 + BARK_CODE) { (true, ((c - 0.5) * 2.0).clamp(0.0, 1.0)) } else { (false, (c / BARK_CODE).clamp(0.0, 1.0)) }
}

/// The aux levels: the normal of each texel the mean of its four children's (each its coherence
/// long), its coherence that mean's length, the depth their mean, leaf by the majority.
fn aux_mips(base: Vec<[f32; 4]>, side: usize, levels: usize) -> Vec<Vec<[f32; 4]>> {
    let mut out = vec![base];
    for l in 1..levels {
        let (s, src) = (side >> (l - 1), out.last().unwrap());
        let h = s / 2;
        let mut dst = Vec::with_capacity(h * h);
        for y in 0..h {
            for x in 0..h {
                let (mut m, mut d, mut leaves) = (Vec3::ZERO, 0.0, 0);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = src[(2 * y + dy) * s + 2 * x + dx];
                    let (leaf, k) = decode(p[3]);
                    let n = Vec3::new(p[0], p[1], (1.0 - p[0] * p[0] - p[1] * p[1]).max(0.0).sqrt());
                    m += n * k * 0.25;
                    d += p[2] * 0.25;
                    leaves += leaf as u32;
                }
                let n = m.normalize_or(Vec3::Z);
                dst.push([n.x, n.y, d, code(leaves >= 2, m.length())]);
            }
        }
        out.push(dst);
    }
    out
}

/// `levels` box-filtered levels of a square of side `side`.
fn mips(base: Vec<[f32; 4]>, side: usize, levels: usize) -> Vec<Vec<[f32; 4]>> {
    let mut out = vec![base];
    for l in 1..levels {
        let (s, src) = (side >> (l - 1), out.last().unwrap());
        let h = s / 2;
        let mut dst = Vec::with_capacity(h * h);
        for y in 0..h {
            for x in 0..h {
                let mut v = [0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = src[(2 * y + dy) * s + 2 * x + dx];
                    for k in 0..4 {
                        v[k] += p[k] * 0.25;
                    }
                }
                dst.push(v);
            }
        }
        out.push(dst);
    }
    out
}

/// What the set is baked from (the near tier's forms) and how.
pub struct Inputs<'a> {
    pub repo: &'a Path,
    pub js: &'a eo_props::JsProps,
    pub ez: &'a eo_props::eztree::EzLibrary,
    pub arbor: Option<&'a eo_props::arbor::ArborLibrary>,
    /// The props' alpha test (`PropLibrary::alpha_test`).
    pub alpha_test: f32,
}

/// The set: one entry a form in `Layout` order.
pub struct ImpostorSet {
    pub layout: Layout,
    pub forms: Vec<Baked>,
    pub from_cache: bool,
    pub millis: f64,
}

impl ImpostorSet {
    /// Bytes on the GPU (both layers' levels).
    pub fn bytes(&self) -> u64 {
        self.forms.iter().map(|f| f.albedo.iter().chain(&f.aux).map(|l| l.len() as u64).sum::<u64>()).sum()
    }
}

/// A form's top and reach from its trunk's axis (m at scale 1: `ImpostorInfo::top`, `reach`,
/// what `hlod_trees::FarTree::impostor` sizes a tree by).
pub fn form_dims(m: &EzMesh) -> [f32; 2] {
    let top = m.positions.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let reach = m.positions.iter().map(|p| p[0].hypot(p[2])).fold(0.01f32, f32::max);
    [top, reach]
}

/// The set's layout and each entry's `form_dims`, from the forms it is baked from (no bake).
pub fn layout_dims(ez: &eo_props::eztree::EzLibrary, arbor: Option<&eo_props::arbor::ArborLibrary>) -> Result<(Layout, Vec<[f32; 2]>)> {
    let streets = street_forms(ez);
    let layout = Layout { street: streets.len() as u32, arbor: arbor.map_or(0, |a| a.forms.len() as u32) };
    let mut dims: Vec<[f32; 2]> = streets.iter().map(|s| form_dims(&s.mesh)).collect();
    if let Some(a) = arbor {
        dims.extend(arbor_forms(a)?.iter().map(|m| form_dims(m)));
    }
    Ok((layout, dims))
}

/// The street species' forms in order (the near tier's street tree models): each one's far form,
/// the props' level past their mid one (its fewer, larger cards keep the crown's cover at a
/// distance: a crown a few dozen pixels across reads whole, as a far tree does), its species' own
/// with `--species-lod`, else the export's silhouette (props_lib2.rs, the street trees' mesh 2).
fn street_forms(ez: &eo_props::eztree::EzLibrary) -> Vec<Arc<eo_props::eztree::StreetTreeMesh>> {
    let mode = eo_props::eztree::StreetTreeMode::default();
    let n = eo_props::eztree::street_tree_species().map(|s| s.len()).unwrap_or(0).min(crate::props_lib2::MAX_TREE_SPECIES as usize);
    let species_lod = eo_props::eztree::species_lod_enabled();
    (0..n)
        .map_while(|si| {
            let sil = if species_lod { si } else { eo_props::eztree::street_tree_silhouette_for(si, mode).unwrap_or(0) };
            ez.street_tree(sil, true, true, mode).ok().cloned()
        })
        .collect()
}

/// Each arbor slot's own far level (the library keeps one a group of `FAR_SHARE`: the others are
/// grown again here, a few milliseconds each), so a far tree keeps its variant.
fn arbor_forms(a: &eo_props::arbor::ArborLibrary) -> Result<Vec<Arc<EzMesh>>> {
    let far = eo_props::arbor::Level::Far as usize;
    let jobs: Vec<usize> = (0..a.forms.len()).collect();
    let built: Vec<Result<Arc<EzMesh>>> = std::thread::scope(|s| {
        let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).clamp(1, 8);
        let chunk = jobs.len().div_ceil(threads).max(1);
        let hs: Vec<_> = jobs
            .chunks(chunk)
            .map(|c| {
                s.spawn(move || {
                    c.iter()
                        .map(|&k| {
                            let f = &a.forms[k][far];
                            let (t, v) = (a.forms[k][0].taxon, a.forms[k][0].variant);
                            if f.variant == v {
                                Ok(Arc::new(f.mesh.clone()))
                            } else {
                                let mut levels = eo_props::arbor::build_forms(t, v)?;
                                Ok(Arc::new(levels.swap_remove(far).mesh))
                            }
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    built.into_iter().collect()
}

fn hash_mesh(h: &mut impl sha2::Digest, m: &EzMesh) {
    h.update(bytemuck::cast_slice(&m.positions));
    h.update(bytemuck::cast_slice(&m.normals));
    h.update(bytemuck::cast_slice(&m.uvs));
    h.update(bytemuck::cast_slice(&m.colors));
    h.update(&m.part);
    h.update(bytemuck::cast_slice(&m.indices));
}

/// One arbor card atlas, its digest checked against the cards' provenance.
fn card_atlas(repo: &Path, cards: &eo_props::arbor::Cards, kind: &str) -> Result<(usize, usize, Vec<u8>)> {
    use sha2::Digest;
    let f = cards.files.get(kind).ok_or_else(|| anyhow!("no {kind} file in the cards' provenance"))?;
    let path = repo.join("public/assets/vegetation/arbor").join(&f.file);
    let bytes = std::fs::read(&path).with_context(|| path.display().to_string())?;
    let got: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if got != f.sha256 {
        bail!("{}: sha256 {got} is not its provenance's {}", path.display(), f.sha256);
    }
    crate::props_lib::decode_png(&bytes)
}

fn crop(rgba: &[u8], w: usize, x0: u32, y0: u32, tile: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((tile * tile * 4) as usize);
    for y in 0..tile as usize {
        let row = (y0 as usize + y) * w + x0 as usize;
        out.extend_from_slice(&rgba[row * 4..(row + tile as usize) * 4]);
    }
    out
}

/// The set from the cache, else baked (on every core) and cached.
pub fn load_or_bake(inp: &Inputs, cache_dir: Option<&Path>) -> Result<ImpostorSet> {
    use sha2::Digest;
    let t0 = std::time::Instant::now();
    let streets = street_forms(inp.ez);
    let arbors = inp.arbor.map(arbor_forms).transpose()?.unwrap_or_default();
    let layout = Layout { street: streets.len() as u32, arbor: inp.arbor.map_or(0, |a| a.forms.len() as u32) };
    let cards = inp.arbor.map(|_| eo_props::arbor::Cards::get()).transpose()?;
    // the key: this file, the bake's constants, the forms, the maps' provenance
    let mut h = sha2::Sha256::new();
    h.update(BAKE_VERSION.as_bytes());
    h.update(include_bytes!("impostor_bake.rs"));
    h.update(format!("{GRID} {FRAME} {AUX_FRAME} {LEVELS} {AUX_LEVELS} {RASTER} {MARGIN} {} {:?}", inp.alpha_test, layout).as_bytes());
    h.update(crate::props_lib::VEGETATION_PROVENANCE.as_bytes());
    h.update(inp.js.consts["vegetationAtlas"].to_string().as_bytes());
    for m in streets.iter().map(|s| &s.mesh) {
        hash_mesh(&mut h, m);
    }
    if let Some(a) = inp.arbor {
        h.update(eo_props::arbor::cards_provenance().as_bytes());
        let _ = a;
        for m in &arbors {
            hash_mesh(&mut h, m);
        }
    }
    let key: String = h.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect();
    let path = cache_dir.map(|d| d.join("props").join(format!("impostors-{key}.bin")));
    if let Some(p) = &path
        && let Ok(forms) = read_cache(p, layout.count())
    {
        return Ok(ImpostorSet { layout, forms, from_cache: true, millis: t0.elapsed().as_secs_f64() * 1e3 });
    }
    // the maps
    let atlas_png = inp.repo.join("public").join(inp.js.consts["vegetationAtlas"]["url"].as_str().context("vegetation atlas URL")?);
    let (w, hh, rgba) = crate::props_lib::decode_png(&std::fs::read(&atlas_png).with_context(|| atlas_png.display().to_string())?)?;
    let atlas = Image::new(w, hh, &rgba);
    let mut card_maps = vec![];
    if let Some(cards) = cards {
        let (alb, orm) = (card_atlas(inp.repo, cards, "albedo")?, card_atlas(inp.repo, cards, "orm")?);
        for t in eo_props::arbor::TAXA {
            let (ax, ay) = cards.tile_origin(t, cards.tile);
            let (nx, ny) = cards.tile_origin(t, cards.aux_tile);
            let o = cards.of(t);
            let (at, xt) = (cards.tile as usize, cards.aux_tile as usize);
            card_maps.push(CardMaps {
                albedo: Image::new(at, at, &crop(&alb.2, alb.0, ax, ay, cards.tile)),
                orm: Image::new(xt, xt, &crop(&orm.2, orm.0, nx, ny, cards.aux_tile)),
                lower_ratio: std::array::from_fn(|k| (o.lower[k] / o.upper[k].max(1e-4)) as f32),
            });
        }
    }
    // the sources in layout order: the ez leaves pass light as the props' thin leaves (1), an
    // arbor species' as its cards' transmission says
    let mut sources: Vec<Source> = vec![];
    for s in &streets {
        sources.push(Source { mesh: &s.mesh, leaves: Leaves::Atlas, transmission: 1.0, flags: 0 });
    }
    if let (Some(a), Some(cards)) = (inp.arbor, cards) {
        for (f, m) in a.forms.iter().zip(&arbors) {
            let t = f[0].taxon;
            sources.push(Source { mesh: m, leaves: Leaves::Cards(&card_maps[t as usize]), transmission: cards.of(t).transmission as f32, flags: FLAG_ARBOR });
        }
    }
    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).clamp(1, 8);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut forms: Vec<Option<Baked>> = (0..sources.len()).map(|_| None).collect();
    let done: Vec<(usize, Baked)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut out = vec![];
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= sources.len() {
                            break;
                        }
                        out.push((k, bake_form(&sources[k], &atlas, inp.alpha_test)));
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    for (k, b) in done {
        forms[k] = Some(b);
    }
    let forms: Vec<Baked> = forms.into_iter().map(|f| f.unwrap()).collect();
    if let Some(p) = &path
        && let Err(e) = write_cache(p, &forms)
    {
        eprintln!("tree impostors: cache not written ({e:#})");
    }
    Ok(ImpostorSet { layout, forms, from_cache: false, millis: t0.elapsed().as_secs_f64() * 1e3 })
}

const MAGIC: &[u8; 8] = b"EOIMPv1\0";

fn level_sizes() -> (Vec<usize>, Vec<usize>) {
    ((0..LEVELS).map(|l| eo_assets::bc::bc7_bytes(SIDE >> l, SIDE >> l)).collect(), (0..AUX_LEVELS).map(|l| eo_assets::bc::bc7_bytes(AUX_SIDE >> l, AUX_SIDE >> l)).collect())
}

fn write_cache(path: &PathBuf, forms: &[Baked]) -> Result<()> {
    use sha2::Digest;
    let mut body = vec![];
    body.extend_from_slice(&(forms.len() as u32).to_le_bytes());
    for f in forms {
        body.extend_from_slice(bytemuck::bytes_of(&f.info));
        for l in f.albedo.iter().chain(&f.aux) {
            body.extend_from_slice(l);
        }
    }
    let digest = sha2::Sha256::digest(&body);
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&digest);
    out.extend_from_slice(&body);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn read_cache(path: &PathBuf, count: u32) -> Result<Vec<Baked>> {
    use sha2::Digest;
    let bytes = std::fs::read(path)?;
    if bytes.len() < 44 || &bytes[..8] != MAGIC {
        bail!("not an impostor cache");
    }
    let body = &bytes[40..];
    if sha2::Sha256::digest(body).as_slice() != &bytes[8..40] {
        bail!("digest");
    }
    let n = u32::from_le_bytes(body[..4].try_into()?);
    if n != count {
        bail!("{n} forms, {count} wanted");
    }
    let (al, xl) = level_sizes();
    let info_size = std::mem::size_of::<ImpostorInfo>();
    let mut at = 4;
    let mut forms = vec![];
    for _ in 0..n {
        let take = |at: &mut usize, k: usize| -> Result<Vec<u8>> {
            let v = body.get(*at..*at + k).ok_or_else(|| anyhow!("short"))?.to_vec();
            *at += k;
            Ok(v)
        };
        let info: ImpostorInfo = bytemuck::pod_read_unaligned(&take(&mut at, info_size)?);
        let albedo = al.iter().map(|&k| take(&mut at, k)).collect::<Result<Vec<_>>>()?;
        let aux = xl.iter().map(|&k| take(&mut at, k)).collect::<Result<Vec<_>>>()?;
        forms.push(Baked { info, albedo, aux });
    }
    Ok(forms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_round_trips_its_views() {
        for j in 0..GRID {
            for i in 0..GRID {
                let g = oct_grid(frame_dir(i, j));
                assert!((g - Vec2::new(i as f32, j as f32)).length() < 1e-4, "({i}, {j}) -> {g}");
                let f = frame_dir(i, j);
                let (r, u) = frame_basis(f);
                assert!(r.dot(f).abs() < 1e-5 && u.dot(f).abs() < 1e-5 && r.dot(u).abs() < 1e-5);
                assert!(u.y >= -1e-5, "a view's up never points down");
            }
        }
        // straight down from above is the square's centre, the horizon its border
        assert!((oct_grid(Vec3::Y) - Vec2::splat((GRID - 1) as f32 * 0.5)).length() < 1e-5);
        let g = oct_grid(Vec3::new(1.0, -0.2, 0.0));
        assert!((g - Vec2::splat((GRID - 1) as f32)).length() < 1e-4, "below the horizon reads on it: {g}");
    }

    /// `EO_IMPOSTOR_DUMP=<dir> cargo test -p eo-render --lib impostor_bake::tests::dump_views -- --ignored`:
    /// the first street form's and (with the arbor cook) the first arbor form's layers as PNGs.
    #[test]
    #[ignore]
    fn dump_views() {
        let dir = std::path::PathBuf::from(std::env::var("EO_IMPOSTOR_DUMP").expect("EO_IMPOSTOR_DUMP"));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = std::env::var("EO_NATIVE_CACHE").ok().map(std::path::PathBuf::from);
        let ez = eo_props::eztree::cook_all(cache.as_deref()).unwrap();
        let data = eo_data::DataPaths::discover().unwrap();
        let js = eo_props::JsProps::load().unwrap();
        let atlas_png = data.repo_root.join("public").join(js.consts["vegetationAtlas"]["url"].as_str().unwrap());
        let (w, h, rgba) = crate::props_lib::decode_png(&std::fs::read(atlas_png).unwrap()).unwrap();
        let atlas = Image::new(w, h, &rgba);
        let write = |name: &str, side: u32, bytes: &[u8]| {
            let f = std::fs::File::create(dir.join(name)).unwrap();
            let mut e = png::Encoder::new(std::io::BufWriter::new(f), side, side);
            e.set_color(png::ColorType::Rgba);
            e.set_depth(png::BitDepth::Eight);
            e.write_header().unwrap().write_image_data(bytes).unwrap();
        };
        let m = street_forms(&ez).into_iter().next().unwrap();
        let (info, al, ax) = bake_form_rgba(&Source { mesh: &m.mesh, leaves: Leaves::Atlas, transmission: 1.0, flags: 0 }, &atlas, 0.42);
        eprintln!("street 0: {info:?}");
        for (l, lv) in al.iter().enumerate() {
            let n = lv.len() / 4;
            let over = lv.chunks_exact(4).filter(|p| p[3] >= 128).count();
            let any = lv.chunks_exact(4).filter(|p| p[3] > 0).count();
            eprintln!("  level {l}: {:.4} of texels at or over the test, {:.4} with any coverage", over as f64 / n as f64, any as f64 / n as f64);
        }
        write("street0-albedo.png", SIDE, &al[0]);
        write("street0-aux.png", AUX_SIDE, &ax[0]);
        let arbor = eo_props::arbor::cook_all(cache.as_deref()).unwrap();
        let cards = eo_props::arbor::Cards::get().unwrap();
        let (a, o) = (card_atlas(&data.repo_root, cards, "albedo").unwrap(), card_atlas(&data.repo_root, cards, "orm").unwrap());
        for slot in [0usize, 16, 64] {
            let f = &arbor.forms[slot][eo_props::arbor::Level::Far as usize];
            let t = f.taxon;
            let (ax0, ay0) = cards.tile_origin(t, cards.tile);
            let (nx, ny) = cards.tile_origin(t, cards.aux_tile);
            let ot = cards.of(t);
            let cm = CardMaps {
                albedo: Image::new(cards.tile as usize, cards.tile as usize, &crop(&a.2, a.0, ax0, ay0, cards.tile)),
                orm: Image::new(cards.aux_tile as usize, cards.aux_tile as usize, &crop(&o.2, o.0, nx, ny, cards.aux_tile)),
                lower_ratio: std::array::from_fn(|k| (ot.lower[k] / ot.upper[k].max(1e-4)) as f32),
            };
            let (info, al, ax) = bake_form_rgba(&Source { mesh: &f.mesh, leaves: Leaves::Cards(&cm), transmission: ot.transmission as f32, flags: FLAG_ARBOR }, &atlas, 0.42);
            eprintln!("arbor {slot}: {info:?}");
            write(&format!("arbor{slot}-albedo.png"), SIDE, &al[0]);
            write(&format!("arbor{slot}-aux.png"), AUX_SIDE, &ax[0]);
        }
    }

    /// The aux alpha holds leaf or bark and the normals' coherence; a coarser texel's coherence
    /// falls where its children face apart.
    #[test]
    fn the_coherence_code_round_trips_and_falls_where_normals_part() {
        for (leaf, k) in [(true, 0.0), (true, 0.37), (true, 1.0), (false, 0.0), (false, 0.6), (false, 1.0)] {
            let (l, kk) = decode(code(leaf, k));
            assert!(l == leaf && (kk - k).abs() < 1e-5, "{leaf} {k}: {l} {kk}");
        }
        let n = |x: f32| [x, 0.0, 0.5, code(true, 1.0)];
        let alike = aux_mips(vec![n(0.3); 4], 2, 2);
        assert!((decode(alike[1][0][3]).1 - 1.0).abs() < 1e-4, "alike normals stay coherent");
        let apart = aux_mips(vec![n(0.9), n(-0.9), n(0.9), n(-0.9)], 2, 2);
        let (leaf, k) = decode(apart[1][0][3]);
        assert!(leaf && k < 0.5 && k > 0.3, "normals 64 degrees either way: coherence {k}");
    }

    #[test]
    fn a_form_bakes_its_outline_and_aux_layers() {
        let ez = eo_props::eztree::cook_all(None).unwrap();
        let data = eo_data::DataPaths::discover().unwrap();
        let js = eo_props::JsProps::load().unwrap();
        let atlas_png = data.repo_root.join("public").join(js.consts["vegetationAtlas"]["url"].as_str().unwrap());
        let (w, h, rgba) = crate::props_lib::decode_png(&std::fs::read(atlas_png).unwrap()).unwrap();
        let atlas = Image::new(w, h, &rgba);
        let m = street_forms(&ez).into_iter().next().expect("a street form");
        let b = bake_form(&Source { mesh: &m.mesh, leaves: Leaves::Atlas, transmission: 1.0, flags: 0 }, &atlas, 0.42);
        let (al, xl) = level_sizes();
        assert_eq!(b.albedo.iter().map(|l| l.len()).collect::<Vec<_>>(), al);
        assert_eq!(b.aux.iter().map(|l| l.len()).collect::<Vec<_>>(), xl);
        assert!(b.info.radius > 1.0 && b.info.top > 2.0 && b.info.reach > 0.5, "{:?}", b.info);
        // the same inputs, the same bytes
        let again = bake_form(&Source { mesh: &m.mesh, leaves: Leaves::Atlas, transmission: 1.0, flags: 0 }, &atlas, 0.42);
        assert!(b.albedo == again.albedo && b.aux == again.aux);
    }
}
