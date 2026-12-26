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

use crate::photoreal_trees::{Photoreal, SURVEYED};
use crate::tree_impostors::park_pictures;
use anyhow::{Context, Result, anyhow, bail};
use eo_props::crown_light::{self, Table};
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

/// Street forms in near-tier order, optional coastal forms and arbor slots, then optional survey-only layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub street: u32,
    /// (`--park-tree-pictures`) the hill and park trees' models (tree_impostors/park_pictures.rs).
    pub coastal: u32,
    pub arbor: u32,
    pub photoreal: bool,
    /// Dense, surveyed model slots after the two stored layers, clipped to the device.
    pub geometry: u32,
}

impl Layout {
    pub fn street(&self, species: u32) -> Option<u32> {
        (species < self.street).then_some(species)
    }
    pub fn arbor(&self, slot: u32) -> Option<u32> {
        (slot < self.arbor).then(|| self.street + self.coastal + slot)
    }
    /// A far park tree's form (`PARK_STREET_FORMS`), by its park model.
    pub fn park(&self, model: u32) -> Option<u32> {
        let id = PARK_STREET_FORMS.get(model as usize)?;
        let k = eo_props::eztree::street_tree_species().ok()?.iter().position(|s| s == id)?;
        self.street(k as u32)
    }
    pub fn count(&self) -> u32 {
        self.street + self.coastal + self.arbor + self.geometry + if self.photoreal { SURVEYED.len() as u32 } else { 0 }
    }
}

/// Resolve a zero-based sf-tree-species-v1 survey row using its scientific name.
/// Street silhouettes and park model numbers are never evidence of species identity.
pub fn photoreal_layer(layout: &Layout, row: usize) -> Option<u32> {
    if !layout.photoreal {
        return None;
    }
    if layout.geometry > 0
        && let Some(slot) = eo_props::survey_models::index(row)
        && slot < layout.geometry as usize
    {
        return Some(layout.count() - layout.geometry + slot as u32);
    }
    let entry = eo_props::arbor::species::SpeciesTable::get().ok()?.rows.get(row)?;
    if entry.rank != "species" {
        return None;
    }
    let i = SURVEYED.iter().position(|&(key, _)| key == entry.key.as_str())?;
    Some(layout.street + layout.coastal + layout.arbor + i as u32)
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
    /// Low byte: arbor light (1), zoom handoff (2), extra pages (4).
    /// Bit 3 selects the unsigned vertical leaf normal moment in aux alpha.
    /// The high bits hold the first extra page for this form.
    pub flags: u32,
}

pub const FLAG_ARBOR: u32 = 1;
const FLAG_BOX_ZOOM: u32 = 2;
pub(crate) const FLAG_DETAIL: u32 = 4;
pub(crate) const FLAG_LEAF_MOMENT: u32 = 8;
pub(crate) const PAGE_SHIFT: u32 = 8;
/// A grid of extra pages, each holding a subset of the full set of directions
/// at four times the resolution. No page takes an existing species' slot.
pub(crate) const DETAIL_SCALE: u32 = 4;
const PAGES_PER_FORM: u32 = DETAIL_SCALE * DETAIL_SCALE;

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

/// The leaves' maps: the vegetation atlas (atlas UVs), an arbor species' cards (tile UVs), or a
/// form's own leaf and bark maps (`--photoreal-impostors`: the leaf's UVs in its map, the bark's
/// repeating; a twig, part `PART_TWIG`, is its vertex colour alone).
pub enum Leaves<'a> {
    Atlas,
    Cards(&'a CardMaps),
    Own { leaf: &'a Image, bark: &'a Image },
}

/// A twig's part in an `Own` form (neither leaf nor bark texel).
pub const PART_TWIG: u8 = 3;

const WHITE: [u8; 4] = [255; 4];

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
    /// (`--leaf-light`) How much sky and ground each part of the crown sees; None: lit as before.
    pub light: Option<Box<Table>>,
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
    encode(info, &albedo, &aux)
}

fn encode(info: ImpostorInfo, albedo: &[Vec<u8>], aux: &[Vec<u8>]) -> Baked {
    let albedo = albedo.iter().enumerate().map(|(l, b)| eo_assets::bc::bc7_rgba(b, SIDE >> l, SIDE >> l)).collect();
    let aux = aux.iter().enumerate().map(|(l, b)| eo_assets::bc::bc7_rgba(b, AUX_SIDE >> l, AUX_SIDE >> l)).collect();
    Baked { info, albedo, aux, light: None }
}

/// `bake_form` before the block compression: its levels as RGBA8 (rows top first).
pub fn bake_form_rgba(src: &Source, atlas: &Image, alpha_test: f32) -> (ImpostorInfo, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    bake_page(src, atlas, alpha_test, 1, 0, None)
}

// A page covers a square subset of the same angular grid. Rasterize at
// twice the output resolution on each axis even for the largest views.
fn bake_page(src: &Source, atlas: &Image, alpha_test: f32, scale: u32, page: u32, mut moments: Option<&mut [Vec2]>) -> (ImpostorInfo, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let grid = GRID / scale;
    let frame = FRAME * scale;
    let aux_frame = AUX_FRAME * scale;
    let raster = RASTER * scale as usize;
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
    let n = raster * raster;
    let mut depth = vec![f32::NEG_INFINITY; n];
    let mut tex = vec![Texel::default(); n];
    let mut screen = vec![Vec3::ZERO; m.positions.len()];
    for j in 0..grid {
        for i in 0..grid {
            let f = frame_dir(i + page % scale * grid, j + page / scale * grid);
            let (right, up) = frame_basis(f);
            depth.fill(f32::NEG_INFINITY);
            for (s, p) in screen.iter_mut().zip(&m.positions) {
                let q = Vec3::from(*p) - c;
                *s = Vec3::new(q.dot(right) / r, q.dot(up) / r, q.dot(f) / r);
            }
            let px = |s: Vec3| Vec2::new((s.x * 0.5 + 0.5) * raster as f32, (0.5 - s.y * 0.5) * raster as f32);
            for t in m.indices.chunks_exact(3) {
                let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
                let part = ids.map(|k| m.part.get(k).copied().unwrap_or(0));
                if part.contains(&2) {
                    continue; // (a crown core: not on a near form)
                }
                let twig = part.contains(&PART_TWIG);
                let leaf = !twig && part.iter().any(|&p| p != 0);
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
                    (Leaves::Own { leaf, .. }, true) => *leaf,
                    (Leaves::Own { bark, .. }, false) => *bark,
                    _ => atlas,
                };
                let wrap = matches!(src.leaves, Leaves::Own { .. }) && !leaf;
                let (tw, th) = img.size();
                let uv_area = ((ub - ua).perp_dot(uc - ua)).abs() * (tw * th) as f32;
                let lod = if leaf { 0 } else { (0.5 * (uv_area / area.abs()).max(1e-6).log2() - 1.0).max(0.0) as usize };
                let lo_px = a.min(b).min(cc).floor().max(Vec2::ZERO);
                let hi_px = a.max(b).max(cc).ceil().min(Vec2::splat(raster as f32));
                for y in lo_px.y as usize..hi_px.y as usize {
                    for x in lo_px.x as usize..hi_px.x as usize {
                        let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                        let w1 = (q - a).perp_dot(cc - a) / area;
                        let w2 = (b - a).perp_dot(q - a) / area;
                        let w0 = 1.0 - w1 - w2;
                        if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                            continue;
                        }
                        let k = y * raster + x;
                        let z = w0 * sa.z + w1 * sb.z + w2 * sc.z;
                        if z <= depth[k] {
                            continue;
                        }
                        let uv = ua * w0 + ub * w1 + uc * w2;
                        let texel = if twig {
                            WHITE
                        } else if wrap {
                            img.at(Vec2::new(uv.x.rem_euclid(1.0), uv.y.rem_euclid(1.0)), lod)
                        } else {
                            img.at(uv, lod)
                        };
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
            let (fx, fy) = ((i * frame) as usize, (j * frame) as usize);
            for oy in 0..frame as usize {
                for ox in 0..frame as usize {
                    let mut s = [0f32; 4];
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let k = (2 * oy + dy) * raster + 2 * ox + dx;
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
            let (gx, gy) = ((i * aux_frame) as usize, (j * aux_frame) as usize);
            for oy in 0..aux_frame as usize {
                for ox in 0..aux_frame as usize {
                    let (mut nn, mut d, mut leaf, mut w) = (Vec3::ZERO, 0.0, 0.0, 0.0);
                    let mut vertical = 0.0;
                    for dy in 0..AUX_STEP {
                        for dx in 0..AUX_STEP {
                            let k = (AUX_STEP * oy + dy) * raster + AUX_STEP * ox + dx;
                            if depth[k] > f32::NEG_INFINITY {
                                nn += Vec3::from(tex[k].normal);
                                if moments.is_some() && tex[k].leaf > 0.0 {
                                    // Recover model Y. The horizontal right axis has no Y component.
                                    vertical += (tex[k].normal[1] * up.y + tex[k].normal[2] * f.y).abs();
                                }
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
                        if let Some(m) = moments.as_deref_mut() {
                            m[at] = Vec2::new(vertical, leaf);
                        }
                    }
                }
            }
            dilate(&mut aux, &mut aux_w, gx, gy, aux_frame as usize);
        }
    }
    let (albedo, aux) = levels(alb, aux, grid);
    let info = ImpostorInfo { center: c.to_array(), radius: r, fade: [0.0; 4], top, reach, transmission: src.transmission, flags: src.flags };
    (info, albedo, aux)
}

/// The levels from the first: box filters (each view's texels stay its own: a view's side halves
/// with them); the albedo's coverage kept at each level (`keep_coverage`).
fn levels(alb: Vec<[f32; 4]>, aux: Vec<[f32; 4]>, grid: u32) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut alb_levels = mips(alb, SIDE as usize, LEVELS as usize);
    keep_coverage(&mut alb_levels, grid);
    let aux_levels = aux_mips(aux, AUX_SIDE as usize, AUX_LEVELS as usize);
    let albedo = alb_levels.iter().map(|px| px.iter().flat_map(|p| [linear_to_srgb8(p[0]), linear_to_srgb8(p[1]), linear_to_srgb8(p[2]), (p[3].clamp(0.0, 1.0) * 255.0).round() as u8]).collect()).collect();
    let u = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    let aux = aux_levels.iter().map(|px| px.iter().flat_map(|p| [u(p[0]), u(p[1]), u(p[2]), (p[3].clamp(0.0, 1.0) * 255.0).round() as u8]).collect()).collect();
    (albedo, aux)
}

/// A form from its first levels as `bake_form_rgba` writes them (RGBA8, `SIDE` and `AUX_SIDE`
/// square): every level again, block-compressed (a stored set: `--photoreal-impostors`).
pub fn form_from_first(info: ImpostorInfo, albedo0: &[u8], aux0: &[u8]) -> Result<Baked> {
    let (al, ax) = levels_from_first(albedo0, aux0)?;
    Ok(encode(info, &al, &ax))
}

fn levels_from_first(albedo0: &[u8], aux0: &[u8]) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>)> {
    if albedo0.len() != (SIDE * SIDE * 4) as usize || aux0.len() != (AUX_SIDE * AUX_SIDE * 4) as usize {
        bail!("first levels of {} and {} bytes, not {SIDE} and {AUX_SIDE} px square", albedo0.len(), aux0.len());
    }
    let alb = albedo0.chunks_exact(4).map(|p| [srgb_to_linear(p[0] as f32 / 255.0), srgb_to_linear(p[1] as f32 / 255.0), srgb_to_linear(p[2] as f32 / 255.0), p[3] as f32 / 255.0]).collect();
    let s = |v: u8| v as f32 / 255.0 * 2.0 - 1.0;
    let aux = aux0.chunks_exact(4).map(|p| [s(p[0]), s(p[1]), s(p[2]), p[3] as f32 / 255.0]).collect();
    Ok(levels(alb, aux, GRID))
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fill a view's uncovered aux texels from their covered neighbours (normal, depth; code 0),
/// `DILATE` rings out; the rest face the eye on the view's centre plane.
fn dilate(aux: &mut [[f32; 4]], w: &mut [f32], gx: usize, gy: usize, s: usize) {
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
            // The ring was collected in full above. Its neighbours first
            // read it next pass, without rescanning every other view.
            w[k] = 1e-3;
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
fn keep_coverage(levels: &mut [Vec<[f32; 4]>], grid: u32) {
    let g = grid as usize;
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
                // The detail pages end where the ordinary layer starts. Preserve the
                // measured gaps here and apply far fill only below that resolution.
                let reach = if grid == GRID { l as f32 / (levels.len() - 1).max(1) as f32 } else { 0.0 };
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

/// Forms in `Layout` order, then any detail pages. Only the forms are
/// addressable by the placement table. The GPU budget includes both.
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
pub fn layout_dims(ez: &eo_props::eztree::EzLibrary, arbor: Option<&eo_props::arbor::ArborLibrary>, repo: &Path) -> Result<(Layout, Vec<[f32; 2]>)> {
    let streets = street_forms(ez);
    let layout = active_layout(streets.len(), arbor.map_or(0, |a| a.forms.len()), photoreal())?;
    let mut dims: Vec<[f32; 2]> = streets.iter().map(|s| form_dims(&s.mesh)).collect();
    if layout.coastal > 0 {
        dims.extend_from_slice(park_pictures::dims()?);
    }
    if let Some(a) = arbor {
        dims.extend(arbor_forms(a)?.iter().map(|m| form_dims(m)));
    }
    if layout.photoreal {
        let pr = Photoreal::read(repo)?;
        for (_, preset) in SURVEYED {
            let info = pr.info(preset)?;
            dims.push([info.top, info.reach]);
        }
    }
    // Match the placement envelope in props/surveyed.rs. Workers use
    // these dimensions even before the detailed source has been generated.
    dims.extend(std::iter::repeat_n(SURVEY_DIMS, layout.geometry as usize));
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

static PHOTOREAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// (`--photoreal-impostors`, off by default) Append layers for identified survey species.
/// Set before the world loads (eo-app).
pub fn set_photoreal(on: bool) {
    PHOTOREAL.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn photoreal() -> bool {
    PHOTOREAL.load(std::sync::atomic::Ordering::Relaxed)
}

static GEOMETRY_IMPOSTORS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_geometry_impostors(on: bool) {
    GEOMETRY_IMPOSTORS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn geometry_impostors() -> bool {
    GEOMETRY_IMPOSTORS.load(std::sync::atomic::Ordering::Relaxed)
}

static PLANE_CROWNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Request finer distant views for the two surveyed plane species. The
/// geometry impostor layout determines whether their slots are available.
pub fn set_plane_crowns(on: bool) {
    PLANE_CROWNS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn plane_crowns() -> bool {
    PLANE_CROWNS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn box_zoom() -> bool {
    photoreal() && eo_props::survey_models::botanical_box()
        && GEOMETRY_IMPOSTORS.load(std::sync::atomic::Ordering::Relaxed)
}

const SURVEY_DIMS: [f32; 2] = [eo_props::survey_models::HEIGHT, eo_props::survey_models::WIDTH * 0.5];

// Placement and the background bake must see the same cap, including
// when startup has not published the device limits yet.
fn layer_limit() -> u32 {
    static LAYERS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LAYERS.get_or_init(|| crate::props::survey_limits().map_or(256, |l| l.max_texture_array_layers.min(4096)))
}

fn active_layout(street: usize, arbor: usize, photoreal: bool) -> Result<Layout> {
    let coastal = if park_pictures::enabled() { park_pictures::meshes()?.len() as u32 } else { 0 };
    let mut layout = Layout { street: street as u32, coastal, arbor: arbor as u32, photoreal, geometry: 0 };
    if photoreal && eo_props::survey_models::leaf_geometry()
        && GEOMETRY_IMPOSTORS.load(std::sync::atomic::Ordering::Relaxed)
    {
        let cap = layer_limit();
        layout.geometry = (eo_props::survey_models::model_count()? as u32).min(cap.saturating_sub(layout.count()));
    }
    Ok(layout)
}

// Detail pages follow all ordinary forms. Keep the existing Brisbane
// allocation first, even when a plane has an earlier slot in the survey.
const PLANE_SPECIES: [&str; 2] = ["Platanus racemosa", "Platanus x hispanica"];

#[derive(Default)]
struct DetailPages {
    first: u32,
    slots: Vec<usize>,
    plane_slots: Vec<usize>,
}

impl DetailPages {
    fn for_survey(layout: Layout, cap: u32, growth: bool, planes: bool) -> Result<Self> {
        let mut slots = Vec::new();
        if growth {
            slots.push(eo_props::survey_models::index(eo_props::survey_models::brisbane_box_row()?));
        }
        let mut plane_slots = Vec::new();
        if planes {
            let table = eo_props::arbor::species::SpeciesTable::get()?;
            for key in PLANE_SPECIES {
                let row = table.rows.iter().position(|r| r.rank == "species" && r.key == key);
                for slot in row.map(eo_props::survey_models::slots_of).unwrap_or_default() {
                    plane_slots.push(slot);
                    slots.push(Some(slot));
                }
            }
        }
        let mut pages = Self::allocate(layout, cap, slots);
        pages.plane_slots = plane_slots;
        Ok(pages)
    }

    fn allocate(layout: Layout, cap: u32, candidates: impl IntoIterator<Item = Option<usize>>) -> Self {
        let first = layout.count();
        let capacity = cap.saturating_sub(first) / PAGES_PER_FORM;
        let mut slots = Vec::new();
        for slot in candidates.into_iter().flatten() {
            if slots.len() >= capacity as usize {
                break;
            }
            if slot < layout.geometry as usize && !slots.contains(&slot) {
                slots.push(slot);
            }
        }
        Self { first, slots, plane_slots: Vec::new() }
    }

    fn count(&self) -> u32 {
        self.slots.len() as u32 * PAGES_PER_FORM
    }

    fn offset(&self, slot: usize) -> Option<u32> {
        self.slots.iter().position(|&s| s == slot).map(|k| k as u32 * PAGES_PER_FORM)
    }

    fn flags(&self, slot: usize) -> u32 {
        self.offset(slot).map_or(0, |offset| {
            let moment = if self.plane_slots.contains(&slot) { FLAG_LEAF_MOMENT } else { 0 };
            FLAG_DETAIL | moment | ((self.first + offset) << PAGE_SHIFT)
        })
    }

    // The same layer count can represent different species on a capped device.
    fn hash(&self, h: &mut impl sha2::Digest) {
        h.update(self.first.to_le_bytes());
        h.update(self.count().to_le_bytes());
        for slot in &self.slots {
            h.update((*slot as u32).to_le_bytes());
            h.update(self.flags(*slot).to_le_bytes());
        }
    }
}

// Keep signed normal filtering, bark, depth and coverage unchanged. Only
// after the normal mips are complete do we replace a leaf's coherence by
// the mean of |normal.y|. Opposite leaf faces then add instead of cancelling.
// Vec2 holds (sum, samples), so a sparse edge never gets a full texel's vote.
// Return the last level's sums to seed the ordinary layer without rounding.
fn apply_leaf_moments(aux: &mut [Vec<u8>], mut side: usize, mut moments: Vec<Vec2>) -> Vec<Vec2> {
    for (l, level) in aux.iter_mut().enumerate() {
        if l > 0 {
            let mut next = Vec::with_capacity(side * side / 4);
            for y in (0..side).step_by(2) {
                for x in (0..side).step_by(2) {
                    let i = y * side + x;
                    next.push(moments[i] + moments[i + 1] + moments[i + side] + moments[i + side + 1]);
                }
            }
            moments = next;
            side /= 2;
        }
        debug_assert_eq!(level.len(), moments.len() * 4);
        for (rgba, m) in level.chunks_exact_mut(4).zip(&moments) {
            if rgba[3] >= 128 && m.y > 0.0 {
                rgba[3] = (code(true, m.x / m.y) * 255.0).round() as u8;
            }
        }
    }
    moments
}

fn copy_page<T: Copy>(dst: &mut [T], tile: &[T], page: u32, side: u32, channels: u32) {
    let width = side / DETAIL_SCALE;
    let x = (page % DETAIL_SCALE) * width;
    let y = (page / DETAIL_SCALE) * width;
    for (row, line) in tile.chunks_exact((width * channels) as usize).enumerate() {
        let at = (((y + row as u32) * side + x) * channels) as usize;
        dst[at..at + line.len()].copy_from_slice(line);
    }
}

// Reuse the exact detail level at the crossover for the ordinary 64 px
// layer. The shadow path samples this layer as usual. No mesh is baked twice.
fn bake_detail_pages(src: &Source, atlas: &Image, alpha_test: f32) -> Result<(Baked, Vec<Baked>)> {
    const L: usize = DETAIL_SCALE.ilog2() as usize;
    let mut albedo = vec![0; (SIDE * SIDE * 4) as usize];
    let mut aux = vec![0; (AUX_SIDE * AUX_SIDE * 4) as usize];
    let mut pages = Vec::with_capacity(PAGES_PER_FORM as usize);
    let blank = || vec![Vec2::ZERO; (AUX_SIDE * AUX_SIDE) as usize];
    let mut base_moments = (src.flags & FLAG_LEAF_MOMENT != 0).then(blank);
    for page in 0..PAGES_PER_FORM {
        let mut moments = base_moments.is_some().then(blank);
        let (mut info, al, mut ax) = bake_page(src, atlas, alpha_test, DETAIL_SCALE, page, moments.as_deref_mut());
        [info.top, info.reach] = SURVEY_DIMS;
        copy_page(&mut albedo, &al[L], page, SIDE, 4);
        copy_page(&mut aux, &ax[L], page, AUX_SIDE, 4);
        if let (Some(dst), Some(m)) = (&mut base_moments, moments) {
            let sums = apply_leaf_moments(&mut ax, AUX_SIDE as usize, m);
            copy_page(dst, &sums, page, AUX_SIDE, 1);
        }
        pages.push(encode(info, &al, &ax));
    }
    let (al, mut ax) = levels_from_first(&albedo, &aux)?;
    if let Some(m) = base_moments {
        apply_leaf_moments(&mut ax, AUX_SIDE as usize, m);
    }
    Ok((encode(pages[0].info, &al, &ax), pages))
}

// Only the leaf surface is averaged. The individual outlines, gaps, twig
// positions and fold normals are rasterised independently in all 64 views.
fn append_survey_bakes(forms: &mut Vec<Baked>, atlas: &Image, alpha_test: f32, threads: usize, count: usize, pages: &DetailPages) -> Result<()> {
    let leaf = Image::new(1, 1, &WHITE);
    let box_row = box_zoom().then(eo_props::survey_models::brisbane_box_row).transpose()?;
    let models = eo_props::survey_models::models()?;
    let stream = std::sync::Mutex::new(eo_props::survey_models::close_meshes_plain()?.take(count).enumerate()); // (`--leaf-shapes` or not: the plain polygons)
    let mut baked = std::thread::scope(|scope| {
        let workers = (0..threads).map(|_| scope.spawn(|| -> Result<Vec<(usize, Baked)>> {
            let mut out = Vec::new();
            loop {
                let job = stream.lock().map_err(|_| anyhow!("interrupted survey bake"))?.next();
                let Some((slot, record)) = job else { break };
                let (row, mesh) = record?;
                let model = models.get(slot).filter(|m| m.row == row).context("survey bake order changed")?;
                let transmission = match model.transmission_class { 1 => 0.51, 2 => 0.77, 3 => 0.93, 4 => 1.06, _ => 1.0 };
                let mut flags = pages.flags(slot);
                if Some(row) == box_row {
                    flags |= FLAG_BOX_ZOOM;
                }
                let src = Source { mesh: &mesh, leaves: Leaves::Own { leaf: &leaf, bark: atlas }, transmission, flags };
                let mut b = if flags & FLAG_DETAIL != 0 {
                    let (base, detail) = bake_detail_pages(&src, atlas, alpha_test)?;
                    let offset = (flags >> PAGE_SHIFT) - pages.first;
                    out.extend(detail.into_iter().enumerate().map(|(k, page)| (count + offset as usize + k, page)));
                    base
                } else {
                    bake_form(&src, atlas, alpha_test)
                };
                [b.info.top, b.info.reach] = SURVEY_DIMS;
                if crown_light::enabled() {
                    b.light = crown_light::of_survey(row, &mesh).map(|c| Box::new(c.table()));
                }
                out.push((slot,b));
            }
            Ok(out)
        })).collect::<Vec<_>>();
        let mut parts = Vec::new();
        for worker in workers {
            parts.extend(worker.join().map_err(|_| anyhow!("survey bake worker failed"))??);
        }
        Ok::<_,anyhow::Error>(parts)
    })?;
    baked.sort_unstable_by_key(|x| x.0);
    if baked.len() != count + pages.count() as usize || baked.iter().enumerate().any(|(i, (slot, _))| i != *slot) {
        bail!("incomplete survey impostor set");
    }
    forms.extend(baked.into_iter().map(|(_,b)| b));
    Ok(())
}

/// Load the set from cache, or bake and cache every form in `Layout` order.
pub fn load_or_bake(inp: &Inputs, cache_dir: Option<&Path>) -> Result<ImpostorSet> {
    use sha2::Digest;
    let t0 = std::time::Instant::now();
    let photoreal = photoreal().then(|| Photoreal::read(inp.repo)).transpose()?;
    let streets = street_forms(inp.ez);
    let arbors = inp.arbor.map(arbor_forms).transpose()?.unwrap_or_default();
    let layout = active_layout(streets.len(), inp.arbor.map_or(0, |a| a.forms.len()), photoreal.is_some())?;
    let pages = if layout.geometry > 0 {
        DetailPages::for_survey(layout, layer_limit(), box_zoom() && eo_props::survey_models::box_growth(), plane_crowns())?
    } else {
        DetailPages::default()
    };
    let cards = inp.arbor.map(|_| eo_props::arbor::Cards::get()).transpose()?;
    // the key: this file, the bake's constants, the forms, the maps' provenance
    let mut h = sha2::Sha256::new();
    h.update(BAKE_VERSION.as_bytes());
    if layout.geometry > 0 {
        h.update(eo_props::survey_models::source_hash_plain().as_bytes());
        pages.hash(&mut h);
    }
    h.update(include_bytes!("impostor_bake.rs"));
    if crown_light::enabled() {
        h.update(b"leaf-light");
        h.update(include_bytes!("../../eo-props/src/crown_light.rs"));
        if layout.coastal > 0 {
            h.update(include_bytes!("props_lib2/woodland_light.rs"));
        }
    }
    h.update(format!("{GRID} {FRAME} {AUX_FRAME} {LEVELS} {AUX_LEVELS} {RASTER} {MARGIN} {} {:?}", inp.alpha_test, layout).as_bytes());
    h.update(crate::props_lib::VEGETATION_PROVENANCE.as_bytes());
    h.update(inp.js.consts["vegetationAtlas"].to_string().as_bytes());
    for m in streets.iter().map(|s| &s.mesh) {
        hash_mesh(&mut h, m);
    }
    let parks = if layout.coastal > 0 { park_pictures::meshes()? } else { &[] };
    for m in parks {
        hash_mesh(&mut h, m);
    }
    if let Some(a) = inp.arbor {
        h.update(eo_props::arbor::cards_provenance().as_bytes());
        let _ = a;
        for m in &arbors {
            hash_mesh(&mut h, m);
        }
    }
    if let Some(pr) = &photoreal {
        h.update(include_bytes!("photoreal_trees.rs"));
        h.update(pr.provenance.as_bytes());
    }
    let key: String = h.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect();
    let path = cache_dir.map(|d| d.join("props").join(format!("impostors-{key}.bin")));
    if let Some(p) = &path
        && let Ok(forms) = read_cache(p, layout.count() + pages.count())
    {
        if let Some(pr) = &photoreal {
            pr.verify_surveyed()?;
        }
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
    sources.extend(parks.iter().map(|mesh| Source { mesh, leaves: Leaves::Atlas, transmission: 1.0, flags: park_pictures::FLAG_PARK }));
    if let (Some(a), Some(cards)) = (inp.arbor, cards) {
        for (f, m) in a.forms.iter().zip(&arbors) {
            let t = f[0].taxon;
            sources.push(Source { mesh: m, leaves: Leaves::Cards(&card_maps[t as usize]), transmission: cards.of(t).transmission as f32, flags: FLAG_ARBOR });
        }
    }
    let lights = if layout.coastal > 0 { park_pictures::lights() } else { vec![] };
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
                        let mut b = bake_form(&sources[k], &atlas, inp.alpha_test);
                        // (`--leaf-light`) a park tree's crown light, its mesh's own
                        b.light = k.checked_sub(layout.street as usize).and_then(|i| lights.get(i)).and_then(|t| t.clone());
                        out.push((k, b));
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
    let mut forms: Vec<Baked> = forms.into_iter().map(|f| f.unwrap()).collect();
    if let Some(pr) = &photoreal {
        for (_, preset) in SURVEYED {
            forms.push(pr.form(preset)?);
        }
    }
    if layout.geometry > 0 {
        let t = std::time::Instant::now();
        append_survey_bakes(&mut forms, &atlas, inp.alpha_test, threads, layout.geometry as usize, &pages)?;
        eprintln!("tree impostors: {} survey meshes, {} directions each, {} extra pages in {:.0} ms", layout.geometry, GRID * GRID, pages.count(), t.elapsed().as_secs_f64()*1000.);
    }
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
        if crown_light::enabled() {
            body.extend(f.light.as_deref().unwrap_or(&Table::NONE).to_bytes());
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
        let light = if crown_light::enabled() {
            Table::from_bytes(&take(&mut at, Table::BYTES)?).filter(|t| t.size[0] > 0.0).map(Box::new)
        } else {
            None
        };
        forms.push(Baked { info, albedo, aux, light });
    }
    Ok(forms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photoreal_layers_are_exclusive_to_identified_survey_rows() {
        let street = eo_props::eztree::street_tree_species().unwrap().len() as u32;
        let survey = eo_props::arbor::species::SpeciesTable::get().unwrap();
        for arbor in [0, 96] {
            let off = Layout { street, coastal: 0, arbor, photoreal: false, geometry: 0 };
            let on = Layout { photoreal: true, ..off };
            let base = off.count();
            assert_eq!(base, street + arbor);
            assert_eq!(on.count(), base + 2);
            for model in 0..=PARK_STREET_FORMS.len() as u32 {
                assert_eq!(off.park(model), on.park(model));
            }
            for i in 0..=on.count() {
                assert_eq!(off.street(i), on.street(i));
                assert_eq!(off.arbor(i), on.arbor(i));
            }
            for row in 0..=survey.rows.len() {
                let expected = match row {
                    20 => Some(base),
                    86 => Some(base + 1),
                    _ => None,
                };
                assert_eq!(photoreal_layer(&off, row), None);
                assert_eq!(photoreal_layer(&on, row), expected, "survey row {row}");
            }
        }
    }

    #[test]
    fn geometry_impostors_follow_dense_survey_order_and_device_cap() {
        let count = eo_props::survey_models::model_count().unwrap() as u32;
        let layout = Layout { street: 12, coastal: 0, arbor: 96, photoreal: true, geometry: count };
        let capped = Layout { geometry: 146, ..layout };
        let off = Layout { geometry: 0, ..layout };
        let table = eo_props::arbor::species::SpeciesTable::get().unwrap();
        let mut layers = std::collections::BTreeSet::new();
        for row in 0..=table.rows.len() {
            let slot = eo_props::survey_models::index(row);
            let layer = photoreal_layer(&layout,row);
            if let Some(k) = slot {
                assert_eq!(layer,Some(off.count()+k as u32));
                assert!(layers.insert(layer.unwrap()));
                let fallback = if k<146 {layer} else {photoreal_layer(&off,row)};
                assert_eq!(photoreal_layer(&capped,row),fallback);
            } else {
                assert_eq!(layer,photoreal_layer(&off,row));
            }
        }
        assert_eq!(layers.len(),count as usize);
        assert_eq!(capped.count(),256);
    }

    #[test]
    fn box_growth_pages_never_displace_a_species() {
        let layout = Layout { street: 12, coastal: 0, arbor: 96, photoreal: true, geometry: 146 };
        let cap = layout.count() + PAGES_PER_FORM;
        let count = |slot, cap| DetailPages::allocate(layout, cap, [slot]).count();
        assert_eq!(count(None, cap), 0);
        assert_eq!(count(Some(146), cap), 0);
        assert_eq!(count(Some(145), layout.count()), 0);
        assert_eq!(count(Some(145), cap - 1), 0);
        assert_eq!(count(Some(145), cap), PAGES_PER_FORM);
    }

    #[test]
    fn plane_crowns_reserve_whole_pages_per_identified_species() {
        use eo_props::survey_models;
        let geometry = survey_models::model_count().unwrap() as u32;
        let layout = Layout { street: 12, coastal: 0, arbor: 96, photoreal: true, geometry };
        let table = eo_props::arbor::species::SpeciesTable::get().unwrap();
        let slot = |key: &str| {
            let row = table.rows.iter().position(|s| s.key == key).unwrap();
            survey_models::index(row).unwrap()
        };
        let brisbane = slot("Lophostemon confertus");
        let [sycamore, london] = PLANE_SPECIES.map(slot);
        let first = layout.count();
        for (growth, planes, expected) in [
            (false, false, vec![]),
            (true, false, vec![brisbane]),
            (false, true, vec![sycamore, london]),
            (true, true, vec![brisbane, sycamore, london]),
        ] {
            for spare in 0..=PAGES_PER_FORM * 3 {
                let pages = DetailPages::for_survey(layout, first + spare, growth, planes).unwrap();
                let n = expected.len().min((spare / PAGES_PER_FORM) as usize);
                assert_eq!(pages.count(), n as u32 * PAGES_PER_FORM);
                for s in 0..geometry as usize {
                    if let Some(i) = expected[..n].iter().position(|&k| s == k) {
                        let flags = pages.flags(s);
                        let moment = if s == brisbane { 0 } else { FLAG_LEAF_MOMENT };
                        assert_eq!(flags & 255, FLAG_DETAIL | moment);
                        assert_eq!(flags >> PAGE_SHIFT, first + i as u32 * PAGES_PER_FORM);
                    } else {
                        assert_eq!(pages.flags(s), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn plane_crowns_opposite_leaf_faces_keep_vertical_light_across_mips() {
        // Two full vertical samples with opposing signs, one sparse
        // horizontal leaf and a bark texel. Only leaf samples count.
        let base = vec![
            [0., 1., 0.2, code(true, 1.)],
            [0., -1., 0.2, code(true, 1.)],
            [0., 0., 0.2, code(true, 1.)],
            [0., 0., 0.2, code(false, 0.8)],
        ];
        let weights = [16., 16., 1., 0.];
        let moments: Vec<Vec2> = base.iter().zip(weights)
            .map(|(p, w)| Vec2::new(p[1].abs() * w, w)).collect();
        let mut levels: Vec<Vec<u8>> = aux_mips(base, 2, 2).iter().map(|level| {
            level.iter().flat_map(|p| [127, 35, 140, (255. * p[3]).round() as u8]).collect()
        }).collect();
        let original = levels.clone();
        let sums = apply_leaf_moments(&mut levels, 2, moments);
        assert_eq!(&levels[0][12..], &original[0][12..]);
        for (a, b) in levels.iter().zip(&original) {
            for (pixel, old) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                assert_eq!(&pixel[..3], &old[..3]);
            }
        }
        let (leaf, value) = decode(levels[1][3] as f32 / 255.);
        assert!(leaf && (value - 32. / 33.).abs() < 0.005);
        let mut ordinary = [original[1].clone()];
        apply_leaf_moments(&mut ordinary, 1, sums);
        assert_eq!(ordinary[0], levels[1]);
    }

    #[test]
    fn plane_crowns_cache_tracks_the_actual_page_order() {
        use sha2::Digest;
        let layout = Layout { street: 1, coastal: 0, arbor: 0, photoreal: true, geometry: 3 };
        let key = |candidates| {
            let pages = DetailPages::allocate(layout, layout.count() + 2 * PAGES_PER_FORM, candidates);
            let mut h = sha2::Sha256::new();
            pages.hash(&mut h);
            h.finalize()
        };
        let first = key([Some(2), Some(0), None, None]);
        assert_ne!(first, key([Some(0), Some(2), None, None]));
        assert_ne!(first, key([Some(2), Some(1), None, None]));
        // Duplicates, unavailable slots and candidates beyond the cap
        // produce the same ordered pages and reuse the same cached bake.
        assert_eq!(first, key([Some(3), Some(2), Some(2), Some(0)]));
        assert_eq!(first, key([Some(2), Some(0), Some(1), None]));
    }

    #[test]
    fn box_growth_fine_gap_survives_and_joins_the_same_shadow_mip() {
        // A 7 cm slice of sky through a 10 m crown. From +Z (last column
        // of the first grid row) it lies between the old raster samples.
        let mut mesh = EzMesh::default();
        for (a, b) in [(-2.0, -0.035), (0.035, 2.0)] {
            let i = mesh.positions.len() as u32;
            mesh.positions.extend([[a, 0., 0.], [b, 0., 0.], [b, 10., 0.], [a, 10., 0.]]);
            mesh.part.extend([1; 4]);
            mesh.indices.extend([i, i + 1, i + 2, i, i + 2, i + 3]);
        }
        let white = Image::new(1, 1, &WHITE);
        let src = Source {
            mesh: &mesh,
            leaves: Leaves::Own { leaf: &white, bark: &white },
            transmission: 1.,
            flags: FLAG_BOX_ZOOM | FLAG_DETAIL,
        };
        let (_, regular, _) = bake_form_rgba(&src, &white, 0.5);
        let (_, zoom, _) = bake_page(&src, &white, 0.5, DETAIL_SCALE, DETAIL_SCALE - 1, None);
        let gap = |px: &[u8], frame: u32| {
            let mid = (frame / 2 * SIDE + SIDE - frame / 2) as usize;
            [mid - 2, mid - 1, mid, mid + 1].map(|i| px[4 * i + 3])
        };
        assert_eq!(gap(&regular[0], FRAME), [255; 4]);
        assert_eq!(gap(&zoom[0], FRAME * DETAIL_SCALE), [255, 0, 0, 255]);

        // Every page must meet the ordinary layer at the exact same BC7
        // texels, including the normals and depth used for parallax.
        let (base, pages) = bake_detail_pages(&src, &white, 0.5).unwrap();
        assert_eq!(pages.len(), PAGES_PER_FORM as usize);
        let l = DETAIL_SCALE.ilog2() as usize;
        for (page, b) in pages.iter().enumerate() {
            for (full, tile, side) in [(&base.albedo[0], &b.albedo[l], SIDE), (&base.aux[0], &b.aux[l], AUX_SIDE)] {
                let columns = side as usize / 4;
                let n = columns / DETAIL_SCALE as usize;
                for (row, blocks) in tile.chunks_exact(n * 16).enumerate() {
                    let y = page / DETAIL_SCALE as usize * n + row;
                    let x = page % DETAIL_SCALE as usize * n;
                    let start = (y * columns + x) * 16;
                    assert!(blocks == &full[start..start + blocks.len()], "page {page}, row {row}, side {side}");
                }
            }
        }
    }

    #[test]
    fn geometry_impostors_have_coverage_and_relief_in_every_direction() {
        let white=Image::new(1,1,&WHITE);
        let (row,mesh) = eo_props::survey_models::close_meshes().unwrap().find_map(|r| {
            let (row,m)=r.unwrap();
            (row==4).then_some((row,m))
        }).unwrap();
        assert_eq!(row,4);
        let source = Source{ mesh:&mesh, leaves:Leaves::Own { leaf:&white, bark:&white }, transmission:1., flags:0 };
        let (_info,albedo,aux)=bake_form_rgba(&source,&white,0.5);
        let tile = |data:&[u8], x:u32, y:u32, size:u32, channel:u32| -> Vec<u8> {
            (0..size*size).map(|i| data[((((y*size+i/size)*size*GRID+x*size+i%size)*4)+channel) as usize]).collect()
        };
        let mut shapes=std::collections::BTreeSet::new();
        for y in 0..GRID {
            for x in 0..GRID {
                let cover=tile(&albedo[0],x,y,FRAME,3);
                let relief=tile(&aux[0],x,y,AUX_FRAME,2);
                assert!(cover.iter().filter(|&&v| v>127).count()>90, "empty angle {x} {y}");
                assert!(relief.into_iter().collect::<std::collections::BTreeSet<_>>().len()>15, "no depth at {x} {y}");
                shapes.insert(cover);
            }
        }
        assert!(shapes.len()>=49);
    }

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
