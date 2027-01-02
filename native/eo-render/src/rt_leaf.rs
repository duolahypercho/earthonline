//! (`--rt-shadows --rt-leaf-shadows`) The traced sun shadow's leaves: every drawn crown's alpha-tested leaf and
//! frond cards, as the sun's shadow cascades draw them, in a shadow-only part of the traced scene.
//!
//! Why (PR #49's street regression, out of the play look on 2026-12-03): the traced scene held
//! each crown as a coarse stand-in (`props_lib::build_rt_tree_canopy`: up to 16 icosphere lobes
//! a tree), which the primary shadow ray stepped past and flagged so the composite handed that
//! texel back to the shadow map (`rt_composite.wgsl`, `fol_w`). A ray that met no lobe (a card
//! reaching past its lobes: most of a crown's fringe; or a park crown not traced at all) took the
//! traced "sun", and the composite painted full sunlight into the lacy raster leaf shadow, cut
//! off along the lobes' facets: straight-edged sunlit blocks on the road.
//!
//! The fix: the shadow ray meets the leaves themselves. A tree's cut-out cards (the very mesh,
//! triangles, UVs and alpha the near cascade draws for it at its distance: props_cull.wgsl's
//! shadow level, props_shadow.wgsl's cutout) go into one BLAS per mesh, in a region of `rt_dyn`
//! after the shared pool ([`crate::rt_scene::LEAF_VERT_BASE_W`]), and are instanced beside the
//! tree with instance mask [`crate::rt_scene::RT_MASK_LEAF_CARDS`] ([`RtLeafPick`]). Their
//! geometry is non-opaque: the primary shadow query (`rt_sun_visibility_primary`) takes each
//! candidate triangle, interpolates its UV from the barycentrics and confirms the hit only where
//! the card's alpha passes the cascades' cutoff (the alpha-tested any-hit of hardware ray tracing:
//! Khronos `GL_EXT_ray_query`, 2020, candidate triangle intersections confirmed by the shader).
//! The alpha comes from a mask cooked from the same mip the cascades sample, with the same
//! coverage-preserving scale (Castano 2010, `props::preserve_coverage`) and bilinear filter. Every
//! other query (reflections, diffuse light, contact, glass, the secondary sun) leaves the mask's
//! bit out (`RT_MASK_SCENE`), so it never sees a card. A tree whose cards are traced loses its
//! stand-in for the shadow ray (and with it the hand-back to the shadow map): the traced shadow
//! is the leaf shadow, softened by the sun's disc. The park crowns the traced scene leaves out
//! (the forked park trees, the tea trees, the specimens without `--shade-fix`) are traced for the
//! shadow whole: their wood joins the cards as opaque geometry.
//!
//! Off (no `--rt-shadows --rt-leaf-shadows`): nothing here runs. The library is not built, the region is not
//! allocated, no card instance exists, and the other queries' mask (`0x7F` against every
//! instance's `0xFF`) changes nothing they see.

use crate::props_lib::{GpuPropMesh, P_BIG, P_PARK_BOTANICAL, P_PLATE, PropLibrary};

pub mod every_tree; // (`--leaves-for-every-tree`)

/// The cascades' crown core (props_lib2.rs `P_CROWN`, props_shadow.wgsl `PR_S_CROWN`): a far
/// tree's noise-dappled stand-in, cast only past the near ring; never a traced leaf.
const P_CROWN: u32 = crate::props_lib2::P_CROWN;

/// A card part's mask word ([`RtLeafPart::mask`]) for an always-opaque part (the wood of a crown
/// traced whole, an untextured card).
pub const MASK_OPAQUE: u32 = u32::MAX;

/// Whether the traced shadow's leaves are wanted: with `--rt-shadows --rt-leaf-shadows` compiled in (eo-app sets
/// the process's shader features before the renderer, its props library or the traced scene).
pub fn enabled() -> bool {
    let f = crate::look::shader_features();
    f.rt_shadows && f.rt_leaf_shadows
}

/// One leaf card vertex in the region (16 bytes): the BLAS reads `pos` at a 16-byte stride, the
/// shadow query reads `uv` (the prop vertex's own `Unorm16x2`, u in the low half).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LeafVertex {
    pub pos: [f32; 3],
    pub uv: u32,
}
const _: () = assert!(std::mem::size_of::<LeafVertex>() == crate::rt_scene::LEAF_VERT_WORDS * 4);

/// One alpha mask: `res` x `res` bytes, rows top first, the alpha the cascades test.
#[derive(Clone, Debug, PartialEq)]
pub struct RtLeafMask {
    pub res: u32,
    pub alpha: Vec<u8>,
}

/// One BLAS geometry of a card model: model-local triangles over one mask.
#[derive(Clone, Debug, PartialEq)]
pub struct RtLeafPart {
    pub indices: Vec<u32>,
    /// Index into [`RtLeafLibrary::masks`], or [`MASK_OPAQUE`].
    pub mask: u32,
}

/// One drawn mesh's shadow-only geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct RtLeafModel {
    /// The props library mesh it was cut from (its key: the twins of every model that casts it).
    pub mesh: u32,
    pub vertices: Vec<LeafVertex>,
    pub parts: Vec<RtLeafPart>,
}

impl RtLeafModel {
    /// The top of its leaves, metres in the model's space: the height props_lib2.rs `tree_mesh` measures
    /// a leaf's place by.
    pub fn height(&self) -> f32 {
        self.vertices.iter().map(|v| v.pos[1]).fold(1.0, f32::max)
    }
}

/// (`--pane-leaf-depth`) The light a crown leaves each of its cards (the vertex colour, tint x tone)
/// over the crown's mean, for the rays of the window glass: 8 bits, 0 to 2, in the 4 lowest bits of u and
/// of v. That moves a card's cut-out by at most an eighth of a texel. `lums`: None at the wood.
pub(crate) fn pack_shade(vertices: &mut [LeafVertex], lums: &[Option<f32>]) {
    let seen: Vec<f32> = lums.iter().flatten().copied().collect();
    let mean = seen.iter().sum::<f32>() / seen.len().max(1) as f32;
    for (v, lum) in vertices.iter_mut().zip(lums) {
        let share = lum.filter(|_| mean > 1e-4).map_or(1.0, |l| l / mean);
        let b = (share * 127.5).round().clamp(0.0, 255.0) as u32;
        v.uv = (v.uv & 0xfff0_fff0) | (b >> 4) | (b & 15) << 16;
    }
}

fn luminance(srgb: [u8; 4]) -> f32 {
    let l = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * l(srgb[0]) + 0.7152 * l(srgb[1]) + 0.0722 * l(srgb[2])
}

/// The near cascade's shadow caster level (props_cull.wgsl: `select(max(lod, 1), 2, ... || d > 10.0)`):
/// within this many metres of the eye (the bounding sphere's surface) a tree casts its level 1
/// mesh, beyond it its level 2.
pub const SHADOW_NEAR_M: f32 = 10.0;

/// Which mesh a drawn model casts into the near cascade by its distance from the eye: props_cull.wgsl's
/// rule for cascade 0 (its close mesh while in reach, else level 1 near, level 2 beyond), so the
/// traced leaves are the leaves the shadow map draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtLeafPick {
    pub model_id: u32,
    /// The meshes at levels 1 and 2 (`props_cull.wgsl` `pr_mesh_at`: a missing level falls back).
    pub near: u32,
    pub far: u32,
    /// The close-interaction mesh (`crate::props_lib::NONE` without one) and its reach.
    pub close: u32,
    pub close_m: f32,
    /// Level 1 ends here (`GpuPropModel::lod[1]`; for a plant without a picture of its own
    /// at `SHADOW_NEAR_M`, `level1_end`).
    pub level1_m: f32,
    /// The model's bounding sphere (`GpuPropModel::center`, `radius`), model space.
    pub center: [f32; 3],
    pub radius: f32,
}

/// (`--tree-shadow-detail`) The end of a model's level 1 as a sun caster: a street tree's own
/// (`casts.z`, a tree with a picture), any other plant's where the near cascade ends it.
fn level1_end(m: &crate::props_lib::GpuPropModel) -> f32 {
    if m.cast[2] != 0 { m.lod[1] } else { m.lod[1].min(SHADOW_NEAR_M.next_up()) }
}

impl RtLeafPick {
    /// The mesh it casts at `d` metres from the eye to its bounding sphere.
    /// (`--tree-shadow-detail`) its level 1 mesh to that level's end, not only to
    /// [`SHADOW_NEAR_M`]: with plant pages the near cascade draws the camera's own level there,
    /// so the coarsest one would shade less truly than the map it replaces.
    pub fn mesh_at(&self, d: f32) -> u32 {
        self.mesh_with(d, crate::props::tree_shadow_detail_traced())
    }

    fn mesh_with(&self, d: f32, detail: bool) -> u32 {
        if self.close != crate::props_lib::NONE && d < self.close_m {
            self.close
        } else if (d > SHADOW_NEAR_M && !detail) || d >= self.level1_m {
            self.far
        } else {
            self.near
        }
    }
}

/// The cards of every drawn crown, handed to `RtScene::set_leaf_library`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RtLeafLibrary {
    pub models: Vec<RtLeafModel>,
    pub picks: Vec<RtLeafPick>,
    pub masks: Vec<RtLeafMask>,
    /// The cascades' cutoff (`PropLibrary::alpha_test`, props_shadow.wgsl `pr.lens.y`): a texel
    /// whose filtered alpha is under it lets the sun through.
    pub alpha_test: f32,
    /// (`--leaves-for-every-tree`) A mesh that finds no room is answered by the tree's next best.
    pub every_tree: bool,
}

impl RtLeafLibrary {
    pub fn vertices(&self) -> usize {
        self.models.iter().map(|m| m.vertices.len()).sum()
    }

    pub fn indices(&self) -> usize {
        self.models.iter().flat_map(|m| &m.parts).map(|p| p.indices.len()).sum()
    }

    /// The masks' words in the region (4 texels a word).
    pub fn mask_words(&self) -> usize {
        self.masks.iter().map(|m| m.alpha.len().div_ceil(4)).sum()
    }
}

/// What the traced shadow adds for a drawn model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Twin {
    /// A traced tree (`props_lib::is_rt_tree_model`): its wood is in the shared pool, its cards
    /// join here and replace its crown stand-in for the shadow ray.
    Cards,
    /// A park crown the traced scene leaves out (`shade_fix::left_out_ranges`, and the specimens
    /// without `--shade-fix`): wood and cards both join here.
    Whole,
}

/// What the traced shadow adds for `model` (with or without `--rt-shadows --rt-leaf-shadows`; [`enabled`] gates use).
pub fn twin(model: u32) -> Option<Twin> {
    if crate::props_lib::is_rt_tree_model(model) {
        return Some(Twin::Cards);
    }
    let park = crate::shade_fix::extra_tree_ranges().into_iter().chain(crate::shade_fix::left_out_ranges());
    park.into_iter().any(|r| r.contains(&model)).then_some(Twin::Whole)
}

/// Whether a drawn prop instance joins the traced scene's sync (eo-app's props loader): the
/// traced props, and with `--rt-shadows --rt-leaf-shadows` the park crowns traced whole for the shadow.
pub fn is_traced_instance(model: u32) -> bool {
    crate::props_lib::is_rt_prop_model(model) || (enabled() && twin(model) == Some(Twin::Whole))
}

/// Where a card's alpha comes from, as props_shadow.wgsl `prop_shadow_cut_fs` samples it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MaskKey {
    /// The albedo array's layer at a mip (1, or 0 for the park's botanical cards).
    Albedo { layer: u32, mip: u32 },
    /// The big array's layer at mip 1.
    Big { layer: u32 },
    /// (`--canopy-shade`) The vegetation atlas under a form's cover, hundredths (canopy/sprig_cover.rs).
    Sprig { cover: i8 },
    /// No alpha (a plate, a layer that is not there): every texel passes.
    Opaque,
}

fn mask_key(lib: &PropLibrary, material: u32) -> Option<MaskKey> {
    let Some(m) = lib.materials.get(material as usize) else { return Some(MaskKey::Opaque) };
    if (m.flags & P_CROWN) != 0 {
        return None;
    }
    // a negative layer reads layer 0, as the texture array clamps it
    let layer = m.layer.max(0) as u32;
    Some(if crate::canopy::measured() && (m.flags & P_BIG) != 0 && m.layer == 0 && m.rough_flatten != 0.0 && lib.big_layers.first().is_some_and(|l| l.len() == (crate::props_lib::BIG_RES as usize).pow(2) * 4) {
        MaskKey::Sprig { cover: (m.rough_flatten / crate::canopy::sprig_cover::STORE * 100.0).round() as i8 }
    } else if (m.flags & P_BIG) != 0 {
        let big_ok = !lib.big_layers.is_empty() && lib.big_layers.iter().all(|l| l.len() == (crate::props_lib::BIG_RES as usize).pow(2) * 4);
        if big_ok && (layer as usize) < lib.big_layers.len() { MaskKey::Big { layer } } else { MaskKey::Opaque }
    } else if (m.flags & P_PLATE) != 0 || (layer as usize) >= lib.layers.len() {
        MaskKey::Opaque
    } else {
        MaskKey::Albedo { layer, mip: if (m.flags & P_PARK_BOTANICAL) != 0 { 0 } else { 1 } }
    })
}

/// The alpha of mip `mip` of an RGBA layer `res` wide, as `props::texture_array` uploads it:
/// `authored::mip_chain`'s 2 x 2 box (alpha averaged as integers, rounded), then, for a layer
/// that keeps its coverage, `props::preserve_coverage`'s scale (bisection to mip 0's share of
/// texels passing `test`).
pub fn alpha_mip(rgba: &[u8], res: usize, mip: u32, keep_coverage: bool, test: f32) -> Vec<u8> {
    let mut level: Vec<u8> = rgba.chunks_exact(4).map(|p| p[3]).collect();
    let mut r = res;
    for _ in 0..mip {
        let n = (r / 2).max(1);
        let mut next = vec![0u8; n * n];
        for y in 0..n {
            for x in 0..n {
                let at = |xx: usize, yy: usize| level[yy.min(r - 1) * r + xx.min(r - 1)] as u32;
                next[y * n + x] = ((at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1) + 2) / 4) as u8;
            }
        }
        level = next;
        r = n;
    }
    if keep_coverage && mip >= 1 && (res >> mip) >= 4 {
        let cov = |m: &[u8], s: f32| m.iter().filter(|&&a| (a as f32 / 255.0 * s) >= test).count() as f32 / m.len().max(1) as f32;
        let a0: Vec<u8> = rgba.chunks_exact(4).map(|p| p[3]).collect();
        let target = cov(&a0, 1.0);
        let (mut lo, mut hi) = (0.25f32, 4.0f32);
        for _ in 0..12 {
            let mid = (lo + hi) / 2.0;
            if cov(&level, mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let s = (lo + hi) / 2.0;
        for a in &mut level {
            *a = (*a as f32 * s).round().clamp(0.0, 255.0) as u8;
        }
    }
    level
}

/// The cascades' alpha at `uv` in a mask: the sampler's bilinear filter with repeat addressing
/// (props.rs `prop-sampler`), as rt_scene.wgsl `rt_leaf_alpha` reads it (the CPU reference).
pub fn mask_alpha(mask: &RtLeafMask, uv: [f32; 2]) -> f32 {
    let res = mask.res as i64;
    let t = [uv[0] * mask.res as f32 - 0.5, uv[1] * mask.res as f32 - 0.5];
    let i = [t[0].floor() as i64, t[1].floor() as i64];
    let f = [t[0] - t[0].floor(), t[1] - t[1].floor()];
    let at = |x: i64, y: i64| mask.alpha[(y.rem_euclid(res) * res + x.rem_euclid(res)) as usize] as f32 / 255.0;
    let top = at(i[0], i[1]) * (1.0 - f[0]) + at(i[0] + 1, i[1]) * f[0];
    let bot = at(i[0], i[1] + 1) * (1.0 - f[0]) + at(i[0] + 1, i[1] + 1) * f[0];
    top * (1.0 - f[1]) + bot * f[1]
}

/// props_cull.wgsl `pr_mesh_at` for levels 0..2: the level's mesh, else the nearest finer one.
fn mesh_at(m: &crate::props_lib::GpuPropModel, level: usize) -> u32 {
    let mut l = level.min(2);
    while m.meshes[l] == crate::props_lib::NONE && l > 0 {
        l -= 1;
    }
    m.meshes[l]
}

/// Whether a model casts into the near cascade at all (`GpuPropModel::cast[0]`, or a plant the
/// plant cast rule may raise into it: props_cull.wgsl `pr_plant_casts`).
fn casts_near(m: &crate::props_lib::GpuPropModel) -> bool {
    m.cast[0] >= 1 || (m.cast[1] & crate::props_lib2::CAST_PLANT) != 0
}

/// Every drawn crown's shadow geometry ([`twin`]): for each mesh the near cascade may draw for it
/// ([`RtLeafPick`]), its cards split by mask (crown cores left out) and, for a crown traced whole,
/// its opaque wood as one always-opaque part.
pub fn build(lib: &PropLibrary) -> RtLeafLibrary {
    build_with_wind(lib, None)
}

pub(crate) fn build_with_wind(lib: &PropLibrary, wind: Option<&mut crate::rt_scene::wind::Catalog>) -> RtLeafLibrary {
    build_for(lib, wind, every_tree::on())
}

fn build_for(lib: &PropLibrary, mut wind: Option<&mut crate::rt_scene::wind::Catalog>, every: bool) -> RtLeafLibrary {
    use std::collections::HashMap;
    let cov = crate::props::coverage_layers(lib);
    let mut masks: Vec<RtLeafMask> = Vec::new();
    let mut mask_of: HashMap<MaskKey, u32> = HashMap::new();
    let mut models = Vec::new();
    let mut asked = Vec::new();
    for model in 0..lib.models.len() as u32 {
        let Some(kind) = twin(model) else { continue };
        // Preserve the selected instance ID while tracing its rest-pose donor proxy.
        let m = &lib.models[lib.fig.as_ref().map_or(model, |fig| fig.rest_proxy(model)) as usize];
        if !casts_near(m) {
            continue;
        }
        asked.push((RtLeafPick { model_id: model, near: mesh_at(m, 1), far: mesh_at(m, 2), close: every_tree::close_mesh(m, every), close_m: m.lod[2], level1_m: level1_end(m), center: m.center, radius: m.radius }, kind));
    }
    let mut built: HashMap<u32, bool> = HashMap::from([(crate::props_lib::NONE, false)]);
    for (mesh, kind) in every_tree::order(&asked, every) {
        if built.contains_key(&mesh) {
            continue;
        }
        let cut = lib.meshes.get(mesh as usize).and_then(|gm| cut_model(lib, *gm, mesh, kind, &cov, &mut masks, &mut mask_of, wind.as_deref_mut()));
        built.insert(mesh, cut.is_some());
        models.extend(cut);
    }
    let picks = asked.into_iter().map(|(p, _)| p).filter(|p| [p.near, p.far, p.close].iter().any(|m| built[m])).collect();
    RtLeafLibrary { models, picks, masks, alpha_test: lib.alpha_test, every_tree: every }
}

/// One mesh's shadow geometry: its cut-out cards by mask, and for a crown traced whole its
/// opaque range too; None when it has no card.
fn cut_model(
    lib: &PropLibrary,
    gm: GpuPropMesh,
    mesh: u32,
    kind: Twin,
    cov: &[usize],
    masks: &mut Vec<RtLeafMask>,
    mask_of: &mut std::collections::HashMap<MaskKey, u32>,
    wind: Option<&mut crate::rt_scene::wind::Catalog>,
) -> Option<RtLeafModel> {
    use std::collections::HashMap;
    if gm.cut_count < 3 && kind == Twin::Cards {
        return None;
    }
    {
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut vertices: Vec<LeafVertex> = Vec::new();
        let mut lums: Vec<Option<f32>> = Vec::new();
        let mut by_mask: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut add = |first: u32, count: u32, cut: bool, masks: &mut Vec<RtLeafMask>, mask_of: &mut HashMap<MaskKey, u32>| {
            let Some(tris) = lib.indices.get(first as usize..(first + count / 3 * 3) as usize) else { return };
            for tri in tris.chunks_exact(3) {
                let abs: Vec<i64> = tri.iter().map(|&i| gm.base_vertex as i64 + i as i64).collect();
                if abs.iter().any(|&a| a < 0 || a as usize >= lib.vertices.len()) {
                    continue;
                }
                let mask = if cut {
                    let Some(key) = mask_key(lib, lib.vertices[abs[0] as usize].material) else { continue };
                    match key {
                        MaskKey::Opaque => MASK_OPAQUE,
                        key => *mask_of.entry(key).or_insert_with(|| {
                            let alpha = match key {
                                MaskKey::Albedo { layer, mip } => {
                                    let res = crate::props_lib::ALBEDO_RES as usize;
                                    alpha_mip(&lib.layers[layer as usize][0], res, mip, cov.contains(&(layer as usize)), lib.alpha_test)
                                }
                                // (`--canopy-shade`) the cascades' cut of a sprig (props_shadow.wgsl)
                                MaskKey::Big { layer: 0 } if crate::canopy::measured() => crate::canopy::shut_mask(alpha_mip(&lib.big_layers[0], crate::props_lib::BIG_RES as usize, crate::canopy::SPRIG_MIP, true, lib.alpha_test), lib.alpha_test),
                                MaskKey::Big { layer } => alpha_mip(&lib.big_layers[layer as usize], crate::props_lib::BIG_RES as usize, 1, layer == 0 || (layer as usize == crate::props_lib2::survey_models::SPRAY_LAYER && crate::props_lib2::survey_models::has_sprays(&lib.big_layers, &lib.materials)), lib.alpha_test),
                                MaskKey::Sprig { cover } => crate::canopy::sprig_cover::covered(&crate::canopy::shut_mask(alpha_mip(&lib.big_layers[0], crate::props_lib::BIG_RES as usize, crate::canopy::SPRIG_MIP, true, lib.alpha_test), lib.alpha_test), f32::from(cover) / 100.0),
                                MaskKey::Opaque => unreachable!(),
                            };
                            let res = (alpha.len() as f64).sqrt() as u32;
                            masks.push(RtLeafMask { res, alpha });
                            masks.len() as u32 - 1
                        }),
                    }
                } else {
                    MASK_OPAQUE
                };
                let part = match by_mask.iter().position(|(m, _)| *m == mask) {
                    Some(p) => p,
                    None => {
                        by_mask.push((mask, Vec::new()));
                        by_mask.len() - 1
                    }
                };
                for &a in &abs {
                    let local = *remap.entry(a as u32).or_insert_with(|| {
                        let pv = lib.vertices[a as usize];
                        vertices.push(LeafVertex { pos: pv.pos, uv: pv.uv[0] as u32 | (pv.uv[1] as u32) << 16 });
                        lums.push(cut.then(|| luminance(pv.color)));
                        vertices.len() as u32 - 1
                    });
                    by_mask[part].1.push(local);
                }
            }
        };
        if kind == Twin::Whole {
            add(gm.first, gm.count, false, masks, mask_of);
        }
        add(gm.cut_first, gm.cut_count, true, masks, mask_of);
        if crate::pane_mirror::leaf_depth_packed() {
            pack_shade(&mut vertices, &lums);
        }
        let parts: Vec<RtLeafPart> = by_mask.into_iter().filter(|(_, ix)| ix.len() >= 3).map(|(mask, indices)| RtLeafPart { indices, mask }).collect();
        if kind == Twin::Cards && let Some(wind) = wind {
            wind.register(lib, mesh, &remap, &parts);
        }
        (!parts.is_empty()).then_some(RtLeafModel { mesh, vertices, parts })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(res: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        let mut v = Vec::with_capacity(res * res * 4);
        for _ in 0..res * res {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            v.extend_from_slice(&[(s >> 8) as u8, (s >> 16) as u8, (s >> 24) as u8, (s >> 13) as u8]);
        }
        v
    }

    /// The mask's alpha is the cascades' texture's, mip for mip, with and without the coverage
    /// scale (the albedo array's upload path, props.rs `texture_array`).
    /// (`--tree-shadow-detail`) Level 1 is cast to its own end instead of to 10 m; nearer than that
    /// and past it nothing changes.
    #[test]
    fn shadow_detail_keeps_the_middle_level_to_its_end() {
        let pick = RtLeafPick { model_id: 7, near: 1, far: 2, close: 3, close_m: 5.0, level1_m: 200.0, center: [0.0; 3], radius: 4.0 };
        let at = |detail| [2.0, 8.0, 30.0, 199.0, 200.0].map(|d| pick.mesh_with(d, detail));
        assert_eq!(at(false), [3, 1, 2, 2, 2]);
        assert_eq!(at(true), [3, 1, 1, 1, 2]);
        // a shrub has no picture: the switch leaves it as the cascades draw it
        let mut m: crate::props_lib::GpuPropModel = bytemuck::Zeroable::zeroed();
        m.lod[1] = 200.0;
        let shrub = RtLeafPick { level1_m: level1_end(&m), ..pick };
        let at = |detail| [2.0, 8.0, 10.0, 10.1, 30.0, 199.0, 200.0].map(|d| shrub.mesh_with(d, detail));
        assert_eq!(at(true), at(false));
        assert_eq!(at(false), [3, 1, 1, 2, 2, 2, 2]);
        m.cast[2] = 1;
        assert_eq!(level1_end(&m), 200.0);
    }

    #[test]
    fn alpha_mip_is_the_uploaded_alpha() {
        let res = 64;
        for (seed, keep) in [(1u32, false), (2, true), (7, true)] {
            let rgba = layer(res, seed);
            let mut chain = crate::authored::mip_chain(&rgba, res, true);
            if keep {
                crate::props::preserve_coverage(&mut chain, res, 0.42);
            }
            for mip in 0..4u32 {
                let want: Vec<u8> = chain[mip as usize].chunks_exact(4).map(|p| p[3]).collect();
                assert_eq!(alpha_mip(&rgba, res, mip, keep, 0.42), want, "seed {seed} keep {keep} mip {mip}");
            }
        }
    }

    #[test]
    fn mask_alpha_filters_bilinear_and_repeats() {
        // 4 x 4: the left two columns opaque, the right two clear.
        let alpha: Vec<u8> = (0..16).map(|i| if i % 4 < 2 { 255 } else { 0 }).collect();
        let m = RtLeafMask { res: 4, alpha };
        assert_eq!(mask_alpha(&m, [0.25, 0.5]), 1.0, "between texels 0 and 1: both opaque");
        assert_eq!(mask_alpha(&m, [0.75, 0.5]), 0.0, "between texels 2 and 3: both clear");
        assert!((mask_alpha(&m, [0.5, 0.5]) - 0.5).abs() < 1e-6, "on the edge: half");
        assert!((mask_alpha(&m, [1.25, 0.5]) - 1.0).abs() < 1e-6, "repeat addressing");
        assert!((mask_alpha(&m, [0.0, 0.5]) - 0.5).abs() < 1e-6, "texel 0 against texel 3 (wrapped)");
    }

    /// What `rt_sun_visibility_primary` (and, for the mask, `rt_sun_visibility`) returns for rays
    /// straight up from `origins` through a traced tree: a crown stand-in (a quad at 5 m, foliage)
    /// and, with `cards`, its leaf card (a quad at 4 m over x, z in -1..1; u = (x + 1) / 2, its
    /// mask's left half opaque, its right half clear). None without hardware ray queries.
    fn trace_through_a_card(cards: bool, origins: &[[f32; 3]]) -> Option<Vec<[f32; 4]>> {
        trace_with_wind(cards, origins, None)
    }

    fn trace_with_wind(cards: bool, origins: &[[f32; 3]], wind: Option<crate::rt_scene::wind::Probe>) -> Option<Vec<[f32; 4]>> {
        let f = crate::look::ShaderFeatures { rt_shadows: true, rt_leaf_shadows: true, rt_wind_leaf_shadows: wind.is_some(), ..crate::look::ShaderFeatures::NONE };
        let look = "    let p = rt_sun_visibility_primary(o, up, 0.004, 50.0);\n    let s = rt_sun_visibility(o, up, 0.004, 50.0);\n    lt_out[gid.x] = vec4<f32>(p, s.y);\n";
        trace_scene(cards, origins, wind, f, look)
    }

    /// The same scene under `f`; `look` is what the probe does with a ray from `o` along `up`.
    fn trace_scene(cards: bool, origins: &[[f32; 3]], wind: Option<crate::rt_scene::wind::Probe>, f: crate::look::ShaderFeatures, look: &str) -> Option<Vec<[f32; 4]>> {
        use crate::rt_scene::{RT_DYN_PART_FOLIAGE, RT_DYN_VTAG_FOLIAGE, RtDynLibrary, RtDynModel, RtPropInstance, RtScene, RtSceneInit};
        use wgpu::util::DeviceExt;
        let ctx = crate::rt_scene::test_context()?;
        const MODEL: u32 = 7;
        Some(crate::look::with_shader_features(f, || {
            let d = &ctx.device;
            let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
            let verts = [crate::scene::Vertex { pos: [0.0; 3], normal: 0x0000_7f00, color: 0xffff_ffff }];
            let idx = [0u32, 0, 0];
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT;
            let vbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&verts), usage });
            let ibuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&idx), usage });
            let mbuf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
            let lbuf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: crate::look::LOOK_UNIFORM_BYTES as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let scene = RtScene::new(d, &ctx.queue, RtSceneInit { vertex_buf: &vbuf, index_buf: &ibuf, material_buf: &mbuf, look_buf: &lbuf, kit_albedo_view: None, kit_normal_view: None, kit_orm_view: None, kit_layers: 1 });
            // the stand-in: a foliage quad at 5 m
            let foliage = u32::from_le_bytes([60, 90, 40, RT_DYN_VTAG_FOLIAGE]);
            let quad = |h: f32, r: f32| [[-r, h, -r], [r, h, -r], [r, h, r], [-r, h, r]];
            let stand_in = quad(5.0, 2.0).map(|pos| crate::scene::Vertex { pos, normal: 0x0000_7f00, color: foliage });
            scene.set_prop_library(RtDynLibrary { models: vec![RtDynModel { model_id: MODEL, vertices: stand_in.to_vec(), parts: vec![(vec![0, 1, 2, 0, 2, 3], RT_DYN_PART_FOLIAGE)], radius: 3.0 }] });
            if cards {
                let uv = |u: f32, v: f32| (u * 65535.0).round() as u32 | ((v * 65535.0).round() as u32) << 16;
                let card = quad(4.0, 1.0).map(|pos| LeafVertex { pos, uv: uv((pos[0] + 1.0) / 2.0, (pos[2] + 1.0) / 2.0) });
                let alpha: Vec<u8> = (0..16).map(|i| if i % 4 < 2 { 255 } else { 0 }).collect();
                let none = crate::props_lib::NONE;
                scene.set_leaf_library(&RtLeafLibrary {
                    models: vec![RtLeafModel { mesh: 0, vertices: card.to_vec(), parts: vec![RtLeafPart { indices: vec![0, 1, 2, 0, 2, 3], mask: 0 }] }],
                    picks: vec![RtLeafPick { model_id: MODEL, near: 0, far: 0, close: none, close_m: 0.0, level1_m: 68.0, center: [0.0, 4.0, 0.0], radius: 2.0 }],
                    masks: vec![RtLeafMask { res: 4, alpha }],
                    alpha_test: 0.42,
                    every_tree: false,
                });
            }
            let eye = glam::Vec3::ZERO;
            scene.sync_props(eye, &[RtPropInstance { orientation: Default::default(), pos: [0.0; 3], yaw: 0.0, scale: [1.0; 3], model: MODEL, variant: 0, color: [1.0; 3] }]);
            for _ in 0..4 {
                let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                scene.update(&mut enc, eye);
                ctx.queue.submit([enc.finish()]);
            }
            let moving = matches!(&wind, Some(crate::rt_scene::wind::Probe::Moving));
            if let Some(probe) = wind {
                crate::rt_scene::wind::pose_probe(&scene, quad(4., 1.), probe);
            }
            assert!(scene.live(), "the test scene's TLAS is built");
            assert_eq!(scene.stats().leaf_instances, usize::from(cards), "one card twin with the cards");
            let probe = format!("\n@group(1) @binding(0) var<storage, read> lt_rays: array<vec4<f32>>;\n@group(1) @binding(1) var<storage, read_write> lt_out: array<vec4<f32>>;\n@compute @workgroup_size(1)\nfn leaf_probe(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let o = lt_rays[gid.x].xyz;\n    let up = vec3<f32>(0.0, 1.0, 0.0);\n{look}}}\n");
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("leaf-probe"), source: wgpu::ShaderSource::Wgsl(crate::rt_scene::module_source(&probe).into()) });
            let storage = |read_only: bool, binding: u32| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            };
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[storage(true, 0), storage(false, 1)] });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)], immediate_size: 0 });
            let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("leaf-probe"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("leaf_probe"),
                compilation_options: Default::default(),
                cache: None,
            });
            let rays: Vec<[f32; 4]> = origins.iter().map(|o| [o[0], o[1], o[2], 0.0]).collect();
            let rbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&rays), usage: wgpu::BufferUsages::STORAGE });
            let bytes = (rays.len() * 16) as u64;
            let obuf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: rbuf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: obuf.as_entire_binding() }],
            });
            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, &bg, &[]);
                pass.dispatch_workgroups(rays.len() as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(&obuf, 0, &read, 0, bytes);
            ctx.queue.submit([enc.finish()]);
            let slice = read.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let out: Vec<[f32; 4]> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
            // Preserve the original probe's input uniforms and result.
            if moving {
                crate::rt_shadow::sun_fixture::check(&scene, d, &ctx.queue, &lbuf);
            }
            if let Some(e) = pollster::block_on(scope.pop()) {
                panic!("wgpu validation error in the leaf card probe: {e}");
            }
            out
        }))
    }

    /// (`--pane-leaf-depth`) The crown's light comes back out of a card as the shader reads it, its mean is
    /// one, the wood has none, and the cut-out moves by under an eighth of a texel.
    #[test]
    fn a_card_carries_its_crowns_light() {
        let uvs: Vec<[u16; 2]> = (0..64u32).map(|i| [(i * 1021 % 65536) as u16, (i * 7919 % 65536) as u16]).collect();
        let before: Vec<LeafVertex> = uvs.iter().map(|u| LeafVertex { pos: [0.0, 4.0, 0.0], uv: u[0] as u32 | (u[1] as u32) << 16 }).collect();
        let lums: Vec<Option<f32>> = (0..64).map(|i| (i % 8 != 0).then(|| 0.2 + 0.6 * (i as f32 / 63.0))).collect();
        let mut after = before.clone();
        pack_shade(&mut after, &lums);
        let mean = lums.iter().flatten().sum::<f32>() / lums.iter().flatten().count() as f32;
        for ((a, b), lum) in after.iter().zip(&before).zip(&lums) {
            let share = (((a.uv & 15) << 4) | ((a.uv >> 16) & 15)) as f32 / 127.5;
            assert!((share - lum.map_or(1.0, |l| l / mean)).abs() < 0.005);
            for shift in [0, 16] {
                let (a, b) = ((a.uv >> shift) & 0xffff, (b.uv >> shift) & 0xffff);
                assert!(a.abs_diff(b) as f32 / 65535.0 * 512.0 < 0.125);
            }
        }
        assert!(luminance([255; 4]) > 0.999 && luminance([0; 4]) == 0.0);
        let tree = RtLeafModel { mesh: 0, vertices: vec![LeafVertex { pos: [0.0, 9.5, 0.0], uv: 0 }, LeafVertex { pos: [1.0, 3.0, 0.0], uv: 0 }], parts: vec![] };
        assert_eq!(tree.height(), 9.5);
    }

    /// The traced sun shadow meets the leaves as the shadow cascades draw them: a ray through a
    /// card's opaque texels is stopped at the card, one through its clear texels reaches the sun,
    /// and the crown's stand-in no longer hands either to the shadow map. Without the cards (the
    /// shadow before this fix) both rays pass the stand-in as "foliage" and the opaque texel's ray
    /// takes the sun: the straight-edged sunlit blocks in the leaf shadow.
    #[test]
    fn a_shadow_ray_through_clear_texels_passes_and_through_opaque_texels_stops() {
        // x = -0.5: the card's opaque half; x = 0.5: its clear half; x = 1.5: the stand-in alone;
        // x = 3: open sky; (-0.5, 3.9): under the opaque half, nearer than the sway's reach.
        let origins = [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [-0.5, 3.9, 0.0]];
        let Some(with) = trace_through_a_card(true, &origins) else {
            eprintln!("no hardware ray queries: skipped");
            return;
        };
        let without = trace_through_a_card(false, &origins).unwrap();
        // (vis, blocker t, foliage, the secondary sun ray's first blocker)
        let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
        assert!(close(with[0][0], 0.0) && close(with[0][1], 4.0) && close(with[0][2], 0.0), "opaque texels stop the sun at the card: {:?}", with[0]);
        assert!(close(with[1][0], 1.0) && close(with[1][2], 0.0), "clear texels let the sun through, the stand-in passed over: {:?}", with[1]);
        assert!(close(with[2][0], 1.0) && close(with[2][2], 0.0), "a carded crown's stand-in casts nothing: {:?}", with[2]);
        assert!(close(with[3][0], 1.0) && close(with[3][2], 0.0), "open sky: {:?}", with[3]);
        assert!(close(with[4][0], 1.0), "a card within the sway's reach is the receiver's own: {:?}", with[4]);
        assert!(close(with[0][3], 5.0), "the other queries never meet a card (their first blocker is the stand-in): {:?}", with[0]);
        for (i, w) in without.iter().take(3).enumerate() {
            assert!(close(w[0], 1.0), "without cards ray {i} takes the traced sun: {w:?}");
        }
        assert!(close(without[0][2], 1.0) && close(without[1][2], 1.0) && close(without[2][2], 1.0), "without cards the stand-in hands the texel to the shadow map: {without:?}");
    }

    /// (`--glass-detail`) A pane's mirror ray passes over the closed stand-in of a tree whose leaves
    /// are traced, in both forms of the trace, and still meets the one of a tree that has none.
    #[test]
    fn a_panes_ray_passes_over_the_stand_in_of_a_tree_with_leaves() {
        // under the stand-in's lobe alone (the card ends at 1 m), at places the lace of the trace lets through or not
        let origins: Vec<[f32; 3]> = (0..24).map(|i| [1.1 + 0.035 * i as f32, 0.0, -0.8 + 0.07 * i as f32]).collect();
        let look = "    rt_fine = true;\n    let h = rt_hit(o, up, 0.04, 50.0);\n    lt_out[gid.x] = vec4<f32>(select(0.0, h.t, h.hit), 0.0, 0.0, 0.0);\n";
        for photoreal in [false, true] {
            let f = crate::look::ShaderFeatures { rt_shadows: true, rt_leaf_shadows: true, glass_detail: true, photoreal, ..crate::look::ShaderFeatures::NONE };
            let met = |cards, past| {
                let hits = crate::pane_mirror::with_past(past, || trace_scene(cards, &origins, None, f, look))?;
                assert!(hits.iter().all(|h| h[0] == 0.0 || (h[0] - 5.0).abs() < 1e-3), "{hits:?}");
                Some(hits.iter().filter(|h| h[0] > 0.0).count())
            };
            let Some(bare) = met(false, true) else {
                eprintln!("no hardware ray queries: skipped");
                return;
            };
            assert!(bare > 0, "photoreal {photoreal}: a tree without leaves keeps its stand-in");
            assert_eq!(met(true, true), Some(0), "photoreal {photoreal}: a tree with leaves is not met by its stand-in");
            if !photoreal {
                assert_eq!(met(true, false), Some(bare), "the fault this repairs");
            }
        }
    }

    #[test]
    fn rt_wind_leaf_shadows_move_the_card_and_retire_it_without_moving_the_proxy() {
        use crate::rt_scene::wind::Probe;
        // With the classic wind at t=1, the vertices move 0.37..0.50 m east.
        let rays = [[-0.8, 0., 0.], [0.18, 0., 0.], [0.8, 0., 0.]];
        let Some(moving) = trace_with_wind(true, &rays, Some(Probe::Moving)) else {
            eprintln!("no hardware ray queries: skipped");
            return;
        };
        let retired = trace_with_wind(true, &rays, Some(Probe::Retired)).unwrap();
        let reused = trace_with_wind(true, &rays, Some(Probe::Reused)).unwrap();
        assert_eq!([moving[0][0], moving[1][0], moving[2][0]], [1., 0., 1.], "{moving:?}");
        assert_eq!([retired[0][0], retired[1][0], retired[2][0]], [0., 1., 1.], "{retired:?}");
        assert_eq!([reused[0][0], reused[1][0], reused[2][0]], [0., 1., 1.], "same transform, different variant: {reused:?}");
        let other = trace_with_wind(true, &rays, Some(Probe::OtherArena)).unwrap();
        assert_eq!(other, retired, "a different arena must restore the rest card");
        // At t=5 the same slot moves 0.45..0.58 m west. The first ray
        // misses both the initial and rest card. The second now passes through.
        let west = [[-1.2, 0., 0.], [-0.22, 0., 0.]];
        let next = trace_with_wind(true, &west, Some(Probe::NextGust)).unwrap();
        assert_eq!([next[0][0], next[1][0]], [0., 1.], "stationary eye, opposite gust: {next:?}");
        assert!((3.96..3.99).contains(&next[0][1]), "leaf droop must move the blocker: {next:?}");
        for ray in moving.iter().chain(&retired).chain(&reused).chain(&other).chain(&next) {
            assert_eq!(ray[2], 0., "ray must see the leaf path, never a mapped proxy");
            assert!((ray[3] - 5.).abs() < 1e-3, "secondary ray must see its original proxy");
        }
    }

    #[test]
    fn traced_trees_add_cards_and_park_crowns_trace_whole() {
        use crate::props_lib2::{TEA_TREE_BASE, vegetation_models::{V_FORK, V_SPECIMEN, V_TREE}};
        crate::shade_fix::with_enabled(false, || {
            assert_eq!(twin(eo_props::Model::Tree as u32), Some(Twin::Cards));
            assert_eq!(twin(eo_props::Model::Palm as u32), Some(Twin::Cards));
            assert_eq!(twin(V_TREE), Some(Twin::Cards));
            assert_eq!(twin(V_FORK), Some(Twin::Whole));
            assert_eq!(twin(TEA_TREE_BASE), Some(Twin::Whole));
            assert_eq!(twin(V_SPECIMEN), Some(Twin::Whole), "a specimen is traced whole without --shade-fix");
            assert_eq!(twin(eo_props::Model::Hydrant as u32), None);
            assert_eq!(twin(eo_props::Model::SignPost as u32), None);
        });
        crate::shade_fix::with_enabled(true, || assert_eq!(twin(V_SPECIMEN), Some(Twin::Cards), "with --shade-fix a specimen's wood is in the shared pool"));
        let off = crate::look::ShaderFeatures { rt_shadows: false, ..crate::look::ShaderFeatures::NONE };
        let on = crate::look::ShaderFeatures { rt_shadows: true, rt_leaf_shadows: true, ..crate::look::ShaderFeatures::NONE };
        crate::shade_fix::with_enabled(false, || {
            crate::look::with_shader_features(off, || assert!(!is_traced_instance(V_FORK), "off: the sync is today's"));
            crate::look::with_shader_features(on, || assert!(is_traced_instance(V_FORK)));
            for f in [off, on] {
                crate::look::with_shader_features(f, || {
                    assert!(is_traced_instance(V_TREE));
                    assert!(!is_traced_instance(crate::props_lib2::vegetation_models::V_GRASS));
                });
            }
        });
    }
}
