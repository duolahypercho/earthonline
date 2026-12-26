//! (`--plant-pictures`, off by default; with `--tree-impostors`) A far picture for
//! every plant of the props library that has none: the same octahedral bake as the
//! trees' (impostor_bake.rs: colour and coverage; normal, depth and leaf-or-bark;
//! the light through a leaf is the form's `transmission` times its leaf mask; no
//! sun or sky in it), made from the plant's own mesh when the library is built and
//! kept in the project's cache, never during play.
//!
//! Which plants: a rule on size, never a list of names (`select`): a plant model
//! with no picture whose larger side still covers more than `MIN_PIXELS` screen
//! pixels where the mesh ends (its own draw distance). A plant added as data is a
//! new model of the library, so it is measured by the same rule.
//!
//! What differs from the trees' bake: each view's alpha is rescaled on every level
//! so that the share of texels at or over the shader's test equals the mesh's own
//! covered share (`keep_area`), and the draw blends the three views' tests by
//! their weights (tree_impostors.wgsl `pp:`), so sparse leaves are not thinned.

use crate::impostor_bake::{self, AUX_SIDE, Baked, COVER_TEST, GRID, Image, ImpostorInfo, LEVELS, Leaves, SIDE, Source};
use crate::props_lib::{GpuPropModel, NONE, P_BIG, P_LEAF, P_TEX, PropLibrary, PropMaterial, PropVertex};
use anyhow::{Context, Result, bail};
use eo_props::eztree::EzMesh;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

static WANTED: AtomicBool = AtomicBool::new(false);

/// Set with the command line, before the world loads.
pub fn set_enabled(on: bool) {
    WANTED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    WANTED.load(Ordering::Relaxed)
}

/// `TiInfo::flags`: a plant's own picture.
pub const FLAG_PLANT: u32 = 16;

/// A plant gets a picture while it still covers more than this many pixels where
/// its mesh ends: the side of one view at the bake's coarsest level (8 px).
/// Smaller than that, the picture has no level left to hold it.
pub const MIN_PIXELS: f32 = (impostor_bake::FRAME >> (LEVELS - 1)) as f32;

/// Screen pixels per metre at 1 m: 1080 lines at the game's lens.
pub fn focal_px() -> f32 {
    540.0 / (0.5 * crate::camera::GAME_FOV_Y_DEG.to_radians()).tan()
}

/// The band over which the mesh fades out at `draw_m` and the picture in
/// (props_cull.wgsl `pr_fade`).
pub fn band(draw_m: f32) -> [f32; 2] {
    [draw_m * (1.0 - crate::props_lib2::FADE_BAND), draw_m]
}

/// A plant that takes a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub model: u32,
    /// The level on screen where the mesh ends.
    pub mesh: u32,
    /// Where the mesh ends (the model's own draw distance, m).
    pub draw_m: f32,
    /// Its larger side at scale 1 (m).
    pub size_m: f32,
    /// The props' sphere (model metres), whose distance the mesh's fade reads.
    pub sphere: [f32; 4],
}

impl Candidate {
    pub fn pixels(&self) -> f32 {
        self.size_m * focal_px() / self.draw_m.max(1e-3)
    }
}

/// The parts of a cooked library the bake reads.
pub struct Cooked<'a> {
    pub vertices: &'a [PropVertex],
    pub indices: &'a [u32],
    pub meshes: &'a [crate::props_lib::GpuPropMesh],
    pub models: &'a [GpuPropModel],
    pub materials: &'a [PropMaterial],
    pub layers: &'a [[Vec<u8>; 3]],
    pub big_layers: &'a [Vec<u8>],
}

impl<'a> From<&'a PropLibrary> for Cooked<'a> {
    fn from(l: &'a PropLibrary) -> Self {
        Cooked { vertices: &l.vertices, indices: &l.indices, meshes: &l.meshes, models: &l.models, materials: &l.materials, layers: &l.layers, big_layers: &l.big_layers }
    }
}

/// The level drawn just inside the draw distance (props_cull.wgsl `pr_lod_of`).
fn last_level(m: &GpuPropModel) -> u32 {
    let k = if m.lod[1] < m.lod[3] { 2 } else if m.lod[0] < m.lod[3] { 1 } else { 0 };
    m.meshes[k]
}

/// Whether model `id` is a plant: the vegetation families' table, and the survey trees past it.
fn is_plant(id: u32) -> bool {
    id >= crate::props_lib2::SURVEY_BASE || crate::veg_family::family_of(id).is_some_and(|f| f.is_props())
}

/// Every plant of `lib` that needs a picture of its own. `has_picture` says a
/// model has one already (the trees' set).
pub fn select(lib: &Cooked, has_picture: impl Fn(u32) -> bool) -> Vec<Candidate> {
    let mut out = vec![];
    for (id, m) in lib.models.iter().enumerate() {
        let id = id as u32;
        let mesh = last_level(m);
        if mesh == NONE || !is_plant(id) || has_picture(id) || !(m.lod[3] > 0.0) {
            continue;
        }
        let Some((lo, hi)) = bounds(lib, mesh) else { continue };
        let size_m = (hi[1] - lo[1]).max(hi[0] - lo[0]).max(hi[2] - lo[2]);
        let c = Candidate { model: id, mesh, draw_m: m.lod[3], size_m, sphere: [m.center[0], m.center[1], m.center[2], m.radius] };
        if c.pixels() > MIN_PIXELS {
            out.push(c);
        }
    }
    out
}

/// The mesh's triangles: the opaque ones (false) and the alpha-tested ones (true).
fn triangles<'a>(lib: &'a Cooked, mesh: u32) -> impl Iterator<Item = ([&'a PropVertex; 3], bool)> {
    let g = lib.meshes.get(mesh as usize).copied().unwrap_or_default();
    [(g.first, g.count, false), (g.cut_first, if g.glass_slot != 0 { 0 } else { g.cut_count }, true)].into_iter().flat_map(move |(first, count, cut)| {
        lib.indices.get(first as usize..(first + count) as usize).unwrap_or_default().chunks_exact(3).filter_map(move |t| {
            let v = |i: u32| lib.vertices.get((i64::from(i) + i64::from(g.base_vertex)) as usize);
            Some(([v(t[0])?, v(t[1])?, v(t[2])?], cut))
        })
    })
}

fn bounds(lib: &Cooked, mesh: u32) -> Option<([f32; 3], [f32; 3])> {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for (t, _) in triangles(lib, mesh) {
        for v in t {
            for k in 0..3 {
                lo[k] = lo[k].min(v.pos[k]);
                hi[k] = hi[k].max(v.pos[k]);
            }
        }
    }
    (lo[0] <= hi[0]).then_some((lo, hi))
}

/// An alpha-tested material's map: (in the big array, its layer, the grey sprig's gain's bits).
type Tile = (bool, i32, u32);

fn tile_of(m: &PropMaterial) -> Option<Tile> {
    let grey = if m.flags & P_LEAF != 0 && m.params[3] > 0.0 { m.params[3] } else { 0.0 };
    (m.flags & P_TEX != 0 && m.layer >= 0).then_some((m.flags & P_BIG != 0, m.layer, grey.to_bits()))
}

/// A material's albedo map (RGBA8 sRGB, square, rows top first), if the library holds it.
fn map_of<'a>(lib: &Cooked<'a>, (big, layer, _): Tile) -> Option<(&'a [u8], usize)> {
    let data: &[u8] = if big { lib.big_layers.get(layer as usize)? } else { &lib.layers.get(layer as usize)?[0] };
    let side = if big { crate::props_lib::BIG_RES } else { crate::props_lib::ALBEDO_RES } as usize;
    (data.len() >= side * side * 4).then_some((data, side))
}

/// props_draw.wgsl: the flora pass's sprigs are drawn grey times their gain.
fn greyed(px: [u8; 4], gain: f32) -> [u8; 4] {
    if gain <= 0.0 {
        return px;
    }
    let l = |v: u8| crate::props_lib::srgb_to_linear(v as f32 / 255.0);
    let y = (0.2126 * l(px[0]) + 0.7152 * l(px[1]) + 0.0722 * l(px[2])) * gain;
    let s = crate::props_lib2::to_srgb8(y.min(1.0));
    [s, s, s, px[3]]
}

/// One plant as the baker takes it.
pub struct Plant {
    pub candidate: Candidate,
    pub mesh: EzMesh,
    /// The alpha-tested maps it uses, side by side after a white one (shared between plants).
    pub leaves: Arc<Image>,
    /// That image's texels: RGBA8, width, height.
    #[cfg(test)]
    maps: Arc<(Vec<u8>, usize, usize)>,
    leaves_hash: [u8; 32],
}

#[cfg(test)]
type Maps = Arc<(Vec<u8>, usize, usize)>;
#[cfg(test)]
fn maps(rgba: Vec<u8>, w: usize, h: usize) -> Maps {
    Arc::new((rgba, w, h))
}
#[cfg(not(test))]
type Maps = ();
#[cfg(not(test))]
fn maps(_: Vec<u8>, _: usize, _: usize) -> Maps {}

/// Every candidate's mesh and maps from the cooked library. An alpha-tested
/// triangle keeps its map; an opaque one takes its map's mean colour into its
/// vertex colour (at a picture's size the bark's grain is its mean).
pub fn plants(lib: &Cooked, candidates: &[Candidate]) -> Vec<Plant> {
    use sha2::Digest;
    let srgb = crate::props_lib::srgb_to_linear;
    let mut atlases: HashMap<Vec<Tile>, (Arc<Image>, Maps, [u8; 32])> = HashMap::new();
    let mut means: HashMap<Tile, [f32; 3]> = HashMap::new();
    let mut out = vec![];
    for c in candidates {
        let material = |v: &PropVertex| lib.materials.get(v.material as usize).copied().unwrap_or(bytemuck::Zeroable::zeroed());
        let mut tiles: Vec<Tile> = triangles(lib, c.mesh).filter(|t| t.1).filter_map(|(t, _)| tile_of(&material(t[0]))).filter(|&t| map_of(lib, t).is_some()).collect();
        tiles.sort_unstable();
        tiles.dedup();
        let (leaves, _maps, leaves_hash) = atlases
            .entry(tiles.clone())
            .or_insert_with(|| {
                let side = tiles.iter().filter_map(|&t| map_of(lib, t)).map(|m| m.1).max().unwrap_or(4);
                let n = tiles.len() + 1;
                let mut rgba = vec![255u8; n * side * side * 4];
                for (k, &t) in tiles.iter().enumerate() {
                    let Some((data, s)) = map_of(lib, t) else { continue };
                    for y in 0..side {
                        for x in 0..side {
                            let from = 4 * (y * s / side * s + x * s / side);
                            let px = greyed([data[from], data[from + 1], data[from + 2], data[from + 3]], f32::from_bits(t.2));
                            let at = 4 * (y * n * side + (k + 1) * side + x);
                            rgba[at..at + 4].copy_from_slice(&px);
                        }
                    }
                }
                let hash = sha2::Sha256::new().chain_update(((n * side) as u64).to_le_bytes()).chain_update(&rgba).finalize().into();
                (Arc::new(Image::new(n * side, side, &rgba)), maps(rgba, n * side, side), hash)
            })
            .clone();
        let n = (tiles.len() + 1) as f32;
        let mut m = EzMesh { positions: vec![], normals: vec![], uvs: vec![], colors: vec![], part: vec![], indices: vec![], user: Default::default() };
        for (t, cut) in triangles(lib, c.mesh) {
            let mat = material(t[0]);
            let tile = tile_of(&mat);
            let slot = tile.filter(|_| cut).and_then(|t| tiles.binary_search(&t).ok());
            let mean = match tile.filter(|_| !cut) {
                Some(t) => *means.entry(t).or_insert_with(|| {
                    let Some((data, _)) = map_of(lib, t) else { return [1.0; 3] };
                    let mut sum = [0f64; 3];
                    for px in data.chunks_exact(4) {
                        let px = greyed([px[0], px[1], px[2], px[3]], f32::from_bits(t.2));
                        for k in 0..3 {
                            sum[k] += f64::from(srgb(px[k] as f32 / 255.0));
                        }
                    }
                    sum.map(|s| (s / (data.len() / 4) as f64) as f32)
                }),
                None => [1.0; 3],
            };
            let leaf = cut || mat.flags & P_LEAF != 0;
            for v in t {
                m.indices.push(m.positions.len() as u32);
                m.positions.push(v.pos);
                m.normals.push(std::array::from_fn(|k| v.normal[k] as f32 / 127.0));
                // (a map's rows are top first; the baker's uv is y up)
                let [u, w] = v.uv.map(|x| (x as f32 / 65535.0).clamp(0.001, 0.999));
                m.uvs.push(match slot {
                    Some(k) => [((k + 1) as f32 + u) / n, 1.0 - w],
                    None => [0.5 / n, 0.5],
                });
                m.colors.push(std::array::from_fn(|k| srgb(v.color[k] as f32 / 255.0) * mat.base[k] * mean[k]));
                m.part.push(leaf as u8);
            }
        }
        out.push(Plant { candidate: *c, mesh: m, leaves, #[cfg(test)]
            maps: _maps,
            leaves_hash });
    }
    out
}

/// The share of a view's texels (a square of side `f` at `(x0, y0)` of a level of side
/// `side`) whose alpha times `k` passes the shader's test.
fn share(level: &[u8], side: usize, x0: usize, y0: usize, f: usize, k: f32) -> f32 {
    let mut n = 0;
    for y in y0..y0 + f {
        for x in x0..x0 + f {
            n += (level[4 * (y * side + x) + 3] as f32 * k >= COVER_TEST * 255.0) as usize;
        }
    }
    n as f32 / (f * f) as f32
}

/// Each view of each albedo level rescaled (alpha and the premultiplied colour with
/// it) so that the share of its texels passing the test is its first level's mean
/// alpha: the share of the view the mesh really covers.
pub fn keep_area(albedo: &mut [Vec<u8>]) {
    let g = GRID as usize;
    let side0 = SIDE as usize;
    let f0 = side0 / g;
    let linear: [f32; 256] = std::array::from_fn(|v| crate::props_lib::srgb_to_linear(v as f32 / 255.0));
    // (the trees' coverage rule has already scaled the coarser levels: the mean alpha of the
    // first one, which it leaves alone, is the area)
    let areas: Vec<f32> = (0..g * g)
        .map(|v| {
            let (i, j) = (v % g, v / g);
            let sum: u64 = (0..f0).flat_map(|y| (0..f0).map(move |x| (x, y))).map(|(x, y)| u64::from(albedo[0][4 * ((j * f0 + y) * side0 + i * f0 + x) + 3])).sum();
            sum as f32 / (255 * f0 * f0) as f32
        })
        .collect();
    for (l, level) in albedo.iter_mut().enumerate() {
        let side = side0 >> l;
        let f = side / g;
        for (v, &area) in areas.iter().enumerate() {
            let (x0, y0) = (v % g * f, v / g * f);
            if area <= 0.0 {
                continue;
            }
            let (mut lo, mut hi) = (1.0 / 64.0f32, 64.0f32);
            for _ in 0..24 {
                let mid = (lo * hi).sqrt();
                if share(level, side, x0, y0, f, mid) < area { lo = mid } else { hi = mid }
            }
            // the nearer of the two sides of the step
            let k = if (share(level, side, x0, y0, f, lo) - area).abs() < (share(level, side, x0, y0, f, hi) - area).abs() { lo } else { hi };
            for y in y0..y0 + f {
                for x in x0..x0 + f {
                    let p = &mut level[4 * (y * side + x)..4 * (y * side + x) + 4];
                    let a = p[3] as f32 / 255.0;
                    if a <= 0.0 {
                        continue;
                    }
                    let to = (a * k).min(1.0);
                    for c in &mut p[..3] {
                        *c = crate::props_lib2::to_srgb8((linear[*c as usize] * to / a).min(1.0));
                    }
                    p[3] = (to * 255.0).round() as u8;
                }
            }
        }
    }
}

/// One plant's picture before block compression: its numbers and RGBA8 levels.
pub fn bake_rgba(p: &Plant, alpha_test: f32) -> (ImpostorInfo, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let white = Image::new(1, 1, &[255; 4]);
    // (transmission 1: thin leaves, as the ez trees' and the props' own)
    let src = Source { mesh: &p.mesh, leaves: Leaves::Own { leaf: &p.leaves, bark: &white }, transmission: 1.0, flags: FLAG_PLANT };
    let (mut info, mut albedo, aux) = impostor_bake::bake_form_rgba(&src, &white, alpha_test);
    keep_area(&mut albedo);
    info.fade = p.candidate.sphere;
    (info, albedo, aux)
}

fn bake(p: &Plant, alpha_test: f32) -> Baked {
    let (info, albedo, aux) = bake_rgba(p, alpha_test);
    let albedo = albedo.iter().enumerate().map(|(l, b)| eo_assets::bc::bc7_rgba(b, SIDE >> l, SIDE >> l)).collect();
    let aux = aux.iter().enumerate().map(|(l, b)| eo_assets::bc::bc7_rgba(b, AUX_SIDE >> l, AUX_SIDE >> l)).collect();
    Baked { info, albedo, aux, light: None }
}

/// The pictures, in the candidates' order (the layer is the index).
pub struct PlantSet {
    pub candidates: Vec<Candidate>,
    pub forms: Vec<Baked>,
    pub from_cache: bool,
    pub millis: f64,
}

/// The cache's key: what the pictures depend on.
pub fn key(plants: &[Plant], alpha_test: f32) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(b"plant-pictures-v1");
    h.update(include_bytes!("plant_pictures.rs"));
    h.update(include_bytes!("../impostor_bake.rs"));
    h.update(alpha_test.to_le_bytes());
    for p in plants {
        let c = &p.candidate;
        h.update(c.model.to_le_bytes());
        h.update(bytemuck::cast_slice(&c.sphere));
        h.update(p.leaves_hash);
        h.update(bytemuck::cast_slice(&p.mesh.positions));
        h.update(bytemuck::cast_slice(&p.mesh.normals));
        h.update(bytemuck::cast_slice(&p.mesh.uvs));
        h.update(bytemuck::cast_slice(&p.mesh.colors));
        h.update(&p.mesh.part);
    }
    h.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect()
}

fn level_bytes() -> Vec<usize> {
    let albedo = (0..LEVELS).map(|l| eo_assets::bc::bc7_bytes(SIDE >> l, SIDE >> l));
    albedo.chain((0..impostor_bake::AUX_LEVELS).map(|l| eo_assets::bc::bc7_bytes(AUX_SIDE >> l, AUX_SIDE >> l))).collect()
}

/// A cached form: its `ImpostorInfo`, then every level.
fn write_cache(path: &Path, forms: &[Baked]) -> Result<()> {
    let mut out = vec![];
    for f in forms {
        out.extend_from_slice(bytemuck::bytes_of(&f.info));
        for l in f.albedo.iter().chain(&f.aux) {
            out.extend_from_slice(l);
        }
    }
    std::fs::create_dir_all(path.parent().context("a cache path with no parent")?)?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, out)?;
    Ok(std::fs::rename(tmp, path)?)
}

fn read_cache(path: &Path, count: usize) -> Result<Vec<Baked>> {
    let data = std::fs::read(path)?;
    let info = std::mem::size_of::<ImpostorInfo>();
    let sizes = level_bytes();
    let each = info + sizes.iter().sum::<usize>();
    if data.len() != count * each {
        bail!("{} bytes, not {count} forms", data.len());
    }
    Ok(data
        .chunks_exact(each)
        .map(|c| {
            let mut at = info;
            let mut levels = sizes.iter().map(|&n| {
                let l = c[at..at + n].to_vec();
                at += n;
                l
            });
            let albedo = levels.by_ref().take(LEVELS as usize).collect();
            Baked { info: bytemuck::pod_read_unaligned(&c[..info]), albedo, aux: levels.collect(), light: None }
        })
        .collect())
}

/// The set from the cache, else baked and cached.
pub fn load_or_bake(plants: Vec<Plant>, alpha_test: f32, cache_dir: Option<&Path>) -> PlantSet {
    let t0 = std::time::Instant::now();
    let candidates: Vec<Candidate> = plants.iter().map(|p| p.candidate).collect();
    let path = cache_dir.map(|d| d.join("props").join(format!("plant-pictures-{}.bin", key(&plants, alpha_test))));
    if let Some(forms) = path.as_ref().and_then(|p| read_cache(p, plants.len()).ok()) {
        return PlantSet { candidates, forms, from_cache: true, millis: t0.elapsed().as_secs_f64() * 1e3 };
    }
    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).clamp(1, 8);
    let chunk = plants.len().div_ceil(threads).max(1);
    let forms: Vec<Baked> = std::thread::scope(|s| {
        let hs: Vec<_> = plants.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|p| bake(p, alpha_test)).collect::<Vec<_>>())).collect();
        hs.into_iter().flat_map(|h| h.join().expect("plant picture bake")).collect()
    });
    if let Some(p) = &path
        && let Err(e) = write_cache(p, &forms)
    {
        eprintln!("plant pictures: cache not written ({e:#})");
    }
    PlantSet { candidates, forms, from_cache: false, millis: t0.elapsed().as_secs_f64() * 1e3 }
}

/// The trees' set's form that pictures model `id` already, if any (its layer).
pub fn tree_form(layout: &impostor_bake::Layout, id: u32) -> Option<u32> {
    use crate::props_lib2::{SURVEY_BASE, TREE_BASE, arbor_models::{ARBOR_BASE, ARBOR_MODELS}};
    if id >= SURVEY_BASE {
        return (id - SURVEY_BASE < layout.geometry).then(|| layout.count() - layout.geometry + (id - SURVEY_BASE));
    }
    if (ARBOR_BASE..ARBOR_BASE + ARBOR_MODELS).contains(&id) {
        return layout.arbor(id - ARBOR_BASE);
    }
    layout.street(id.checked_sub(TREE_BASE)?)
}

#[cfg(test)]
#[path = "plant_pictures_tests.rs"]
mod tests;
