//! (`--car-wheel-master`; CM7 of Docs/CAR-MATERIALS-PLAN.md, section 7.2) The wheels from
//! their records and the tyres' baked tread and sidewall maps.
//!
//! Off by default; off, every shader text is as before, byte for byte, and so is every
//! frame: the shader's additions sit in `// sf:CAR_WHEEL_MASTER+` blocks (look.rs
//! `sf_select` strips them, and keeps them only in modules with `--car-materials`, as
//! `CAR_GLASS`), the `AG_CM7_*` constants they declare are left undeclared (car_records
//! skips them), and the rotor bake is `rotor::bake`. The tyres' maps and table (group 2,
//! 23 and 24) are bound whenever the cars draw with materials, the switch on or off, so
//! a running game can turn the switch on by building its pipelines again, with no
//! restart: off, that is their GPU bytes (about 16 MB, BC7) and their load from the cache
//! (about 15 ms), and nothing reads them. The rotor bake follows the switch at load only:
//! pipelines turned on later keep the off bake's cleared track.
//!
//! On:
//! - The tyres (agents_draw.wgsl `ag_cm7_tyre`): each body the tread list measured
//!   (eo-agents `automotive::treads`, data/vehicle-treads.json) gets its type's sidewall
//!   map, and its tread map where the list lays one on the tread face (`tread_face` "on":
//!   12 bodies today), projected per pixel in the wheel's frame (the fleet has no UV0) by
//!   the measured radii, band, tiles and knots. The maps' hao channels are read too:
//!   R height (the tread's low relief and the wear bars' lift), B void on the tread and
//!   the size code's lettering on the sidewall, A the wear-bar footprint (on
//!   `AG_CM7_TWI_COUNT` tiles a turn, rising `AG_CM7_TWI_MM` over the type's new depth) and
//!   the sidewall ribs. Level of detail 0 takes the normal, the hao channels and the
//!   occlusion, the normal fading out from 15 to 22 m; level 1 the occlusion and hao
//!   channels, from the 4096 map's mip 4 down; level 2 and the box nothing. The maps are
//!   bound from their mip 2 (1024 x 1024, 0.2 mm a texel across a passenger tread) as BC7
//!   where the device has it, built once and kept in the cache (`<cache>/vehicle-treads/`).
//!   A type whose maps are not fetched draws its tyres without them, with one line saying so.
//! - The rubber: car-wheels.json car/tyre/rubber's new colour and roughness, the sidewall
//!   browned toward the bloom by the car's age (a plain per-car input until CM3's car
//!   state lands); the tread's face stays new. With CM3's age layer compiled, the record
//!   tyre lends its role to the brake's for that one call: `car-age.json`'s role vectors
//!   agree between them for every tell but sun fade (0 for brake), so CM3's tyre bloom
//!   does not stack on the records' sidewall-only bloom or brown the tread.
//! - The brakes: the rotor's swept track from 0.57 R in front and 0.653 R behind to
//!   0.984 R (the bake's B channel raw, the shader clearing its own track), its rust the
//!   records' colour at roughness 1, the swept face the records' iron, and a car parked
//!   wet rusts its ring like the hat; a floating caliper (the brake classes without
//!   `front_fixed`, and every rear caliper) is plated or black cast iron with no enamel,
//!   whitening as it ages (car-calipers.json); fixed calipers keep the enamel.
//!
//! Group 2 bindings 23 (the maps: a 12-layer array, type x {tread, sidewall} x {normal,
//! occlusion}) and 24 (the table: `TABLE_WIDTH` RGBA32F texels a row; per model
//! `MODEL_TEXELS` directory texels, then `TYRE_TEXELS` per tyre). With `--car-materials`.

use anyhow::{Context, Result, anyhow};
use eo_agents::automotive::treads::{self, TYPES, TreadState, Treads};
use eo_agents::library::Library;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// (`--car-wheel-master` / `--no-car-wheel-master`; off by default) The wheels from their
/// records and the tyres' maps. Read when the agents attach and their shaders are put together.
pub fn set_car_wheel_master(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// The switch on this thread: a [`with_car_wheel_master`] scope's, else the resident lab's
/// toggle `car_wheel_master` for the side being drawn (`earth_ab --toggle
/// car_wheel_master=1`), else the process's.
pub fn car_wheel_master() -> bool {
    SCOPED.with(|s| s.get()).unwrap_or_else(|| crate::lab::toggle_bool("car_wheel_master", ON.load(Ordering::Relaxed)))
}

/// `f` with the switch set on this thread only (tests build one side's pipelines while
/// other tests run).
pub fn with_car_wheel_master<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = SCOPED.with(|s| s.replace(Some(on)));
    let out = f();
    SCOPED.with(|s| s.set(was));
    out
}

/// The maps' binding in the agents' group 2 (agents_draw.wgsl `ag_cm7_maps`).
pub const MAPS_BINDING: u32 = 23;
/// The table's binding (agents_draw.wgsl `ag_cm7_table`).
pub const TABLE_BINDING: u32 = 24;
/// Texels a row of the table (agents_draw.wgsl `ag_cm7_texel`: `i & 63`, `i >> 6`).
pub const TABLE_WIDTH: usize = 64;
/// A model's texels at `model * MODEL_TEXELS`: (level 0, 1) x (front, rear) as
/// (first, count) of the left wheel's tyres then the right's, then the brakes
/// (front caliper fixed: 1).
pub const MODEL_TEXELS: usize = 5;
/// A tyre's texels: (layer of its type, tread face on, tiles round, tile mm), (axial
/// inboard, outboard, band inboard, outboard), (outer, bead, shoulder inboard, outboard)
/// in mm, (knots, ..), six map knots, then six mesh knots (the last repeated), padding.
pub const TYRE_TEXELS: usize = 8;
/// Knots a tyre carries (the list's most).
pub const KNOTS: usize = 6;
/// The maps' side as bound: the baked 4096 from its mip 2.
pub const MAP_SIZE: usize = 1024;
/// Levels bound: 1024 down to 4 (BC7's block).
pub const MAP_LEVELS: u32 = 9;
/// The wheels in `GpuModel::wheel` order (eo-agents `vehicles::WHEELS`).
const WHEELS: [&str; 4] = ["FL", "FR", "RL", "RR"];
/// Changes with the way the bound levels are made (part of the cache's key).
const MAPS_VERSION: &str = "cm7-wheel-maps-v1";

/// The tyres' table for one library.
#[derive(Debug, Default)]
pub struct Table {
    /// RGBA32F texels, `TABLE_WIDTH` a row (a whole number of rows).
    pub texels: Vec<[f32; 4]>,
    /// Bodies drawn whose tyres the list measured.
    pub bodies: usize,
    /// Tyres with maps (every measured level and wheel).
    pub tyres: usize,
}

/// The table for `lib`'s vehicle bodies: each measured body's brakes, and its tyres where
/// its type's maps are `present` (in `TYPES` order).
pub fn table(lib: &Library, list: &Treads, present: [bool; 3]) -> Result<Table> {
    let models = lib.meta.vehicle_models.values().map(|&m| m as usize + 1).max().unwrap_or(0);
    let mut texels = vec![[0f32; 4]; models * MODEL_TEXELS];
    let records = treads::wheel_records()?;
    let fixed = |brake: &str| {
        records.get(brake).and_then(|r| r.param("front_fixed").ok()).and_then(|p| p.number().ok()).map_or(0.0, |v| if v >= 0.5 { 1.0 } else { 0.0 })
    };
    let (mut bodies, mut tyres) = (0, 0);
    for (id, &m) in &lib.meta.vehicle_models {
        // a body registration refused is not drawn; one outside the tread sets has no row
        let Some(lods) = lib.meta.vehicle_lods.get(id) else { continue };
        // an imported car's own measurements (eo-agents `masks::kit`), else the fleet's list
        let kit = lods.first().and_then(|l| treads::kit_tyres(&l.url).unwrap_or_else(|e| {
            eprintln!("car wheels: {id} draws without its tyres' maps: {e:#}");
            None
        }));
        let Some(b) = kit.as_ref().or_else(|| list.body(lods).ok().flatten()) else { continue };
        let k = TYPES.iter().position(|t| *t == b.kind).with_context(|| format!("{id}: tyre type {}", b.kind))?;
        let base = m as usize * MODEL_TEXELS;
        texels[base + 4] = [fixed(&b.brake), 0.0, 0.0, 0.0];
        bodies += 1;
        if !present[k] {
            continue;
        }
        let tile = list.types.get(&b.kind).and_then(|t| t.tread.tile_length_mm).with_context(|| format!("{}: no tread tile length", b.kind))?;
        let face = if b.tread_face == "on" { 1.0 } else { 0.0 };
        for (lod, l) in b.lods.iter().enumerate().take(2) {
            for (wi, name) in WHEELS.iter().enumerate() {
                let Some(ts) = l.wheels.get(*name).filter(|ts| !ts.is_empty()) else { continue };
                let first = texels.len();
                for t in ts {
                    let n = t.knots_mm.len().min(KNOTS);
                    anyhow::ensure!(n >= 2, "{id} {name}: {n} knots");
                    let (mut map, mut mesh) = ([0f32; KNOTS], [0f32; KNOTS]);
                    for i in 0..KNOTS {
                        let kn = t.knots_mm[i.min(n - 1)];
                        (map[i], mesh[i]) = (kn[0] as f32, kn[1] as f32);
                    }
                    let f = |v: f64| v as f32;
                    texels.push([(k * 4) as f32, face, t.tread_tiles as f32, tile as f32]);
                    texels.push([f(t.axial_mm[0]), f(t.axial_mm[1]), f(t.band_mm[0]), f(t.band_mm[1])]);
                    texels.push([f(t.outer_radius_mm), f(t.bead_radius_mm), f(t.shoulder_radius_mm[0]), f(t.shoulder_radius_mm[1])]);
                    texels.push([n as f32, 0.0, 0.0, 0.0]);
                    texels.push([map[0], map[1], map[2], map[3]]);
                    texels.push([map[4], map[5], mesh[0], mesh[1]]);
                    texels.push([mesh[2], mesh[3], mesh[4], mesh[5]]);
                    texels.push([0.0; 4]);
                    tyres += 1;
                }
                let slot = &mut texels[base + lod * 2 + wi / 2];
                slot[(wi & 1) * 2] = first as f32;
                slot[(wi & 1) * 2 + 1] = ts.len() as f32;
            }
        }
    }
    anyhow::ensure!(texels.len() < 1 << 24, "the tyre table's {} texels pass f32's whole numbers", texels.len());
    texels.resize(texels.len().div_ceil(TABLE_WIDTH).max(1) * TABLE_WIDTH, [0.0; 4]);
    Ok(Table { texels, bodies, tyres })
}

/// The tyres' maps and table as bound (group 2, bindings 23 and 24).
pub(crate) struct WheelMaps {
    maps: wgpu::TextureView,
    table: wgpu::TextureView,
    /// GPU bytes of both.
    pub bytes: u64,
}

impl WheelMaps {
    /// The two bindings' layout entries.
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
        let fs = wgpu::ShaderStages::FRAGMENT;
        let tex = |binding, filterable, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fs,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension, multisampled: false },
            count: None,
        };
        [tex(MAPS_BINDING, true, wgpu::TextureViewDimension::D2Array), tex(TABLE_BINDING, false, wgpu::TextureViewDimension::D2)]
    }

    /// The two bindings' views, for another copy of group 2 (`--car-wear`'s, car_wear.rs).
    pub(crate) fn views(&self) -> [(u32, wgpu::TextureView); 2] {
        [(MAPS_BINDING, self.maps.clone()), (TABLE_BINDING, self.table.clone())]
    }

    /// The two bindings' entries.
    pub(crate) fn entries(&self) -> [wgpu::BindGroupEntry<'_>; 2] {
        [
            wgpu::BindGroupEntry { binding: MAPS_BINDING, resource: wgpu::BindingResource::TextureView(&self.maps) },
            wgpu::BindGroupEntry { binding: TABLE_BINDING, resource: wgpu::BindingResource::TextureView(&self.table) },
        ]
    }
}

/// The repository's root this run (`native/`'s parent).
fn repo_root() -> PathBuf {
    let native = eo_data::native_dir();
    native.parent().map(Path::to_path_buf).unwrap_or(native)
}

/// With `car_materials` (the cars drawn with materials, the switch on or off), the tyres'
/// maps and table for `lib`; None without (no binding, the layouts as before). Maps that
/// are not fetched, or that fail, leave their tyres drawn without them and one line saying so.
pub(crate) fn wheel_maps(d: &wgpu::Device, q: &wgpu::Queue, lib: &Library, car_materials: bool) -> Option<WheelMaps> {
    if !car_materials {
        return None;
    }
    let t0 = std::time::Instant::now();
    let list = match Treads::compiled() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("car wheel master: no tread list ({e:#}); the tyres are drawn without their maps");
            Treads::default()
        }
    };
    let root = treads::root(&repo_root());
    let mut present = [false; 3];
    let mut absent = vec![];
    for (k, kind) in TYPES.iter().enumerate() {
        match list.verify_type(kind, root.as_deref()) {
            Ok(TreadState::Present) => present[k] = true,
            Ok(TreadState::NotFetched) => absent.push(format!("{kind} not fetched")),
            Err(e) => absent.push(format!("{e:#}")),
        }
    }
    let bc = d.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    let (levels, from_cache) = match root.as_deref().filter(|_| present.iter().any(|&p| p)).map(|r| levels(&list, r, present, bc)) {
        Some(Ok(l)) => l,
        Some(Err(e)) => {
            absent.push(format!("the maps could not be read ({e:#})"));
            present = [false; 3];
            (vec![], false)
        }
        None => (vec![], false),
    };
    let table = table(lib, &list, present).unwrap_or_else(|e| {
        eprintln!("car wheel master: the tyre table ({e:#}); the tyres are drawn without their maps");
        Table { texels: vec![[0.0; 4]; TABLE_WIDTH], ..Default::default() }
    });
    let (maps, map_bytes) = upload_maps(d, q, &levels, bc);
    let rows = (table.texels.len() / TABLE_WIDTH) as u32;
    let tt = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("car-wheel-table"),
        size: wgpu::Extent3d { width: TABLE_WIDTH as u32, height: rows, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    q.write_texture(
        tt.as_image_copy(),
        bytemuck::cast_slice(&table.texels),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(TABLE_WIDTH as u32 * 16), rows_per_image: Some(rows) },
        wgpu::Extent3d { width: TABLE_WIDTH as u32, height: rows, depth_or_array_layers: 1 },
    );
    let bytes = map_bytes + table.texels.len() as u64 * 16;
    let kinds: Vec<&str> = TYPES.iter().zip(present).filter(|(_, p)| *p).map(|(k, _)| *k).collect();
    eprintln!(
        "car wheel master ({}): tyre maps of {} bound ({} bodies measured, {} tyres mapped; {} bytes, {:.1} MB {}, {} in {:.0} ms){}",
        if car_wheel_master() { "on" } else { "off, bound for the lab" },
        if kinds.is_empty() { "no type".to_string() } else { kinds.join(", ") },
        table.bodies,
        table.tyres,
        bytes,
        bytes as f64 / 1048576.0,
        if bc { "BC7" } else { "RGBA8" },
        if from_cache { "from the cache" } else { "built" },
        t0.elapsed().as_secs_f64() * 1e3,
        if absent.is_empty() { String::new() } else { format!("; drawn without maps: {}", absent.join("; ")) },
    );
    Some(WheelMaps { maps, table: tt.create_view(&Default::default()), bytes })
}

/// The bound levels of the twelve layers (type x part x map), 1024 down to 4, as BC7 (`bc`)
/// or RGBA8, from the cache or built (and cached). A type not `present` has flat layers.
fn levels(list: &Treads, root: &Path, present: [bool; 3], bc: bool) -> Result<(Vec<Vec<Vec<u8>>>, bool)> {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(format!("{MAPS_VERSION} {MAP_SIZE} {MAP_LEVELS} bc{bc}"));
    for (k, kind) in TYPES.iter().enumerate() {
        let t = list.types.get(*kind).with_context(|| format!("{kind}: not listed"))?;
        for (f, _) in t.files() {
            h.update(if present[k] { f.sha256.as_bytes() } else { b"absent" });
        }
    }
    let key: String = h.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect();
    let path = eo_assets::default_cache_dir().join("vehicle-treads").join(format!("maps-{key}.bin"));
    let sizes: Vec<usize> = (0..MAP_LEVELS).map(|l| level_bytes(MAP_SIZE >> l, bc)).collect();
    let layer_bytes: usize = sizes.iter().sum();
    if let Ok(raw) = std::fs::read(&path)
        && raw.len() == layer_bytes * 12
    {
        let out = raw
            .chunks_exact(layer_bytes)
            .map(|layer| {
                let mut at = 0;
                sizes.iter().map(|&n| (layer[at..at + n].to_vec(), at += n).0).collect()
            })
            .collect();
        return Ok((out, true));
    }
    let mut out: Vec<Vec<Vec<u8>>> = vec![];
    for (k, kind) in TYPES.iter().enumerate() {
        let t = list.types.get(*kind).with_context(|| format!("{kind}: not listed"))?;
        let files = t.files();
        let built: Vec<Result<Vec<Vec<u8>>>> = std::thread::scope(|s| {
            let jobs: Vec<_> = files
                .iter()
                .enumerate()
                .map(|(i, (f, _))| {
                    let normal = i % 2 == 0;
                    s.spawn(move || -> Result<Vec<Vec<u8>>> {
                        let rgba = if present[k] {
                            let bytes = f.read(root)?;
                            let (w, hgt, rgba) = eo_agents::packed_glb::decode_png_rgba(&bytes).with_context(|| f.path.clone())?;
                            anyhow::ensure!(w as usize == treads::TREAD_SIZE as usize && hgt == w, "{}: {w} x {hgt}", f.path);
                            shrink(&rgba, w as usize, w as usize / MAP_SIZE, normal)
                        } else {
                            let flat: [u8; 4] = if normal { [128, 128, 255, 255] } else { [255, 255, 0, 0] };
                            flat.repeat(MAP_SIZE * MAP_SIZE)
                        };
                        let mut chain = vec![rgba];
                        while chain.len() < MAP_LEVELS as usize {
                            let side = MAP_SIZE >> (chain.len() - 1);
                            chain.push(shrink(chain.last().unwrap(), side, 2, normal));
                        }
                        Ok(if bc { chain.iter().enumerate().map(|(l, c)| eo_assets::bc::bc7_rgba(c, (MAP_SIZE >> l) as u32, (MAP_SIZE >> l) as u32)).collect() } else { chain })
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap_or_else(|_| Err(anyhow!("a tread map thread panicked")))).collect()
        });
        for b in built {
            out.push(b?);
        }
    }
    if let Some(dir) = path.parent() {
        let all: Vec<u8> = out.iter().flatten().flatten().copied().collect();
        if let Err(e) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&path, &all)) {
            eprintln!("car wheel master: could not keep the tyre maps in {} ({e})", path.display());
        }
    }
    Ok((out, false))
}

fn level_bytes(side: usize, bc: bool) -> usize {
    if bc { (side / 4).max(1) * (side / 4).max(1) * 16 } else { side * side * 4 }
}

/// `rgba` (`side` x `side`) shrunk by `f` (a box of f x f texels): a normal map's vectors
/// averaged and renormalised, other maps' channels averaged.
fn shrink(rgba: &[u8], side: usize, f: usize, normal: bool) -> Vec<u8> {
    let n = side / f;
    let mut out = vec![0u8; n * n * 4];
    let inv = 1.0 / (f * f) as f32;
    for y in 0..n {
        for x in 0..n {
            let mut acc = [0f32; 4];
            for j in 0..f {
                let row = ((y * f + j) * side + x * f) * 4;
                for i in 0..f {
                    let p = &rgba[row + i * 4..row + i * 4 + 4];
                    for c in 0..4 {
                        acc[c] += if normal && c < 3 { p[c] as f32 / 127.5 - 1.0 } else { p[c] as f32 };
                    }
                }
            }
            let o = &mut out[(y * n + x) * 4..(y * n + x) * 4 + 4];
            if normal {
                let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt().max(1e-6);
                for c in 0..3 {
                    o[c] = ((acc[c] / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                }
                o[3] = 255;
            } else {
                for c in 0..4 {
                    o[c] = (acc[c] * inv).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

/// The maps' array (12 layers; one texel a layer when there are none) and its GPU bytes.
fn upload_maps(d: &wgpu::Device, q: &wgpu::Queue, levels: &[Vec<Vec<u8>>], bc: bool) -> (wgpu::TextureView, u64) {
    let (side, count) = if levels.is_empty() { (1, 1) } else { (MAP_SIZE as u32, MAP_LEVELS) };
    let format = if bc && !levels.is_empty() { wgpu::TextureFormat::Bc7RgbaUnorm } else { wgpu::TextureFormat::Rgba8Unorm };
    let t = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("car-wheel-tyre-maps"),
        size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 12 },
        mip_level_count: count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = 0u64;
    for layer in 0..12u32 {
        for level in 0..count {
            let s = (side >> level).max(1);
            let flat = [128u8, 128, 255, 255];
            let data: &[u8] = match levels.get(layer as usize) {
                Some(l) => &l[level as usize],
                None => &flat,
            };
            let (row, rows) = if format == wgpu::TextureFormat::Bc7RgbaUnorm { (s.div_ceil(4) * 16, s.div_ceil(4)) } else { (s * 4, s) };
            q.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: level, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(rows) },
                wgpu::Extent3d { width: s, height: s, depth_or_array_layers: 1 },
            );
            bytes += data.len() as u64;
        }
    }
    (t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }), bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn car_wheel_master_is_off_by_default_and_scoped() {
        assert!(!car_wheel_master());
        assert!(with_car_wheel_master(true, car_wheel_master));
        assert!(!car_wheel_master());
    }

    /// The box filter keeps a flat normal flat and averages the other maps' channels.
    #[test]
    fn car_wheel_maps_shrink_keeps_flat_normals_and_averages() {
        let flat = [128u8, 128, 255, 255].repeat(16);
        assert_eq!(shrink(&flat, 4, 2, true), [128u8, 128, 255, 255].repeat(4));
        let hao: Vec<u8> = (0..16).flat_map(|i| [if i % 2 == 0 { 0 } else { 255 }, 255, 0, 10]).collect();
        let s = shrink(&hao, 4, 4, false);
        assert_eq!(s, vec![128, 255, 0, 10]);
        // a tilted normal stays unit length after averaging with a flat one
        let mixed: Vec<u8> = [[128u8, 128, 255, 255], [255, 128, 128, 255]].iter().cycle().take(4).flatten().copied().collect();
        let o = shrink(&mixed, 2, 2, true);
        let v: Vec<f32> = o[..3].iter().map(|&c| c as f32 / 127.5 - 1.0).collect();
        assert!(((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() - 1.0).abs() < 0.02, "{o:?}");
    }

    #[test]
    fn car_wheel_maps_levels_are_block_sized() {
        assert_eq!(level_bytes(1024, true), 1024 * 1024);
        assert_eq!(level_bytes(4, true), 16);
        assert_eq!(level_bytes(4, false), 64);
        assert_eq!(MAP_SIZE >> (MAP_LEVELS - 1), 4);
    }

    /// The tyre masks' constants (the wear bars and each type's new tread depth) are the
    /// wheels' records' values, and the masks and the bloom guard are in the switch's
    /// `// sf:CAR_WHEEL_MASTER+` blocks only (off: every line stripped).
    #[test]
    fn car_wheel_master_tyre_masks_are_recorded_and_behind_the_switch() {
        use crate::look::{ShaderFeatures, sf_select, with_shader_features};
        let raw = include_str!("agents_draw.wgsl");
        let set = treads::wheel_records().unwrap();
        for name in [
            "AG_CM7_TWI_MM",
            "AG_CM7_TWI_COUNT",
            "AG_CM7_TREAD_DEPTH_PASSENGER",
            "AG_CM7_TREAD_DEPTH_LIGHT_TRUCK",
            "AG_CM7_TREAD_DEPTH_BUS_TRUCK",
        ] {
            let line = raw.lines().find(|l| l.starts_with(&format!("const {name}: f32 = "))).unwrap_or_else(|| panic!("{name}: declared in agents_draw.wgsl"));
            let value: f32 = line.split('=').nth(1).unwrap().trim().trim_end_matches(';').parse().unwrap();
            let (_, _, param) = set.shader_constants().find(|(w, _, _)| *w == name).unwrap_or_else(|| panic!("{name}: no car-wheels.json record"));
            assert_eq!(value.to_bits(), (param.number().unwrap() as f32).to_bits(), "{name}: the shader's value is its record's");
        }
        let features = ShaderFeatures { car_materials: true, ..ShaderFeatures::NONE };
        for (on, kept) in [(false, false), (true, true)] {
            let src = with_car_wheel_master(on, || with_shader_features(features, || sf_select(raw)));
            for needle in ["fn ag_cm7_tyre(", "AG_CM7_TWI_MM", "ag_cm7_bloom_guard", "cm7.ink", "cm7.rib"] {
                assert_eq!(src.contains(needle), kept, "switch {on}: {needle}");
            }
        }
    }

    /// The bloom guard lends CM3's age layer the brake role: `car-age.json`'s role vectors
    /// must match the tyre's for every tell except sun fade, which is 0 for the brake (no
    /// `AG_WEAR_TYRE_BLOOM` mixed over the records' rubber).
    #[test]
    fn car_wheel_master_bloom_guard_keeps_cm3_tyre_dirt_without_bloom() {
        let set = eo_assets::material_record::RecordSet::parse(eo_agents::automotive::wear::CAR_AGE).unwrap();
        let roles = set.get("car/wear/roles").unwrap();
        for tell in ["dust", "film", "spots", "prints", "swirls", "chips", "dings", "clearcoat", "mask_trust"] {
            let v = roles.param(tell).unwrap().value.components().unwrap();
            assert_eq!(v.len(), 16, "{tell}: a role vector");
            assert_eq!(v[3], v[12], "{tell}: the brake role's weight equals the tyre's");
        }
        let fade = roles.param("sun_fade").unwrap().value.components().unwrap();
        assert_eq!(fade[3], 1.0, "the old CM3 tyre bloom");
        assert_eq!(fade[12], 0.0, "no CM3 bloom under the wheels' records");
    }
}
