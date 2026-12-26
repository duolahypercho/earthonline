//! The assets of an A/B side: `"assets": {"<path in the tree>": "<file drawn in its place>"}`.
//! Between two sides only these are swapped in the running game; the engine's own come back
//! after the job (`end`), whether it ended well, failed or panicked. A swap builds no pipeline
//! (`Built` in lab.rs leaves assets out).
//!
//! What swaps live: a source file of a CC0 scanned set (eo-assets `cc0`). Its set is cooked
//! again with the file in its place (on a worker, before the job holds the game), both
//! versions are kept on the GPU for the job, and a change of side copies one of them into the
//! set's texture array layer and writes its rows of the layer and material tables. Every other
//! file is named in the answer as NOT measured, with the reason.

use anyhow::{Context, Result, anyhow, ensure};
use eo_assets::cc0 as ac;
use eo_render::cc0 as rc;
use eo_render::{GpuContext, Renderer, wgpu};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A side's assets: a path in the tree, and the file drawn in its place.
pub type Swaps = BTreeMap<String, PathBuf>;

/// Read a side's `"assets"`: relative paths in the tree, absolute files.
pub fn parse(v: Option<&serde_json::Value>) -> Result<Swaps> {
    let mut out = Swaps::new();
    let Some(v) = v.filter(|v| !v.is_null()) else { return Ok(out) };
    let o = v.as_object().context("\"assets\" is an object: {\"<path in the tree>\": \"<file>\"}")?;
    ensure!(o.len() <= 64, "at most 64 assets a side");
    for (path, file) in o {
        let rel = Path::new(path);
        ensure!(
            !path.is_empty() && path.len() <= 512 && rel.components().all(|c| matches!(c, std::path::Component::Normal(_))),
            "asset {path:?}: a relative path in the tree, without .."
        );
        let file = PathBuf::from(file.as_str().with_context(|| format!("asset {path}: the file in its place is a path"))?);
        ensure!(file.is_absolute(), "asset {path}: give the file in its place as an absolute path");
        out.insert(path.clone(), file);
    }
    Ok(out)
}

/// Where a file of the tree is drawn from in the running game.
#[derive(Clone, Copy, Debug)]
pub enum Place {
    /// A source file of a CC0 set: the set's array (kind) and layer.
    Cc0 { kind: ac::SetKind, layer: u32, def: ac::SetDef },
    /// No live swap: why.
    Fixed(&'static str),
}

/// The manifest's path of a CC0 source file given as a path in the tree (`external/cc0/...`,
/// or under `EO_CC0_ROOT`).
fn cc0_file(repo: &Path, cc0_root: Option<&Path>, path: &str) -> Option<String> {
    let abs = repo.join(path);
    let under = |root: &Path| {
        abs.strip_prefix(root).ok().map(Path::to_path_buf).or_else(|| {
            let (a, r) = (abs.canonicalize().ok()?, root.canonicalize().ok()?);
            a.strip_prefix(r).ok().map(Path::to_path_buf)
        })
    };
    let rel = cc0_root.and_then(under).or_else(|| path.strip_prefix("external/cc0/").map(PathBuf::from))?;
    Some(rel.to_string_lossy().into_owned())
}

pub fn place(repo: &Path, cc0_root: Option<&Path>, path: &str) -> (Place, Option<String>) {
    if let Some(rel) = cc0_file(repo, cc0_root, path) {
        let man = ac::Cc0Manifest::get();
        let Some(asset) = man.assets.iter().find(|a| a.files.iter().any(|f| f.path == rel && f.role != "archive")) else {
            return (Place::Fixed("a file under the CC0 folder that no set of the manifest reads"), None);
        };
        return match rc::all_sets().into_iter().find(|(_, _, d)| d.id == asset.id) {
            Some((kind, layer, def)) => (Place::Cc0 { kind, layer, def }, Some(rel)),
            None => (Place::Fixed("a CC0 scan no set of this launch draws (its switch is off)"), None),
        };
    }
    let lower = path.to_ascii_lowercase();
    let dir = |d: &[&str]| d.iter().any(|d| lower.starts_with(&format!("public/assets/{d}/")));
    let why = if lower.ends_with(".wgsl") {
        "a shader: give it as a worktree's shader edit, not as an asset"
    } else if dir(&["street-props", "street-signs", "street-signals", "signal-poles", "vegetation", "boats", "park-heroes"]) {
        "the props and trees library is cooked whole into one set of GPU buffers and texture arrays (eo-render props_lib.rs PropLibrary): one model of it changes only with a restart"
    } else if dir(&["vehicles", "characters", "animals", "bicycles", "trains", "props"]) {
        "the agent library (cars, people, animals) is cooked whole into one .eoal (eo-agents library.rs): one model of it changes only with a restart"
    } else {
        "this kind of file is read when the world loads; nothing swaps it live"
    };
    (Place::Fixed(why), None)
}

/// A cooked replacement: the set's id and, per replaced file, its manifest path, the file, its size and time.
type Key = (String, Vec<(String, PathBuf, u64, u128)>);

enum Cook {
    Running,
    Done(Result<Arc<ac::CookedSet>, String>),
}

/// One version of one layer on the GPU: its three maps (every mip) and its layer-table rows.
struct Version {
    maps: [wgpu::Texture; 3],
    rows: [[f32; 4]; 3],
}

/// A layer some side of this job swaps: the engine's own version, and the sides'.
struct Held {
    kind: ac::SetKind,
    layer: u32,
    own: Version,
    versions: Vec<Version>,
    /// What the layer holds now: None the engine's own, else a version.
    now: Option<usize>,
}

/// What a side draws: per held layer the version (None: the engine's own), and its tables.
struct SideSet {
    swaps: Swaps,
    pick: Vec<Option<usize>>,
    mats: Vec<[f32; 4]>,
    layers: Vec<[f32; 4]>,
}

#[derive(Default)]
pub struct Assets {
    repo: Option<PathBuf>,
    cc0_root: Option<PathBuf>,
    cooked: Arc<Mutex<HashMap<Key, (Cook, Instant)>>>,
    held: Vec<Held>,
    sides: Vec<SideSet>,
    /// The engine's own tables, as read back when the job began.
    own_tables: Option<(Vec<[f32; 4]>, Vec<[f32; 4]>)>,
    tables_now: Option<usize>,
    used: Vec<Key>,
}

/// What `begin` found: the answer's warnings, and how many layers swap live.
pub struct Begun {
    pub warnings: Vec<String>,
    pub live: usize,
}

impl Assets {
    pub fn new() -> Self {
        Self { repo: eo_data::DataPaths::discover().ok().map(|p| p.repo_root), cc0_root: ac::root(), ..Default::default() }
    }

    /// A side's CC0 sets, each with the files it replaces; the files that do not swap live, with why.
    fn sets(&self, swaps: &Swaps) -> (BTreeMap<(u8, u32), (ac::SetDef, BTreeMap<String, PathBuf>)>, Vec<(String, &'static str)>) {
        let (mut sets, mut fixed) = (BTreeMap::new(), vec![]);
        let Some(repo) = &self.repo else {
            return (sets, swaps.keys().map(|p| (p.clone(), "the engine does not know its own tree")).collect());
        };
        for (path, file) in swaps {
            match place(repo, self.cc0_root.as_deref(), path) {
                (Place::Cc0 { kind, layer, def }, Some(rel)) => {
                    let e = sets.entry((kind as u8, layer)).or_insert_with(|| (def, BTreeMap::new()));
                    e.1.insert(rel, file.clone());
                }
                (Place::Fixed(why), _) => fixed.push((path.clone(), why)),
                (Place::Cc0 { .. }, None) => fixed.push((path.clone(), "not found in the CC0 manifest")),
            }
        }
        (sets, fixed)
    }

    fn key(def: &ac::SetDef, files: &BTreeMap<String, PathBuf>) -> Result<Key> {
        let mut v = vec![];
        for (rel, file) in files {
            let m = std::fs::metadata(file).with_context(|| format!("the file in place of {rel}: {}", file.display()))?;
            ensure!(m.is_file(), "{} is not a file", file.display());
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
            v.push((rel.clone(), file.clone(), m.len(), t));
        }
        Ok((def.id.to_string(), v))
    }

    /// Cook, on worker threads, the sets the sides of a waiting job replace. True when there is
    /// nothing left to cook for them (a failed cook too: the job's run reports it).
    pub fn prepare(&mut self, sides: &[&Swaps]) -> bool {
        let Some(root) = self.cc0_root.clone() else { return true };
        let mut all = true;
        let mut cooked = self.cooked.lock().unwrap_or_else(|e| e.into_inner());
        // (a job that left the queue leaves its cooks behind: dropped after ten minutes)
        cooked.retain(|_, (c, t)| matches!(c, Cook::Running) || t.elapsed() < Duration::from_secs(600));
        for side in sides {
            for (def, files) in self.sets(side).0.into_values() {
                let Ok(key) = Self::key(&def, &files) else { continue };
                match cooked.get_mut(&key) {
                    Some((Cook::Done(_), t)) => *t = Instant::now(),
                    Some((Cook::Running, _)) => all = false,
                    None => {
                        all = false;
                        cooked.insert(key.clone(), (Cook::Running, Instant::now()));
                        let (map, root) = (self.cooked.clone(), root.clone());
                        let spawned = std::thread::Builder::new().name("eo-lab-asset-cook".into()).spawn(move || {
                            eo_render::hitch::worker_started();
                            let t = Instant::now();
                            let r = std::panic::catch_unwind(|| ac::cook_replacing(&root, &def, &files))
                                .unwrap_or_else(|_| Err(anyhow!("the cook panicked")))
                                .map(Arc::new)
                                .map_err(|e| format!("{}: {e:#}", def.id));
                            eprintln!("live A/B: {} cooked with {} replaced files in {:.1} s", def.id, files.len(), t.elapsed().as_secs_f64());
                            map.lock().unwrap_or_else(|e| e.into_inner()).insert(key, (Cook::Done(r), Instant::now()));
                        });
                        if spawned.is_err() {
                            return true; // (the run cooks it then)
                        }
                    }
                }
            }
        }
        all
    }

    /// A cooked replacement: the worker's, else cooked here.
    fn cooked(&mut self, def: &ac::SetDef, files: &BTreeMap<String, PathBuf>) -> Result<Arc<ac::CookedSet>> {
        let key = Self::key(def, files)?;
        self.used.push(key.clone());
        let t = Instant::now();
        loop {
            let mut map = self.cooked.lock().unwrap_or_else(|e| e.into_inner());
            match map.get(&key) {
                Some((Cook::Done(r), _)) => return r.clone().map_err(|e| anyhow!(e)),
                Some((Cook::Running, _)) if t.elapsed() < Duration::from_secs(600) => {}
                _ => {
                    let root = self.cc0_root.clone().context("no CC0 folder")?;
                    let set = Arc::new(ac::cook_replacing(&root, def, files)?);
                    map.insert(key, (Cook::Done(Ok(set.clone())), Instant::now()));
                    return Ok(set);
                }
            }
            drop(map);
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Before a job: the engine's own versions of every layer a side swaps, and each side's,
    /// on the GPU. Nothing is drawn differently until `apply`.
    pub fn begin(&mut self, ctx: &GpuContext, renderer: &Renderer, base: &Swaps, new: &Swaps) -> Result<Begun> {
        self.end(ctx, renderer)?;
        let mut warnings = vec![];
        let live_why = if !renderer.cc0.is_on() {
            Some("the CC0 sets are not on in this game (still loading, or off)")
        } else if eo_render::virtual_texture::enabled() {
            Some("virtual texture packs use immutable verified pages for this launch")
        } else if eo_render::pbr_pipeline::texture_stream() {
            Some("with --texture-stream the sets move between pool slots, which this swap does not follow")
        } else {
            None
        };
        let mut per_side = vec![];
        for (label, swaps) in [("base", base), ("new", new)] {
            let (sets, fixed) = self.sets(swaps);
            for (path, why) in fixed {
                warnings.push(format!("NOT measured: {path} ({label} side): {why}"));
            }
            if let Some(why) = live_why {
                for files in sets.values() {
                    for rel in files.1.keys() {
                        warnings.push(format!("NOT measured: {rel} ({label} side): {why}"));
                    }
                }
                per_side.push((swaps.clone(), BTreeMap::new()));
                continue;
            }
            if eo_render::pbr_pipeline::detail_layer() {
                for (def, _) in sets.values() {
                    if ac::DETAIL_SOURCES.contains(&def.id) {
                        warnings.push(format!("NOT measured: the --detail-layer copy of {} ({label} side) keeps the engine's", def.id));
                    }
                }
            }
            per_side.push((swaps.clone(), sets));
        }
        if per_side.iter().all(|(_, s)| s.is_empty()) {
            return Ok(Begun { warnings, live: 0 });
        }
        let (mats_buf, layers_buf) = renderer.cc0.table_buffers().context("the CC0 tables are not attached")?;
        let read = |b: &wgpu::Buffer| -> Result<Vec<[f32; 4]>> {
            let tmp = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("lab-asset-table-read"), size: b.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(b, 0, &tmp, 0, b.size());
            eo_render::pace::submit(&ctx.queue, [enc.finish()]);
            Ok(bytemuck::pod_collect_to_vec(&eo_render::read_mapped(ctx, &tmp)?))
        };
        let (own_mats, own_layers) = (read(mats_buf)?, read(layers_buf)?);
        // the engine's own version of every layer a side swaps
        let mut layers: Vec<(u8, u32)> = per_side.iter().flat_map(|(_, s)| s.keys().copied()).collect();
        layers.sort();
        layers.dedup();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        for &(kind, layer) in &layers {
            let kind = if kind == ac::SetKind::Material as u8 { ac::SetKind::Material } else { ac::SetKind::Decal };
            let arrays = arrays(renderer, kind)?;
            let row = row_of(kind, layer);
            let own = Version { maps: snapshot(&ctx.device, &mut enc, arrays, layer), rows: table_rows(&own_layers, row)? };
            self.held.push(Held { kind, layer, own, versions: vec![], now: None });
        }
        eo_render::pace::submit(&ctx.queue, [enc.finish()]);
        for (swaps, sets) in per_side {
            let mut pick = vec![None; self.held.len()];
            let (mut mats, mut layer_rows) = (own_mats.clone(), own_layers.clone());
            for ((_, layer), (def, files)) in sets {
                let set = self.cooked(&def, &files)?;
                let h = self.held.iter().position(|h| h.layer == layer && h.kind == def.kind).expect("held above");
                let arrays = arrays(renderer, def.kind)?;
                ensure!(
                    set.res == arrays[0].width() && set.maps.iter().all(|m| m.len() as u32 == arrays[0].mip_level_count()),
                    "{}: cooked at {} px with {} mips, the game's array is {} px with {}",
                    def.id, set.res, set.maps[0].len(), arrays[0].width(), arrays[0].mip_level_count()
                );
                let info = rc::LayerInfo::from_set(&set);
                let own = info_of(&self.held[h].own.rows);
                let mut rows = match def.kind {
                    ac::SetKind::Material => rc::layer_table_with_residency(&[info], &[], None),
                    ac::SetKind::Decal => rc::layer_table_with_residency(&[], &[info], None),
                };
                rows[1][3] = self.held[h].own.rows[1][3];
                let rows: [[f32; 4]; 3] = [rows[0], rows[1], rows[2]];
                let at = row_of(def.kind, layer);
                layer_rows[at..at + 3].copy_from_slice(&rows);
                if def.kind == ac::SetKind::Material {
                    patch_mats(&mut mats, layer, &own, &info);
                }
                let maps = upload(&ctx.device, &ctx.queue, arrays, &set);
                self.held[h].versions.push(Version { maps, rows });
                pick[h] = Some(self.held[h].versions.len() - 1);
            }
            self.sides.push(SideSet { swaps, pick, mats, layers: layer_rows });
        }
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
        self.own_tables = Some((own_mats, own_layers));
        let live = self.held.len();
        eprintln!("live A/B: {live} asset layers held on the GPU for this job");
        Ok(Begun { warnings, live })
    }

    /// Put `swaps` in force: each held layer gets that side's version, or the engine's own.
    pub fn apply(&mut self, ctx: &GpuContext, renderer: &Renderer, swaps: &Swaps) -> Result<()> {
        if self.held.is_empty() {
            return Ok(());
        }
        let side = self.sides.iter().position(|s| &s.swaps == swaps);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let mut copied = 0;
        for (i, h) in self.held.iter_mut().enumerate() {
            let want = side.and_then(|s| self.sides[s].pick[i]);
            if want == h.now {
                continue;
            }
            let v = want.map_or(&h.own, |k| &h.versions[k]);
            put(&mut enc, &v.maps, arrays(renderer, h.kind)?, h.layer);
            renderer.cc0.clear_height_max(&ctx.queue); // (`--hex-weight-skip`) other texels now
            h.now = want;
            copied += 1;
        }
        if self.tables_now != side {
            let (mats, layers) = match side {
                Some(s) => (&self.sides[s].mats, &self.sides[s].layers),
                None => self.own_tables.as_ref().map(|(m, l)| (m, l)).context("no tables")?,
            };
            anyhow::ensure!(renderer.cc0_write_tables(&ctx.queue, bytemuck::cast_slice(mats), bytemuck::cast_slice(layers)), "the CC0 tables are not attached");
            self.tables_now = side;
            copied += 1;
        }
        if copied > 0 {
            eo_render::pace::submit(&ctx.queue, [enc.finish()]);
        }
        Ok(())
    }

    /// After a job, whatever happened: the engine's own layers and tables, the job's copies freed.
    pub fn end(&mut self, ctx: &GpuContext, renderer: &Renderer) -> Result<()> {
        let restored = self.apply(ctx, renderer, &Swaps::new());
        let done = ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"));
        self.held.clear();
        self.sides.clear();
        self.own_tables = None;
        self.tables_now = None;
        let mut map = self.cooked.lock().unwrap_or_else(|e| e.into_inner());
        for k in self.used.drain(..) {
            map.remove(&k);
        }
        restored.and(done.map(|_| ()))
    }

    /// The layers this job swaps, for its answer.
    pub fn report(&self) -> serde_json::Value {
        serde_json::json!(self.held.iter().map(|h| serde_json::json!({ "kind": format!("{:?}", h.kind), "layer": h.layer, "versions": h.versions.len() })).collect::<Vec<_>>())
    }
}

/// The three arrays a set of `kind` is drawn from.
fn arrays(r: &Renderer, kind: ac::SetKind) -> Result<[&wgpu::Texture; 3]> {
    let base: u8 = if kind == ac::SetKind::Material { 0 } else { 3 };
    let a = |k: u8| r.cc0.array(base + k).context("the CC0 arrays are not attached");
    Ok([a(0)?, a(1)?, a(2)?])
}

/// A layer's first row in the layer table: the material layers, then the decal layers.
fn row_of(kind: ac::SetKind, layer: u32) -> usize {
    rc::LAYER_VEC4 * (layer as usize + if kind == ac::SetKind::Decal { rc::material_layers() } else { 0 })
}

fn table_rows(table: &[[f32; 4]], at: usize) -> Result<[[f32; 4]; 3]> {
    let r = table.get(at..at + 3).context("layer past the layer table")?;
    Ok([r[0], r[1], r[2]])
}

/// The measures a layer's rows carry (`layer_table_with_residency`).
fn info_of(rows: &[[f32; 4]; 3]) -> rc::LayerInfo {
    rc::LayerInfo { mean_rgb: [rows[0][0], rows[0][1], rows[0][2]], mean_rough: rows[1][0], mean_ao: rows[1][1], mean_height: rows[1][2], size_m: [rows[2][2], rows[2][3]] }
}

/// The material table as `rc::material_table` would write it with `new` in place of `old` at
/// `layer`: the multipliers keep each material's mean colour, the repeats follow the set's size.
/// (A multiplier clamped at 0.02 or 50 before stays near it.)
pub fn patch_mats(mats: &mut [[f32; 4]], layer: u32, old: &rc::LayerInfo, new: &rc::LayerInfo) {
    let l = layer as f32;
    for m in mats.chunks_exact_mut(rc::MAT_VEC4) {
        let mode = (m[1][3].max(0.0) as u32) & 0xf;
        if !(rc::MODE_PAINTED..=rc::MODE_SAND).contains(&mode) {
            continue;
        }
        let ratio = |k: usize| {
            if mode == rc::MODE_PAINTED { old.luma().max(1e-3) / new.luma().max(1e-3) } else { old.mean_rgb[k].max(1e-3) / new.mean_rgb[k].max(1e-3) }
        };
        let scale = |row: &mut [f32; 4]| (0..3).for_each(|k| row[k] = (row[k] * ratio(k)).clamp(0.02, 50.0));
        let su = old.size_m[0].max(0.01) / new.size_m[0].max(0.01);
        let sv = old.size_m[1].max(0.01) / new.size_m[1].max(0.01);
        let b = (m[0][1] >= 0.0).then_some(m[0][1]);
        if m[0][0] == l {
            scale(&mut m[1]);
            m[0][2] *= su;
            m[0][3] *= sv;
            if b.is_none() {
                scale(&mut m[2]);
            }
        }
        if b == Some(l) {
            scale(&mut m[2]);
            m[3][3] *= su;
        }
    }
}

fn map_texture(d: &wgpu::Device, like: &wgpu::Texture, label: &str) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: like.width(), height: like.height(), depth_or_array_layers: 1 },
        mip_level_count: like.mip_level_count(),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: like.format(),
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn copy_layer(enc: &mut wgpu::CommandEncoder, from: (&wgpu::Texture, u32), to: (&wgpu::Texture, u32)) {
    fn at(t: &wgpu::Texture, mip: u32, z: u32) -> wgpu::TexelCopyTextureInfo<'_> {
        wgpu::TexelCopyTextureInfo { texture: t, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z }, aspect: wgpu::TextureAspect::All }
    }
    for mip in 0..from.0.mip_level_count() {
        let w = (from.0.width() >> mip).max(1);
        enc.copy_texture_to_texture(at(from.0, mip, from.1), at(to.0, mip, to.1), wgpu::Extent3d { width: w, height: w, depth_or_array_layers: 1 });
    }
}

/// A copy of `layer` of each array (every mip).
pub fn snapshot(d: &wgpu::Device, enc: &mut wgpu::CommandEncoder, arrays: [&wgpu::Texture; 3], layer: u32) -> [wgpu::Texture; 3] {
    arrays.map(|a| {
        let t = map_texture(d, a, "lab-asset-own");
        copy_layer(enc, (a, layer), (&t, 0));
        t
    })
}

/// A cooked set's maps as textures shaped like `arrays`' layers.
pub fn upload(d: &wgpu::Device, q: &wgpu::Queue, arrays: [&wgpu::Texture; 3], set: &ac::CookedSet) -> [wgpu::Texture; 3] {
    let mut k = 0;
    arrays.map(|a| {
        let t = map_texture(d, a, "lab-asset-side");
        for (mip, data) in set.maps[k].iter().enumerate() {
            let w = (a.width() >> mip).max(4);
            q.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: mip as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(w / 4) },
                wgpu::Extent3d { width: w, height: w, depth_or_array_layers: 1 },
            );
        }
        k += 1;
        t
    })
}

/// One version into `layer` of the arrays.
pub fn put(enc: &mut wgpu::CommandEncoder, maps: &[wgpu::Texture; 3], arrays: [&wgpu::Texture; 3], layer: u32) {
    for (m, a) in maps.iter().zip(arrays) {
        copy_layer(enc, (m, 0), (a, layer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
    }

    #[test]
    fn a_cc0_scan_is_found_by_its_path_and_other_files_say_why_not() {
        let repo = repo();
        let root = repo.join("external/cc0");
        let (p, rel) = place(&repo, Some(&root), "external/cc0/polyhaven/worn_asphalt/worn_asphalt_diff_4k.jpg");
        assert!(matches!(p, Place::Cc0 { kind: ac::SetKind::Material, layer: 17, .. }), "{p:?}");
        assert_eq!(rel.as_deref(), Some("polyhaven/worn_asphalt/worn_asphalt_diff_4k.jpg"));
        // the same under a root given elsewhere
        let (p, _) = place(&repo, Some(Path::new("/elsewhere/cc0")), "external/cc0/ambientcg/ManholeCover001/x/ManholeCover001_1K-JPG_Color.jpg");
        assert!(matches!(p, Place::Cc0 { kind: ac::SetKind::Decal, layer: 1, .. }), "{p:?}");
        for (path, says) in [
            ("external/cc0/polyhaven/worn_asphalt/worn_asphalt_diff_2k.jpg", "no set"),
            ("public/assets/street-props/palm-v2.glb", "props and trees library"),
            ("public/assets/vehicles/sedan.glb", "agent library"),
            ("public/assets/facade-detail-v1.jpg", "when the world loads"),
        ] {
            match place(&repo, Some(&root), path).0 {
                Place::Fixed(why) => assert!(why.contains(says), "{path}: {why}"),
                p => panic!("{path}: {p:?}"),
            }
        }
    }

    #[test]
    fn a_sides_assets_are_relative_paths_and_absolute_files() {
        let ok = parse(Some(&serde_json::json!({"external/cc0/a.jpg": "/tmp/a.jpg"}))).unwrap();
        assert_eq!(ok["external/cc0/a.jpg"], PathBuf::from("/tmp/a.jpg"));
        assert!(parse(None).unwrap().is_empty());
        for bad in [serde_json::json!({"../x.jpg": "/tmp/a.jpg"}), serde_json::json!({"/abs.jpg": "/tmp/a.jpg"}), serde_json::json!({"a.jpg": "rel.jpg"}), serde_json::json!(["a"])] {
            assert!(parse(Some(&bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_material_table_keeps_each_materials_mean_colour() {
        let info = |rgb: [f32; 3], s: f32| rc::LayerInfo { mean_rgb: rgb, size_m: [s, s], ..Default::default() };
        let (old, new) = (info([0.2, 0.2, 0.2], 2.0), info([0.4, 0.1, 0.2], 4.0));
        // a natural material on layer 7 alone, a painted one with 7 as its second set, one on layer 3
        let natural = [[7.0, -1.0, 0.5, 0.5], [1.0, 1.0, 1.0, rc::MODE_NATURAL as f32], [1.0, 1.0, 1.0, 0.8], [0.0, 0.0, 1.0, 0.0]];
        let painted = [[3.0, 7.0, 0.5, 0.5], [1.0, 1.0, 1.0, rc::MODE_PAINTED as f32], [1.0, 1.0, 1.0, 0.8], [0.0, 0.0, 1.0, 0.5]];
        let other = [[3.0, -1.0, 0.5, 0.5], [1.0, 1.0, 1.0, rc::MODE_NATURAL as f32], [1.0, 1.0, 1.0, 0.8], [0.0, 0.0, 1.0, 0.0]];
        let unmapped = [[7.0, 0.0, 0.0, 1.0], [0.0; 4], [0.0; 4], [0.0; 4]];
        let mut mats: Vec<[f32; 4]> = [natural, painted, other, unmapped].concat();
        patch_mats(&mut mats, 7, &old, &new);
        assert_eq!(mats[1][..3], [0.5, 2.0, 1.0]);
        assert_eq!(mats[2][..3], [0.5, 2.0, 1.0]);
        assert_eq!(mats[0][2..], [0.25, 0.25]);
        let r = old.luma() / new.luma();
        assert!((mats[6][0] - r).abs() < 1e-6 && mats[5][..3] == [1.0; 3]);
        assert_eq!(mats[7][3], 0.25);
        assert_eq!(&mats[8..], &[other, unmapped].concat()[..]);
    }

    /// Two versions of one layer of a small BC7 array go in and out; the other layer and the
    /// engine's own come back bit for bit.
    #[test]
    fn a_layer_is_swapped_and_the_engines_own_comes_back() {
        let ctx = match eo_render::GpuContext::new(eo_render::GpuContext::create_instance(&Default::default()), None, Default::default()) {
            Ok(c) if c.device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC) => c,
            _ => return eprintln!("SKIP: no GPU with BC textures"),
        };
        let (d, q) = (&ctx.device, &ctx.queue);
        let res = 16u32;
        let mips = ac::mip_count(res);
        let array = |f| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 2 },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: f,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let a = rc::FORMATS.map(array);
        let arrays = [&a[0], &a[1], &a[2]];
        // one byte value a layer: blocks of junk are still blocks (copies move bytes)
        let fill = |t: &wgpu::Texture, z: u32, v: u8| {
            for mip in 0..mips {
                let w = (res >> mip).max(4);
                q.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: t, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z }, aspect: wgpu::TextureAspect::All },
                    &vec![v; (w * w) as usize],
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(w / 4) },
                    wgpu::Extent3d { width: w, height: w, depth_or_array_layers: 1 },
                );
            }
        };
        for t in &a {
            fill(t, 0, 11);
            fill(t, 1, 22);
        }
        let read = |t: &wgpu::Texture, z: u32| -> Vec<u8> {
            let buf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256 * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = d.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z }, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } },
                wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
            );
            q.submit([enc.finish()]);
            let raw = eo_render::read_mapped(&ctx, &buf).unwrap();
            raw.chunks(256).flat_map(|r| r[..(res * 4) as usize].to_vec()).collect()
        };
        let set = ac::CookedSet {
            id: "t".into(),
            kind: ac::SetKind::Material,
            res,
            maps: [0, 1, 2].map(|_| (0..mips).map(|m| vec![33u8; ((res >> m).max(4) as usize).pow(2)]).collect()),
            mean_rgb: [0.5; 3],
            mean_rough: 0.5,
            mean_ao: 1.0,
            mean_height: 0.5,
            size_m: [1.0; 2],
            from_cache: false,
            ms: 0.0,
        };
        let mut enc = d.create_command_encoder(&Default::default());
        let own = snapshot(d, &mut enc, arrays, 1);
        q.submit([enc.finish()]);
        let side = upload(d, q, arrays, &set);
        for (maps, want) in [(&side, 33u8), (&own, 22), (&side, 33), (&own, 22)] {
            let mut enc = d.create_command_encoder(&Default::default());
            put(&mut enc, maps, arrays, 1);
            q.submit([enc.finish()]);
            for t in &a {
                assert_eq!(read(t, 1).len(), (res * res) as usize);
                assert!(read(t, 1).iter().all(|&b| b == want), "layer 1 is not {want}");
                assert!(read(t, 0).iter().all(|&b| b == 11), "layer 0 moved");
            }
        }
    }
}
