//! `--model-lods`: a Model object drawn with fewer triangles where the
//! difference stays under a limit. Off by default; with it off no level is
//! made, no buffer exists and the shaders are the old text.
//!
//! When the renderer is built, each eligible object gets up to three coarser
//! index ranges over its own vertices (`eo_props::model_lods`), after the
//! index buffer's other ranges. The camera's cull takes the coarsest whose
//! measured error covers at most the limit on screen; a sun cascade takes the
//! coarsest within the limit in its texels. The limit is the lab toggle
//! `model_lods`, in quarters of a pixel (or texel): 4 with the switch, 0 the
//! full meshes. Object rows are not changed, so rays, lamp shadows, probes and
//! the far map keep the full meshes, and so does any later pass that reads an
//! object's own range.
//!
//! Objects that are streamed in later (a walk-in house's items) have a place in
//! the table (`reserve`): their owner makes the levels with `levels` before
//! play, puts the indices in its own range and writes the rows with the mesh
//! (`Renderer::write_model_levels`).
//! Plain glass Models (what `--glass-by-material` calls plain) have levels too,
//! with their walls kept apart. They have a limit of their own, the lab toggle
//! `model_lods_glass`, 0 (full) unless set.

use crate::city_counts::Ring;
use crate::scene::{self, GpuObject, ObjectKind};
use crate::{GpuMaterial, Vertex};
use eo_props::model_lods::{LEVELS, Levels, Mesh};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

pub const SWITCHES: [&str; 2] = ["--model-lods", "--no-model-lods"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn cell() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(crate::facade::last_switch(&args, "--model-lods", "--no-model-lods"))
    })
}

/// Whether renderers made from now on have levels.
pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests.
pub fn set_on(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// The allowed error this frame, quarters of a pixel.
fn quarters() -> u32 {
    crate::lab::toggle_u32("model_lods", if on() { 4 } else { 0 }).min(64)
}

static CACHE: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Where the levels are kept between runs (the app's cache; none: not kept).
pub fn set_cache_dir(dir: Option<PathBuf>) {
    *CACHE.lock().unwrap() = dir;
}

static RESERVED: AtomicU32 = AtomicU32::new(0);

/// Renderers made from now on have a row for each object under `end`, also
/// for those still empty, so that a streamed one can take levels.
pub fn reserve(end: u32) {
    RESERVED.store(end, Ordering::Relaxed);
}

/// One object's levels in the index buffer: first index, count (0: no such
/// level) and measured error in metres.
pub type Ranges = [(u32, u32, f32); LEVELS];

/// An object's row of the table; all zero: it keeps its full mesh.
fn row(first: u32, count: u32, ranges: &Ranges) -> [u32; ROW] {
    let mut row = [0u32; ROW];
    if ranges.iter().all(|r| r.1 == 0) {
        return row;
    }
    (row[0], row[1]) = (first, count);
    for (k, (first, count, error)) in ranges.iter().enumerate() {
        row[2 + k] = *first;
        row[2 + LEVELS + k] = *count;
        row[2 + 2 * LEVELS + k] = error.to_bits();
    }
    row
}

/// The levels of each object in the object's own indices, for a mesh that is
/// streamed in later; `None`: it keeps its full mesh whatever the camera does.
pub fn levels(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], materials: &[GpuMaterial]) -> Vec<Option<Levels>> {
    let (mut meshes, mut owners) = (Vec::new(), Vec::new());
    let at: Vec<Option<usize>> = objects
        .iter()
        .map(|o| {
            let (m, own) = mesh(o, vertices, indices, materials, true).ok()?;
            meshes.push(m);
            owners.push(own);
            Some(meshes.len() - 1)
        })
        .collect();
    let dir = CACHE.lock().unwrap().clone();
    let (built, _) = eo_props::model_lods::all(&meshes, dir.as_deref());
    at.into_iter()
        .map(|at| {
            let at = at?;
            let mut levels = built[at].clone();
            for i in levels.iter_mut().flat_map(|l| &mut l.indices) {
                *i = owners[at][*i as usize];
            }
            levels.iter().any(|l| !l.indices.is_empty()).then_some(levels)
        })
        .collect()
}

/// The word of the glass's view limit (word 0 is the other objects').
const GLASS_WORD: usize = 4;
/// Where the counts are among the words before the first object's row
/// (model_lods.wgsl): levels 0 (the full mesh) to `LEVELS`.
const VIEW_TRIANGLES: usize = 5;
const VIEW_OBJECTS: usize = VIEW_TRIANGLES + LEVELS + 1;
const SHADOW_TRIANGLES: usize = VIEW_OBJECTS + LEVELS + 1;
const HEAD: usize = (SHADOW_TRIANGLES + 3 * (LEVELS + 1)).next_multiple_of(4);
/// The full range's first and count, then firsts, counts and errors.
const ROW: usize = 2 + 3 * LEVELS;
/// An object with fewer triangles keeps its own.
const MIN_TRIANGLES: u32 = 64;
const F_UV0_MAPS: u32 = crate::authored::F_UV0_MAPS;

fn half_to_f32(h: u32) -> f32 {
    let (sign, exp, frac) = (if h & 0x8000 != 0 { -1.0f32 } else { 1.0 }, (h >> 10) & 31, h & 0x3ff);
    match exp {
        0 => sign * frac as f32 * (-24f32).exp2(),
        _ => sign * (1.0 + frac as f32 / 1024.0) * ((exp as i32 - 15) as f32).exp2(),
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Kept {
    pub objects: u32,
    pub with_levels: u32,
    /// Left out: a vertex names a UV pair by number, which cannot be weighed.
    pub uv_pairs: u32,
    /// Meshes simplified (copies of one shape are one).
    pub shapes: u32,
}

pub(crate) struct Plan {
    /// The table as the shaders read it.
    pub words: Vec<u32>,
    /// The levels' indices, to go at `index_base` of the index buffer.
    pub indices: Vec<u32>,
    pub kept: Kept,
}

enum Left {
    No,
    UvPair,
}

/// Whether `o` is a Model of plain glass: seen from both sides, and with levels
/// of its own limit.
fn glass(o: &GpuObject, materials: &[GpuMaterial]) -> bool {
    o.kind == ObjectKind::Model as u32 | scene::BLEND_BIT && materials.get(o.material as usize).is_some_and(crate::glass_runs::plain)
}

/// Object `o` as the simplifier takes it, with the object's own index of each
/// local vertex; `Err` if it keeps its full mesh whatever the camera does.
fn mesh(o: &GpuObject, vertices: &[Vertex], indices: &[u32], materials: &[GpuMaterial], lock_borders: bool) -> Result<(Mesh, Vec<u32>), Left> {
    let glass = glass(o, materials);
    if (o.kind != ObjectKind::Model as u32 && !glass)
        || o.lod_role != scene::LOD_ALWAYS
        || o.copy != 0
        || o.index_count < MIN_TRIANGLES * 3
        || o.index_count % 3 != 0
        || o.base_vertex < 0
        || (!glass && crate::cluster_geometry::submission::opaque_material(materials, o.material as usize) != Ok(true))
    {
        return Err(Left::No);
    }
    let range = indices.get(o.first_index as usize..(o.first_index + o.index_count) as usize).ok_or(Left::No)?;
    let textured = materials[o.material as usize].flags & F_UV0_MAPS != 0;
    let mut local_of: HashMap<u32, u32> = HashMap::new();
    let (mut own, mut picked, mut local) = (Vec::new(), Vec::new(), Vec::with_capacity(range.len()));
    for &i in range {
        let next = own.len() as u32;
        let l = *local_of.entry(i).or_insert(next);
        if l == next {
            let v = vertices.get(o.base_vertex as usize + i as usize).ok_or(Left::No)?;
            if crate::cluster_geometry::submission::moves_in_shader(o.kind & 255, v) {
                return Err(Left::No);
            }
            own.push(i);
            picked.push(v);
        }
        local.push(l);
    }
    let origin = picked[0].pos;
    let positions: Vec<[f32; 3]> = picked.iter().map(|v| std::array::from_fn(|a| v.pos[a] - origin[a])).collect();
    let size = (0..3)
        .map(|a| {
            let (lo, hi) = positions.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), p| (l.min(p[a]), h.max(p[a])));
            hi - lo
        })
        .fold(0.0f32, f32::max);
    let mut attrs = Vec::with_capacity(picked.len() * 6);
    for v in &picked {
        let n = v.normal.to_le_bytes();
        attrs.extend(n[..3].iter().map(|&b| (b as i8) as f32 / 127.0));
        if !textured {
            attrs.extend(v.color.to_le_bytes()[..3].iter().map(|&b| f32::from(b) / 255.0));
        } else if v.color == 0xffff_ffff {
            attrs.extend([0.0; 3]);
        } else if v.color & 0x7c00_0000 == 0x7c00_0000 {
            return Err(Left::UvPair);
        } else {
            attrs.extend([half_to_f32(v.color & 0xffff), half_to_f32(v.color >> 16), 0.0]);
        }
    }
    // A whole normal (or colour) of difference counts as a twentieth of the
    // object, a whole texture coordinate as a half.
    let (n, c) = (0.05 * size, if textured { 0.5 * size } else { 0.05 * size });
    Ok((Mesh { positions, attrs, weights: vec![n, n, n, c, c, c], indices: local, lock_borders, walls: glass }, own))
}

pub(crate) fn plan(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], materials: &[GpuMaterial], index_base: u32) -> Plan {
    plan_with(objects, vertices, indices, materials, index_base, true)
}

fn plan_with(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], materials: &[GpuMaterial], index_base: u32, lock_borders: bool) -> Plan {
    let mut kept = Kept::default();
    let (mut meshes, mut owners) = (Vec::new(), Vec::new());
    // Instances that share their indices and vertices are one mesh.
    let mut seen: HashMap<(u32, u32, i32, u32), usize> = HashMap::new();
    let mut rows: Vec<(usize, usize)> = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        if (o.kind != ObjectKind::Model as u32 && !glass(o, materials)) || o.lod_role != scene::LOD_ALWAYS || o.copy != 0 {
            continue;
        }
        let shared = (o.first_index, o.index_count, o.base_vertex, o.material);
        let at = match seen.get(&shared) {
            Some(&at) => at,
            None => match mesh(o, vertices, indices, materials, lock_borders) {
                Ok((m, own)) => {
                    meshes.push(m);
                    owners.push(own);
                    seen.insert(shared, meshes.len() - 1);
                    meshes.len() - 1
                }
                Err(Left::UvPair) => {
                    kept.uv_pairs += 1;
                    continue;
                }
                Err(Left::No) => continue,
            },
        };
        rows.push((i, at));
    }
    let dir = CACHE.lock().unwrap().clone();
    let (levels, built): (Vec<Levels>, usize) = eo_props::model_lods::all(&meshes, dir.as_deref());
    kept.shapes = built as u32;

    let mut out = Vec::new();
    // Copies of one shape have the same indices: each list is stored once.
    let mut stored: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut placed: Vec<Option<Ranges>> = vec![None; meshes.len()];
    let last = rows.iter().filter(|r| levels[r.1].iter().any(|l| !l.indices.is_empty())).map(|r| r.0 + 1).max().unwrap_or(0);
    let mut words = vec![0u32; HEAD + last * ROW];
    for &(i, at) in &rows {
        kept.objects += 1;
        if levels[at].iter().all(|l| l.indices.is_empty()) {
            continue;
        }
        kept.with_levels += 1;
        let ranges = *placed[at].get_or_insert_with(|| {
            std::array::from_fn(|k| {
                let l = &levels[at][k];
                let own: Vec<u32> = l.indices.iter().map(|&v| owners[at][v as usize]).collect();
                let count = own.len() as u32;
                let first = *stored.entry(own).or_insert_with_key(|own| {
                    let first = index_base + out.len() as u32;
                    out.extend_from_slice(own);
                    first
                });
                (first, count, l.error_m)
            })
        });
        words[HEAD + i * ROW..][..ROW].copy_from_slice(&row(objects[i].first_index, objects[i].index_count, &ranges));
    }
    Plan { words, indices: out, kept }
}

/// The allowed error for glass this frame, quarters of a pixel: none unless
/// asked for, and only with the switch.
fn glass_quarters() -> u32 {
    if on() { crate::lab::toggle_u32("model_lods_glass", 0).min(64) } else { 0 }
}

/// The camera's header word: `quarters` of a pixel of `height` rows.
fn view_word(quarters: u32, height: u32) -> f32 {
    quarters as f32 * 0.25 * 2.0 / height.max(1) as f32
}

/// The renderer's table and counts.
pub(crate) struct ModelLods {
    pub buf: wgpu::Buffer,
    kept: Kept,
    index_bytes: u64,
    ring: Ring,
    quarters: AtomicU32,
}

impl ModelLods {
    pub(crate) fn new(d: &wgpu::Device, queue: &wgpu::Queue, plan: &Plan) -> Self {
        // (a new buffer is all zero: no row until its object is streamed in)
        let words = plan.words.len().max(HEAD + RESERVED.load(Ordering::Relaxed) as usize * ROW);
        let buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("model-lods"),
            size: (words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, bytemuck::cast_slice(&plan.words));
        Self { buf, kept: plan.kept, index_bytes: plan.indices.len() as u64 * 4, ring: Ring::new(d, HEAD), quarters: AtomicU32::new(u32::MAX) }
    }

    /// This frame's camera limit; true when the limit changed (kept shadow
    /// maps were then drawn with another).
    pub(crate) fn frame(&self, queue: &wgpu::Queue, height: u32) -> bool {
        let q = quarters();
        queue.write_buffer(&self.buf, 0, bytemuck::bytes_of(&view_word(q, height)));
        queue.write_buffer(&self.buf, GLASS_WORD as u64 * 4, bytemuck::bytes_of(&view_word(glass_quarters(), height)));
        self.quarters.swap(q, Ordering::Relaxed) != q
    }

    /// Writes the rows of the objects from `first_object` on. Rows past the
    /// table (nothing was reserved) are left out: those keep their full mesh.
    fn write_rows(&self, queue: &wgpu::Queue, first_object: usize, rows: &[[u32; ROW]]) {
        let at = ((HEAD + first_object * ROW) * 4) as u64;
        let room = self.buf.size().saturating_sub(at) as usize / (ROW * 4);
        let rows = &rows[..rows.len().min(room)];
        if !rows.is_empty() {
            queue.write_buffer(&self.buf, at, bytemuck::cast_slice(rows));
        }
    }

    /// The sun cascades' limits, metres, from their texels.
    pub(crate) fn shadow_texels(&self, queue: &wgpu::Queue, texels: [f32; 3]) {
        let q = quarters() as f32 * 0.25;
        queue.write_buffer(&self.buf, 4, bytemuck::cast_slice(&texels.map(|t| t * q)));
    }

    pub(crate) fn clear_view(&self, enc: &mut wgpu::CommandEncoder) {
        enc.clear_buffer(&self.buf, VIEW_TRIANGLES as u64 * 4, Some((SHADOW_TRIANGLES - VIEW_TRIANGLES) as u64 * 4));
    }

    pub(crate) fn clear_shadows(&self, enc: &mut wgpu::CommandEncoder) {
        enc.clear_buffer(&self.buf, SHADOW_TRIANGLES as u64 * 4, Some((3 * (LEVELS + 1)) as u64 * 4));
    }

    pub(crate) fn record(&self, enc: &mut wgpu::CommandEncoder) {
        self.ring.record(enc, &[(&self.buf, 0, (HEAD * 4) as u64)]);
    }

    pub(crate) fn status(&self) -> Value {
        let k = &self.kept;
        let mut out = json!({
            "quarters": self.quarters.load(Ordering::Relaxed),
            "objects": k.objects, "with_levels": k.with_levels, "left_uv_pairs": k.uv_pairs, "shapes": k.shapes,
            "index_bytes": self.index_bytes,
        });
        if let Some((age, w)) = self.ring.latest() {
            out["age_frames"] = age.into();
            out["view_triangles_by_level"] = json!(&w[VIEW_TRIANGLES..VIEW_OBJECTS]);
            out["view_objects_by_level"] = json!(&w[VIEW_OBJECTS..SHADOW_TRIANGLES]);
            let shadows = &w[SHADOW_TRIANGLES..SHADOW_TRIANGLES + 3 * (LEVELS + 1)];
            out["shadow_triangles_by_level"] = json!(shadows.chunks(LEVELS + 1).collect::<Vec<_>>());
        }
        out
    }
}

fn swap(src: &mut String, at: &str, with: &str) {
    assert!(src.contains(at), "missing model-lods hook {at}");
    *src = src.replace(at, with);
}

fn shader(binding: u32) -> String {
    let mut src = crate::wgsl!("model_lods.wgsl").replace("ML_BINDING", &binding.to_string());
    for (name, value) in words() {
        src.push_str(&format!("const {name}: u32 = {value}u;\n"));
    }
    src
}

/// The table's layout, as the shaders name it.
fn words() -> [(&'static str, usize); 7] {
    [("ML_GLASS_WORD", GLASS_WORD), ("ML_LEVELS", LEVELS), ("ML_ROW", ROW), ("ML_HEAD", HEAD), ("ML_VIEW_TRIANGLES", VIEW_TRIANGLES), ("ML_VIEW_OBJECTS", VIEW_OBJECTS), ("ML_SHADOW_TRIANGLES", SHADOW_TRIANGLES)]
}

/// The bindings in the two culls.
pub(crate) const CULL_BINDING: u32 = 20;
pub(crate) const SHADOW_BINDING: u32 = 5;

/// The city cull with the camera's choice, or `src` itself.
pub(crate) fn cull_source(mut src: String, on: bool) -> String {
    if !on {
        return src;
    }
    swap(
        &mut src,
        "    return vec3<u32>(select(0u, 1u, visible), first, count);",
        "    if (o.lod_role == 0u) {\n        let ml_range = ml_view(i, o, first, count);\n        first = ml_range.x;\n        count = ml_range.y;\n    }\n    return vec3<u32>(select(0u, 1u, visible), first, count);",
    );
    swap(&mut src, "    count_drawn(o, count);\n}", "    count_drawn(o, count);\n    ml_count(i, o, count);\n}");
    src.push_str(&shader(CULL_BINDING));
    src.push_str(&crate::wgsl!("model_lods_view.wgsl"));
    src
}

/// The sun casters' cull with each cascade's choice, or `src` itself.
pub(crate) fn shadow_source(mut src: String, on: bool) -> String {
    if !on {
        return src;
    }
    swap(
        &mut src,
        "        if (sp.compact == 1u) {",
        "        var ml_range = vec2<u32>(first, count);\n        if (o.lod_role == 0u) {\n            ml_range = ml_shadow(i, c, inside, first, count);\n        }\n        if (sp.compact == 1u) {",
    );
    swap(&mut src, "write_cmd(c * n + slot, count, 1u, first,", "write_cmd(c * n + slot, ml_range.y, 1u, ml_range.x,");
    swap(&mut src, "write_cmd(c * n + i, count, select(0u, 1u, inside), first,", "write_cmd(c * n + i, ml_range.y, select(0u, 1u, inside), ml_range.x,");
    swap(&mut src, "atomicAdd(&counters[3u + c], count / 3u);", "atomicAdd(&counters[3u + c], ml_range.y / 3u);");
    src.push_str(&shader(SHADOW_BINDING));
    src.push_str(&crate::wgsl!("model_lods_shadow.wgsl"));
    src
}

impl crate::Renderer {
    /// (`--model-lods`) levels, objects and triangles by level; `None` without
    /// the switch.
    pub fn model_lods_status(&self) -> Option<Value> {
        Some(self.model_lods.as_ref()?.status())
    }

    /// (`--model-lods`) The levels of `objects`, which are written at
    /// `first_object` (all of a slot, the empty ones too: their rows go). A row
    /// counts only while its object has the range it was written for, so this
    /// may go before the objects themselves.
    pub fn write_model_levels(&self, queue: &wgpu::Queue, first_object: usize, objects: &[GpuObject], ranges: &[Ranges]) {
        let Some(m) = &self.model_lods else { return };
        let none = Ranges::default();
        let rows: Vec<_> = objects.iter().enumerate().map(|(i, o)| row(o.first_index, o.index_count, ranges.get(i).unwrap_or(&none))).collect();
        m.write_rows(queue, first_object, &rows);
    }
}

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod tests;
