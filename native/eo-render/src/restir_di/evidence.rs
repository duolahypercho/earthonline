//! Fixed-shot ReSTIR DI inputs and sparse fresh picks or temporal reservoir pairs.
//! A single shot-end map returns each active prefix and the final receiver counts.
use super::{DiReservoir, RestirUniform, Targets, penumbra::Mode};
use crate::rt_composite::receiver_counts;
use crate::light_samples::clustered;
use crate::{GpuContext, RestirState, Renderer, rt_scene::RtScene, sky::{FRAME_LIGHT_CAP, GpuLight}};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::{mem::size_of, sync::{Mutex, OnceLock}};
use wgpu::{Buffer, BufferUsages as U};

pub(crate) mod motion;
pub(super) mod source;

const MAX_FRAMES: usize = 96;
const LAST: usize = 8;
const UNIFORM: usize = size_of::<RestirUniform>();
const ROW: usize = size_of::<GpuLight>();
const PICK: usize = size_of::<DiReservoir>();
const TWIN: usize = PICK * 2;

fn tap_bytes(mode: Mode) -> usize {
    if mode.fresh { PICK } else { TWIN }
}
const LIMIT: usize = FRAME_LIGHT_CAP as usize;
const PREFIX: usize = UNIFORM + 16 + 4;
const TABLE: usize = PREFIX + 4; // Eight-byte staging alignment. Padding never exported.
const STRIDE: usize = TABLE + LIMIT * ROW;
const ORDER: usize = LIMIT * size_of::<u32>();
const _: () = assert!(ORDER as u64 == super::ORDER_BYTES);

fn stride(ordered: bool) -> usize {
    STRIDE + if ordered { ORDER } else { 0 }
}
const _: () = assert!(ROW == 64 && UNIFORM == 192 && TWIN == 64 && LIMIT == 1024);

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("EO_RESTIR_EVIDENCE").as_deref() == Ok("1"))
}

pub(crate) fn copy_src() -> U {
    if enabled() || motion::enabled() { U::COPY_SRC } else { U::empty() }
}

fn tap_first(frames: usize) -> usize {
    frames.saturating_sub(LAST).max(1) // zero based, always retain an in-shot predecessor
}

fn half_pixel(uv: [f32; 2], size: [u32; 4]) -> [u32; 2] {
    // Map the full-rate pixel to the half-resolution cell. DI samples depth at 2*cell.
    [0, 1].map(|i| (((uv[i] * size[i + 2] as f32).round() as u32) / 2).min(size[i] - 1))
}

// Sampled before the renderer applies its history guard, not inferred
// from the uniform or from an expected shot ordinal. No GPU allocation.
type Extent = (u32, u32);
#[derive(Clone, Copy)]
struct View {
    active: Extent,
    previous: Option<Extent>,
    allocation: Extent,
    had_history: bool,
    sky_cut: bool,
    parity: usize,
}

impl View {
    fn metadata(&self) -> Value {
        json!({
            "active":self.active, "previous":self.previous, "allocation":self.allocation,
            "had_history":self.had_history, "sky_cut":self.sky_cut, "parity":self.parity,
        })
    }

    fn expected(&self, i: usize, first: usize, size: [u32; 4], ordered: bool) -> Result<bool> {
        let full = (size[2], size[3]);
        // Fixed-shot proof excludes DRS subrects even when the allocation stayed constant.
        ensure!(self.active == full && self.allocation.0 != 0 && self.allocation.1 != 0,
            "DI active view or allocation");
        ensure!(first <= 1 && self.parity == (first ^ (i & 1)), "DI parity chain");
        // Earlier raw captures had no viewport predecessor. Live capture
        // requires it for every warm frame, independent of rank ordering.
        let tracked = ordered || self.previous.is_some();
        ensure!(self.previous.is_none_or(|(w, h)| w > 0 && h > 0), "DI invalid prior extent");
        let prior_ok = !tracked || self.previous == Some(full);
        let allocated = self.allocation == full;
        // Only the first frame may be cold, resized, or follow a different viewport.
        // A sky cut cannot excuse a broken chain or a skipped dispatch.
        ensure!(i == 0 || (self.had_history && allocated && prior_ok), "DI missing view predecessor");
        Ok(self.had_history && allocated && prior_ok && !(tracked && self.sky_cut))
    }
}

type Source = (Buffer, Buffer, Buffer, bool);
pub(super) struct Recorder {
    dst: Buffer,
    retained: bool,
    source: Option<Source>,
    order: Option<Buffer>,
    mode: Mode,
    before: u64,
    seed: u32,
    frames: usize,
    next: usize,
    views: Vec<View>,
    size: [u32; 4],
    uv: Vec<[f32; 2]>,
    error: Option<&'static str>,
    interior: bool,
}

impl Recorder {
    pub(super) fn observe_view(&mut self, active: Option<Extent>, sky_cut: bool,
                                had_history: bool, allocation: Extent, previous: Option<Extent>,
                                parity: usize) {
        if self.error.is_some() { return; }
        let Some(active) = active else {
            if !self.views.is_empty() { self.error = Some("DI view lost during capture"); }
            return;
        };
        if self.views.len() != self.next || self.next >= self.frames {
            self.error = Some("DI duplicate view observation");
            return;
        }
        if (had_history && previous.is_none())
            || self.views.last().is_some_and(|v| previous != Some(v.active))
        {
            self.error = Some("DI missing viewport predecessor");
            return;
        }
        self.views.push(View { active, previous, allocation, had_history, sky_cut, parity });
    }

    // Called on the very encoder that dispatched the four DI pipelines.
    pub(super) fn record(&mut self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, rt: &RtScene,
                         frame_bg: &wgpu::BindGroup, pipe: Option<&wgpu::ComputePipeline>,
                         uniform: &Buffer, targets: &Targets, parity: usize, u: RestirUniform,
                         mode: Mode, order: Option<&Buffer>) {
        if self.error.is_some() { return; }
        let i = self.next;
        if self.views.len() != i + 1 || self.views[i].parity != parity {
            self.error = Some("DI missing view or changed reservoir bank");
            return;
        }
        if i >= self.frames || self.seed.wrapping_add(i as u32) != u.params[0]
            || crate::scene_light::recorded_frame() != Some(self.before + i as u64)
            || targets.full_size != (u.size[2], u.size[3])
            || (i > 0 && self.size != u.size)
        {
            self.error = Some("DI dispatch order, size or scene frame changed");
            return;
        }
        if mode != self.mode {
            self.error = Some("DI sampling mode changed during capture");
            return;
        }
        if self.order.as_ref() != order {
            self.error = Some("DI rank buffer owner changed");
            return;
        }
        let (water, lights, count, merged) = rt.di_inputs();
        if let Some((a, b, c, d)) = &self.source {
            if (a, b, c, *d) != (water, lights, count, merged) {
                self.error = Some("DI input buffers changed");
                return;
            }
        } else {
            if ![water, lights, count, uniform].iter().all(|b| b.usage().contains(U::COPY_SRC))
                || lights.size() < (LIMIT * ROW) as u64 || count.size() < 4 || water.size() < 48
            {
                self.error = Some("DI input buffers unavailable");
                return;
            }
            self.source = Some((water.clone(), lights.clone(), count.clone(), merged));
        }
        self.size = u.size;
        let dst = &self.dst;
        let step = stride(order.is_some());
        let base = i * step;
        let copy = |enc: &mut wgpu::CommandEncoder, src: &Buffer, from: usize, to: usize, bytes: usize| {
            enc.copy_buffer_to_buffer(src, from as u64, dst, to as u64, bytes as u64);
        };
        copy(enc, uniform, 0, base, UNIFORM);
        copy(enc, water, 32, base + UNIFORM, 16);
        copy(enc, count, 0, base + UNIFORM + 16, 4);
        copy(enc, lights, 0, base + TABLE, LIMIT * ROW);
        if let Some(indices) = order {
            // Same dispatch sequence, before the next frame overwrites the rank map.
            copy(enc, indices, 0, base + STRIDE, ORDER);
        }
        if i >= tap_first(self.frames) {
            let bytes = tap_bytes(mode);
            let start = self.frames * step + (i - tap_first(self.frames)) * bytes * self.uv.len();
            for (j, uv) in self.uv.iter().enumerate() {
                let [x, y] = half_pixel(*uv, u.size);
                let src = (y as usize * u.size[0] as usize + x as usize) * PICK;
                copy(enc, &targets._res_init, src, start + j * bytes, PICK);
                // The fresh route writes its shadow share to textures.
                // A retained history buffer is not a second reservoir.
                if !mode.fresh {
                    copy(enc, &targets._res_hist[parity], src, start + j * bytes + PICK, PICK);
                }
            }
        }
        if i + 1 == self.frames {
            let Some(pipe) = pipe else {
                self.error = Some("DI source probe missing from fixed capture");
                return;
            };
            let offset = self.frames * step +
                (self.frames - tap_first(self.frames)) * tap_bytes(mode) * self.uv.len();
            source::encode(device, enc, pipe, rt.di_bind_group(), frame_bg, &targets._rad_raw,
                &targets.rad_out, &source::pixels(&self.uv, u.size), dst, offset as u64);
        }
        self.next += 1;
    }
}

/// One synchronous convergence loop. Dropping this on any early return disarms the pass.
pub struct Shot<'a>(&'a Mutex<RestirState>, &'a Renderer);

impl<'a> Shot<'a> {
    pub fn begin(renderer: &'a Renderer, fixed: Option<usize>) -> Result<Option<Self>> {
        if !enabled() { return Ok(None); }
        let frames = fixed.filter(|f| (2..=MAX_FRAMES).contains(f))
            .ok_or_else(|| anyhow!("EO_RESTIR_EVIDENCE requires a fixed shot of at most {MAX_FRAMES} frames"))?;
        let before = crate::scene_light::recorded_frame().ok_or_else(|| anyhow!("DI requires scene-light capture"))?;
        let uv = renderer.light_samples.get().map(|s| s.sample_coordinates().to_vec()).unwrap_or_default();
        ensure!(uv.len() <= 32 && cfg!(target_endian = "little"), "DI witness layout");
        let state = renderer.restir_di.as_ref().ok_or_else(|| anyhow!("standalone ReSTIR DI not attached"))?;
        let mut locked = state.lock().unwrap();
        ensure!(locked.pass.recorder.is_none(), "nested DI capture");
        let order = locked.pass.ordered_indices().cloned();
        if let Some(b) = &order {
            // The ordered ABI is a prefix. Other projections may retain history after it.
            ensure!(b.size() >= ORDER as u64 && b.usage().contains(U::COPY_SRC), "DI rank buffer unavailable");
        }
        let mode = locked.pass.sample_mode();
        ensure!(!mode.fresh || (order.is_some() && locked.pass.split_direct), "DI fresh route requires ranked split");
        let bytes = frames * stride(order.is_some()) + (frames - tap_first(frames)) * tap_bytes(mode) * uv.len();
        let counts = renderer.rt_composite.as_ref().and_then(|c| c.receiver_counts.as_ref());
        let retained = clustered::retained_buffer(renderer).cloned();
        let dst = locked.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot-di-inputs"),
            size: (bytes + source::bytes(uv.len())) as u64 + counts.map_or(0, |_| receiver_counts::BYTES)
                + retained.as_ref().map_or(0, Buffer::size),
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        if let Some(c) = counts {
            c.arm_with_clustered(before + frames as u64, &dst, &uv, retained.clone());
        }
        let seed = locked.frame_idx;
        locked.pass.recorder = Some(Box::new(Recorder {
            dst, retained: retained.is_some(), source: None, order, mode, before, seed, frames, next: 0,
            views: Vec::with_capacity(frames), size: [0; 4], uv, error: None,
            interior: renderer.look.compiled_features().rt_interior_emitters_active(),
        }));
        Ok(Some(Self(state, renderer)))
    }

    pub fn read(self, ctx: &GpuContext, saved: usize, scene_frame: Option<u64>) -> Result<(Value, Vec<u8>)> {
        let locked = self.0.lock().unwrap();
        let r = locked.pass.recorder.as_ref().ok_or_else(|| anyhow!("DI recorder missing"))?;
        if let Some(err) = r.error { anyhow::bail!("{err}"); }
        let last = r.before + saved as u64;
        ensure!(r.frames == saved && r.next == saved && Some(last) == scene_frame
            && crate::scene_light::recorded_frame() == Some(last)
            && locked.frame_idx == r.seed.wrapping_add(saved as u32), "DI capture not the saved shot");
        let merged = r.source.as_ref().ok_or_else(|| anyhow!("DI input owner missing"))?.3;
        let mut data = crate::read_mapped(ctx, &r.dst)?;
        let retained = if r.retained {
            let start = data.len() - clustered::READBACK as usize;
            let record = clustered::decode_retained(&data[start..], last, &r.uv, [r.size[2], r.size[3]])?;
            Some(record)
        } else if clustered::retained() {
            let reason = self.1.look.lamp_receivers_unavailable.unwrap_or(
                if !clustered::supported_view() { "unsupported_clustered_view" }
                else { "unsupported_composite_layout" });
            Some(json!({"role":"retained", "state":"unavailable", "reason":reason, "scene_frame":last}))
        } else { None };
        let counters = self.1.rt_composite.as_ref().and_then(|c| c.receiver_counts.as_ref())
            .map(|_| data.split_off(data.len() - receiver_counts::BYTES as usize));
        if r.retained { data.truncate(data.len() - clustered::BYTES as usize); }
        ensure!(r.order.as_ref() == locked.pass.ordered_indices(), "DI rank owner");
        let ordered = r.order.is_some();
        // This is the actual DI input, including an optional dynamic merge.
        // Read it before compact_views overwrites the staging layout.
        let base = (saved - 1) * stride(ordered);
        let final_count = bytemuck::pod_read_unaligned::<u32>(&data[base + PREFIX - 4..base + PREFIX]);
        let used = (final_count as usize).min(LIMIT) * ROW;
        let rows = bytemuck::pod_collect_to_vec::<_, GpuLight>(&data[base + TABLE..base + TABLE + used]);
        let final_list = source_census(&rows, final_count, r.interior, None)?;
        let xy = source::pixels(&r.uv, r.size);
        let source_data = data.split_off(data.len() - source::bytes(xy.len()));
        let source_report = source::report(&source_data, last, &xy, &rows, r.mode.history)?;
        let summary = compact_views(&mut data, saved, r.seed, r.size, r.uv.len(), ordered, &r.views, r.mode)?;
        let mut meta = json!({
            "schema":"restir-shot-v1", "frames":saved, "scene_frame":last,
            "first_seed":r.seed, "size":r.size, "merged":merged,
            "final_visibility":locked.pass.final_visibility, "source":"standalone_restir_di",
            "half_xy":xy, "sample_from":tap_first(saved) + 1, "staging_bytes":r.dst.size(),
            "bytes":data.len(), "counts":summary,
            "view_source":"pre-guard-v1", "views":r.views.iter().map(View::metadata).collect::<Vec<_>>(),
            "records":"LE RestirUniform[192 bytes], RtWaterParams.lights[16 bytes], raw_count u32, min(raw_count,1024) GpuLight[64 bytes]. Trailing sampled frames then UV order: initial + temporal DiReservoir[32 bytes each].",
            "scope":"Encoded inputs and temporal outputs. No stable emitter ID, spatial winner or visibility result."
        });
        if let Some(record) = retained { meta["clustered_receivers"] = record; }
        meta["source_probes"] = source_report;
        meta["final_list"] = final_list;
        meta["ordered_proposals"] = json!(ordered);
        meta["split_direct"] = json!(locked.pass.split_direct);
        if ordered {
            meta["schema"] = json!("restir-shot-v2");
            meta["records"] = json!("LE RestirUniform[192 bytes], RtWaterParams.lights[16 bytes], raw_count u32, n=min(raw_count,1024) raw GpuLight[64 bytes], n rank-to-raw u32. Trailing sampled frames then UV order: initial + temporal DiReservoir[32 bytes each], light_idx is rank or u32::MAX.");
            meta["rank_key"] = json!("unsigned LE words 0..14 lexicographic, then raw index, ignoring pad");
            if locked.pass.split_direct {
                meta["schema"] = json!("restir-shot-v3");
                meta["records"] = json!("Same ranked frame prefix as v2. Split record (32 bytes LE) has residual rank u32 or MAX, residual sum Y f32, M u32, dominant rank f32, residual target Y f32, receiver world xyz f32. M=0 is empty.");
            }
        }
        describe_mode(&mut meta, r.mode);
        let extent = [r.size[2], r.size[3]];
        drop(locked);
        meta["receiver_contributions"] = match counters {
            Some(bytes) => receiver_counts::report(&bytes, last, extent, &self.1.restir_receiver_report(),
                meta["final_list"]["eligible"].as_u64().ok_or_else(|| anyhow!("DI light eligibility missing"))?)?,
            None => json!({"state":"unavailable","reason":"no_composite_counter_binding"}),
        };
        Ok((meta, data))
    }
}

impl Drop for Shot<'_> {
    fn drop(&mut self) {
        if let Some(c) = self.1.rt_composite.as_ref().and_then(|c| c.receiver_counts.as_ref()) {
            c.cancel();
        }
        if let Ok(mut locked) = self.0.lock() {
            locked.pass.recorder = None;
        }
    }
}

// The raw index is the final word of a strict total key. Exactly n increasing
// in-range keys imply a bijection, including duplicates differing only in pad.
// Never infer the mapping from a CPU sort or export an inactive GPU tail.
fn validate_ranks(data: &[u8], at: usize, n: usize) -> Result<()> {
    let mut previous: Option<[u32; 16]> = None;
    for rank in 0..n {
        let offset = at + STRIDE + rank * 4;
        let raw = bytemuck::pod_read_unaligned::<u32>(&data[offset..offset+4]);
        ensure!((raw as usize) < n, "DI rank outside active prefix");
        let row = at + TABLE + raw as usize * ROW;
        let mut key = bytemuck::pod_read_unaligned::<[u32; 16]>(&data[row..row+ROW]);
        key[15] = raw;
        ensure!(previous.is_none_or(|p| p < key), "DI rank duplicate or out of order");
        previous = Some(key);
    }
    Ok(())
}

#[cfg(test)]
fn compact(data: &mut Vec<u8>, frames: usize, seed: u32, size: [u32; 4], n: usize) -> Result<Vec<u32>> {
    compact_order(data, frames, seed, size, n, false)
}

#[cfg(test)]
fn fixture_views(frames: usize, size: [u32; 4], ordered: bool) -> Vec<View> {
    let active = (size[2], size[3]);
    (0..frames).map(|i| View {
        active, allocation: active, previous: (ordered && i > 0).then_some(active),
        had_history: i > 0, sky_cut: false, parity: i % 2,
    }).collect()
}

#[cfg(test)]
fn compact_order(data: &mut Vec<u8>, frames: usize, seed: u32, size: [u32; 4], n: usize, ordered: bool) -> Result<Vec<u32>> {
    compact_views(data, frames, seed, size, n, ordered, &fixture_views(frames, size, ordered), Mode::default())
}

// Mirror lk_di_support for the exact bounded list copied by an existing
// capture. No ordering inference: each bit names a raw slot in this list.
fn source_census(lights: &[GpuLight], attempted: u32, interior: bool, linked: Option<&[bool]>) -> Result<Value> {
    ensure!(lights.len() == (attempted as usize).min(LIMIT), "light list count does not match prefix");
    ensure!(linked.is_none_or(|v| v.len() == lights.len()), "incomplete cluster membership");
    let mut support = vec![0u32; lights.len().div_ceil(32)];
    // Fixed captures already have the complete bounded list. Compare the
    // eligible records as a multiset, including duplicate emitters, floor
    // tags and shadow slots. Equal per-kind counts cannot identify lamps.
    let mut payloads: Vec<[u8; ROW]> = Vec::new();
    let mut linked_support = 0;
    let mut raster_only = 0;
    let mut tagged = 0;
    let mut shadowed = 0;
    let mut by_kind = std::collections::BTreeMap::<u32, usize>::new();
    for (i, l) in lights.iter().enumerate() {
        let clustered = linked.is_some_and(|v| v[i]);
        let short = interior && matches!(l.kind, 4 | 11) && l.cos_outer < 0.;
        // The mapped tag (0.25) gains 0.125 only in the handoff. Shadow
        // assignment preserves the fraction, even on unassigned slot -1.
        let pooled = matches!(l.kind, 0 | 3) && l.pad >= -1. && l.pad.rem_euclid(1.) == 0.375;
        let allowed = !pooled && !matches!(l.kind, 5 | 6 | 10) && l.intensity > 0.
            && l.range > if short { 0. } else { 0.1 };
        if !allowed {
            if clustered && l.intensity > 0. && l.range > 0. { raster_only += 1; }
            continue;
        }
        support[i / 32] |= 1 << (i % 32);
        payloads.push(bytemuck::cast(*l));
        *by_kind.entry(l.kind).or_default() += 1;
        linked_support += usize::from(clustered);
        tagged += usize::from(l.pad < -500.);
        shadowed += usize::from(l.pad >= 1.);
    }
    let eligible: usize = by_kind.values().sum();
    payloads.sort_unstable();
    Ok(json!({
        "attempted":attempted, "capacity":LIMIT, "kept":lights.len(),
        "overflow":attempted as usize - lights.len(),
        "eligible":eligible, "eligible_by_kind":by_kind, "eligible_words":support,
        "eligible_payload_sha256":eo_assets::glb::sha256_hex(bytemuck::cast_slice(&payloads)),
        "with_floor":tagged, "with_atlas_slot":shadowed,
        "clustered_eligible":linked.map(|_| linked_support),
        "unclustered_eligible":linked.map(|_| eligible - linked_support),
        "clustered_outside_support":linked.map(|_| raster_only),
        "scope":"Raw slots in this capture, 32 per word, low bit first. Eligibility precedes receiver range, floor, occlusion and intensity at the eye."
    }))
}

fn probe_masks(samples: &Value) -> Result<Value> {
    let uv = samples["uv"].as_array().ok_or_else(|| anyhow!("missing light probes"))?;
    ensure!(uv.len() <= 32, "too many light probes");
    let layers = &samples["layers"];
    let mask = |layer: &str, accept: fn([f64; 4]) -> bool| -> Result<Option<u32>> {
        let Some(patches) = layers[layer]["patches"].as_array() else { return Ok(None) };
        ensure!(patches.len() == uv.len(), "incomplete {layer} probes");
        let mut bits = 0;
        for (i, p) in patches.iter().enumerate() {
            let rgba = serde_json::from_value::<[f64; 4]>(p["rgba"].clone())?;
            if accept(rgba) { bits |= 1u32 << i; }
        }
        Ok(Some(bits))
    };
    let positive = |v: [f64; 4]| v[..3].iter().any(|x| *x > 0.);
    let opaque = mask("normal", |v| (0.25..0.85).contains(&v[3]))?;
    let response = mask("diffuse_factor", positive)?;
    Ok(json!({
        "frame":samples["frame"], "count":uv.len(),
        "opaque":opaque, "glass":mask("normal", |v| v[3] >= 0.85)?,
        "no_primary":mask("normal", |v| v[3] < 0.25)?,
        "opaque_with_response":opaque.zip(response).map(|(n,b)| n & b),
        "nonzero_di_texel":mask("restir_diffuse", positive)?,
        "scope":"Bit i is light_samples.uv[i]. Null means the layer was unavailable. The DI texel is sampled at half resolution before composite filtering."
    }))
}

impl Renderer {
    /// Only for an explicit still probe. Reuse its light list, cluster
    /// membership and image patches without submitting another GPU copy.
    pub fn captured_direct_lighting(&self, lights: &[GpuLight], attempted: u32,
        linked: &[bool], samples: &Value) -> Result<Value> {
        let routes = self.restir_receiver_report();
        let pages = self.virtual_shadow_stats();
        let atlas = self.local_shadow_receiver_report();
        let supplied = self.planet_scene().is_none();
        let sky = if supplied {
            source_census(lights, attempted, self.look.compiled_features().rt_interior_emitters_active(), Some(linked))?
        } else { Value::Null };
        let status = if !supplied { "regional_view" }
            else if routes["sources_suppressed"] == true { "sources_suppressed" }
            else if routes["active"] != true { "standalone_inactive" }
            else if routes["source_list"] == "merged_dynamic" { "merged_list_requires_restir_inputs" }
            else if routes["source_list"] != "sky_frame" { "unknown_list" }
            else if sky["eligible"] == 0 { "empty_support" }
            else { "sky_frame" };
        Ok(json!({
            "routes":routes, "source_status":status, "sky_frame":sky,
            "receiver_probes":probe_masks(samples)?,
            "vsm":{"active":pages["active"],"fallback_reason":pages["fallback_reason"],"mapped":pages["mapped"]},
            "local_atlas":{"active":atlas["active"],"fallback_reason":atlas["fallback_reason"]}
        }))
    }
}

fn describe_mode(meta: &mut Value, mode: Mode) {
    meta["fresh_pick"] = mode.fresh.into();
    meta["shadow_history"] = mode.history.into();
    meta["tube_shadows"] = mode.tube.into();
    meta["top_shadows"] = mode.top.into();
    meta["bytes_per_tap"] = tap_bytes(mode).into();
    if mode.fresh {
        meta["schema"] = json!("restir-shot-v4");
        meta["records"] = json!("LE RestirUniform[192], RtWaterParams.lights[16], raw_count u32, n=min(raw_count,1024) raw GpuLight[64], n rank-to-raw u32. Trailing sampled frames then UV order, one 32-byte record per tap. Residual rank u32 or MAX, residual sum Y f32, M u32, dominant rank f32, residual target Y f32, unshadowed RGB f32. M=0 is empty. With top_shadows, M is bit 22 plus 11-bit second and third ranks at bits 0 and 11, absent rank 2047.");
        meta["scope"] = json!("Current fresh picks and unshadowed RGB. Shadow-share history, visibility and final pixel energy are not sampled.");
    }
}

fn validate_pick(pick: DiReservoir, count: usize, top: bool) -> Result<()> {
    if pick.m == 0 {
        ensure!(pick == DiReservoir::default(), "DI malformed empty pick");
        return Ok(());
    }
    let valid = |rank: u32| (rank as usize) < count;
    ensure!(pick.w >= 0. && pick.w.fract() == 0. && valid(pick.w as u32), "DI dominant rank");
    ensure!(pick.light_idx == super::INVALID_LIGHT || valid(pick.light_idx), "DI residual rank");
    ensure!([pick.weight_sum, pick.p_hat, pick.light_pos_x, pick.light_pos_y, pick.light_pos_z]
        .into_iter().all(f32::is_finite), "DI nonfinite fresh pick");
    if top {
        ensure!(pick.m >> 22 == 1, "DI top rank marker");
        for rank in [pick.m & 2047, (pick.m >> 11) & 2047] {
            ensure!(rank == 2047 || valid(rank), "DI extra rank");
        }
    } else {
        ensure!(pick.m == super::M_INIT, "DI fresh candidate count");
    }
    Ok(())
}

// Strip padding and inactive GPU allocation tails in place before any bytes leave the renderer.
fn compact_views(data: &mut Vec<u8>, frames: usize, seed: u32, size: [u32; 4], n: usize,
                 ordered: bool, views: &[View], mode: Mode) -> Result<Vec<u32>> {
    ensure!((2..=MAX_FRAMES).contains(&frames) && n <= 32 && size.iter().all(|&v| v > 0), "DI dimensions");
    ensure!(views.len() == frames, "DI incomplete view observations");
    let step = stride(ordered);
    let end = frames * step;
    ensure!(!mode.fresh || ordered, "DI fresh picks require rank records");
    ensure!(data.len() == end + (frames - tap_first(frames)) * n * tap_bytes(mode), "DI length");
    let mut counts = Vec::with_capacity(frames);
    let mut out = 0;
    let mut prev = None;
    for i in 0..frames {
        let at = i * step;
        let u = bytemuck::pod_read_unaligned::<RestirUniform>(&data[at..at + UNIFORM]);
        ensure!(u.params[0] == seed.wrapping_add(i as u32) && u.size == size, "DI uniform mismatch");
        let valid = views[i].expected(i, views[0].parity, size, ordered)?;
        let expected = if valid { 1.0f32 } else { 0.0f32 };
        ensure!(u.cam_pos_valid[3].to_bits() == expected.to_bits(), "DI history mask");
        ensure!(i == 0 || prev == Some(u.prev_vp), "DI history break");
        if mode.fresh {
            ensure!((u.params[1] >> 16) == u32::from(mode.top), "DI top selection changed");
            if mode.history {
                ensure!(u.params[3] <= u32::from(valid), "DI shadow history crossed a reset");
            }
        } else if !valid && i >= tap_first(frames) {
            let start = end + (i - tap_first(frames)) * n * TWIN;
            for twin in data[start..start + n * TWIN].chunks_exact(TWIN) {
                ensure!(twin[..TWIN / 2] == twin[TWIN / 2..], "DI reset reused a sampled reservoir");
            }
        }
        prev = Some(u.cur_vp);
        let lights = bytemuck::pod_read_unaligned::<[f32; 4]>(&data[at + UNIFORM..at + UNIFORM + 16]);
        ensure!(lights[2] == LIMIT as f32, "DI capacity");
        let raw = bytemuck::pod_read_unaligned::<u32>(&data[at + PREFIX - 4..at + PREFIX]);
        counts.push(raw);
        let count = (raw as usize).min(LIMIT);
        let used = count * ROW;
        if mode.fresh && i >= tap_first(frames) {
            let start = end + (i - tap_first(frames)) * n * PICK;
            for bytes in data[start..start + n * PICK].chunks_exact(PICK) {
                validate_pick(bytemuck::pod_read_unaligned(bytes), count, mode.top)?;
            }
        }
        if ordered {
            validate_ranks(data, at, count)?;
        }
        data.copy_within(at..at + PREFIX, out);
        data.copy_within(at + TABLE..at + TABLE + used, out + PREFIX);
        out += PREFIX + used;
        if ordered {
            data.copy_within(at + STRIDE..at + STRIDE + count * 4, out);
            out += count * 4;
        }
    }
    let len = out + data.len() - end;
    data.copy_within(end.., out);
    data.truncate(len);
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    const SIZE: [u32; 4] = [960, 540, 1920, 1080];

    #[test]
    fn direct_capture_matches_only_the_same_eligible_light_records() {
        let a = GpuLight { kind: 0, intensity: 1., range: 2., ..Default::default() };
        let b = GpuLight { pos: [0., 1., 2.], ..a };
        let id = |rows: &[GpuLight]| {
            source_census(rows, rows.len() as u32, false, None).unwrap()["eligible_payload_sha256"].clone()
        };
        assert_eq!(id(&[a]), json!(eo_assets::glb::sha256_hex(bytemuck::bytes_of(&a))));
        assert_eq!(id(&[a, b]), id(&[b, GpuLight { intensity: 0., ..a }, a]));
        assert_ne!(id(&[a, b]), id(&[a, a]));
        assert_ne!(id(&[a, b]), id(&[a, b, b]));
        for changed in [GpuLight { pad: -1010., ..b }, GpuLight { pad: 2., ..b },
                        GpuLight { intensity: 2., ..b }, GpuLight { color: [1.; 3], ..b }] {
            assert_ne!(id(&[a, b]), id(&[a, changed]));
        }
    }

    #[test]
    fn direct_capture_leaves_only_transition_lamps_with_the_cluster() {
        let base = GpuLight { intensity: 1., range: 2., ..Default::default() };
        let samples = [(0, -0.625), (3, 0.375), (3, 19.375), (0, -1.), (3, 0.),
                       (0, 19.), (0, -1000.625), (1, 0.375), (0, -0.75), (3, 0.25), (3, 19.25)];
        let lamps = samples.map(|(kind, pad)| GpuLight { kind, pad, ..base });
        let record = source_census(&lamps, 11, true, Some(&[true; 11])).unwrap();
        assert_eq!(record["eligible_words"][0], 0b111_1111_1000);
        assert_eq!(record["clustered_outside_support"], 3);
        assert_eq!(record["clustered_eligible"], 8);
        assert_eq!(record["with_floor"], 1);
        assert_eq!(record["with_atlas_slot"], 2);
        assert_eq!(record["eligible_payload_sha256"],
                   source_census(&lamps[3..], 8, true, None).unwrap()["eligible_payload_sha256"]);
    }

    #[test]
    fn direct_capture_accounts_for_slot_owners_and_overflow() {
        let base = GpuLight { kind: 0, intensity: 1., range: 2., color: [1.; 3], ..Default::default() };
        let mut lights = vec![GpuLight::default(); LIMIT];
        lights[0] = base;
        lights[1] = GpuLight { kind: 6, ..base };
        lights[31] = GpuLight { kind: 11, cos_outer: -0.2, range: 0.1, pad: -1002., ..base };
        lights[32] = GpuLight { kind: 4, cos_outer: 0.2, range: 0.05, ..base };
        lights[33] = GpuLight { kind: 4, cos_outer: -0.2, range: 0.05, ..base };
        lights[LIMIT - 1] = GpuLight { pad: 12., ..base };
        let mut linked = vec![false; LIMIT];
        for i in [0, 1, 31, 32, LIMIT - 1] { linked[i] = true; }
        let record = source_census(&lights, FRAME_LIGHT_CAP + 7, true, Some(&linked)).unwrap();
        assert_eq!(record["eligible"], 4);
        assert_eq!(record["eligible_words"][0], 0x8000_0001u32);
        assert_eq!(record["eligible_words"][1], 2);
        assert_eq!(record["eligible_words"][31], 0x8000_0000u32);
        assert_eq!(record["with_floor"], 1);
        assert_eq!(record["with_atlas_slot"], 1);
        assert_eq!(record["clustered_eligible"], 3);
        assert_eq!(record["unclustered_eligible"], 1);
        assert_eq!(record["clustered_outside_support"], 2);
        assert_eq!(record["overflow"], 7);
        let merged = source_census(&lights, FRAME_LIGHT_CAP, false, None).unwrap();
        assert_eq!(merged["eligible"], 2);
        assert_eq!(merged["overflow"], 0);
        assert!(merged["clustered_eligible"].is_null());
        assert!(source_census(&lights, 3, true, None).is_err());
        assert!(source_census(&lights, FRAME_LIGHT_CAP, true, Some(&linked[..1])).is_err());
        assert_eq!(source_census(&[], 0, true, None).unwrap()["eligible"], 0);
    }

    #[test]
    fn direct_capture_separates_missing_taps_glass_and_zero_response() {
        let patches = |rows: &[[f64; 4]]| -> Value {
            json!({"patches":rows.iter().map(|rgba| json!({"rgba":rgba})).collect::<Vec<_>>()})
        };
        let mut capture = json!({"uv":[[0,0],[1,0],[0,1],[1,1]], "frame":9, "layers":{}});
        let none = probe_masks(&capture).unwrap();
        assert!(none["opaque"].is_null() && none["nonzero_di_texel"].is_null());
        capture["layers"]["normal"] = patches(&[[0.; 4], [0.,0.,0.,0.33], [0.,0.,0.,0.67], [0.,0.,0.,1.]]);
        capture["layers"]["diffuse_factor"] = patches(&[[1.;4], [1.;4], [0.,0.,0.,1.], [1.;4]]);
        capture["layers"]["restir_diffuse"] = patches(&[[0.;4], [0.,0.,0.,1.], [0.,0.01,0.,0.], [0.;4]]);
        let masks = probe_masks(&capture).unwrap();
        assert_eq!(masks["opaque"], 6);
        assert_eq!(masks["no_primary"], 1);
        assert_eq!(masks["glass"], 8);
        assert_eq!(masks["opaque_with_response"], 2);
        assert_eq!(masks["nonzero_di_texel"], 4);
        capture["layers"]["normal"] = patches(&[[0.;4]]);
        assert!(probe_masks(&capture).is_err());
    }

    fn two_frames() -> Vec<u8> {
        let mut data = vec![0xa5; 2 * STRIDE + TWIN];
        for i in 0..2 {
            let base = i * STRIDE;
            let mut u = <RestirUniform as bytemuck::Zeroable>::zeroed();
            u.cur_vp[0][0] = (i + 1) as f32;
            u.prev_vp[0][0] = i as f32;
            u.params[0] = u32::MAX.wrapping_add(i as u32);
            u.size = SIZE;
            u.cam_pos_valid[3] = i as f32;
            data[base..base + UNIFORM].copy_from_slice(bytemuck::bytes_of(&u));
            data[base + UNIFORM..base + UNIFORM + 16].copy_from_slice(bytemuck::bytes_of(&[1f32, 1., 1024., 0.]));
            data[base + PREFIX - 4..base + PREFIX].copy_from_slice(&(i as u32).to_ne_bytes());
        }
        data[STRIDE + TABLE..STRIDE + TABLE + ROW].fill(0x36);
        data[2 * STRIDE..].fill(0x71);
        data
    }

    #[test]
    fn restir_witness_compacts_only_active_rows_and_preserves_twins() {
        let mut data = two_frames();
        let mut expected = data[..PREFIX].to_vec();
        expected.extend_from_slice(&data[STRIDE..STRIDE + PREFIX]);
        expected.extend([0x36; ROW]);
        expected.extend([0x71; TWIN]);
        assert_eq!(compact(&mut data, 2, u32::MAX, SIZE, 1).unwrap(), [0, 1]);
        assert_eq!(data, expected);
        assert_eq!(half_pixel([3./1920., 19./1080.], SIZE), [1, 9]);
        assert_eq!(half_pixel([1., 1.], SIZE), [959, 539]);
    }

    #[test]
    fn restir_witness_rejects_wrong_seed_size_history_or_partial_capture() {
        let mut data = two_frames();
        assert!(compact(&mut data, 2, 7, SIZE, 1).is_err());
        assert!(compact(&mut data, 2, u32::MAX, [1; 4], 1).is_err());
        let mut data = two_frames();
        data[STRIDE + 64..STRIDE + 68].fill(0); // break the exact previous matrix link
        assert!(compact(&mut data, 2, u32::MAX, SIZE, 1).is_err());
        let mut data = two_frames();
        data.pop();
        assert!(compact(&mut data, 2, u32::MAX, SIZE, 1).is_err());
    }

    #[test]
    fn restir_witness_preserves_overflow_without_copying_a_longer_prefix() {
        let mut data = two_frames();
        data[PREFIX - 4..PREFIX].copy_from_slice(&(FRAME_LIGHT_CAP + 2).to_ne_bytes());
        assert_eq!(compact(&mut data, 2, u32::MAX, SIZE, 1).unwrap(), [FRAME_LIGHT_CAP + 2, 1]);
        assert_eq!(data.len(), 2 * PREFIX + (LIMIT + 1) * ROW + TWIN);
    }

    fn ordered_pair() -> Vec<u8> {
        let mut data = vec![0xa5; stride(true) * 2 + TWIN];
        let raw = two_frames();
        for i in 0..2 {
            let offset = i * stride(true);
            data[offset..offset + STRIDE].copy_from_slice(&raw[i * STRIDE..(i + 1) * STRIDE]);
            let n = if i == 0 { 3u32 } else { 1u32 };
            data[offset + PREFIX - 4..offset + PREFIX].copy_from_slice(&n.to_ne_bytes());
        }
        // The two first lights differ only in padding. The third has
        // a smaller last meaningful word and must sort before both.
        for (i, pair) in [[2u32,42], [2,1], [1,88]].into_iter().enumerate() {
            let start = TABLE + i * ROW;
            data[start..start+ROW].fill(0);
            data[start+56..start+ROW].copy_from_slice(bytemuck::bytes_of(&pair));
        }
        data[STRIDE..STRIDE+12].copy_from_slice(bytemuck::bytes_of(&[2u32,0,1]));
        let last = stride(true) + STRIDE;
        data[last..last+4].copy_from_slice(&0u32.to_ne_bytes());
        data[2*stride(true)..].fill(0x71);
        data
    }

    fn check_views(mut data: Vec<u8>, views: &[View], ordered: bool) -> bool {
        compact_views(&mut data, 2, u32::MAX, SIZE, 1, ordered, views, Mode::default()).is_ok()
    }

    fn fresh_pair(pick: DiReservoir, top: bool) -> Vec<u8> {
        let mut data = ordered_pair();
        data.truncate(2 * stride(true) + PICK);
        data[2 * stride(true)..].copy_from_slice(bytemuck::bytes_of(&pick));
        for i in 0..2 {
            let at = i * stride(true) + std::mem::offset_of!(RestirUniform, params);
            data[at+4..at+8].copy_from_slice(&(super::super::M_INIT | (u32::from(top) << 16)).to_ne_bytes());
            data[at+12..at+16].copy_from_slice(&(i as u32).to_ne_bytes());
        }
        data
    }

    fn fresh_bytes(data: &mut Vec<u8>, top: bool) -> Result<Vec<u32>> {
        let mode = Mode { fresh: true, history: true, top, tube: true };
        compact_views(data, 2, u32::MAX, SIZE, 1, true, &fixture_views(2, SIZE, true), mode)
    }

    #[test]
    fn restir_witness_fresh_picks_omit_temporal_slots_and_reject_false_ranks() {
        let empty = DiReservoir::default();
        let mut data = fresh_pair(empty, false);
        let mut meta = json!({"schema":"restir-shot-v3"});
        describe_mode(&mut meta, Mode::default());
        assert_eq!(meta["schema"], "restir-shot-v3");
        assert_eq!(meta["bytes_per_tap"], 64);
        describe_mode(&mut meta, Mode { fresh: true, history: true, top: false, tube: false });
        assert_eq!(meta["schema"], "restir-shot-v4");
        assert_eq!(meta["bytes_per_tap"], 32);
        assert_eq!(meta["shadow_history"], true);
        assert!(fresh_bytes(&mut ordered_pair(), false).is_err());
        assert!(!check_views(data.clone(), &fixture_views(2, SIZE, true), true));
        assert_eq!(fresh_bytes(&mut data, false).unwrap(), [3, 1]);
        assert_eq!(data.len(), 2 * PREFIX + 4 * (ROW + 4) + PICK);
        for pick in [
            DiReservoir { m: 8, w: 1., ..empty },
            DiReservoir { m: 8, light_idx: 1, ..empty },
            DiReservoir { m: 8, light_pos_y: f32::NAN, ..empty },
            DiReservoir { m: 0, light_idx: 0, ..empty },
        ] {
            assert!(fresh_bytes(&mut fresh_pair(pick, false), false).is_err());
        }
        let extra = DiReservoir { m: (1 << 22) | 1 | (2047 << 11), ..empty };
        assert!(fresh_bytes(&mut fresh_pair(extra, true), true).is_err());
    }

    #[test]
    #[ignore = "requires a GPU with hardware ray queries"]
    fn restir_witness_fresh_gpu_unshadowed_rgb_and_extra_rank_words() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use wgpu::util::DeviceExt;
        let ctx = crate::rt_scene::test_context().expect("ray query device");
        let d = &ctx.device;
        // Supply one lamp and a receiver, retaining the native sampler,
        // ranking lookup, radiometry, top selection and exact GPU layout.
        let mut source = with_shader_features(ShaderFeatures { restir_di: true, ..ShaderFeatures::NONE },
            || super::super::penumbra::source(Mode { fresh: true, history: true, tube: true, top: false }));
        let at = source.find("fn rdi_light_count(").unwrap();
        let start = at + source[at..].find('{').unwrap() + 1;
        let end = start + source[start..].find("\n}").unwrap();
        source.replace_range(start..end, "return arrayLength(&rt_local_lights);");
        source.push_str(r#"
            @compute @workgroup_size(1) fn probe_fresh_pick() {
                rdi_begin_pixel(vec2u(0));
                let surface = RdiSurface(vec3f(0.), vec3f(0., 1., 0.), 4., .5, true);
                rdi_res_out[0] = rdi_fresh_draw(surface, RDI_TILE_MAX_LIGHTS + 1u);
            }
        "#);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fresh split witness"), source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("probe_fresh_pick"),
            compilation_options: Default::default(), cache: None,
        });
        let lamp = GpuLight {
            pos: [0., 4., 0.], intensity: 64., range: 8., color: [1., 0.5, 0.25],
            dir: [0., -1., 0.], cos_inner: 0.8, cos_outer: 0.2, kind: 2, ..Default::default()
        };
        let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents, usage,
        });
        let lights = init(bytemuck::bytes_of(&lamp), U::STORAGE);
        let indices = init(&vec![0; super::super::ORDER_BUFFER_BYTES as usize], U::STORAGE);
        let pick = init(&[0; PICK], U::STORAGE | U::COPY_SRC);
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: PICK as u64, usage: U::COPY_DST | U::MAP_READ, mapped_at_creation: false,
        });
        let group = |index, entries: &[wgpu::BindGroupEntry<'_>]| d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipe.get_bind_group_layout(index), entries,
        });
        let lights_bg = group(0, &[wgpu::BindGroupEntry { binding: 16, resource: lights.as_entire_binding() }]);
        let output = group(2, &[wgpu::BindGroupEntry { binding: 2, resource: pick.as_entire_binding() }]);
        for top in [false, true] {
            let mut bytes = fresh_pair(DiReservoir::default(), top);
            let start = stride(true);
            bytes[start + TABLE..start + TABLE + ROW].copy_from_slice(bytemuck::bytes_of(&lamp));
            let u = init(&bytes[start..start + UNIFORM], U::UNIFORM);
            let frame = group(1, &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: indices.as_entire_binding() },
            ]);
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &lights_bg, &[]);
                pass.set_bind_group(1, &frame, &[]);
                pass.set_bind_group(2, &output, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&pick, 0, &read, 0, PICK as u64);
            ctx.queue.submit([enc.finish()]);
            bytes[start * 2..].copy_from_slice(&crate::read_mapped(&ctx, &read).unwrap());
            assert_eq!(fresh_bytes(&mut bytes, top).unwrap(), [3, 1]);
            let record = bytemuck::pod_read_unaligned::<DiReservoir>(&bytes[bytes.len() - PICK..]);
            assert_eq!(record.light_idx, u32::MAX);
            assert_eq!(record.w, 0.);
            assert_eq!(record.m, if top { 0x7fffff } else { super::super::M_INIT });
            let expected = 64. / 16. * (1. - 0.5f32.powi(4)).powi(2);
            for (got, c) in [record.light_pos_x, record.light_pos_y, record.light_pos_z].into_iter().zip(lamp.color) {
                assert!((got - c * expected).abs() < 1e-5, "{record:?}");
            }
            eprintln!("fresh GPU record top={top} {record:?}");
        }
    }

    fn write_validity(data: &mut [u8], pos: usize, value: f32) {
        let at = pos + std::mem::offset_of!(RestirUniform, cam_pos_valid) + 12;
        data[at..at + 4].copy_from_slice(&value.to_ne_bytes());
    }

    #[test]
    fn restir_witness_view_accepts_warm_cold_and_both_sky_recut_draws() {
        let mut views = fixture_views(2, SIZE, true);
        let mut data = ordered_pair();
        assert!(check_views(data.clone(), &views, true));
        views[0].previous = Some(views[0].active);
        views[0].had_history = true;
        assert!(!check_views(data.clone(), &views, true));
        write_validity(&mut data, 0, 1.);
        assert!(check_views(data.clone(), &views, true));
        for v in &mut views { v.sky_cut = true; }
        assert!(!check_views(data.clone(), &views, true));
        write_validity(&mut data, 0, 0.);
        assert!(!check_views(data.clone(), &views, true));
        write_validity(&mut data, stride(true), 0.);
        assert!(check_views(data.clone(), &views, true));
        views[1].sky_cut = false;
        assert!(!check_views(data, &views, true));

        let mut raw = fixture_views(2, SIZE, false);
        for v in &mut raw { v.sky_cut = true; }
        assert!(check_views(two_frames(), &raw, false));
        let mut broken = two_frames();
        write_validity(&mut broken, STRIDE, 0.);
        assert!(!check_views(broken, &raw, false));
    }

    #[test]
    fn restir_witness_tracked_raw_view_rejects_cut_history_and_mismatched_extent() {
        let mut views = fixture_views(2, SIZE, false);
        views[1].previous = Some(views[0].active);
        assert!(check_views(two_frames(), &views, false));
        views[1].sky_cut = true;
        assert!(!check_views(two_frames(), &views, false));
        let mut reset = two_frames();
        write_validity(&mut reset, STRIDE, 0.);
        assert!(check_views(reset.clone(), &views, false));
        views[1].previous = Some((1919, 1080));
        assert!(!check_views(reset, &views, false));
    }

    #[test]
    fn restir_witness_view_reset_does_not_hide_lost_view_or_wrong_output() {
        let mut views = fixture_views(2, SIZE, true);
        views[1].sky_cut = true;
        let mut data = ordered_pair();
        write_validity(&mut data, stride(true), 0.);
        assert!(check_views(data.clone(), &views, true));
        assert!(!check_views(data.clone(), &views[..1], true));
        let v = views[1];
        for invalid in [
            View { parity: 0, ..v },
            View { previous: None, ..v },
            View { previous: Some((1919, 1080)), ..v },
            View { active: (1919, 1080), ..v },
            View { allocation: (1919, 1080), ..v },
            View { had_history: false, ..v },
        ] {
            assert!(!check_views(data.clone(), &[views[0], invalid], true));
        }
        for offset in [stride(true) + 64, stride(true) + std::mem::offset_of!(RestirUniform, params),
                       2 * stride(true) + TWIN / 2] {
            let mut bad = data.clone();
            bad[offset] ^= 1;
            assert!(!check_views(bad, &views, true));
        }
    }

    #[test]
    fn restir_witness_joins_active_rank_prefixes_and_preserves_raw_order() {
        let mut data = ordered_pair();
        let mut expected = Vec::new();
        for (i, n) in [3,1].into_iter().enumerate() {
            let at = i * stride(true);
            expected.extend_from_slice(&data[at..at+PREFIX]);
            expected.extend_from_slice(&data[at+TABLE..at+TABLE+n*ROW]);
            expected.extend_from_slice(&data[at+STRIDE..at+STRIDE+n*4]);
        }
        expected.extend([0x71; TWIN]);
        assert_eq!(compact_order(&mut data, 2, u32::MAX, SIZE, 1, true).unwrap(), [3,1]);
        assert_eq!(data, expected);
    }

    #[test]
    fn restir_witness_refuses_missing_duplicate_inverted_or_stale_rank() {
        for mapping in [[2u32,0,0], [1,0,2], [2,1,0], [2,0,3]] {
            let mut data = ordered_pair();
            data[STRIDE..STRIDE+12].copy_from_slice(bytemuck::bytes_of(&mapping));
            assert!(compact_order(&mut data, 2, u32::MAX, SIZE, 1, true).is_err());
        }
        let mut data = ordered_pair();
        let at = stride(true) + STRIDE;
        data[at..at+4].copy_from_slice(&2u32.to_ne_bytes());
        assert!(compact_order(&mut data, 2, u32::MAX, SIZE, 1, true).is_err());
        assert!(compact_order(&mut two_frames(), 2, u32::MAX, SIZE, 1, true).is_err());
        assert!(compact_order(&mut ordered_pair(), 2, u32::MAX, SIZE, 1, false).is_err());
    }

    #[test]
    fn restir_witness_clamps_order_on_overflow_and_ignores_empty_tails() {
        let mut data = ordered_pair();
        data[PREFIX-4..PREFIX].copy_from_slice(&u32::MAX.to_ne_bytes());
        data[TABLE..STRIDE].fill(0);
        for i in 0..LIMIT {
            let start = STRIDE + i * 4;
            data[start..start+4].copy_from_slice(&(i as u32).to_ne_bytes());
        }
        let end = stride(true) + PREFIX;
        data[end-4..end].fill(0);
        data[stride(true)+STRIDE..stride(true)*2].fill(0xff);
        assert_eq!(compact_order(&mut data, 2, u32::MAX, SIZE, 1, true).unwrap(), [u32::MAX,0]);
        assert_eq!(data.len(), 2 * PREFIX + LIMIT * (ROW + 4) + TWIN);
    }
}
