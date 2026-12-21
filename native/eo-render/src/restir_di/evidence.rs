//! Fixed-shot ReSTIR DI inputs and sparse temporal reservoir witnesses.
//! CPU copies each active prefix after a single shot-end map. No shader changes.
use super::{DiReservoir, RestirUniform, Targets};
use crate::{GpuContext, RestirState, Renderer, rt_scene::RtScene, sky::{FRAME_LIGHT_CAP, GpuLight}};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::{mem::size_of, sync::{Mutex, OnceLock}};
use wgpu::{Buffer, BufferUsages as U};

const MAX_FRAMES: usize = 96;
const LAST: usize = 8;
const UNIFORM: usize = size_of::<RestirUniform>();
const ROW: usize = size_of::<GpuLight>();
const TWIN: usize = size_of::<DiReservoir>() * 2;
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

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("EO_RESTIR_EVIDENCE").as_deref() == Ok("1"))
}

pub(crate) fn copy_src() -> U {
    if enabled() { U::COPY_SRC } else { U::empty() }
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
        ensure!(ordered || self.previous.is_none(), "DI raw view has rank history");
        ensure!(self.previous.is_none_or(|(w, h)| w > 0 && h > 0), "DI invalid prior extent");
        let prior_ok = !ordered || self.previous == Some(full);
        let allocated = self.allocation == full;
        // Only the first frame may be cold, resized, or follow a different viewport.
        // A sky cut cannot excuse a broken chain or a skipped dispatch.
        ensure!(i == 0 || (self.had_history && allocated && prior_ok), "DI missing view predecessor");
        Ok(self.had_history && allocated && prior_ok && !(ordered && self.sky_cut))
    }
}

type Source = (Buffer, Buffer, Buffer, bool);
pub(super) struct Recorder {
    dst: Buffer,
    source: Option<Source>,
    order: Option<Buffer>,
    before: u64,
    seed: u32,
    frames: usize,
    next: usize,
    views: Vec<View>,
    size: [u32; 4],
    uv: Vec<[f32; 2]>,
    error: Option<&'static str>,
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
        self.views.push(View { active, previous, allocation, had_history, sky_cut, parity });
    }

    // Called on the very encoder that dispatched the four DI pipelines.
    pub(super) fn record(&mut self, enc: &mut wgpu::CommandEncoder, rt: &RtScene,
                         uniform: &Buffer, targets: &Targets, parity: usize, u: RestirUniform,
                         order: Option<&Buffer>) {
        if self.error.is_some() { return; }
        let i = self.next;
        if self.views.len() != i + 1 || self.views[i].parity != parity {
            self.error = Some("DI missing view or changed reservoir bank");
            return;
        }
        if i >= self.frames || self.seed.wrapping_add(i as u32) != u.params[0]
            || crate::scene_light::recorded_frame() != Some(self.before + i as u64)
            || (i > 0 && self.size != u.size)
        {
            self.error = Some("DI dispatch order, size or scene frame changed");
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
            let start = self.frames * step + (i - tap_first(self.frames)) * TWIN * self.uv.len();
            for (j, uv) in self.uv.iter().enumerate() {
                let [x, y] = half_pixel(*uv, u.size);
                let src = (y as usize * u.size[0] as usize + x as usize) * (TWIN / 2);
                copy(enc, &targets._res_init, src, start + j * TWIN, TWIN / 2);
                copy(enc, &targets._res_hist[parity], src, start + j * TWIN + TWIN / 2, TWIN / 2);
            }
        }
        self.next += 1;
    }
}

/// One synchronous convergence loop. Dropping this on any early return disarms the pass.
pub struct Shot<'a>(&'a Mutex<RestirState>);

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
        let order = locked.pass.proposal_order.as_ref().map(|p| p.indices.clone());
        if let Some(b) = &order {
            // The ordered ABI is a prefix. Other projections may retain history after it.
            ensure!(b.size() >= ORDER as u64 && b.usage().contains(U::COPY_SRC), "DI rank buffer unavailable");
        }
        let bytes = frames * stride(order.is_some()) + (frames - tap_first(frames)) * TWIN * uv.len();
        let dst = locked.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot-di-inputs"),
            size: bytes as u64,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        let seed = locked.frame_idx;
        locked.pass.recorder = Some(Box::new(Recorder {
            dst, source: None, order, before, seed, frames, next: 0,
            views: Vec::with_capacity(frames), size: [0; 4], uv, error: None,
        }));
        Ok(Some(Self(state)))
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
        ensure!(r.order.as_ref() == locked.pass.proposal_order.as_ref().map(|p| &p.indices), "DI rank owner");
        let ordered = r.order.is_some();
        let summary = compact_views(&mut data, saved, r.seed, r.size, r.uv.len(), ordered, &r.views)?;
        let xy: Vec<_> = r.uv.iter().map(|u| half_pixel(*u, r.size)).collect();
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
        drop(locked);
        Ok((meta, data))
    }
}

impl Drop for Shot<'_> {
    fn drop(&mut self) {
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
    compact_views(data, frames, seed, size, n, ordered, &fixture_views(frames, size, ordered))
}

// Strip padding and inactive GPU allocation tails in place before any bytes leave the renderer.
fn compact_views(data: &mut Vec<u8>, frames: usize, seed: u32, size: [u32; 4], n: usize,
                 ordered: bool, views: &[View]) -> Result<Vec<u32>> {
    ensure!((2..=MAX_FRAMES).contains(&frames) && n <= 32 && size.iter().all(|&v| v > 0), "DI dimensions");
    ensure!(views.len() == frames, "DI incomplete view observations");
    let step = stride(ordered);
    let end = frames * step;
    ensure!(data.len() == end + (frames - tap_first(frames)) * n * TWIN, "DI length");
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
        if !valid && i >= tap_first(frames) {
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
        compact_views(&mut data, 2, u32::MAX, SIZE, 1, ordered, views).is_ok()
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
