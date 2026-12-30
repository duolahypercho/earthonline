//! Per-frame timestamps for scripted play and connected drives. Each caller waits
//! for submission i - 2 before recording frame i and drains the queue before readback.
use super::{TS_FRAMES, read_resolved, ts_chunk_stride};
use anyhow::Result;
use eo_render::{GpuContext, QUERIES_PER_FRAME, wgpu};

/// Metal has a small limit on live counter buffers. Reuse two sets regardless of
/// route length. Only the resolved bytes, in frame order, grow with the route.
pub(crate) struct FrameTimer {
    queries: [wgpu::QuerySet; 2],
    resolved: wgpu::Buffer,
    written: usize,
}

impl FrameTimer {
    pub(crate) fn new(ctx: &GpuContext, frames: usize) -> Option<Self> {
        if !ctx.timestamps || frames == 0 { return None; }
        let bytes = (frames.div_ceil(TS_FRAMES) as u64).checked_mul(ts_chunk_stride(QUERIES_PER_FRAME))?;
        if bytes > ctx.device.limits().max_buffer_size { return None; }
        let queries = std::array::from_fn(|_| ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("route-frame-times"), ty: wgpu::QueryType::Timestamp,
            count: TS_FRAMES as u32 * QUERIES_PER_FRAME,
        }));
        let resolved = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolved-route-times"), size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Some(Self { queries, resolved, written: 0 })
    }

    pub(crate) fn slot(&self, frame: usize) -> (&wgpu::QuerySet, u32) {
        (&self.queries[frame / TS_FRAMES % self.queries.len()], (frame % TS_FRAMES) as u32 * QUERIES_PER_FRAME)
    }

    fn resolve_completed(&mut self, enc: &mut wgpu::CommandEncoder, completed: usize) {
        while self.written < completed {
            let n = (completed - self.written).min(TS_FRAMES);
            let offset = (self.written / TS_FRAMES) as u64 * ts_chunk_stride(QUERIES_PER_FRAME);
            enc.resolve_query_set(self.slot(self.written).0, 0..n as u32 * QUERIES_PER_FRAME, &self.resolved, offset);
            self.written += n;
        }
    }

    // On Metal, resolving in the submission that writes the last end-of-pass
    // timestamp can return an unwritten sample. Count only completed whole sets.
    pub(crate) fn resolve_ready(&mut self, enc: &mut wgpu::CommandEncoder, frame: usize) {
        self.resolve_completed(enc, frame.saturating_sub(1) / TS_FRAMES * TS_FRAMES);
    }

    /// A wall-clock route can stop before its frame cap, even in the middle of a set.
    pub(crate) fn read(mut self, ctx: &GpuContext, frames: usize) -> Result<Vec<u64>> {
        if self.written < frames {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            self.resolve_completed(&mut enc, frames);
            eo_render::pace::submit(&ctx.queue, [enc.finish()]);
        }
        let mut ticks = read_resolved(ctx, &self.resolved, frames.div_ceil(TS_FRAMES), QUERIES_PER_FRAME, ts_chunk_stride(QUERIES_PER_FRAME))?;
        ticks.truncate(frames * QUERIES_PER_FRAME as usize);
        Ok(ticks)
    }
}

/// Match the city benchmark's CPU + GPU definition. A missing or inverted
/// timestamp invalidates the route rather than shifting later samples.
pub(crate) fn frame_times(cpu: &[f64], stamps: &[u64], period_ns: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut gpu = Vec::with_capacity(cpu.len());
    let mut total = Vec::with_capacity(cpu.len());
    let end = eo_render::look::Q_POST as usize + 1;
    for (i, &ms) in cpu.iter().enumerate() {
        let offset = i * QUERIES_PER_FRAME as usize;
        let q = stamps.get(offset..=offset + end)?;
        if q[0] == 0 || q[end] <= q[0] { return None; }
        let gpu_ms = (q[end] - q[0]) as f64 * period_ns / 1e6;
        if !gpu_ms.is_finite() || gpu_ms <= 0. { return None; }
        gpu.push(gpu_ms);
        total.push(ms + gpu_ms);
    }
    Some((gpu, total))
}

#[test]
fn route_times_cover_each_frame_across_the_metal_set_limit() {
    let count = QUERIES_PER_FRAME as usize;
    let end = eo_render::look::Q_POST as usize + 1;
    let frames = 32 * (wgpu::QUERY_SET_MAX_QUERIES as usize / count) + 1;
    let mut stamps = vec![0; frames * count];
    for (i, q) in stamps.chunks_exact_mut(count).enumerate() {
        q[0] = 1 + i as u64 * 10_000;
        q[end] = q[0] + (i + 1) as u64;
    }
    let cpu = vec![2.; frames];
    for n in [1, TS_FRAMES - 1, TS_FRAMES, TS_FRAMES + 1, TS_FRAMES * 2, frames] {
        let (gpu, total) = frame_times(&cpu[..n], &stamps[..n * count], 1.).unwrap();
        assert_eq!(gpu.len(), n);
        assert_eq!(total.len(), n);
        for i in 0..n {
            assert_eq!(gpu[i], (i + 1) as f64 / 1e6);
            assert_eq!(total[i], cpu[i] + gpu[i]);
        }
        assert!(frame_times(&cpu[..n], &stamps[..(n - 1) * count + end], 1.).is_none());
    }
    stamps[TS_FRAMES * count + end] = stamps[TS_FRAMES * count] - 1;
    assert!(frame_times(&cpu, &stamps, 1.).is_none());
}
