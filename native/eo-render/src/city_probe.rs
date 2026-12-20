//! Optional live High early city diagnostic. No class omissions or extra culls.
//! EO_LAB_CITY_PROBE=unsplit|split|timed or cycle (32 frames per mode).
//! EO_LAB_CITY_PROBE_COPY=1 also snapshots commands and early attachments
//! every 32nd frame. Exclude the copy and its later CPU poll from timings.
//! Separate render passes can change tile traffic, hidden-surface rejection,
//! overlap and VT feedback. Their nested spans are never production timings.

use crate::{COUNTER_WORDS, DRAW_ARGS_BYTES, QUERIES_PER_FRAME, Renderer, scene::GpuObject};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::{Mutex, OnceLock};

mod geometry;

// Up to seven class lists. The two outside endpoints remain city queries 2 and 3.
pub(super) const MAX_Q: u32 = QUERIES_PER_FRAME + 2 * (7 - 1);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Unsplit,
    Split,
    Timed,
    Cycle,
}

fn setting() -> Option<Mode> {
    static SETTING: OnceLock<Option<Mode>> = OnceLock::new();
    *SETTING.get_or_init(|| match std::env::var("EO_LAB_CITY_PROBE").as_deref() {
        Ok("unsplit") => Some(Mode::Unsplit),
        Ok("split") => Some(Mode::Split),
        Ok("timed") => Some(Mode::Timed),
        Ok("cycle") => Some(Mode::Cycle),
        _ => None,
    })
}

pub(super) fn copies() -> bool {
    static COPY: OnceLock<bool> = OnceLock::new();
    enabled() && *COPY.get_or_init(|| std::env::var("EO_LAB_CITY_PROBE_COPY").as_deref() == Ok("1"))
}

pub(super) fn enabled() -> bool {
    setting().is_some()
}

pub(super) type Pending = Mutex<Option<Frame>>;

struct Lane {
    name: &'static str,
    word: usize,
    offset: u64,
    bound: u32,
}

pub(super) struct Frame {
    id: u64,
    set: wgpu::QuerySet,
    base: u32,
    mode: Mode,
    lanes: Vec<Lane>,
    snapshot: Option<Snapshot>,
}

pub(super) fn arm(renderer: &Renderer, set: &wgpu::QuerySet, base: u32, id: u64) {
    if let (Some(pending), Some(mode)) = (&renderer.city_probe, setting()) {
        let mode = if mode == Mode::Cycle {
            [Mode::Unsplit, Mode::Split, Mode::Timed][(id / 32 % 3) as usize]
        } else {
            mode
        };
        *pending.lock().unwrap() = Some(Frame {
            id,
            set: set.clone(),
            base,
            mode,
            lanes: Vec::with_capacity(7),
            snapshot: None,
        });
    }
}

pub(super) fn take(renderer: &Renderer, set: &wgpu::QuerySet, base: u32, id: u64) -> Option<Frame> {
    renderer
        .city_probe
        .as_ref()?
        .lock()
        .unwrap()
        .take()
        .filter(|f| f.id == id && f.set == *set && f.base == base && !f.lanes.is_empty())
}

fn endpoints(i: u32, last: bool) -> [u32; 2] {
    let next = QUERIES_PER_FRAME + 2 * i;
    [
        if i == 0 { 2 } else { next - 1 },
        if last { 3 } else { next },
    ]
}

impl Frame {
    pub(super) fn matches(&self, ts: Option<(&wgpu::QuerySet, u32)>) -> bool {
        self.lanes.is_empty()
            && ts.is_some_and(|(set, start)| self.set == *set && self.base + 2 == start)
    }

    pub(super) fn count(&self) -> u32 {
        QUERIES_PER_FRAME
            + if self.mode == Mode::Timed {
                2 * self.lanes.len().saturating_sub(1) as u32
            } else {
                0
            }
    }

    pub(super) fn split(&self) -> bool {
        self.mode != Mode::Unsplit
    }

    pub(super) fn timestamps(&self, last: bool) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if self.mode == Mode::Split && !self.lanes.is_empty() && !last {
            return None;
        }
        let [a, b] = if self.mode == Mode::Timed {
            endpoints(self.lanes.len() as u32, last)
        } else {
            [2, 3]
        };
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: (self.mode == Mode::Timed || self.lanes.is_empty())
                .then_some(self.base + a),
            end_of_pass_write_index: (self.mode == Mode::Timed || last).then_some(self.base + b),
        })
    }

    pub(super) fn record(&mut self, counter: u64, offset: u64, bound: u32) {
        let word = (counter / 4) as usize;
        let name = match word {
            0 => "general",
            28 => "general_near",
            20 => "street",
            30 => "street_near",
            22 => "landmark",
            24 => "special",
            26 => "opaque_glass",
            _ => unreachable!("unexpected early opaque counter {word}"),
        };
        self.lanes.push(Lane {
            name,
            word,
            offset,
            bound,
        });
    }

    // The early render only reads these three buffers. Copy after the last
    // draw and before HZB/late cull, while they still name the same objects.
    pub(super) fn capture(
        &mut self,
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        colors: &[Option<wgpu::RenderPassColorAttachment<'_>>],
    ) {
        if copies() && self.id % 32 == 16 {
            self.snapshot = Snapshot::capture(r, enc, depth.texture(), colors, &self.lanes);
        }
    }

    pub(super) fn report(&self, ts: &[u64], period_ns: f64, drained_at: u64) {
        let [start, end] = [ts[2], ts[3]];
        let valid = ts[0] != 0
            && start >= ts[0]
            && end >= start
            && (end - ts[0]) as f64 * period_ns <= 1.0e10;
        let spans = self
            .lanes
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let span = (self.mode == Mode::Timed && valid)
                    .then(|| {
                        let [a, b] =
                            endpoints(i as u32, i + 1 == self.lanes.len()).map(|q| ts[q as usize]);
                        (a >= start && a <= b && b <= end).then(|| {
                            [
                                (a - start) as f64 * period_ns / 1e6,
                                (b - start) as f64 * period_ns / 1e6,
                            ]
                        })
                    })
                    .flatten();
                json!({"list":l.name, "word":l.word, "issued_slots":l.bound, "interval_ms":span})
            })
            .collect::<Vec<_>>();
        let wanted = copies() && self.id % 32 == 16;
        let copy = wanted.then(|| {
            self.snapshot.as_ref().map_or_else(
                || json!({"state":"unsupported"}),
                |s| s.describe(&self.lanes),
            )
        });
        let complete = valid
            && (self.mode != Mode::Timed || spans.iter().all(|l| !l["interval_ms"].is_null()));
        eprintln!(
            "[CITY_PROBE] {}",
            json!({
                "frame":self.id, "mode":format!("{:?}", self.mode), "last_begin_before_poll":drained_at,
                "early_ms":valid.then(|| (end-start) as f64 * period_ns / 1e6),
                "timing_complete":complete, "queries":self.count(),
                "lists":spans, "copy_requested":wanted, "copy":copy,
            })
        );
    }
}

struct Snapshot {
    buf: wgpu::Buffer,
    objects: u32,
    geometry_bytes: usize,
    // Depth first, then HDR and G-buffer in actual attachment order.
    surfaces: Vec<std::ops::Range<usize>>,
    state: std::sync::Arc<std::sync::atomic::AtomicU8>,
}

impl Snapshot {
    fn capture(
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::Texture,
        colors: &[Option<wgpu::RenderPassColorAttachment<'_>>],
        lanes: &[Lane],
    ) -> Option<Self> {
        if r.object_count == 0 || depth.format() != crate::DEPTH_FORMAT {
            return None;
        }
        let counters = (COUNTER_WORDS * 4) as u64;
        let objects = u64::from(r.object_count) * size_of::<GpuObject>() as u64;
        if counters > r.counter_buf.size() || objects > r.object_buf.size() {
            return None;
        }
        let mut geometry = counters + objects;
        for lane in lanes {
            let bytes = u64::from(lane.bound) * DRAW_ARGS_BYTES;
            if lane.offset.checked_add(bytes)? > r.draw_buf.size() {
                return None;
            }
            geometry = geometry.checked_add(bytes)?;
        }
        let mut total = geometry.next_multiple_of(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
        let mut targets = Vec::new();
        for tex in std::iter::once(depth).chain(colors.iter().flatten().map(|c| c.view.texture())) {
            let size = tex.size();
            if !tex.usage().contains(wgpu::TextureUsages::COPY_SRC)
                || tex.sample_count() != 1
                || (size.width, size.height, size.depth_or_array_layers) != (1920, 1080, 1)
            {
                return None;
            }
            let aspect = if tex.format() == crate::DEPTH_FORMAT {
                wgpu::TextureAspect::DepthOnly
            } else {
                wgpu::TextureAspect::All
            };
            let row = size.width * tex.format().block_copy_size(Some(aspect))?;
            if row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT != 0 {
                return None;
            }
            let start = total;
            total = total.checked_add(u64::from(row) * u64::from(size.height))?;
            targets.push((tex, aspect, row, start..total));
        }
        if total
            > r.look
                .device
                .limits()
                .max_buffer_size
                .min(128 * 1024 * 1024)
        {
            return None;
        }
        let buf = r.look.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("city-probe-snapshot"),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            size: total,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&r.counter_buf, 0, &buf, 0, counters);
        enc.copy_buffer_to_buffer(&r.object_buf, 0, &buf, counters, objects);
        let mut pos = counters + objects;
        for l in lanes {
            let bytes = u64::from(l.bound) * DRAW_ARGS_BYTES;
            if bytes > 0 {
                enc.copy_buffer_to_buffer(&r.draw_buf, l.offset, &buf, pos, bytes);
            }
            pos += bytes;
        }
        let mut surfaces = Vec::new();
        for (texture, aspect, row, range) in targets {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: range.start,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(texture.height()),
                    },
                },
                texture.size(),
            );
            surfaces.push(range.start as usize..range.end as usize);
        }
        let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
        let status = state.clone();
        enc.map_buffer_on_submit(&buf, wgpu::MapMode::Read, .., move |r| {
            status.store(
                if r.is_ok() { 1 } else { 2 },
                std::sync::atomic::Ordering::Release,
            );
        });
        Some(Self {
            buf,
            objects: r.object_count,
            geometry_bytes: geometry as usize,
            surfaces,
            state,
        })
    }

    // The live timer already defers its own readback. Do not wait on a probe.
    fn describe(&self, lanes: &[Lane]) -> serde_json::Value {
        match self.state.load(std::sync::atomic::Ordering::Acquire) {
            0 => return json!({"state":"pending_at_poll"}),
            1 => {}
            _ => return json!({"state":"map_failed"}),
        }
        let Ok(view) = self.buf.slice(..).get_mapped_range() else {
            return json!({"state":"range_failed"});
        };
        let hashes = self
            .surfaces
            .iter()
            .map(|range| {
                Sha256::digest(&view[range.clone()])
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            })
            .collect::<Vec<_>>();
        let geometry = geometry::describe(lanes, self.objects, &view[..self.geometry_bytes]);
        json!({"state":if geometry.is_some() {"ok"} else {"geometry_failed"},
                "bytes":view.len(), "depth_sha256":hashes[0],"color_sha256":hashes[1..],"geometry":geometry})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_ranges_cover_only_live_queries_once() {
        for count in 3..=7 {
            let mut queries = (0..count)
                .flat_map(|i| endpoints(i, i + 1 == count))
                .collect::<Vec<_>>();
            assert_eq!(queries.remove(0), 2);
            assert_eq!(queries.pop(), Some(3));
            assert_eq!(
                queries,
                (QUERIES_PER_FRAME..QUERIES_PER_FRAME + 2 * (count - 1)).collect::<Vec<_>>()
            );
            assert!(queries.iter().all(|&q| q < MAX_Q));
        }
    }
}
