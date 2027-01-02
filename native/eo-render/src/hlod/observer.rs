//! Optional clip evidence. Read the same LOD selection and command list
//! as this camera. A submitted far entry covers a cell, not a pixel or a
//! guarantee that a particular building was visible inside the entry.
use super::{HlodGpu, HlodRuntime, MAX_CELLS, STATE_CELL, STATE_DISTRICT, STATE_NEAR_FADE};
use crate::{GpuContext, Renderer, authored::GpuLodGroup};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{cell::RefCell, collections::BTreeSet};

mod ordinary;

pub const MAX_MODELS: usize = 16;
pub const MAX_PLANT_ROWS: usize = 256;
const GROUP: u64 = size_of::<GpuLodGroup>() as u64;
const ROW: u64 = GROUP + 4;
const COUNTERS: u64 = 16;

#[derive(Clone, Copy, Default)]
struct Draw {
    calls: u32,
    bound: u32,
}

#[derive(Default)]
struct Capture {
    far: Draw,
    opaque: ordinary::Lists,
}

thread_local! {
    static CAMERA: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(crate) fn record_opaque(objects: u32, offset: u64, counter: u64, bound: Option<u32>) {
    CAMERA.with_borrow_mut(|camera| {
        if let Some(capture) = camera {
            capture.opaque.record(objects, offset, counter, bound);
        }
    });
}

// Observe the issuing call, including a measured zero limit. Never use
// commands left in the buffer by an earlier camera or a skipped pass.
pub(super) fn record_draw(gpu: &HlodGpu, bound: Option<u32>) {
    CAMERA.with_borrow_mut(|camera| {
        let Some(Capture { far: draw, .. }) = camera else {
            return;
        };
        draw.calls += 1;
        draw.bound = if gpu.fallback {
            gpu.frame_bound()
        } else {
            bound
                .or_else(|| gpu.counted.get().map(|lists| lists.bound(0)))
                .unwrap_or(MAX_CELLS)
                .min(MAX_CELLS)
        };
    });
}

struct Target {
    group: u32,
    cell: Option<u32>,
    district_chunk: Option<u32>,
}

impl Target {
    fn new(group: u32, runtime: Option<&HlodRuntime>) -> Self {
        let cell = runtime
            .and_then(|r| r.set.group_cell.get(group as usize))
            .copied()
            .filter(|&entry| entry < MAX_CELLS);
        // Same per-cell order as hlod_district::chunk_by_cell.
        let district_chunk = runtime
            .zip(cell)
            .and_then(|(r, entry)| {
                r.districts.iter().find_map(|d| {
                    d.cells
                        .iter()
                        .position(|&cell| cell == entry)
                        .map(|i| d.entry + i as u32)
                })
            })
            .filter(|&entry| entry < MAX_CELLS);
        Self {
            group,
            cell,
            district_chunk,
        }
    }

    fn report(&self, g: GpuLodGroup, state: Option<u32>, commands: Option<&[u32]>) -> Value {
        let flags = state.unwrap_or(0);
        // lod_select: the detailed object also participates throughout
        // the near cross-fade. No near/footprint draw is inferred here.
        let near = g.ready == 1 && g.detailed == 1;
        let fade = flags & STATE_NEAR_FADE != 0;
        let count = |entry: Option<u32>| {
            commands.zip(entry).map(|(words, id)| {
                words
                    .chunks_exact(5)
                    .filter(|c| c[0] != 0 && c[1] == 1 && c[4] == id)
                    .count()
            })
        };
        json!({
            "group": self.group, "center": g.center, "radius_m": g.radius,
            "ready": g.ready == 1, "detailed": g.detailed == 1, "hlod_state": state,
            "near_selected": near || fade, "footprint_selected": !near && flags == 0,
            "near_fade": fade, "share_u8": (flags >> 8) & 255,
            "cell_selected": flags & STATE_CELL != 0,
            "district_selected": flags & STATE_DISTRICT != 0,
            "cell_entry": self.cell, "cell_commands": count(self.cell),
            "district_chunk_entry": self.district_chunk, "district_chunk_commands": count(self.district_chunk),
        })
    }
}

/// A single reusable staging buffer for one explicitly tracked clip.
pub struct Watch {
    targets: Vec<Target>,
    rows: BTreeSet<u32>,
    staging: wgpu::Buffer,
    far_bytes: u64,
    frame: Capture,
}

impl Watch {
    pub fn new(
        ctx: &GpuContext,
        renderer: &Renderer,
        runtime: Option<&HlodRuntime>,
        groups: &[u32],
    ) -> Result<Self> {
        Self::new_with_rows(ctx, renderer, runtime, groups, &[])
    }

    /// Planted cutouts have scene rows but no authored model LOD group.
    pub fn new_with_rows(
        ctx: &GpuContext,
        renderer: &Renderer,
        runtime: Option<&HlodRuntime>,
        groups: &[u32],
        rows: &[u32],
    ) -> Result<Self> {
        ensure!(
            (!groups.is_empty() || !rows.is_empty()) && groups.len() <= MAX_MODELS,
            "invalid tracked model count"
        );
        let rows = plant_rows(rows, renderer.object_count)?;
        ensure!(
            renderer.planet.is_none() && groups.iter().all(|&g| g < renderer.group_count),
            "tracked model group unavailable in this scene"
        );
        // Keep a nonempty map even for an unissued plant-only camera.
        let far_bytes = if groups.is_empty() {
            COUNTERS
        } else {
            groups.len() as u64 * ROW + COUNTERS + u64::from(MAX_CELLS) * crate::DRAW_ARGS_BYTES
        };
        let size = far_bytes
            + if renderer.compact {
                ordinary::BUDGET
            } else {
                0
            };
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clip-model-lod"),
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        Ok(Self {
            targets: groups.iter().map(|&g| Target::new(g, runtime)).collect(),
            rows,
            staging,
            far_bytes,
            frame: Capture::default(),
        })
    }

    pub fn capture(&mut self, encode: impl FnOnce()) {
        struct Restore(Option<Capture>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CAMERA.set(self.0.take());
            }
        }
        let _restore = Restore(CAMERA.replace(Some(Capture::default())));
        encode();
        self.frame = CAMERA.take().unwrap_or_default();
        self.frame.opaque.plan_with_rows(self.rows.len());
    }

    pub fn copy(&self, renderer: &Renderer, enc: &mut wgpu::CommandEncoder) {
        let mut at = 0;
        for target in &self.targets {
            let group = u64::from(target.group);
            enc.copy_buffer_to_buffer(&renderer.group_buf, group * GROUP, &self.staging, at, GROUP);
            enc.copy_buffer_to_buffer(
                &renderer.hlod_state_buf,
                group * 4,
                &self.staging,
                at + GROUP,
                4,
            );
            at += ROW;
        }
        let draw = self.frame.far;
        if !self.targets.is_empty()
            && draw.calls == 1
            && let Some(gpu) = renderer.hlod.get()
        {
            enc.copy_buffer_to_buffer(&gpu.count_buf, 0, &self.staging, at, COUNTERS);
            if draw.bound != 0 {
                enc.copy_buffer_to_buffer(
                    &gpu.cmd_buf,
                    0,
                    &self.staging,
                    at + COUNTERS,
                    u64::from(draw.bound) * crate::DRAW_ARGS_BYTES,
                );
            }
        }
        self.frame.opaque.copy(
            renderer,
            enc,
            &self.staging,
            self.far_bytes,
            !self.targets.is_empty(),
            &self.rows,
        );
    }

    pub fn read(&self, ctx: &GpuContext, renderer: &Renderer) -> Result<Value> {
        let bytes = crate::read_mapped_prefix(
            ctx,
            &self.staging,
            self.far_bytes + self.frame.opaque.bytes(),
        )?;
        let (far, opaque) = bytes.split_at(self.far_bytes as usize);
        let mut report = if self.targets.is_empty() {
            json!({"models": [], "far_commands": {"status": "not_requested"}})
        } else {
            decode(
                &self.targets,
                renderer.hlod.get().is_some(),
                self.frame.far,
                far,
            )?
        };
        let groups = self
            .targets
            .iter()
            .map(|target| target.group)
            .collect::<Vec<_>>();
        let ids = if groups.is_empty() {
            BTreeSet::new()
        } else {
            renderer.tracked_model_scene_ids(&groups)
        };
        ensure!(
            ids.is_disjoint(&self.rows),
            "plant and model share a scene row"
        );
        let (models, plants) = self.frame.opaque.decode_with_rows(opaque, &ids, &self.rows);
        report["opaque_draws"] = models;
        if let Some(plants) = plants {
            report["plant_draws"] = plants;
        }
        Ok(report)
    }
}

fn plant_rows(rows: &[u32], objects: u32) -> Result<BTreeSet<u32>> {
    ensure!(rows.len() <= MAX_PLANT_ROWS, "too many tracked plant rows");
    let ids = rows.iter().copied().collect::<BTreeSet<_>>();
    ensure!(
        ids.len() == rows.len() && ids.iter().all(|&id| id < objects),
        "duplicate or unavailable tracked plant row"
    );
    Ok(ids)
}

fn decode(targets: &[Target], attached: bool, draw: Draw, bytes: &[u8]) -> Result<Value> {
    let (rows, far) = bytes.split_at(targets.len() * ROW as usize);
    let mut issued = None;
    let summary = if !attached {
        json!({"status":"unattached"})
    } else if draw.calls != 1 {
        json!({"status": if draw.calls == 0 {"not_issued"} else {"ambiguous"}, "calls":draw.calls})
    } else {
        let [count, _, in_frustum, occluded]: [u32; 4] =
            bytemuck::pod_read_unaligned(&far[..COUNTERS as usize]);
        let n = count.min(draw.bound) as usize;
        let at = COUNTERS as usize;
        issued = Some(bytemuck::pod_collect_to_vec::<u8, u32>(
            &far[at..at + n * crate::DRAW_ARGS_BYTES as usize],
        ));
        json!({
            "status":"measured", "capacity":draw.bound, "culled_list_count":count,
            "issued_prefix":n, "above_bound":count.saturating_sub(draw.bound),
            "in_frustum":in_frustum, "occluded":occluded,
        })
    };
    let mut models = Vec::new();
    for (target, row) in targets.iter().zip(rows.chunks_exact(ROW as usize)) {
        let group: GpuLodGroup = bytemuck::pod_read_unaligned(&row[..GROUP as usize]);
        ensure!(
            group.kind == 0 && group.ready <= 1 && group.detailed <= 1,
            "tracked group {} is not an authored model",
            target.group
        );
        let state = attached.then(|| bytemuck::pod_read_unaligned::<u32>(&row[GROUP as usize..]));
        models.push(target.report(group, state, issued.as_deref()));
    }
    Ok(json!({"far_commands": summary, "models": models}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracked_plant_rows_are_unique_and_bounded_in_this_scene() {
        assert_eq!(plant_rows(&[7, 1], 8).unwrap(), BTreeSet::from([1, 7]));
        assert!(plant_rows(&[7, 7], 8).is_err());
        assert!(plant_rows(&[8], 8).is_err());
        let excess = (0..=MAX_PLANT_ROWS as u32).collect::<Vec<_>>();
        assert!(plant_rows(&excess, u32::MAX).is_err());
    }

    fn capture(state: u32, ready: u32, detailed: u32, attached: bool, draw: Draw) -> Value {
        let target = Target {
            group: 1,
            cell: Some(8),
            district_chunk: Some(35),
        };
        let g = GpuLodGroup {
            center: [0.; 3],
            radius: 1.,
            ready,
            detailed,
            kind: 0,
            level: 0,
        };
        let mut bytes = bytemuck::bytes_of(&g).to_vec();
        let words = [
            state, 3, 6, 4, 1, 9, 1, 0, 0, 8, 0, 1, 9, 0, 8, 9, 1, 0, 0, 35, 3, 1, 0, 0,
            8, // stale tail beyond the GPU counter
        ];
        bytes.extend_from_slice(bytemuck::cast_slice(&words));
        decode(&[target], attached, draw, &bytes).unwrap()
    }

    #[test]
    fn tracked_model_distinguishes_missing_draw_from_a_zero_bound() {
        for (attached, calls, reason) in [
            (false, 0, "unattached"),
            (true, 0, "not_issued"),
            (true, 2, "ambiguous"),
        ] {
            let report = capture(STATE_CELL, 0, 0, attached, Draw { calls, bound: 8 });
            assert_eq!(report["far_commands"]["status"], reason);
            let row = &report["models"][0];
            assert!(row["cell_commands"].is_null() && row["district_chunk_commands"].is_null());
            assert_eq!(row["footprint_selected"], !attached);
        }
        let report = capture(STATE_CELL, 0, 0, true, Draw { calls: 1, bound: 0 });
        assert_eq!(report["models"][0]["cell_commands"], 0);
        assert_eq!(report["far_commands"]["above_bound"], 3);
    }

    #[test]
    fn tracked_model_counts_only_submitted_cell_and_district_commands() {
        let both = STATE_CELL | STATE_DISTRICT;
        let bound = capture(both, 0, 0, true, Draw { calls: 1, bound: 2 });
        assert_eq!(bound["far_commands"]["above_bound"], 1);
        assert_eq!(bound["models"][0]["cell_commands"], 1);
        assert_eq!(bound["models"][0]["district_chunk_commands"], 0);
        let all = capture(both, 0, 0, true, Draw { calls: 1, bound: 4 });
        assert_eq!(all["models"][0]["cell_commands"], 1);
        assert_eq!(all["models"][0]["district_chunk_commands"], 1);
    }

    #[test]
    fn tracked_model_reports_near_and_far_selection_during_cold_return() {
        let draw = Draw { calls: 1, bound: 3 };
        for (state, ready, detailed, near, footprint, cell) in [
            (0, 0, 1, false, true, false),
            (STATE_CELL, 0, 1, false, false, true),
            (
                STATE_CELL | STATE_NEAR_FADE | (127 << 8),
                1,
                0,
                true,
                false,
                true,
            ),
            (0, 1, 1, true, false, false),
            (0, 1, 0, false, true, false),
        ] {
            let row = &capture(state, ready, detailed, true, draw)["models"][0];
            assert_eq!(row["near_selected"], near);
            assert_eq!(row["footprint_selected"], footprint);
            assert_eq!(row["cell_selected"], cell);
            assert_eq!(row["share_u8"], (state >> 8) & 255);
        }
    }
}
