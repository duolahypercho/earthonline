//! A saved camera reads the compact list and the places actually issued by
//! that draw. The inspector's asynchronous command ring is never evidence
//! for a particular picture. Neither list says how many pixels were visible.
use super::{Class, Frame, Run};
use crate::{DRAW_ARGS_BYTES, GpuContext, Renderer};
use anyhow::Result;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use wgpu::BufferUsages as Usage;

type Command = [u32; 5];
// Bound the diagnostic transfer independently of the size of the city.
// A partial list cannot establish coverage or order.
const LIMIT: u32 = 16_384;

struct Ordered {
    general_only: bool,
    places: u32,
    runs: Vec<Run>,
}

#[derive(Default)]
pub(crate) struct Capture {
    scatters: u32,
    draws: u32,
    water: bool,
    bound: Option<u32>,
    ordered: Option<Ordered>,
}

thread_local! {
    static CAMERA: RefCell<Option<(*const Renderer, Capture)>> = const { RefCell::new(None) };
}

pub(crate) fn observe(r: &Renderer, draw: impl FnOnce()) -> Option<Capture> {
    if !cfg!(test) && !crate::rt_gi::process_args().iter().any(|a| a == "--shots") {
        draw();
        return None;
    }
    struct Reset(Option<(*const Renderer, Capture)>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CAMERA.set(self.0.take());
        }
    }
    let _reset = Reset(CAMERA.replace(Some((r, Capture::default()))));
    draw();
    CAMERA.take().map(|(_, capture)| capture)
}

fn record(renderer: &Renderer, f: impl FnOnce(&mut Capture)) {
    if !crate::rt_scene::lumen_evidence::enabled() {
        return;
    }
    CAMERA.with_borrow_mut(|state| {
        if let Some((r, capture)) = state
            && std::ptr::eq(*r, renderer)
        {
            f(capture);
        }
    });
}

pub(crate) fn scatter(renderer: &Renderer) {
    record(renderer, |capture| capture.scatters += 1);
}

pub(crate) fn draw(renderer: &Renderer, water: bool, frame: Option<&Frame>, bound: Option<u32>) {
    record(renderer, |capture| {
        capture.draws += 1;
        capture.water = water;
        capture.bound = bound;
        capture.ordered = frame.map(|frame| Ordered {
            general_only: frame.general_only,
            places: frame.places,
            runs: frame.runs.clone(),
        });
    });
}

impl Capture {
    fn owner(&self) -> &'static str {
        match self.ordered.as_ref() {
            Some(o) if o.general_only => "ordered_general",
            Some(_) => "ordered_material",
            None if self.draws == 1 => "cull_list",
            None => "unavailable",
        }
    }

    fn invalid_draw(&self) -> Option<&'static str> {
        match self.draws {
            0 => Some("no_glass_draw"),
            1 if self.scatters != u32::from(self.ordered.is_some()) => {
                Some("unmatched_glass_scatter")
            }
            1 => None,
            _ => Some("multiple_glass_draws"),
        }
    }

    fn unavailable(&self, r: &Renderer) -> Option<&'static str> {
        if r.planet.is_some() {
            return Some("regional_view");
        }
        if !r.compact {
            return Some("fixed_slots");
        }
        if let Some(reason) = self.invalid_draw() {
            return Some(reason);
        }
        if self
            .ordered
            .as_ref()
            .is_some_and(|o| o.places > LIMIT || r.glass_runs.is_none())
        {
            return Some("ordered_places_unavailable");
        }
        None
    }

    /// Append copies to the existing saved-frame encoder after Candidate
    /// checks the scene, frame, draw and cache generations. No play copies.
    pub(crate) fn copy(
        &self,
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
    ) -> Option<wgpu::Buffer> {
        self.unavailable(r).is_none().then(|| {
            let ordered = self.ordered.as_ref().map_or(0, |o| 1 + o.places);
            let listed = self.source_slots(r.object_count);
            let out = r.look.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("saved glass commands"),
                size: 4 + u64::from(listed + ordered) * DRAW_ARGS_BYTES,
                usage: Usage::COPY_DST | Usage::MAP_READ,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(&r.counter_buf, 4, &out, 0, 4);
            let bytes = u64::from(listed) * DRAW_ARGS_BYTES;
            if bytes > 0 {
                enc.copy_buffer_to_buffer(
                    &r.draw_buf,
                    u64::from(r.object_count) * DRAW_ARGS_BYTES,
                    &out,
                    4,
                    bytes,
                );
            }
            if ordered > 0 {
                enc.copy_buffer_to_buffer(
                    &r.glass_runs.as_ref().unwrap().commands,
                    0,
                    &out,
                    4 + bytes,
                    u64::from(ordered) * DRAW_ARGS_BYTES,
                );
            }
            out
        })
    }

    fn source_slots(&self, objects: u32) -> u32 {
        self.ordered
            .as_ref()
            .map(|o| o.places)
            .or(self.bound)
            .unwrap_or(objects)
            .min(objects)
            .min(LIMIT)
    }

    pub(crate) fn report(
        &self,
        ctx: &GpuContext,
        r: &Renderer,
        frame: usize,
        buffer: Option<&wgpu::Buffer>,
    ) -> Result<Value> {
        let requested = super::on();
        let clustered = r.cluster_draw.is_some() && r.planet.is_none();
        let serial = r
            .cluster_draw
            .as_ref()
            .filter(|_| clustered)
            .map(|c| c.stats().submitted_serial);
        let mut output = json!({
            "shot_frame":frame, "requested":requested, "clustered":clustered, "submitted_serial":serial,
            "owner":self.owner(), "draws":self.draws, "scatters":self.scatters,
            "after_water":self.water, "scope":"Submitted city glass commands only. Pixel coverage and intra-object order are separate.",
        });
        if let Some(reason) = self.unavailable(r) {
            output["state"] = "unavailable".into();
            output["fallback_reason"] = reason.into();
            return Ok(output);
        }
        let bytes = crate::read_mapped(ctx, buffer.expect("saved glass commands"))?;
        let n = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let rows: Vec<Command> = bytes[4..]
            .chunks_exact(DRAW_ARGS_BYTES as usize)
            .map(bytemuck::pod_read_unaligned)
            .collect();
        let (source, places) = rows.split_at(self.source_slots(r.object_count) as usize);
        let panels = self
            .ordered
            .as_ref()
            .map(|_| r.glass_runs.as_ref().unwrap().panes.lock().unwrap());
        let order = panels.as_ref().map_or(&[][..], |p| p.ranked.as_slice());
        if let Some(p) = &panels {
            output["order_limits"] = json!({
                "split":p.unsure.split, "crossed":p.unsure.crossed, "left":p.unsure.left, "pairs":p.unsure.pairs,
            });
        }
        let fallback = match self.owner() {
            "ordered_general" => Some("specialized_shader_unavailable"),
            "cull_list" if !requested => Some("glass_by_material_disabled"),
            "cull_list" if r.glass_runs.is_none() => Some("glass_runs_unavailable"),
            "cull_list" => Some("glass_runs_bypassed"),
            _ => None,
        };
        output["fallback_reason"] = json!(fallback);
        output["listed"] = n.into();
        output["bound"] = json!(self.bound);
        match self.verify(r.object_count, clustered, n, source, places, order) {
            Ok(commands) => {
                output["state"] = if n == 0 { "empty" } else { "measured" }.into();
                output["commands"] = commands;
            }
            Err(reason) => {
                output["state"] = "incomplete".into();
                output["reason"] = reason.into();
            }
        }
        Ok(output)
    }
}

fn digest(commands: &[Command]) -> String {
    Sha256::digest(bytemuck::cast_slice::<Command, u8>(commands))
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

impl Capture {
    fn verify(
        &self,
        objects: u32,
        clustered: bool,
        listed: u32,
        source: &[Command],
        placed: &[Command],
        order: &[(f32, u32)],
    ) -> Result<Value, &'static str> {
        if self.bound.is_some_and(|b| listed > b) {
            return Err("draw_bound_exceeded");
        }
        if listed as usize > source.len() || listed > objects {
            return Err("source_limit_exceeded");
        }
        let (source, spare) = source.split_at(listed as usize);
        let mut sorted = source.to_vec();
        sorted.sort_unstable_by_key(|row| row[4]);
        if sorted
            .iter()
            .any(|c| c[0] == 0 || c[0] % 3 != 0 || c[1] == 0 || c[4] >= objects)
            || sorted.windows(2).any(|w| w[0][4] == w[1][4])
        {
            return Err("invalid_or_duplicate_cull_command");
        }
        let triangles = sorted
            .iter()
            .try_fold(0_u64, |sum, c| {
                sum.checked_add(u64::from(c[0] / 3) * u64::from(c[1]))
            })
            .ok_or("triangle_overflow")?;
        let mut commands = json!({
            "listed":listed, "issued":listed, "triangles":triangles, "set_sha256":digest(&sorted),
        });
        let Some(ordered) = &self.ordered else {
            if let Some(bound) = self.bound {
                // In emulation the unused part of the issued prefix must be empty.
                if bound.min(objects) as usize > source.len() + spare.len()
                    || spare.iter().any(|c| c[0] != 0 && c[1] != 0)
                {
                    return Err("unverified_cull_tail");
                }
            }
            commands["issued_sha256"] = digest(source).into();
            return Ok(commands);
        };
        let Some((counters, rows)) = placed.split_first() else {
            return Err("missing_places");
        };
        if rows.len() != ordered.places as usize || order.len() != rows.len() {
            return Err("place_count_mismatch");
        }
        let [unplaced, count, filled, total, duplicates] = *counters;
        if unplaced != 0
            || duplicates != 0
            || (clustered && (count != listed || filled != listed || u64::from(total) != triangles))
        {
            return Err("scatter_mismatch");
        }
        let mut end = 0;
        let mut issued = Vec::with_capacity(source.len());
        let mut classes = [0usize; 3];
        for (class, range) in &ordered.runs {
            if range.is_empty() || range.start < end || range.end > ordered.places {
                return Err("invalid_run_order");
            }
            end = range.end;
            for slot in range.clone().map(|s| s as usize) {
                let row = rows[slot];
                if row[0] == 0 || row[1] == 0 {
                    continue;
                }
                if order[slot].1 != row[4] {
                    return Err("wrong_pane_order");
                }
                issued.push(row);
                classes[match class {
                    Class::General => 0,
                    Class::Plain => 1,
                    Class::Sealed => 2,
                }] += 1;
            }
        }
        if rows.iter().filter(|c| c[0] > 0 && c[1] > 0).count() != issued.len() {
            return Err("place_outside_runs");
        }
        commands["issued_sha256"] = digest(&issued).into();
        issued.sort_unstable_by_key(|row| row[4]);
        if issued != sorted {
            return Err("submitted_commands_differ");
        }
        commands["ordered"] = json!({
            "calls":ordered.runs.len(), "placed":issued.len(), "unplaced":unplaced,
            "duplicate_places":duplicates, "general":classes[0], "plain":classes[1], "sealed":classes[2],
            "matches_ranked_order":true,
        });
        Ok(commands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Command = [6, 1, 0, 6, 1];
    const B: Command = [9, 1, 12, 1, 3];
    const ZERO: Command = [0; 5];
    const COUNTERS: Command = [0, 2, 2, 5, 0];
    const ORDER: [(f32, u32); 3] = [(42., 3), (10., 2), (5., 1)];

    fn ordered() -> Capture {
        Capture {
            draws: 1,
            scatters: 1,
            ordered: Some(Ordered {
                general_only: false,
                places: 3,
                runs: vec![(Class::General, 0..1), (Class::Sealed, 2..3)],
            }),
            ..Default::default()
        }
    }

    #[test]
    fn saved_glass_submission_compares_actual_order_and_ordinary_commands() {
        let placed = [COUNTERS, B, ZERO, A];
        let sorted = ordered()
            .verify(4, true, 2, &[A, B], &placed, &ORDER)
            .unwrap();
        assert_eq!(sorted["triangles"], 5);
        assert_eq!(sorted["ordered"]["placed"], 2);
        assert_eq!(sorted["ordered"]["general"], 1);
        assert_eq!(sorted["ordered"]["sealed"], 1);
        let cull = Capture {
            draws: 1,
            bound: Some(3),
            ..Default::default()
        };
        let ordinary = cull.verify(4, false, 2, &[A, B, ZERO], &[], &[]).unwrap();
        assert_eq!(ordinary["set_sha256"], sorted["set_sha256"]);
        assert_ne!(ordinary["issued_sha256"], sorted["issued_sha256"]);
        assert!(ordinary["ordered"].is_null());
        assert_eq!(ordinary["issued"], 2);
        assert_eq!(cull.owner(), "cull_list");
        assert_eq!(ordered().owner(), "ordered_material");
        let mut pending = ordered();
        pending.ordered.as_mut().unwrap().general_only = true;
        assert_eq!(pending.owner(), "ordered_general");
    }

    #[test]
    fn saved_glass_submission_needs_one_current_draw_and_its_own_scatter() {
        assert_eq!(Capture::default().invalid_draw(), Some("no_glass_draw"));
        let mut sample = ordered();
        assert_eq!(sample.invalid_draw(), None);
        sample.draws += 1;
        assert_eq!(sample.invalid_draw(), Some("multiple_glass_draws"));
        sample.draws = 1;
        sample.scatters = 0;
        assert_eq!(sample.invalid_draw(), Some("unmatched_glass_scatter"));
        sample.ordered = None;
        assert_eq!(sample.invalid_draw(), None);
        sample.scatters = 1;
        assert_eq!(sample.invalid_draw(), Some("unmatched_glass_scatter"));
    }

    #[test]
    fn saved_glass_submission_rejects_lost_duplicated_stale_or_truncated_work() {
        let mut changed = B;
        changed[2] += 3;
        for rows in [
            [COUNTERS, A, ZERO, B],
            [COUNTERS, B, ZERO, B],
            [COUNTERS, B, ZERO, ZERO],
            [COUNTERS, B, B, A],
            [COUNTERS, changed, ZERO, A],
            [[0, 2, 2, 5, 1], B, ZERO, A],
            [[0, 2, 2, 4, 0], B, ZERO, A],
        ] {
            assert!(
                ordered()
                    .verify(4, true, 2, &[A, B], &rows, &ORDER)
                    .is_err()
            );
        }
        let cull = Capture {
            draws: 1,
            bound: Some(2),
            ..Default::default()
        };
        for (listed, src) in [(3, [A, B]), (2, [B, B]), (1, [A, B]), (2, [A, ZERO])] {
            assert!(cull.verify(4, false, listed, &src, &[], &[]).is_err());
        }
        let empty = cull.verify(4, false, 0, &[ZERO, ZERO], &[], &[]).unwrap();
        assert_eq!(empty["issued"], 0);
    }
}
