//! Actual compacted opaque lists issued by this clip camera. The pass also
//! draws transparent surfaces and may replay depth or feedback. None of
//! those draws can establish an ordinary opaque model submission.
use crate::cluster_draw::kit::{BANKS, ModelOrigins};
use crate::{COUNTER_WORDS, DRAW_ARGS_BYTES, Renderer, city_list};
use serde_json::{Value, json};
use std::collections::BTreeSet;

// The watch's existing single map includes just the copied prefix. Never
// allocate a copy of the entire city or derive a fresh bound after drawing.
const COUNTERS: u64 = COUNTER_WORDS as u64 * 4;
pub(super) const BUDGET: u64 = 4 * 1024 * 1024;
const SLOTS: u32 = ((BUDGET - COUNTERS - 4 * BANKS as u64) / DRAW_ARGS_BYTES) as u32;

struct Lane {
    word: usize,
    offset: u64,
    bound: u32,
    copied: u32,
}

#[derive(Default)]
pub(super) struct Lists {
    lanes: Vec<Lane>,
    origins: std::cell::RefCell<Option<ModelOrigins>>,
    invalid: bool,
}

impl Lists {
    pub(super) fn record(&mut self, objects: u32, offset: u64, counter: u64, bound: Option<u32>) {
        let word = (counter / 4) as usize;
        if counter % 4 != 0
            || !matches!(word, 0 | 10 | 20..=31)
            || offset != city_list(counter) as u64 * u64::from(objects) * DRAW_ARGS_BYTES
            || self.lanes.iter().any(|lane| lane.word == word)
        {
            self.invalid = true;
            return;
        }
        self.lanes.push(Lane {
            word,
            offset,
            bound: bound.unwrap_or(objects).min(objects),
            copied: 0,
        });
    }

    pub(super) fn plan(&mut self) {
        if self.invalid {
            self.lanes.clear();
            return;
        }
        self.lanes.sort_by_key(|l| l.bound);
        let mut available = SLOTS;
        let n = self.lanes.len();
        for (i, lane) in self.lanes.iter_mut().enumerate() {
            lane.copied = lane.bound.min(available / (n - i) as u32);
            available -= lane.copied;
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        if self.lanes.is_empty() {
            return 0;
        }
        COUNTERS
            + self.origins.borrow().as_ref().map_or(0, ModelOrigins::bytes)
            + self
                .lanes
                .iter()
                .map(|l| u64::from(l.copied) * DRAW_ARGS_BYTES)
                .sum::<u64>()
    }

    pub(super) fn copy(
        &self,
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        mut at: u64,
    ) {
        if self.lanes.is_empty() {
            return;
        }
        enc.copy_buffer_to_buffer(&r.counter_buf, 0, staging, at, COUNTERS);
        at += COUNTERS;
        for lane in &self.lanes {
            let size = u64::from(lane.copied) * DRAW_ARGS_BYTES;
            if size != 0 {
                enc.copy_buffer_to_buffer(&r.draw_buf, lane.offset, staging, at, size);
                at += size;
            }
        }
        *self.origins.borrow_mut() = r
            .cluster_draw
            .as_ref()
            .and_then(|draw| draw.copy_model_origins(enc, staging, at));
    }

    pub(super) fn decode(&self, bytes: &[u8], tracked: &BTreeSet<u32>) -> Value {
        if self.invalid || self.lanes.is_empty() {
            return json!({"status": if self.invalid {"ambiguous"} else {"not_issued"}});
        }
        let (words, mut remaining) = bytes.split_at(COUNTERS as usize);
        let counts: [u32; COUNTER_WORDS] = bytemuck::pod_read_unaligned(words);
        let mut lists = Vec::new();
        let mut commands = Vec::new();
        let mut complete = true;
        for lane in &self.lanes {
            let count = counts[lane.word];
            let submitted = count.min(lane.bound);
            complete &= submitted <= lane.copied;
            lists.push(json!({
                "word":lane.word, "bound":lane.bound, "count":count, "copied":lane.copied,
            }));
            let (rows, rest) =
                remaining.split_at((u64::from(lane.copied) * DRAW_ARGS_BYTES) as usize);
            remaining = rest;
            for (slot, row) in rows
                .chunks_exact(DRAW_ARGS_BYTES as usize)
                .take(submitted as usize)
                .enumerate()
            {
                let [n, instances, first, vertex, object]: [u32; 5] =
                    bytemuck::pod_read_unaligned(row);
                if tracked.contains(&object) {
                    commands.push(json!({
                        "word":lane.word, "slot":slot, "scene_id":object,
                        "index_count":n, "instance_count":instances,
                        "first_index":first, "base_vertex":vertex as i32,
                    }));
                }
            }
        }
        let origins = self.origins.borrow();
        let origins = origins.as_ref().map(|layout| layout.report(remaining));
        json!({"status":if complete {"measured"} else {"copy_budget"}, "lists":lists,
            "commands":commands, "camera_origins":origins})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_model_draws_clip_by_count_bound_and_placement() {
        let mut lists = Lists::default();
        lists.record(9, 0, 0, Some(2));
        lists.record(9, 18 * DRAW_ARGS_BYTES, 40, Some(2));
        lists.record(9, 99 * DRAW_ARGS_BYTES, 112, Some(0));
        lists.plan();
        let mut words = vec![0u32; COUNTER_WORDS];
        words[0] = 1;
        words[10] = 3;
        words[28] = 1;
        for id in [34, 35, 38, 36] {
            words.extend([21, 1, id + 2, 711, id]);
        }
        assert_eq!(lists.bytes(), words.len() as u64 * 4);
        let result = lists.decode(bytemuck::cast_slice(&words), &BTreeSet::from([34, 35, 36]));
        assert_eq!(result["status"], "measured");
        assert_eq!(
            result["commands"],
            json!([
                {"word":0, "slot":0, "scene_id":34, "index_count":21, "instance_count":1, "first_index":36, "base_vertex":711},
                {"word":10, "slot":1, "scene_id":36, "index_count":21, "instance_count":1, "first_index":38, "base_vertex":711}
            ])
        );
    }

    #[test]
    fn ordinary_model_draws_distinguish_missing_and_truncated_lists() {
        let mut lists = Lists::default();
        let ids = BTreeSet::from([3]);
        assert_eq!(lists.decode(&[], &ids)["status"], "not_issued");
        lists.record(SLOTS + 1, 0, 0, None);
        lists.plan();
        assert!(lists.bytes() <= BUDGET);
        let mut words = vec![0u32; lists.bytes() as usize / 4];
        words[0] = SLOTS + 1;
        assert_eq!(
            lists.decode(bytemuck::cast_slice(&words), &ids)["status"],
            "copy_budget"
        );
        lists.record(SLOTS + 1, 0, 0, None);
        lists.plan();
        assert_eq!(lists.decode(&[], &ids)["status"], "ambiguous");
    }
}
