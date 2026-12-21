//! Share the same draw selection and shader pair between the ordinary
//! renderer and the opt-in same-frame correctness checks.
use crate::ClassPipelines;
use wgpu::RenderPipeline;

// Keep street-near (bit 3) on its unmodified production pipeline.
pub(crate) const PARTIAL: u8 = 127 & !(1 << 3);

/// Counter offsets identify the seven original *early* command ranges.
/// A mask must never be interpreted as a material or asset identifier.
pub(crate) fn lane(word: u64) -> u8 {
    match word {
        0 => 0,
        28 => 1,
        20 => 2,
        30 => 3,
        22 => 4,
        24 => 5,
        26 => 6,
        _ => panic!("unexpected VT comparison list {word}"),
    }
}

fn select(cp: &ClassPipelines, bit: u8) -> &RenderPipeline {
    match bit {
        0 => &cp.general,
        1 => cp.general_near.as_ref().expect("volume general"),
        2 => &cp.street,
        3 => cp.street_near.as_ref().expect("volume street"),
        4 => &cp.landmark,
        5 => cp.special.as_ref().expect("special"),
        6 => cp.glass.as_ref().expect("opaque glass"),
        _ => unreachable!(),
    }
}

pub(crate) struct Pipelines {
    pub(crate) read: ClassPipelines,
    pub(crate) feedback: Option<ClassPipelines>,
}

impl Pipelines {
    pub(crate) fn pair<'a>(
        &'a self,
        original: &'a ClassPipelines,
        mask: u8,
        counter: u64,
    ) -> (&'a RenderPipeline, Option<&'a RenderPipeline>) {
        assert_eq!(counter % 4, 0);
        let bit = lane(counter / 4);
        if mask & (1 << bit) == 0 {
            (select(original, bit), None)
        } else {
            let writer = self.feedback.as_ref().expect("active VT comparison writer");
            (select(&self.read, bit), Some(select(writer, bit)))
        }
    }
}

// Production admission uses actual ordered draw lists, independent of
// timestamp allocation and diagnostics. Replaced pipelines (including
// hot reloads), partial layouts and non-opaque passes keep the old path.
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
const EARLY: [u64; 7] = [0, 28, 20, 30, 22, 24, 26];

fn full_layout(p: &ClassPipelines) -> bool {
    p.general_near.is_some() && p.street_near.is_some() && p.special.is_some() && p.glass.is_some()
}

fn matches_lists<T: PartialEq>(original: &[T; 7], lists: &[(&T, u64, u64)]) -> bool {
    lists.len() == EARLY.len()
        && lists
            .iter()
            .enumerate()
            .all(|(i, &(pipeline, _, counter))| counter == 4 * EARLY[i] && pipeline == &original[i])
}

pub(crate) struct Active {
    original: [RenderPipeline; 7],
    pub(crate) pipelines: Pipelines,
    /// Only allocated for paired and no-copy VT writer experiments.
    pub(crate) batch: Option<Box<[RenderPipeline; 2]>>,
    submitted: [AtomicU64; 7],
    last: AtomicU8,
}

impl Active {
    pub(crate) fn new(original: &ClassPipelines, pipelines: Pipelines) -> Option<Self> {
        if !full_layout(original)
            || !full_layout(&pipelines.read)
            || !full_layout(pipelines.feedback.as_ref()?)
        {
            return None;
        }
        Some(Self {
            original: EARLY.map(|word| select(original, lane(word)).clone()),
            pipelines,
            batch: None,
            submitted: std::array::from_fn(|_| AtomicU64::new(0)),
            last: AtomicU8::new(0),
        })
    }
    pub(crate) fn matches(&self, lists: &[(&RenderPipeline, u64, u64)]) -> bool {
        matches_lists(&self.original, lists)
    }
    pub(crate) fn matches_classes(&self, cp: &ClassPipelines) -> bool {
        full_layout(cp)
            && self
                .original
                .iter()
                .enumerate()
                .all(|(i, p)| p == select(cp, i as u8))
    }
    pub(crate) fn begin_frame(&self) {
        self.last.store(0, Ordering::Relaxed);
    }
    pub(crate) fn record(&self, counter: u64) {
        let bit = lane(counter / 4);
        self.last.fetch_or(1 << bit, Ordering::Relaxed);
        self.submitted[bit as usize].fetch_add(1, Ordering::Relaxed);
    }
}

impl crate::Renderer {
    /// Counts encoded feedback lists. Actual per-page weights belong to the
    /// ordinary VT cache and can be zero for a submitted list.
    pub fn vt_split_status(&self) -> serde_json::Value {
        let counts = self
            .vt_split
            .as_ref()
            .map(|v| v.submitted.each_ref().map(|n| n.load(Ordering::Relaxed)));
        serde_json::json!({
            "requested":crate::pbr_pipeline::vt_split_feedback(),
            "compiled":self.vt_split.is_some(),
            "early_counter_words":EARLY,
            "writer_lists_encoded":counts,
            "last_encode_writer_mask":self.vt_split.as_ref().map(|v|v.last.load(Ordering::Relaxed))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_requires_all_original_pipelines_in_early_order() {
        let original = [1, 3, 5, 7, 9, 11, 13];
        let lists: [_; 7] = std::array::from_fn(|i| (&original[i], 17, EARLY[i] * 4));
        assert!(matches_lists(&original, &lists));
        assert!(!matches_lists(&original, &lists[..6]));
        for i in 0..7 {
            let mut changed = lists;
            changed[i].0 = &2;
            assert!(!matches_lists(&original, &changed));
            changed[i] = lists[i];
            changed[i].2 += 4;
            assert!(!matches_lists(&original, &changed));
            assert_eq!(lane(EARLY[i]), i as u8);
            assert_eq!(PARTIAL & (1 << i) != 0, EARLY[i] != 30);
        }
    }
}
