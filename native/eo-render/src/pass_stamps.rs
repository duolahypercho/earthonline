//! Timestamp pairs for the passes without a slot of their own (`lib.rs`, `look.rs`, `sky.rs` and
//! `lighting.rs` hold the fixed slots). A pass asks for its pair where it begins, and the pairs
//! are handed out in that order: the ones a frame wrote are the first of its range, so a pass
//! that did not run leaves no hole to resolve.
//!
//! Only `perf_log::LiveGpuTimer` arms a frame, and only for `gpu_frame_detail`
//! (`EO_LAB_FRAME_DETAIL`, see native/README.md), whose `passes` they are. In every other frame
//! a pass gets nothing and is recorded as it would be without this file.

use std::cell::RefCell;

/// Pairs of one frame. A pass past them runs untimed and is counted.
const PAIRS: u32 = 64;
/// Queries of one frame.
pub(crate) const QUERIES: u32 = PAIRS * 2;

/// What a frame's passes took, in the order they began.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Taken {
    /// The pass of each pair from the first of the range on. A name comes again when its pass does.
    pub names: Vec<&'static str>,
    /// Passes that found no pair left.
    pub left_out: u32,
}

impl Taken {
    /// The first query of the next pair.
    fn next(&mut self, name: &'static str) -> Option<u32> {
        let pair = self.names.len() as u32;
        if pair == PAIRS {
            self.left_out += 1;
            return None;
        }
        self.names.push(name);
        Some(pair * 2)
    }

    /// Queries written, from the first of the range on.
    pub fn count(&self) -> u32 {
        self.names.len() as u32 * 2
    }
}

struct Frame {
    set: wgpu::QuerySet,
    base: u32,
    taken: Taken,
}

thread_local! {
    // the render thread's frame between `arm` and `take`
    static FRAME: RefCell<Option<Frame>> = const { RefCell::new(None) };
}

/// The coming frame's passes write into `set` from `base` on, `QUERIES` at most.
pub(crate) fn arm(set: wgpu::QuerySet, base: u32) {
    FRAME.with(|f| *f.borrow_mut() = Some(Frame { set, base, taken: Taken::default() }));
}

/// The frame is recorded: no more pairs. What its passes took, nothing when it was not armed.
pub(crate) fn take() -> Taken {
    FRAME.with(|f| f.borrow_mut().take()).map_or_else(Taken::default, |f| f.taken)
}

/// One pass's pair, when its frame is timed.
pub(crate) struct Stamp(Option<(wgpu::QuerySet, u32)>);

/// The pair of the pass that begins now.
pub(crate) fn stamp(name: &'static str) -> Stamp {
    Stamp(FRAME.with(|f| {
        let mut f = f.borrow_mut();
        let f = f.as_mut()?;
        Some((f.set.clone(), f.base + f.taken.next(name)?))
    }))
}

impl Stamp {
    fn ts(&self) -> crate::lighting::Ts<'_> {
        self.0.as_ref().map(|(set, at)| (set, *at))
    }

    pub fn compute(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        crate::lighting::compute_writes(self.ts(), 0)
    }

    pub fn render(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        crate::lighting::render_writes(self.ts(), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_follow_the_passes_and_the_rest_are_counted() {
        let mut t = Taken::default();
        assert_eq!(t.count(), 0);
        assert_eq!([t.next("a"), t.next("b"), t.next("a")], [Some(0), Some(2), Some(4)]);
        assert_eq!(t.names, ["a", "b", "a"], "a pass that runs twice has two pairs");
        while t.names.len() < PAIRS as usize {
            assert!(t.next("c").is_some_and(|q| q + 1 < QUERIES));
        }
        assert_eq!((t.next("d"), t.next("d")), (None, None));
        assert_eq!((t.left_out, t.count()), (2, QUERIES));
    }

    #[test]
    fn a_frame_that_is_not_armed_times_nothing() {
        let s = stamp("a");
        assert!(s.compute().is_none() && s.render().is_none());
        assert_eq!(take(), Taken::default());
    }
}
