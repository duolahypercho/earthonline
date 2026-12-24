//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): which variant is built next, and
//! the counts it goes by.
//!
//! The builders are far slower than the frames, so what is built first decides for how long the
//! screen pays for general shaders after a change of place. A pipeline is worth what it draws now
//! (pixels where the renderer says them, else what the last frame issued) times its size. The queue
//! is weighed again each time a builder is free.

// (of std and nothing of this crate: eo-render compiles this file once more to run its tests)
use std::{
    sync::atomic::{AtomicU32, AtomicU64, Ordering},
    vec::Vec,
};

/// Every such turn takes what has waited longest, so that nothing waits for ever.
pub(super) const OLDEST_EVERY: u32 = 8;
/// Builds that may fail before a pipeline is left as it is.
const TRIES: u8 = 3;
/// The wait after the first failed build (milliseconds); twice as long after each further one.
const AGAIN_AFTER_MS: u32 = 60_000;
/// Frames for which what a pipeline issued counts: some do their work every few frames only.
const RECENT: u32 = 8;

/// What a waiting pipeline is compared by, the first field first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Key {
    /// Pixels, threads or draws of the frame times the shader's size.
    pub worth: u64,
    /// The words of an earlier run: the system's shader cache has that code.
    pub soon: bool,
    pub rank: usize,
    pub size: usize,
}

pub(super) fn worth(amount: u64, size: usize) -> u64 {
    amount.saturating_mul(size as u64)
}

/// How long to wait before the next try after `fails` failed builds (at least 1); `None`: no more.
pub(super) fn again_after(fails: u8) -> Option<u32> {
    (fails < TRIES).then(|| AGAIN_AFTER_MS << (fails.max(1) - 1))
}

/// What waits for a builder, in the order it came.
pub(super) struct Queue<T> {
    waiting: Vec<T>,
    turns: u32,
}

impl<T> Queue<T> {
    pub(super) const fn new() -> Self {
        Self {
            waiting: Vec::new(),
            turns: 0,
        }
    }

    pub(super) fn push(&mut self, item: T) {
        self.waiting.push(item);
    }

    /// The one for the builder that is free now, by what `key` says now; of equals the oldest.
    pub(super) fn take(&mut self, key: impl Fn(&T) -> Key) -> Option<T> {
        if self.waiting.is_empty() {
            return None;
        }
        self.turns = self.turns.wrapping_add(1);
        let at = if self.turns % OLDEST_EVERY == 0 {
            0
        } else {
            let keys = self.waiting.iter().map(key).enumerate();
            // (`max_by_key` keeps the last of equals)
            keys.rev().max_by_key(|(_, k)| *k).map_or(0, |(i, _)| i)
        };
        Some(self.waiting.remove(at))
    }
}

/// What a pipeline issued in the last frame it was used in.
#[derive(Debug, Default)]
pub(super) struct Used {
    frame: AtomicU32,
    count: AtomicU64,
    before: AtomicU64,
}

impl Used {
    /// `n` draws or threads in frame `frame`. (Encoders on two threads at once would only miscount.)
    pub(super) fn add(&self, frame: u32, n: u64) {
        let last = self.frame.swap(frame, Ordering::Relaxed);
        if last != frame {
            let count = self.count.swap(0, Ordering::Relaxed);
            // (a frame long ago says nothing about the one now)
            let whole = if frame.wrapping_sub(last) <= RECENT { count } else { 0 };
            self.before.store(whole, Ordering::Relaxed);
        }
        self.count.fetch_add(n, Ordering::Relaxed);
    }

    /// The whole of the frame before, or of the latest one while there is none before it.
    pub(super) fn amount(&self, frame: u32) -> u64 {
        let last = self.frame.load(Ordering::Relaxed);
        let age = frame.wrapping_sub(last);
        if age > RECENT {
            return 0;
        }
        let (count, before) = (
            self.count.load(Ordering::Relaxed),
            self.before.load(Ordering::Relaxed),
        );
        // (the frame under way is not whole yet)
        if age == 0 && before > 0 {
            before
        } else {
            count
        }
    }
}
