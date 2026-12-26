//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): which variant is built next, and
//! the counts it goes by.
//!
//! The builders are far slower than the frames, so what is built first decides for how long the
//! screen pays for general shaders after a change of place. A pipeline is worth the pixels it covers
//! now times its size, and the queue is weighed again each time a builder is free.
//!
//! The pixels are an estimate, and the order only needs to be roughly right:
//!
//! - what the renderer counted (the city bins' look), where it did;
//! - a draw of 3 to 6 vertices and one instance without vertex buffers: its target, or the part of
//!   it in the scissor and the viewport (a full-screen pass);
//! - any other draw: 1/1024 of that area, and a frame's such guesses no more than a quarter of the
//!   screen. A street's 84 car and 104 people receiver draws come to 8 and 10 % by that, and a
//!   list of thousands of draws, most of them culled, does not pass the large bins;
//! - a dispatch: its threads. An indirect one: what the pipeline last dispatched directly, else a
//!   quarter of the screen (one class of tiles or rays among a few), within the same quarter.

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

/// A draw that has no other figure counts this part of its target.
const DRAW_PART: u64 = 1024;
/// Guesses of a frame, and an indirect dispatch without a figure, count at most this part of the
/// screen.
const GUESS_PART: u64 = 4;
/// A variant that is followed by the next within this time (milliseconds) was of little use.
const SHORT_MS: u32 = 60_000;
/// How long a pipeline waits for the words of an earlier run: with much on screen (this part of
/// it), and without.
const HEAVY_PART: u64 = 16;
const PATIENCE_HEAVY_MS: u32 = 2_500;
const PATIENCE_MS: u32 = 30_000;

pub(super) fn full_screen(vertices: u32, instances: u32, vertex_buffers: bool) -> bool {
    (3..=6).contains(&vertices) && instances == 1 && !vertex_buffers
}

/// The guess for `draws` draws into `target` pixels.
pub(super) fn draws_guess(draws: u32, target: u64) -> u64 {
    u64::from(draws) * (target / DRAW_PART).max(1)
}

/// The threads an indirect dispatch counts, and whether that is a guess.
pub(super) fn indirect_guess(last_direct: u64, screen: u64) -> (u64, bool) {
    match last_direct {
        0 => ((screen / GUESS_PART).max(1), true),
        threads => (threads, false),
    }
}

/// A frame's pixels of what is known and what is guessed. (`screen` 0: not said, no bound.)
pub(super) fn pixels(known: u64, guessed: u64, screen: u64) -> u64 {
    let most = if screen == 0 { u64::MAX } else { screen / GUESS_PART };
    known.saturating_add(guessed.min(most))
}

/// How long to wait for a list of an earlier run that does not fit yet. Such a list is of code
/// that the system's shader cache has, and at a start the buffers do not hold it until the world
/// is loaded. A shader that covers much of the screen costs too much in the meantime.
pub(super) fn patience_ms(amount: u64, screen: u64) -> u32 {
    if screen > 0 && amount >= screen / HEAVY_PART {
        PATIENCE_HEAVY_MS
    } else {
        PATIENCE_MS
    }
}

/// The variants that count against the most a pipeline gets: those that had to be followed by
/// another soon. One that served for a while costs nothing, however many places are visited.
#[derive(Debug, Default)]
pub(super) struct Churn {
    last: Option<u32>,
    short: u32,
}

impl Churn {
    /// A variant was built at `now`: how many were of little use so far.
    pub(super) fn built(&mut self, now: u32) -> u32 {
        if self.last.is_some_and(|last| now.wrapping_sub(last) < SHORT_MS) {
            self.short += 1;
        }
        self.last = Some(now);
        self.short
    }
}

/// What a waiting pipeline is compared by, the first field first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Key {
    /// Pixels of the frame (an estimate, see above) times the shader's size.
    pub worth: u64,
    /// The words of an earlier run: the system's shader cache has that code.
    pub soon: bool,
    pub rank: usize,
    pub size: usize,
}

pub(super) fn worth(amount: u64, size: usize) -> u64 {
    amount.saturating_mul(size as u64)
}

/// How long to wait before the next try after `fails` failed builds (at least 1), the last with
/// `error`; `None`: no more.
///
/// An interrupted compiler that reaches this far is a refusal: `pipeline_retry.rs` has built the
/// shader again with the other builds kept out, as it is and for size. Every further try would
/// stop the compiler again and keep every other build waiting for as long.
pub(super) fn again_after(fails: u8, error: &str) -> Option<u32> {
    let refused = error.contains("XPC_ERROR_CONNECTION_INTERRUPTED")
        || error.contains("interrupted connection");
    (!refused && fails < TRIES).then(|| AGAIN_AFTER_MS << (fails.max(1) - 1))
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

/// The pixels or threads of a pipeline in the last frame it was used in.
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
