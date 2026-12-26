//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): which sampled command buffers a
//! timestamp resolve has to wait for (`sample_gate.rs`). The logic alone, so it can be tested
//! without a device.

use alloc::vec::Vec;

/// The queries of one sample buffer, `first..=last`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampled {
    pub set: usize,
    pub first: u32,
    pub last: u32,
}

/// Note query `index` of `set` in what a command buffer samples: one span a set.
pub fn add(ranges: &mut Vec<Sampled>, set: usize, index: u32) {
    match ranges.iter_mut().find(|r| r.set == set) {
        Some(r) => {
            r.first = r.first.min(index);
            r.last = r.last.max(index);
        }
        None => ranges.push(Sampled {
            set,
            first: index,
            last: index,
        }),
    }
}

/// The sampled command buffers of one queue that have not completed, in the order committed.
#[derive(Debug, Default)]
pub struct Outstanding {
    committed: u64,
    completed: u64,
    buffers: Vec<(u64, Vec<Sampled>)>,
}

impl Outstanding {
    /// A buffer that samples `ranges` is committed: its number.
    pub fn commit(&mut self, ranges: Vec<Sampled>) -> u64 {
        self.committed += 1;
        self.buffers.push((self.committed, ranges));
        self.committed
    }

    /// The buffer of this number, and every one before it, has completed.
    pub fn complete(&mut self, number: u64) {
        self.completed = self.completed.max(number);
        let completed = self.completed;
        self.buffers.retain(|(n, _)| *n > completed);
    }

    /// The number of the last committed buffer that samples any of the queries `first..end`
    /// of `set` and has not completed. `None`: nothing to wait for.
    pub fn wait_for(&self, set: usize, first: u32, end: u32) -> Option<u64> {
        self.buffers
            .iter()
            .rev()
            .find(|(_, ranges)| {
                ranges
                    .iter()
                    .any(|r| r.set == set && r.first < end && r.last >= first)
            })
            .map(|(n, _)| *n)
    }

    pub fn completed(&self) -> u64 {
        self.completed
    }
}
