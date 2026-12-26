//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): a timestamp resolve waits for the
//! command buffers that sampled its queries to complete.
//!
//! Metal does not track counter sample buffers, and on newer Apple GPUs a resolve can run before
//! the samples are written (Dawn crbug.com/372698905). Neither the order of encoders nor an
//! event signalled by the GPU held it back here. A command buffer that has completed has written
//! its samples (the order in which Metal lets the processor resolve them). So the buffer with
//! the resolve waits for an event of its own, which the processor signals from the completion
//! handler of the last buffer, committed before it, that sampled any of the queries resolved.
//! With none still running it is signalled before the commit and nothing waits: the live timer
//! resolves a frame it knows has completed. Buffers without timestamps cost nothing.

use super::sample_ranges::{Outstanding, Sampled};
use alloc::{sync::Arc, vec::Vec};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLCommandBuffer, MTLSharedEvent};
use parking_lot::Mutex;

/// What holds back one resolve, and the queries it resolves.
#[derive(Debug)]
pub(super) struct Gate {
    pub(super) event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    pub(super) set: usize,
    pub(super) first: u32,
    pub(super) end: u32,
}

#[derive(Debug, Default)]
struct Count {
    outstanding: Outstanding,
    waiting: Vec<(u64, Retained<ProtocolObject<dyn MTLSharedEvent>>)>,
}

#[derive(Debug, Default)]
pub(super) struct Samples(Arc<Mutex<Count>>);

// SAFETY: Metal's shared events may be signalled and released from any thread.
unsafe impl Send for Count {}

impl Samples {
    /// `commands` is about to be committed: each of its gates opens when the last buffer
    /// committed so far that sampled its queries has completed, at once if there is none; and
    /// what it `sampled` itself is waited for by later gates. The gates come first, so a buffer
    /// never waits for itself.
    pub(super) fn submit(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        gates: &[&Gate],
        sampled: Vec<Sampled>,
    ) {
        if gates.is_empty() && sampled.is_empty() {
            return;
        }
        let mut count = self.0.lock();
        for gate in gates {
            match count.outstanding.wait_for(gate.set, gate.first, gate.end) {
                Some(after) => count.waiting.push((after, gate.event.clone())),
                None => gate.event.setSignaledValue(1),
            }
        }
        if sampled.is_empty() {
            return;
        }
        let this = count.outstanding.commit(sampled);
        drop(count);
        let shared = Arc::clone(&self.0);
        let block = block2::RcBlock::new(move |_| {
            let mut count = shared.lock();
            count.outstanding.complete(this);
            let completed = count.outstanding.completed();
            count.waiting.retain(|(after, gate)| {
                if *after <= completed {
                    gate.setSignaledValue(1);
                }
                *after > completed
            });
        });
        // SAFETY: added before the commit; Metal copies the block.
        unsafe { commands.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };
    }
}
