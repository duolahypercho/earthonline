//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): a timestamp resolve waits for the
//! command buffers that sampled before it to complete.
//!
//! Metal does not track counter sample buffers, and on newer Apple GPUs a resolve can run before
//! the samples are written (Dawn crbug.com/372698905). Neither the order of encoders nor an
//! event signalled by the GPU held it back here. A command buffer that has completed has written
//! its samples (the order in which Metal lets the processor resolve them). So the buffer with
//! the resolve waits for an event of its own, which the processor signals from the completion
//! handler of the sampled buffers committed before it. Buffers without timestamps cost nothing.

use alloc::{sync::Arc, vec::Vec};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLCommandBuffer, MTLSharedEvent};
use parking_lot::Mutex;

/// What holds back one command buffer's resolves.
pub(super) type Gate = Retained<ProtocolObject<dyn MTLSharedEvent>>;

/// The sampled buffers of one queue: how many are committed, how many have completed (they
/// complete in the order committed), and who waits for which.
#[derive(Debug, Default)]
struct Count {
    committed: u64,
    completed: u64,
    waiting: Vec<(u64, Gate)>,
}

#[derive(Debug, Default)]
pub(super) struct Samples(Arc<Mutex<Count>>);

// SAFETY: Metal's shared events may be signalled and released from any thread.
unsafe impl Send for Count {}

impl Samples {
    /// `commands` is about to be committed: its gates open when every sampled buffer committed
    /// so far has completed; and if it `sampled`, later gates wait for it too. The gates come
    /// first, so a buffer never waits for itself.
    pub(super) fn submit(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        gates: &[Gate],
        sampled: bool,
    ) {
        if gates.is_empty() && !sampled {
            return;
        }
        let mut count = self.0.lock();
        for gate in gates {
            if count.completed >= count.committed {
                gate.setSignaledValue(1);
            } else {
                let after = count.committed;
                count.waiting.push((after, gate.clone()));
            }
        }
        if !sampled {
            return;
        }
        count.committed += 1;
        let this = count.committed;
        drop(count);
        let shared = Arc::clone(&self.0);
        let block = block2::RcBlock::new(move |_| {
            let mut count = shared.lock();
            count.completed = count.completed.max(this);
            let completed = count.completed;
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
