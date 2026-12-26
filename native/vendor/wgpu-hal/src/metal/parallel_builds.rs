//! Earth Online change (see EARTH-ONLINE.md): bodies' ray structures built side by side.
//!
//! Metal runs the builds and refits of one encoder side by side, but only those with different
//! scratch buffers (WWDC22, "Maximize your Metal ray tracing performance"). wgpu-core gives every
//! build of a call its own part of one buffer, so they run one after the other. With
//! [`build_side_by_side`] each takes the next buffer of a small ring instead.
//!
//! That one buffer was also what kept the structure of instances behind the structures it points
//! to: Metal does not know that its build reads them. After such builds a build of instances
//! therefore starts an encoder of its own. Every encoder that builds declares a write to the
//! buffer of `structure_order.rs`, which puts the second behind the first; without that order
//! nothing is built side by side.
use alloc::vec::Vec;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex, PoisonError,
};

/// The most buffers in the ring.
const MOST: usize = 64;
/// A build that needs more scratch than this keeps wgpu-core's buffer.
const LARGEST: u64 = 16 << 20;

static WAYS: AtomicUsize = AtomicUsize::new(0);

/// Up to `ways` builds of one call run side by side; 0 or 1 leaves them one after the other.
/// Takes effect for builds encoded from now on.
pub fn build_side_by_side(ways: u32) {
    WAYS.store((ways as usize).min(MOST), Ordering::Relaxed);
}

/// How many buffers the builds take in turn, if any.
pub(super) fn ways() -> Option<usize> {
    Some(WAYS.load(Ordering::Relaxed)).filter(|&n| n > 1)
}

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

#[derive(Default, Debug)]
struct Kept {
    next: usize,
    buffers: Vec<Buffer>,
    /// Smaller ones a frame may still use. Sizes double, so all of them together hold less
    /// than the buffers in use.
    outgrown: Vec<Buffer>,
}

#[derive(Default, Debug)]
pub(super) struct Ring(Mutex<Kept>);

// SAFETY: a Metal buffer may be used from any thread; the CPU never touches the contents.
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

impl Ring {
    /// The next buffer of the ring, of at least `size` bytes. Builds that take the same one, in
    /// this frame or the one before, wait for each other as they do with a buffer of their own.
    pub(super) fn take(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        size: u64,
        ways: usize,
    ) -> Option<Buffer> {
        if size > LARGEST {
            return None;
        }
        let kept = &mut *self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let at = kept.next % ways;
        kept.next = at + 1;
        let fits = |b: &Buffer| b.length() as u64 >= size;
        if kept.buffers.get(at).is_some_and(fits) {
            return kept.buffers.get(at).cloned();
        }
        let room = size.max(1 << 16).next_power_of_two();
        let made = device
            .newBufferWithLength_options(room as usize, MTLResourceOptions::StorageModePrivate)?;
        if at < kept.buffers.len() {
            let old = core::mem::replace(&mut kept.buffers[at], made.clone());
            kept.outgrown.push(old);
        } else {
            // `at` grows by one at a time, so this is the next place
            kept.buffers.push(made.clone());
        }
        Some(made)
    }
}
