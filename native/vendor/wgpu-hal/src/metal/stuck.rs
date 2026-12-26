//! Earth Online change (see EARTH-ONLINE.md): name the GPU work a wait is stuck on.
//!
//! With `EO_STUCK_GPU_SECONDS=<n>`, a wait that lasts longer than `n` seconds prints the
//! command buffers that have not finished, in commit order, and goes on waiting. wgpu gives
//! each pass its own command buffer and label. It also names each buffer that failed: the
//! system ends work that blocks the screen for too long, and wgpu does not notice. Without
//! the variable nothing is kept.
use super::{MTLCommandBuffer, MTLCommandBufferStatus, ProtocolObject, Retained};
use alloc::{
    collections::VecDeque,
    string::{String, ToString as _},
};
use core::time::Duration;
use parking_lot::Mutex;
use std::sync::OnceLock;

struct Sent(Retained<ProtocolObject<dyn MTLCommandBuffer>>);
// SAFETY: only status, label and times are read, which Metal allows from any thread.
unsafe impl Send for Sent {}

static SENT: Mutex<VecDeque<Sent>> = Mutex::new(VecDeque::new());

pub(super) fn limit() -> Option<Duration> {
    static LIMIT: OnceLock<Option<Duration>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let seconds: f64 = std::env::var("EO_STUCK_GPU_SECONDS").ok()?.parse().ok()?;
        (seconds > 0.0 && seconds < 1e6).then(|| Duration::from_secs_f64(seconds))
    })
}

fn done(buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
    matches!(
        buffer.status(),
        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
    )
}

/// Called for each buffer before its commit.
pub(super) fn watch(buffer: &Retained<ProtocolObject<dyn MTLCommandBuffer>>) {
    if limit().is_none() {
        return;
    }
    let mut sent = SENT.lock();
    while let Some(b) = sent.pop_front_if(|b| done(&b.0)) {
        if let Some(error) = b.0.error() {
            std::eprintln!(
                "metal: command buffer {:?} failed: {}",
                b.0.label().map(|l| l.to_string()).unwrap_or_default(),
                error.localizedDescription()
            );
        }
    }
    sent.push_back(Sent(buffer.clone()));
}

/// The unfinished buffers, printed.
pub(super) fn report(value: crate::FenceValue, waited: Duration) {
    let sent = SENT.lock();
    let mut text = String::new();
    let mut open = 0;
    for b in sent.iter().filter(|b| !done(&b.0)) {
        open += 1;
        if open <= 12 {
            let label = b.0.label().map(|l| l.to_string()).unwrap_or_default();
            // 2: committed, waits for earlier work. 3: handed to the GPU.
            text += &std::format!(" [{} {label:?}]", b.0.status().0);
        }
    }
    let failed = sent
        .iter()
        .filter(|b| b.0.status() == MTLCommandBufferStatus::Error)
        .count();
    std::eprintln!(
        "metal: submission {value} is not finished after {:.0} s; {open} command buffers open, {failed} failed; the first:{text}",
        waited.as_secs_f64()
    );
}
