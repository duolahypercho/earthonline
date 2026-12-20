//! Earth Online change. Observe work submitted on the render thread, including
//! command buffers wgpu inserts for queued writes. No extra GPU commands or waits.
//! Read the captured buffers after waiting on the frame's normal submission.
use super::{MTLCommandBuffer, MTLCommandBufferStatus, ProtocolObject, Retained};
use alloc::{rc::Rc, vec::Vec};
use core::{cell::RefCell, marker::PhantomData};

type Buffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

std::thread_local! {
    static CAPTURE: RefCell<Option<Submitted>> = const { RefCell::new(None) };
}

/// A render-thread scope. Dropping a partially recorded frame cancels it.
#[must_use]
pub struct Capture(PhantomData<Rc<()>>);

/// Retain command buffer handles only until their GPU timestamps can be read.
#[derive(Default)]
pub struct Submitted {
    buffers: Vec<Buffer>,
    last_submit: usize,
    presentation: Option<Buffer>,
}

impl Capture {
    pub fn begin() -> Self {
        CAPTURE.with_borrow_mut(|slot| {
            assert!(slot.is_none(), "nested Metal frame capture");
            *slot = Some(Submitted::default());
        });
        Self(PhantomData)
    }

    pub fn finish(self) -> Submitted {
        CAPTURE.take().expect("active Metal frame capture")
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        CAPTURE.take();
    }
}

pub(super) fn begin_submit() {
    CAPTURE.with_borrow_mut(|slot| {
        if let Some(frame) = slot {
            frame.last_submit = frame.buffers.len();
        }
    });
}

pub(super) fn observe(buffer: &Buffer) {
    CAPTURE.with_borrow_mut(|slot| {
        if let Some(frame) = slot {
            frame.buffers.push(buffer.clone());
        }
    });
}

pub(super) fn observe_present(buffer: &Buffer) {
    CAPTURE.with_borrow_mut(|slot| {
        if let Some(frame) = slot {
            frame.presentation = Some(buffer.clone());
        }
    });
}

impl Submitted {
    /// A stage that overlaps the last submission may still be running.
    pub fn ready(&self) -> bool {
        self.buffers.iter().chain(&self.presentation).all(|b| {
            matches!(
                b.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            )
        })
    }

    pub fn present_command_completed(&self) -> bool {
        self.presentation
            .as_ref()
            .is_some_and(|b| b.status() == MTLCommandBufferStatus::Completed)
    }

    /// The presentation command buffer is separate from rendering. Its
    /// duration can include a display wait and is not a draw cost.
    pub fn present_seconds(&self) -> Option<f64> {
        let b = self.presentation.as_ref()?;
        if b.status() != MTLCommandBufferStatus::Completed {
            return None;
        }
        let (start, end) = (b.GPUStartTime(), b.GPUEndTime());
        (start > 0.0 && end >= start && end.is_finite()).then_some(end - start)
    }

    /// Absolute GPU start/end in seconds, in submission order. The index
    /// splits out the final submit (which can itself have multiple buffers).
    /// Reject the entire frame if even one interval is missing or invalid.
    pub fn times(&self) -> Option<(usize, Vec<(f64, f64)>)> {
        if self.buffers.is_empty() {
            return None;
        }
        let mut times = Vec::with_capacity(self.buffers.len());
        for buffer in &self.buffers {
            if buffer.status() != MTLCommandBufferStatus::Completed {
                return None;
            }
            let start = buffer.GPUStartTime();
            let end = buffer.GPUEndTime();
            if !(start.is_finite() && end.is_finite() && start > 0.0 && end >= start) {
                return None;
            }
            times.push((start, end));
        }
        Some((self.last_submit, times))
    }
}
