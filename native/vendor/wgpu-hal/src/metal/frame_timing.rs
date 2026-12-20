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
    encoder: Option<usize>,
    main_start: Option<usize>,
    main_end: Option<usize>,
    main_has_commands: bool,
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

    /// Record boundaries at the application call sites. Presentation can
    /// submit another signal buffer after the main queue submission.
    pub fn begin_encoder(&self) {
        self.mark(|frame| &mut frame.encoder);
    }

    pub fn begin_main_submit(&self) {
        self.mark(|frame| &mut frame.main_start);
    }

    pub fn end_main_submit(&self) {
        self.mark(|frame| &mut frame.main_end);
    }

    fn mark(&self, field: fn(&mut Submitted) -> &mut Option<usize>) {
        CAPTURE.with_borrow_mut(|slot| {
            let frame = slot.as_mut().expect("active Metal frame capture");
            let index = frame.buffers.len();
            assert!(
                field(frame).replace(index).is_none(),
                "duplicate Metal frame marker"
            );
        });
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

pub(super) fn observe(buffer: &Buffer, submitted_work: bool) {
    CAPTURE.with_borrow_mut(|slot| {
        if let Some(frame) = slot {
            // Internal wait and signal buffers can have valid timestamps
            // even when the application submitted no command buffers.
            if submitted_work && frame.main_start.is_some() && frame.main_end.is_none() {
                frame.main_has_commands = true;
            }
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

    /// Absolute GPU start/end in seconds, in submission order. Indices
    /// mark encoder creation, main submission start and main submission end.
    /// Reject the entire frame if even one interval is missing or invalid.
    pub fn times(&self) -> Option<([usize; 3], Vec<(f64, f64)>)> {
        if !self.main_has_commands {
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
        Some(([self.encoder?, self.main_start?, self.main_end?], times))
    }
}
