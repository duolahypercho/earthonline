//! Earth Online change (see EARTH-ONLINE.md): ray passes and structure builds in order.
//!
//! A shader binds the top level structure alone. Metal is told that the ones it points to
//! are resident, but not that the pass reads them, so it may run the next build of one of
//! them while the rays of the frame before still walk it, or the rays before that build is
//! done. A structure changed in place under a ray can keep the ray unit busy for good.
//!
//! Every encoder that builds structures therefore declares a write to one small buffer, and
//! every pass a read before its first draw or dispatch with a shader that traces. Metal's own
//! hazard tracking then orders builds against ray passes, and leaves ray passes free to overlap
//! each other. A pass that only binds a structure waits for no build.
//!
//! Overlapping ray passes are slow, though: on an M5 Ultra two passes of rays through one scene
//! take 2.4 to 3 times as long side by side as one after the other. With [`trace_in_turn`] every
//! pass that traces declares a write as well, and no two of them run at a time.
use super::{
    command::Encoder,
    hazard_log::{self, Access, Recorder},
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLAccelerationStructureCommandEncoder, MTLBuffer, MTLComputeCommandEncoder, MTLDevice,
    MTLRenderCommandEncoder, MTLRenderStages, MTLResource, MTLResourceOptions, MTLResourceUsage,
};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};

static OFF: AtomicBool = AtomicBool::new(false);
static IN_TURN: AtomicBool = AtomicBool::new(false);

/// Without the order (`false`) the passes run as upstream lets them. For measurements.
pub fn order_acceleration_structures(on: bool) {
    OFF.store(!on, Ordering::Relaxed);
}

/// Passes that trace run one after the other (`true`), or side by side where they share nothing.
/// Takes effect for passes encoded from now on, and only while the order is kept.
pub fn trace_in_turn(on: bool) {
    IN_TURN.store(on, Ordering::Relaxed);
}

#[derive(Default, Debug)]
pub(super) struct Order(OnceLock<Option<Retained<ProtocolObject<dyn MTLBuffer>>>>);

// SAFETY: a Metal buffer may be used from any thread; its contents are never read or written.
unsafe impl Send for Order {}
unsafe impl Sync for Order {}

impl Order {
    fn token(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Option<&ProtocolObject<dyn MTLResource>> {
        if OFF.load(Ordering::Relaxed) {
            return None;
        }
        self.0
            .get_or_init(|| {
                device.newBufferWithLength_options(16, MTLResourceOptions::StorageModePrivate)
            })
            .as_deref()
            .map(ProtocolObject::from_ref)
    }

    /// Whether encoders that build structures run in the order they were made.
    pub(super) fn keeps(&self, device: &ProtocolObject<dyn MTLDevice>) -> bool {
        self.token(device).is_some()
    }

    pub(super) fn build(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        encoder: &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>,
        log: &mut Recorder,
    ) {
        if let Some(token) = self.token(device) {
            log.resource(hazard_log::COPY, token, Access::Write, "structure order");
            encoder.useResource_usage(token, MTLResourceUsage::Read | MTLResourceUsage::Write);
        }
    }

    pub(super) fn read(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        encoder: &Encoder<'_>,
        log: &mut Recorder,
    ) {
        let Some(token) = self.token(device) else {
            return;
        };
        let stage = match *encoder {
            Encoder::Compute(_) => hazard_log::COMPUTE,
            Encoder::Fragment(_) => hazard_log::FRAGMENT,
            _ => hazard_log::VERTEX,
        };
        let (use_, access) = if IN_TURN.load(Ordering::Relaxed) {
            (
                MTLResourceUsage::Read | MTLResourceUsage::Write,
                Access::Write,
            )
        } else {
            (MTLResourceUsage::Read, Access::Read)
        };
        log.resource(stage, token, access, "structure order");
        match *encoder {
            Encoder::Compute(e) => e.useResource_usage(token, use_),
            Encoder::Vertex(e) => e.useResource_usage_stages(token, use_, MTLRenderStages::Vertex),
            Encoder::Fragment(e) => {
                e.useResource_usage_stages(token, use_, MTLRenderStages::Fragment)
            }
            Encoder::Task(_) | Encoder::Mesh(_) => {}
        }
    }
}
