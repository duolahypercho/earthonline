use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSRange, NSString, NSUInteger};
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder, MTLBlitCommandEncoder,
    MTLBlitPassDescriptor, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePassDescriptor, MTLCounterDontSample,
    MTLDevice, MTLLoadAction, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLResidencySet, MTLResidencySetDescriptor, MTLSamplerState, MTLScissorRect, MTLSize,
    MTLStoreAction, MTLTexture, MTLVertexAmplificationViewMapping, MTLViewport,
    MTLVisibilityResultMode,
};

use super::{
    adapter::{self, MAX_BUFFERS},
    conv,
    hazard_log::{self, Access},
    merge::{self, Work},
    sample_gate, sample_ranges,
    parallel_builds,
    settled::Pick,
    TimestampQuerySupport,
};
use crate::CommandEncoder as _;
use alloc::{
    borrow::{Cow, ToOwned as _},
    sync::Arc,
    vec::Vec,
};
use core::{ops::Range, ptr::NonNull, sync::atomic};
use smallvec::SmallVec;

// has to match `Temp::binding_sizes`
const WORD_SIZE: usize = 4;

impl Default for super::CommandState {
    fn default() -> Self {
        Self {
            blit: None,
            acceleration_structure_builder: None,
            builds_apart: false,
            render: None,
            compute: None,
            raw_primitive_type: MTLPrimitiveType::Point,
            index: None,
            check: Default::default(),
            stage_infos: Default::default(),
            sizes_dirty: Default::default(),
            structures_due: Default::default(),
            storage_buffer_length_map: Default::default(),
            vertex_buffer_size_map: Default::default(),
            immediates: Vec::new(),
            pending_timer_queries: Vec::new(),
            settled: Default::default(),
            hazards: Default::default(),
            indirect_pipeline: None,
            sampled: Vec::new(),
            gates: Vec::new(),
            indirect_varied: false,
            indirect: Default::default(),
        }
    }
}

/// Helper for passing encoders to `update_bind_group_state`.
///
/// Combines [`naga::ShaderStage`] and an encoder of the appropriate type for
/// that stage.
pub(super) enum Encoder<'e> {
    Vertex(&'e ProtocolObject<dyn MTLRenderCommandEncoder>),
    Fragment(&'e ProtocolObject<dyn MTLRenderCommandEncoder>),
    Task(&'e ProtocolObject<dyn MTLRenderCommandEncoder>),
    Mesh(&'e ProtocolObject<dyn MTLRenderCommandEncoder>),
    Compute(&'e ProtocolObject<dyn MTLComputeCommandEncoder>),
}

impl Encoder<'_> {
    fn stage(&self) -> naga::ShaderStage {
        match self {
            Self::Vertex(_) => naga::ShaderStage::Vertex,
            Self::Fragment(_) => naga::ShaderStage::Fragment,
            Self::Task(_) => naga::ShaderStage::Task,
            Self::Mesh(_) => naga::ShaderStage::Mesh,
            Self::Compute(_) => naga::ShaderStage::Compute,
        }
    }

    fn set_buffer(
        &self,
        buffer: Option<&ProtocolObject<dyn MTLBuffer>>,
        offset: NSUInteger,
        index: NSUInteger,
    ) {
        unsafe {
            match *self {
                Self::Vertex(enc) => enc.setVertexBuffer_offset_atIndex(buffer, offset, index),
                Self::Fragment(enc) => enc.setFragmentBuffer_offset_atIndex(buffer, offset, index),
                Self::Task(enc) => enc.setObjectBuffer_offset_atIndex(buffer, offset, index),
                Self::Mesh(enc) => enc.setMeshBuffer_offset_atIndex(buffer, offset, index),
                Self::Compute(enc) => enc.setBuffer_offset_atIndex(buffer, offset, index),
            }
        }
    }

    fn set_buffers(
        &self,
        buffers: &[NonNull<ProtocolObject<dyn MTLBuffer>>],
        offsets: &[NSUInteger],
        first: NSUInteger,
    ) {
        let range = NSRange::new(first, buffers.len());
        assert_eq!(buffers.len(), offsets.len());
        let buffers = NonNull::from(buffers).cast();
        let offsets = NonNull::from(offsets).cast();
        // SAFETY: Metal only reads these arrays for this call. NonNull<T>
        // has the same representation as a pointer to T. The slices cover
        // the same validated slots as the per-resource calls.
        unsafe {
            match *self {
                Self::Vertex(e) => e.setVertexBuffers_offsets_withRange(buffers, offsets, range),
                Self::Fragment(e) => e.setFragmentBuffers_offsets_withRange(buffers, offsets, range),
                Self::Task(e) => e.setObjectBuffers_offsets_withRange(buffers, offsets, range),
                Self::Mesh(e) => e.setMeshBuffers_offsets_withRange(buffers, offsets, range),
                Self::Compute(e) => e.setBuffers_offsets_withRange(buffers, offsets, range),
            }
        }
    }

    fn set_acceleration_structure(
        &self,
        buffer: Option<&ProtocolObject<dyn MTLAccelerationStructure>>,
        index: NSUInteger,
    ) {
        unsafe {
            match *self {
                Self::Vertex(enc) => {
                    enc.setVertexAccelerationStructure_atBufferIndex(buffer, index)
                }
                Self::Fragment(enc) => {
                    enc.setFragmentAccelerationStructure_atBufferIndex(buffer, index)
                }
                Self::Task(_) => {
                    unreachable!("Acceleration structures are not allowed in task shaders")
                }
                Self::Mesh(_) => {
                    unreachable!("Acceleration structures are not allowed in mesh shaders")
                }
                Self::Compute(enc) => enc.setAccelerationStructure_atBufferIndex(buffer, index),
            }
        }
    }

    fn set_bytes(&self, bytes: NonNull<core::ffi::c_void>, length: NSUInteger, index: NSUInteger) {
        unsafe {
            match *self {
                Self::Vertex(enc) => enc.setVertexBytes_length_atIndex(bytes, length, index),
                Self::Fragment(enc) => enc.setFragmentBytes_length_atIndex(bytes, length, index),
                Self::Task(enc) => enc.setObjectBytes_length_atIndex(bytes, length, index),
                Self::Mesh(enc) => enc.setMeshBytes_length_atIndex(bytes, length, index),
                Self::Compute(enc) => enc.setBytes_length_atIndex(bytes, length, index),
            }
        }
    }

    fn set_sampler_state(
        &self,
        state: Option<&ProtocolObject<dyn MTLSamplerState>>,
        index: NSUInteger,
    ) {
        unsafe {
            match *self {
                Self::Vertex(enc) => enc.setVertexSamplerState_atIndex(state, index),
                Self::Fragment(enc) => enc.setFragmentSamplerState_atIndex(state, index),
                Self::Task(enc) => enc.setObjectSamplerState_atIndex(state, index),
                Self::Mesh(enc) => enc.setMeshSamplerState_atIndex(state, index),
                Self::Compute(enc) => enc.setSamplerState_atIndex(state, index),
            }
        }
    }

    fn set_samplers(
        &self,
        samplers: &[NonNull<ProtocolObject<dyn MTLSamplerState>>],
        first: NSUInteger,
    ) {
        // SAFETY: Same borrowed pointer representation and slot bounds as
        // set_buffers. The bind group keeps all objects alive.
        unsafe {
            match samplers {
                [] => return,
                [one] => return self.set_sampler_state(Some(one.as_ref()), first),
                _ => {}
            }
            let range = NSRange::new(first, samplers.len());
            let ptrs = NonNull::from(samplers).cast();
            match *self {
                Self::Vertex(e) => e.setVertexSamplerStates_withRange(ptrs, range),
                Self::Fragment(e) => e.setFragmentSamplerStates_withRange(ptrs, range),
                Self::Task(e) => e.setObjectSamplerStates_withRange(ptrs, range),
                Self::Mesh(e) => e.setMeshSamplerStates_withRange(ptrs, range),
                Self::Compute(e) => e.setSamplerStates_withRange(ptrs, range),
            }
        }
    }

    fn set_texture(&self, texture: Option<&ProtocolObject<dyn MTLTexture>>, index: NSUInteger) {
        unsafe {
            match *self {
                Self::Vertex(enc) => enc.setVertexTexture_atIndex(texture, index),
                Self::Fragment(enc) => enc.setFragmentTexture_atIndex(texture, index),
                Self::Task(enc) => enc.setObjectTexture_atIndex(texture, index),
                Self::Mesh(enc) => enc.setMeshTexture_atIndex(texture, index),
                Self::Compute(enc) => enc.setTexture_atIndex(texture, index),
            }
        }
    }

    fn set_textures(
        &self,
        textures: &[NonNull<ProtocolObject<dyn MTLTexture>>],
        first: NSUInteger,
    ) {
        // SAFETY: Same borrowed pointer representation and slot bounds as
        // set_buffers. The bind group keeps all objects alive.
        unsafe {
            match textures {
                [] => return,
                [one] => return self.set_texture(Some(one.as_ref()), first),
                _ => {}
            }
            let range = NSRange::new(first, textures.len());
            let ptrs = NonNull::from(textures).cast();
            match *self {
                Self::Vertex(e) => e.setVertexTextures_withRange(ptrs, range),
                Self::Fragment(e) => e.setFragmentTextures_withRange(ptrs, range),
                Self::Task(e) => e.setObjectTextures_withRange(ptrs, range),
                Self::Mesh(e) => e.setMeshTextures_withRange(ptrs, range),
                Self::Compute(e) => e.setTextures_withRange(ptrs, range),
            }
        }
    }
}

impl super::CommandEncoder {
    /// Earth Online change (`frame_order.rs`).
    fn note_pass(&mut self, label: crate::Label) {
        if super::frame_order::on() {
            self.held.passes.push(label.unwrap_or("?").into());
        }
    }

    /// Earth Online change (`frame_order.rs`): a copy, clear or build reads or writes this.
    fn note_copied<T: ?Sized>(&mut self, resource: &T) {
        if super::frame_order::on() {
            self.held.copied.push(resource as *const T as *const u8 as usize);
        }
    }

    /// Earth Online change (`frame_order.rs`): what a compute pass binds. A texture view
    /// counts as the texture it looks into.
    fn note_bound(&mut self, group: &super::BindGroup) {
        if !super::frame_order::on() || self.state.compute.is_none() {
            return;
        }
        for resource in &group.buffers {
            match resource {
                super::BufferLikeResource::Buffer { ptr, .. } => {
                    self.held.bound.push(ptr.as_ptr() as *const u8 as usize);
                }
                super::BufferLikeResource::StorageBindingArray { .. } => self.held.loose = true,
                super::BufferLikeResource::AccelerationStructure(ptr) => {
                    self.held.bound.push(ptr.as_ptr() as *const u8 as usize);
                }
            }
        }
        for texture in &group.textures {
            // SAFETY: the bind group holds its textures alive.
            let texture = unsafe { texture.as_ref() };
            let root = texture.parentTexture();
            let root = root.as_deref().unwrap_or(texture);
            self.held.bound.push(root as *const _ as *const u8 as usize);
        }
        self.held.loose |= !group.resources_to_use.is_empty();
    }

    /// The Metal command buffer of the encoding in progress, for a caller that encodes
    /// into it itself.
    // Earth Online change: `&mut`, because the buffer may not exist until it is asked for.
    pub fn raw_command_buffer(&mut self) -> Option<&ProtocolObject<dyn MTLCommandBuffer>> {
        self.ensure_command_buffer(Work::Own);
        self.held.other = true; // Earth Online change (`frame_order.rs`).
        self.raw_cmd_buf.as_deref()
    }

    /// Earth Online change (`set_lazy_command_buffers`): make the command buffer that
    /// `begin_encoding` put off, or go on in the one before (`merge.rs`). Nothing to do
    /// when there is one, or none was put off.
    fn ensure_command_buffer(&mut self, work: Work) {
        if !core::mem::take(&mut self.deferred) {
            return;
        }
        let label = self.deferred_label.take();
        let before = merge::Before {
            discarded: self.chain.discarded,
            indirect_checked: super::INDIRECT_CHECKED.load(atomic::Ordering::Relaxed),
            indirect_commands: super::indirect_commands::active(),
        };
        if let Some(answer) = merge::may_join(self.chain.level, work, self.chain.place, before) {
            let tail = self
                .chain
                .tail
                .as_ref()
                .filter(|t| t.status() == MTLCommandBufferStatus::NotEnqueued);
            match (answer, tail) {
                (Ok(()), Some(tail)) => {
                    self.raw_cmd_buf = Some(tail.clone());
                    self.chain.joined = true;
                    super::JOINED.fetch_add(1, atomic::Ordering::Relaxed);
                    return;
                }
                (answer, _) => {
                    let why = answer.err().unwrap_or(merge::Refusal::First);
                    super::REFUSED[why as usize].fetch_add(1, atomic::Ordering::Relaxed);
                }
            }
        }
        let made = self.new_command_buffer(label.as_deref());
        match self.chain.place {
            merge::Place::InOrder => self.chain.tail = Some(made.clone()),
            merge::Place::PrePass => {}
            merge::Place::Internal => self.chain.tail = None,
        }
        self.raw_cmd_buf = Some(made);
    }

    fn new_command_buffer(
        &self,
        label: Option<&str>,
    ) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        let queue = &self.queue_shared.raw;
        let retain_references = self.shared.settings.retain_command_buffer_references;
        let relay = self.queue_shared.relay.get();
        autoreleasepool(move |_| {
            let cmd_buf_ref = if retain_references {
                queue.commandBuffer()
            } else {
                queue.commandBufferWithUnretainedReferences()
            }
            .unwrap();
            if let Some(label) = label {
                cmd_buf_ref.setLabel(Some(&NSString::from_str(label)));
            }
            // If strict event sync is enabled on this queue, gate the
            // CB on the relay event at the value the next submit will
            // signal. The CB pauses at the start until the relay fires.
            if let Some(relay) = relay {
                let expected = relay.next_release_value.load(atomic::Ordering::Acquire);
                cmd_buf_ref.encodeWaitForEvent_value(relay.event.as_ref(), expected);
            }
            cmd_buf_ref.to_owned()
        })
    }

    /// Earth Online change (`sample_gate.rs`): the resolve that follows waits, on the GPU,
    /// until the buffers that sampled before this one have completed.
    fn gate_timestamp_resolve(&mut self, set: &super::QuerySet, range: &Range<u32>) {
        self.leave_blit();
        self.leave_acceleration_structure_builder();
        self.ensure_command_buffer(Work::Run);
        // In a joined buffer the wait could be for that buffer's own completion.
        if core::mem::take(&mut self.chain.joined) {
            let made = self.new_command_buffer(None);
            self.chain.tail = Some(made.clone());
            self.raw_cmd_buf = Some(made);
        }
        let Some(event) = self.shared.device.newSharedEvent() else {
            return;
        };
        let Some(samples) = set.counter_sample_buffer.as_ref() else {
            return;
        };
        let commands = self.raw_cmd_buf.as_ref().unwrap();
        commands.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
        self.state.gates.push(sample_gate::Gate {
            event,
            set: Retained::as_ptr(samples).cast::<u8>() as usize,
            first: range.start,
            end: range.end,
        });
    }

    /// Earth Online change (`sample_gate.rs`): this buffer samples query `index` of `set`.
    fn note_sample(&mut self, set: &super::QuerySet, index: Option<u32>) {
        if let (Some(samples), Some(index)) = (set.counter_sample_buffer.as_ref(), index) {
            let set = Retained::as_ptr(samples).cast::<u8>() as usize;
            sample_ranges::add(&mut self.state.sampled, set, index);
        }
    }

    fn enter_blit(&mut self) -> Retained<ProtocolObject<dyn MTLBlitCommandEncoder>> {
        self.chain.transition_pending = false;
        if self.state.blit.is_none() {
            self.leave_acceleration_structure_builder();
            debug_assert!(self.state.render.is_none() && self.state.compute.is_none());
            self.ensure_command_buffer(Work::Run);
            let cmd_buf = self.raw_cmd_buf.as_ref().unwrap();

            // This code path is currently unused since the written timestamp is always 0.
            // We should see if we can get it working again, if not remove the code.
            //
            // Take care of pending timer queries.
            // If we can't use `sample_counters_in_buffer` we have to create a dummy blit encoder!
            //
            // There is a known bug in Metal where blit encoders won't write timestamps if they don't have a blit operation.
            // See https://github.com/gpuweb/gpuweb/issues/2046#issuecomment-1205793680 & https://source.chromium.org/chromium/chromium/src/+/006c4eb70c96229834bbaf271290f40418144cd3:third_party/dawn/src/dawn/native/metal/BackendMTL.mm;l=350
            //
            // To make things worse:
            // * what counts as a blit operation is a bit unclear, experimenting seemed to indicate that resolve_counters doesn't count.
            // * in some cases (when?) using `set_start_of_encoder_sample_index` doesn't work, so we have to use `set_end_of_encoder_sample_index` instead
            //
            // All this means that pretty much the only *reliable* thing as of writing is to:
            // * create a dummy blit encoder using set_end_of_encoder_sample_index
            // * do a dummy write that is known to be not optimized out.
            // * close the encoder since we used set_end_of_encoder_sample_index and don't want to get any extra stuff in there.
            // * create another encoder for whatever we actually had in mind.
            let supports_sample_counters_in_buffer = self
                .shared
                .private_caps
                .timestamp_query_support
                .contains(TimestampQuerySupport::ON_BLIT_ENCODER);

            if !self.state.pending_timer_queries.is_empty() && !supports_sample_counters_in_buffer {
                autoreleasepool(|_| {
                    let descriptor = MTLBlitPassDescriptor::new();
                    let mut last_query = None;
                    for (i, (set, index)) in self.state.pending_timer_queries.drain(..).enumerate()
                    {
                        let sba_descriptor = unsafe {
                            descriptor
                                .sampleBufferAttachments()
                                .objectAtIndexedSubscript(i)
                        };
                        sba_descriptor
                            .setSampleBuffer(Some(set.counter_sample_buffer.as_ref().unwrap()));

                        // Here be dragons:
                        // As mentioned above, for some reasons using the start of the encoder won't yield any results sometimes!
                        unsafe {
                            sba_descriptor.setStartOfEncoderSampleIndex(MTLCounterDontSample)
                        };
                        unsafe { sba_descriptor.setEndOfEncoderSampleIndex(index as _) };

                        last_query = Some((set, index));
                    }
                    let encoder = cmd_buf
                        .blitCommandEncoderWithDescriptor(&descriptor)
                        .unwrap();

                    // As explained above, we need to do some write:
                    // Conveniently, we have a buffer with every query set, that we can use for this for a dummy write,
                    // since we know that it is going to be overwritten again on timer resolve and HAL doesn't define its state before that.
                    let raw_range = NSRange {
                        location: last_query.as_ref().unwrap().1 as usize
                            * crate::QUERY_SIZE as usize,
                        length: 1,
                    };
                    encoder.fillBuffer_range_value(
                        &last_query.as_ref().unwrap().0.raw_buffer,
                        raw_range,
                        255, // Don't write 0, so it's easier to identify if something went wrong.
                    );

                    encoder.endEncoding();
                });
            }

            autoreleasepool(|_| {
                self.state.blit = Some(cmd_buf.blitCommandEncoder().unwrap());
            });
            self.state.hazards.open("blit", None); // Earth Online change.

            #[allow(clippy::panicking_unwrap, reason = "false positive (fixed by 1.93.1)")]
            let encoder = self.state.blit.as_ref().unwrap();

            // UNTESTED:
            // If the above described issue with empty blit encoder applies to `sample_counters_in_buffer` as well, we should use the same workaround instead!
            for (set, index) in self.state.pending_timer_queries.drain(..) {
                debug_assert!(supports_sample_counters_in_buffer);
                unsafe {
                    encoder.sampleCountersInBuffer_atSampleIndex_withBarrier(
                        set.counter_sample_buffer.as_ref().unwrap(),
                        index as _,
                        true,
                    )
                };
            }
        }
        self.state.blit.as_ref().unwrap().clone()
    }

    pub(super) fn leave_blit(&mut self) {
        if let Some(encoder) = self.state.blit.take() {
            encoder.endEncoding();
            self.state.hazards.close(); // Earth Online change.
        }
    }

    fn enter_acceleration_structure_builder(
        &mut self,
    ) -> Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>> {
        if self.state.acceleration_structure_builder.is_none() {
            self.leave_blit();
            debug_assert!(
                self.state.render.is_none()
                    && self.state.compute.is_none()
                    && self.state.blit.is_none()
            );
            self.ensure_command_buffer(Work::Run);
            self.chain.transition_pending = false;
            let cmd_buf = self.raw_cmd_buf.as_ref().unwrap();
            autoreleasepool(|_| {
                self.state.acceleration_structure_builder =
                    cmd_buf.accelerationStructureCommandEncoder().to_owned();
            });
            // Earth Online change: after the passes that read any structure, before the next.
            if let Some(encoder) = &self.state.acceleration_structure_builder {
                let log = &mut self.state.hazards;
                log.open("structures", None);
                self.shared
                    .structure_order
                    .build(&self.shared.device, encoder, log);
            }
        }
        self.state.acceleration_structure_builder.clone().unwrap()
    }

    pub(super) fn leave_acceleration_structure_builder(&mut self) {
        if let Some(encoder) = self.state.acceleration_structure_builder.take() {
            encoder.endEncoding();
            self.state.hazards.close(); // Earth Online change.
            self.state.builds_apart = false; // Earth Online change.
        }
    }

    fn active_encoder(&mut self) -> Option<&ProtocolObject<dyn MTLCommandEncoder>> {
        if let Some(ref encoder) = self.state.render {
            Some(ProtocolObject::from_ref(&**encoder))
        } else if let Some(ref encoder) = self.state.acceleration_structure_builder {
            Some(ProtocolObject::from_ref(&**encoder))
        } else if let Some(ref encoder) = self.state.compute {
            Some(ProtocolObject::from_ref(&**encoder))
        } else if let Some(ref encoder) = self.state.blit {
            Some(ProtocolObject::from_ref(&**encoder))
        } else {
            None
        }
    }

    /// Earth Online change (`indirect_check.rs`): what these draws are checked against.
    fn watch_draw(
        &mut self,
        buffer: &Retained<ProtocolObject<dyn MTLBuffer>>,
        offset: wgt::BufferAddress,
        count: u32,
        indexed: bool,
    ) {
        if !super::indirect_check::enabled() {
            return;
        }
        let sizes = &self.state.vertex_buffer_size_map;
        let (vertices, instances) = self.state.check.vertex_limits(|slot| {
            sizes
                .get(&(MAX_BUFFERS - 1 - slot))
                .map_or(0, |size| size.get())
        });
        let limits = if indexed {
            let indices = self.state.index.as_ref().map_or(0, |i| i.size / i.stride);
            super::indirect_check::Limits::Indexed { indices, instances }
        } else {
            super::indirect_check::Limits::Plain {
                vertices,
                instances,
            }
        };
        self.state.check.record(buffer, offset, count, limits);
    }

    fn check_indirect(&mut self) {
        if let Some(commands) = self.raw_cmd_buf.as_deref() {
            self.state.check.flush(&self.shared.device, commands);
        }
    }

    fn begin_pass(&mut self) {
        self.state.reset();
        self.leave_blit();
        self.leave_acceleration_structure_builder();
    }

    /// Updates the bindings for a single shader stage, called in `set_bind_group`.
    fn update_bind_group_state(
        &mut self,
        encoder: Encoder<'_>,
        index_base: super::ResourceData<u32>,
        bg_info: &super::BindGroupLayoutInfo,
        dynamic_offsets: &[wgt::DynamicOffset],
        group_index: u32,
        group: &super::BindGroup,
    ) {
        let stage = encoder.stage();
        let counts = &group.counters[stage];
        if counts.buffers == 0 && counts.samplers == 0 && counts.textures == 0 {
            return;
        }
        let resource_indices = &bg_info.base_resource_indices[stage];
        let start = index_base.buffers as usize;
        let range = start..start + counts.buffers as usize;
        let batch = group.buffer_batch.as_ref().filter(|_| counts.buffers > 1);
        if let Some(batch) = batch {
            encoder.set_buffers(
                &batch.buffers[range.clone()],
                &batch.offsets[range.clone()],
                resource_indices.buffers as usize,
            );
        }
        // The shader's storage lengths are updated independently of whether
        // the underlying buffers were set together or individually.
        let mut changes_sizes_buffer = false;
        for (index, res) in group.buffers[range].iter().enumerate() {
            let slot = resource_indices.buffers + index as u32; // Earth Online change: for the log.
            match res {
                super::BufferLikeResource::Buffer {
                    ptr,
                    mut offset,
                    dynamic_index,
                    binding_size,
                    binding_location,
                } => {
                    if batch.is_none() {
                        let buffer = Some(unsafe { ptr.as_ref() });
                        if let Some(dyn_index) = dynamic_index {
                            offset += dynamic_offsets[*dyn_index as usize] as wgt::BufferAddress;
                        }
                        let index = resource_indices.buffers as usize + index;
                        encoder.set_buffer(buffer, offset as usize, index);
                    }
                    self.state.hazards.buffer(
                        stage,
                        slot,
                        *ptr,
                        offset,
                        binding_size.map(|s| s.get()),
                    ); // Earth Online change.
                    let br = naga::ResourceBinding {
                        group: group_index,
                        binding: *binding_location,
                    };
                    if let Some(size) = binding_size {
                        self.state.storage_buffer_length_map.insert((br, 0), *size);
                        changes_sizes_buffer = true;
                    }
                }
                super::BufferLikeResource::StorageBindingArray {
                    ptr,
                    array_element_sizes,
                    binding_location,
                } => {
                    if batch.is_none() {
                        let buffer = Some(unsafe { ptr.as_ref() });
                        let index = resource_indices.buffers as usize + index;
                        encoder.set_buffer(buffer, 0, index);
                    }
                    let br = naga::ResourceBinding {
                        group: group_index,
                        binding: *binding_location,
                    };
                    for &(array_idx, size) in array_element_sizes {
                        self.state
                            .storage_buffer_length_map
                            .insert((br, array_idx), size);
                        changes_sizes_buffer = true;
                    }
                }
                super::BufferLikeResource::AccelerationStructure(ptr) => {
                    let buffer = Some(unsafe { ptr.as_ref() });
                    let index = resource_indices.buffers as usize + index;
                    encoder.set_acceleration_structure(buffer, index);
                    // Earth Online change: a draw that traces reads the structures below it too.
                    self.state.hazards.structure(stage, slot, *ptr);
                    match stage {
                        naga::ShaderStage::Vertex => self.state.structures_due.vs = true,
                        naga::ShaderStage::Fragment => self.state.structures_due.fs = true,
                        naga::ShaderStage::Compute => self.state.structures_due.cs = true,
                        _ => {}
                    }
                }
            }
        }
        if changes_sizes_buffer && self.state.stage_infos[stage].sizes_slot.is_some() {
            let dirty = &mut self.state.sizes_dirty;
            match encoder {
                Encoder::Vertex(_) => dirty.vs = true,
                Encoder::Fragment(_) => dirty.fs = true,
                Encoder::Task(_) => dirty.ts = true,
                Encoder::Mesh(_) => dirty.ms = true,
                Encoder::Compute(_) => dirty.cs = true,
            }
        }
        let first = index_base.samplers as usize;
        encoder.set_samplers(
            &group.samplers[first..first + counts.samplers as usize],
            resource_indices.samplers as usize,
        );
        // Earth Online change: see `indirect_commands`.
        if super::indirect_commands::creating() {
            let stage = match encoder {
                Encoder::Vertex(_) => Some(0),
                Encoder::Fragment(_) => Some(1),
                _ => None,
            };
            if let Some(stage) = stage {
                let first = index_base.textures as usize;
                self.state.indirect.set_textures(
                    stage,
                    resource_indices.textures as usize,
                    &group.textures[first..first + counts.textures as usize],
                );
                let first = index_base.samplers as usize;
                self.state.indirect.set_samplers(
                    stage,
                    resource_indices.samplers as usize,
                    &group.samplers[first..first + counts.samplers as usize],
                );
            }
        }
        let first = index_base.textures as usize;
        let textures = &group.textures[first..first + counts.textures as usize];
        encoder.set_textures(textures, resource_indices.textures as usize);
        self.state
            .hazards
            .textures(stage, resource_indices.textures, textures); // Earth Online change.
    }

    // A pipeline switch, several bind groups and vertex stream changes
    // can all precede one draw. Only the final table for each stage is
    // visible to the GPU. Never carry pending writes across a pipeline
    // change, which can change both the slot and the layout of the table.
    fn flush_render_sizes(&mut self) {
        // Earth Online change: the pipeline for what the uniform buffers hold now.
        match self.state.settled.pick_render() {
            Pick::Same => {}
            Pick::Variant(variant) => {
                self.state.indirect_varied = true;
                self.change_fragment(&variant.pipeline)
            }
            Pick::General(pipeline) => {
                self.state.indirect_varied = false;
                self.change_fragment(unsafe { pipeline.as_ref() })
            }
        }
        self.state.hazards.draw();
        self.order_structures();
        let dirty = core::mem::take(&mut self.state.sizes_dirty);
        if !(dirty.vs || dirty.fs || dirty.ts || dirty.ms) {
            return;
        }
        let render = self.state.render.as_ref().unwrap();
        let mut write = |encoder| self.state.write_sizes(encoder, &mut self.temp.binding_sizes);
        if dirty.vs {
            write(Encoder::Vertex(render));
        }
        if dirty.fs {
            write(Encoder::Fragment(render));
        }
        if dirty.ts {
            write(Encoder::Task(render));
        }
        if dirty.ms {
            write(Encoder::Mesh(render));
        }
    }

    fn flush_compute_sizes(&mut self) {
        // Earth Online change: as in `flush_render_sizes`.
        match self.state.settled.pick_compute() {
            Pick::Same => {}
            Pick::Variant(variant) => self.take_compute_pipeline(&variant.pipeline),
            Pick::General(pipeline) => self.take_compute_pipeline(unsafe { pipeline.as_ref() }),
        }
        self.state.hazards.draw();
        self.order_structures();
        if core::mem::take(&mut self.state.sizes_dirty.cs) {
            let compute = self.state.compute.as_ref().unwrap();
            self.state.write_sizes(Encoder::Compute(compute), &mut self.temp.binding_sizes);
        }
    }

    /// Earth Online change (`structure_order.rs`): before the pass' first draw with a shader that
    /// traces, the pass is put after the builds. A pass that only binds a structure is not.
    fn order_structures(&mut self) {
        let state = &mut self.state;
        let (due, infos) = (&mut state.structures_due, &state.stage_infos);
        let order = &self.shared.structure_order;
        let (device, log) = (&self.shared.device, &mut state.hazards);
        if let Some(render) = &state.render {
            if due.vs && infos.vs.traces {
                due.vs = false;
                order.read(device, &Encoder::Vertex(render), log);
            }
            if due.fs && infos.fs.traces {
                due.fs = false;
                order.read(device, &Encoder::Fragment(render), log);
            }
        }
        if let Some(compute) = &state.compute {
            if due.cs && infos.cs.traces {
                due.cs = false;
                order.read(device, &Encoder::Compute(compute), log);
            }
        }
    }

    /// Earth Online change: a pipeline that differs from the one set in its fragment code alone.
    fn change_fragment(&mut self, pipeline: &super::BuiltRenderPipeline) {
        if let Some(info) = &pipeline.fs_info {
            self.state.stage_infos.fs.assign_from(info);
            self.state.sizes_dirty.fs = info.sizes_slot.is_some();
        }
        self.state
            .render
            .as_ref()
            .unwrap()
            .setRenderPipelineState(&pipeline.raw);
        self.state
            .hazards
            .pipeline(Retained::as_ptr(&pipeline.raw) as usize);
    }

    fn take_compute_pipeline(&mut self, pipeline: &super::BuiltComputePipeline) {
        let previous_sizes =
            core::mem::take(&mut self.state.stage_infos.cs.work_group_memory_sizes);
        self.state.stage_infos.cs.assign_from(&pipeline.cs_info);

        let encoder = self.state.compute.as_ref().unwrap();
        encoder.setComputePipelineState(&pipeline.raw);
        self.state
            .hazards
            .pipeline(Retained::as_ptr(&pipeline.raw) as usize); // Earth Online change.

        self.state.sizes_dirty.cs = self.state.stage_infos.cs.sizes_slot.is_some();

        // update the threadgroup memory sizes
        for (i, current_size) in self
            .state
            .stage_infos
            .cs
            .work_group_memory_sizes
            .iter_mut()
            .enumerate()
        {
            let prev_size = if i < previous_sizes.len() {
                previous_sizes[i]
            } else {
                u32::MAX
            };
            let size: u32 = current_size.next_multiple_of(16);
            *current_size = size;
            if size != prev_size {
                unsafe { encoder.setThreadgroupMemoryLength_atIndex(size as _, i) };
            }
        }
    }
}

impl super::CommandState {
    fn reset(&mut self) {
        self.storage_buffer_length_map.clear();
        self.sizes_dirty = Default::default();
        self.structures_due = Default::default();
        self.vertex_buffer_size_map.clear();
        self.stage_infos.vs.clear();
        self.stage_infos.fs.clear();
        self.stage_infos.cs.clear();
        self.stage_infos.ts.clear();
        self.stage_infos.ms.clear();
        self.immediates.clear();
        self.settled.reset();
        self.hazards.reset();
    }

    fn write_sizes(&self, encoder: Encoder<'_>, result_sizes: &mut Vec<u32>) {
        let stage_info = &self.stage_infos[encoder.stage()];
        let Some(slot) = stage_info.sizes_slot else { return };

        result_sizes.clear();
        result_sizes.extend(stage_info.sized_bindings.iter().map(|(br, array_idx)| {
            self.storage_buffer_length_map
                .get(&(*br, *array_idx))
                .map(|size| u32::try_from(size.get()).unwrap_or(u32::MAX))
                .unwrap_or_default()
        }));

        // Extend with the sizes of the mapped vertex buffers, in the order
        // they were added to the map.
        result_sizes.extend(stage_info.vertex_buffer_mappings.iter().map(|vbm| {
            self.vertex_buffer_size_map
                .get(&vbm.id)
                .map(|size| u32::try_from(size.get()).unwrap_or(u32::MAX))
                .unwrap_or_default()
        }));

        if !result_sizes.is_empty() {
            let bytes = NonNull::new(result_sizes.as_ptr().cast_mut().cast()).unwrap();
            encoder.set_bytes(bytes, result_sizes.len() * WORD_SIZE, slot as _);
        }
    }
}

impl crate::CommandEncoder for super::CommandEncoder {
    type A = super::Api;

    unsafe fn begin_encoding(&mut self, label: crate::Label) -> Result<(), crate::DeviceError> {
        // Guard against exhausting Metal's command buffer budget. Use the hard
        // limit (`MAX_COMMAND_BUFFERS`) so we fail before Metal can hang inside
        // `new_command_buffer`.
        let previous = self
            .queue_shared
            .command_buffer_created_not_submitted
            .fetch_add(1, atomic::Ordering::AcqRel);
        if previous >= adapter::MAX_COMMAND_BUFFERS {
            let current = previous + 1;
            log::warn!(
                "metal: refusing to create new command buffer; {current} outstanding command \
                 buffers exceeds the limit of {}. Treating this as device lost. \
                 Ensure command encoders are submitted or dropped rather than kept alive \
                 to avoid exhausting Metal's command buffer budget.",
                adapter::MAX_COMMAND_BUFFERS
            );
            return Err(crate::DeviceError::Lost);
        }

        // Queries should either be closed out, or cleared in `discard_encoding`.
        // This assertion is here mainly to facilitate comparison with the other
        // backends, which clear in `begin_encoding` rather than `discard_encoding`.
        debug_assert!(self.state.pending_timer_queries.is_empty());

        // Earth Online change: with `set_lazy_command_buffers` the Metal buffer is made
        // at the first command that needs one, and an encoding with none never has one.
        // Strict event sync gates each buffer on the value the next submit signals, read
        // when the buffer is made, so there it is made here as before.
        // Earth Online change (`merge.rs`). Without labels a Pre Pass cannot be told apart.
        self.chain.level = if super::LABELS_DROPPED.load(atomic::Ordering::Relaxed) {
            0
        } else {
            super::merge_command_buffers()
        };
        self.chain.place = merge::Place::of(label);
        self.chain.joined = false;
        self.chain.had_pass = false;
        self.chain.transition_pending = false;
        if (super::lazy_command_buffers() || self.chain.level > 0)
            && self.queue_shared.relay.get().is_none()
        {
            self.deferred = true;
            self.deferred_label = label.map(|l| l.to_owned());
        } else {
            self.raw_cmd_buf = Some(self.new_command_buffer(label));
        }
        self.state.hazards.begin(label); // Earth Online change.

        Ok(())
    }

    unsafe fn discard_encoding(&mut self) {
        self.leave_blit();
        self.leave_acceleration_structure_builder();
        // when discarding, we don't have a guarantee that
        // everything is in a good state, so check carefully
        if let Some(encoder) = self.state.render.take() {
            encoder.endEncoding();
        }
        if let Some(encoder) = self.state.compute.take() {
            encoder.endEncoding();
        }
        self.state.pending_timer_queries.clear();
        self.held = Default::default(); // Earth Online change (`frame_order.rs`).
        let _ = self.state.settled.finish();
        let _ = self.state.hazards.finish();
        self.state.check.clear();
        self.state.sampled.clear(); // Earth Online change (`sample_gate.rs`).
        self.chain.tail = None; // Earth Online change (`merge.rs`).
        self.chain.joined = false;
        self.state.gates.clear();
        // Earth Online change: `indirect_commands`' own command buffer.
        self.state.indirect_pipeline = None;
        if self.state.indirect.discard() {
            self.queue_shared
                .command_buffer_created_not_submitted
                .fetch_sub(1, atomic::Ordering::AcqRel);
        }
        let had_command_buffer =
            core::mem::take(&mut self.deferred) || self.raw_cmd_buf.is_some();
        self.deferred_label = None;
        // Clear the Option first so the underlying `metal::CommandBuffer` is
        // dropped before we update the counter.
        self.raw_cmd_buf = None;
        if had_command_buffer {
            self.queue_shared
                .command_buffer_created_not_submitted
                .fetch_sub(1, atomic::Ordering::AcqRel);
        }
    }

    unsafe fn end_encoding(&mut self) -> Result<super::CommandBuffer, crate::DeviceError> {
        // Handle pending timer query if any.
        if !self.state.pending_timer_queries.is_empty() {
            self.leave_blit();
            self.enter_blit();
        }

        self.leave_blit();
        self.leave_acceleration_structure_builder();
        debug_assert!(self.state.render.is_none());
        debug_assert!(self.state.compute.is_none());
        debug_assert!(self.state.pending_timer_queries.is_empty());

        // Earth Online change: nothing needed a Metal buffer. It holds no budget either,
        // and neither `submit` nor the drop counts it again.
        let raw = if core::mem::take(&mut self.deferred) {
            self.deferred_label = None;
            self.queue_shared
                .command_buffer_created_not_submitted
                .fetch_sub(1, atomic::Ordering::AcqRel);
            None
        } else if core::mem::take(&mut self.chain.joined) {
            // Its commands are in the buffer of an encoding before it (`merge.rs`).
            self.raw_cmd_buf = None;
            self.queue_shared
                .command_buffer_created_not_submitted
                .fetch_sub(1, atomic::Ordering::AcqRel);
            None
        } else {
            Some(self.raw_cmd_buf.take().unwrap())
        };
        // A run that ends in a transition with no command is wgpu-core putting a query
        // resolve off, to a buffer committed here: nothing may join what is before it.
        if core::mem::take(&mut self.chain.transition_pending) && !self.chain.had_pass {
            self.chain.tail = None;
        }

        // Earth Online change: see `indirect_commands`. An encoding left without a
        // buffer had no pass, so it has nothing of its own either.
        let prelude = match &raw {
            Some(main) => self.state.indirect.end(&self.shared.indirect, main),
            None => {
                let _ = self.state.indirect.discard();
                None
            }
        };
        Ok(super::CommandBuffer {
            raw,
            prelude,
            kept: Default::default(),
            sampled: core::mem::take(&mut self.state.sampled),
            gates: core::mem::take(&mut self.state.gates),
            queue_shared: Arc::clone(&self.queue_shared),
            held: core::mem::take(&mut self.held),
            settled: self.state.settled.finish(),
            hazards: self.state.hazards.finish(),
        })
    }

    unsafe fn reset_all<I>(&mut self, _cmd_bufs: I)
    where
        I: Iterator<Item = super::CommandBuffer>,
    {
        // Earth Online change (`merge.rs`): the next recording starts its own buffers.
        self.chain = Default::default();
    }

    unsafe fn transition_buffers<'a, T>(&mut self, mut barriers: T)
    where
        T: Iterator<Item = crate::BufferBarrier<'a, super::Buffer>>,
    {
        // Earth Online change (`merge.rs`): Metal needs no barrier; only that one was asked.
        self.chain.transition_pending |= barriers.next().is_some();
    }

    unsafe fn transition_textures<'a, T>(&mut self, _barriers: T)
    where
        T: Iterator<Item = crate::TextureBarrier<'a, super::Texture>>,
    {
    }

    unsafe fn clear_buffer(&mut self, buffer: &super::Buffer, range: crate::MemoryRange) {
        // Earth Online change (`frame_order.rs`).
        self.note_copied(&*buffer.raw);
        let encoder = self.enter_blit();
        encoder.fillBuffer_range_value(&buffer.raw, conv::map_range(&range), 0);
        self.state.hazards.bytes(
            hazard_log::COPY,
            &buffer.raw,
            Access::Write,
            "clear",
            range.start,
            range.end,
        ); // Earth Online change.
        if let Some(block) = &buffer.settled {
            block.cleared(range.start, range.end - range.start); // Earth Online change.
        }
    }

    unsafe fn copy_buffer_to_buffer<T>(
        &mut self,
        src: &super::Buffer,
        dst: &super::Buffer,
        regions: T,
    ) where
        T: Iterator<Item = crate::BufferCopy>,
    {
        // Earth Online change (`frame_order.rs`).
        self.note_copied(&*src.raw);
        self.note_copied(&*dst.raw);
        let encoder = self.enter_blit();
        for copy in regions {
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &src.raw,
                    copy.src_offset as usize,
                    &dst.raw,
                    copy.dst_offset as usize,
                    copy.size.get() as usize,
                )
            };
            // Earth Online change: for the log.
            let log = &mut self.state.hazards;
            log.bytes(
                hazard_log::COPY,
                &src.raw,
                Access::Read,
                "copy",
                copy.src_offset,
                copy.src_offset + copy.size.get(),
            );
            log.bytes(
                hazard_log::COPY,
                &dst.raw,
                Access::Write,
                "copy",
                copy.dst_offset,
                copy.dst_offset + copy.size.get(),
            );
            // Earth Online change: what a uniform buffer holds from here on.
            if let Some(block) = &dst.settled {
                if src.staging {
                    let from = src.raw.contents().cast::<u8>();
                    // SAFETY: inside `src`, which wgpu-core has filled and writes no more.
                    unsafe { block.copied(from.add(copy.src_offset as usize), copy.dst_offset, copy.size.get()) };
                } else {
                    block.lost(copy.dst_offset, copy.size.get());
                }
            }
        }
    }

    unsafe fn copy_texture_to_texture<T>(
        &mut self,
        src: &super::Texture,
        _src_usage: wgt::TextureUses,
        dst: &super::Texture,
        regions: T,
    ) where
        T: Iterator<Item = crate::TextureCopy>,
    {
        let dst_texture = if src.format != dst.format {
            let raw_format = self
                .shared
                .private_texture_format_caps
                .map_format(src.format);
            Cow::Owned(autoreleasepool(|_| {
                dst.raw.newTextureViewWithPixelFormat(raw_format).unwrap()
            }))
        } else {
            Cow::Borrowed(&dst.raw)
        };
        // Earth Online change (`frame_order.rs`).
        self.note_copied(&*src.raw);
        self.note_copied(&*dst.raw);
        let encoder = self.enter_blit();
        self.state
            .hazards
            .texture(hazard_log::COPY, &src.raw, Access::Read, "copy"); // Earth Online change.
        self.state
            .hazards
            .texture(hazard_log::COPY, &dst.raw, Access::Write, "copy");
        for copy in regions {
            let src_origin = conv::map_origin(&copy.src_base.origin);
            let dst_origin = conv::map_origin(&copy.dst_base.origin);
            // no clamping is done: Metal expects physical sizes here
            let extent = conv::map_copy_extent(&copy.size);
            unsafe {
                encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &src.raw,
                    copy.src_base.array_layer as usize,
                    copy.src_base.mip_level as usize,
                    src_origin,
                    extent,
                    &dst_texture,
                    copy.dst_base.array_layer as usize,
                    copy.dst_base.mip_level as usize,
                    dst_origin,
                )
            };
        }
    }

    unsafe fn copy_buffer_to_texture<T>(
        &mut self,
        src: &super::Buffer,
        dst: &super::Texture,
        regions: T,
    ) where
        T: Iterator<Item = crate::BufferTextureCopy>,
    {
        // Earth Online change (`frame_order.rs`).
        self.note_copied(&*src.raw);
        self.note_copied(&*dst.raw);
        let encoder = self.enter_blit();
        self.state.hazards.bytes(
            hazard_log::COPY,
            &src.raw,
            Access::Read,
            "copy",
            0,
            u64::MAX,
        ); // Earth Online change.
        self.state
            .hazards
            .texture(hazard_log::COPY, &dst.raw, Access::Write, "copy");
        for copy in regions {
            let dst_origin = conv::map_origin(&copy.texture_base.origin);
            // Metal expects buffer-texture copies in virtual sizes
            let extent = copy
                .texture_base
                .max_copy_size(&dst.copy_size)
                .min(&copy.size);
            let bytes_per_row = copy.buffer_layout.bytes_per_row.unwrap_or(0) as u64;
            let image_byte_stride = if extent.depth > 1 {
                copy.buffer_layout
                    .rows_per_image
                    .map_or(0, |v| v as u64 * bytes_per_row)
            } else {
                // Don't pass a stride when updating a single layer, otherwise metal validation
                // fails when updating a subset of the image due to the stride being larger than
                // the amount of data to copy.
                0
            };
            unsafe {
                encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                    &src.raw,
                    copy.buffer_layout.offset as usize,
                    bytes_per_row as usize,
                    image_byte_stride as usize,
                    conv::map_copy_extent(&extent),
                    &dst.raw,
                    copy.texture_base.array_layer as usize,
                    copy.texture_base.mip_level as usize,
                    dst_origin,
                    conv::get_blit_option(dst.format, copy.texture_base.aspect),
                )
            };
        }
    }

    unsafe fn copy_texture_to_buffer<T>(
        &mut self,
        src: &super::Texture,
        _src_usage: wgt::TextureUses,
        dst: &super::Buffer,
        regions: T,
    ) where
        T: Iterator<Item = crate::BufferTextureCopy>,
    {
        if let Some(block) = &dst.settled {
            block.lost(0, dst.size); // Earth Online change.
        }
        // Earth Online change (`frame_order.rs`).
        self.note_copied(&*src.raw);
        self.note_copied(&*dst.raw);
        let encoder = self.enter_blit();
        self.state
            .hazards
            .texture(hazard_log::COPY, &src.raw, Access::Read, "copy"); // Earth Online change.
        self.state.hazards.bytes(
            hazard_log::COPY,
            &dst.raw,
            Access::Write,
            "copy",
            0,
            u64::MAX,
        );
        for copy in regions {
            let src_origin = conv::map_origin(&copy.texture_base.origin);
            // Metal expects texture-buffer copies in virtual sizes
            let extent = copy
                .texture_base
                .max_copy_size(&src.copy_size)
                .min(&copy.size);
            let bytes_per_row = copy.buffer_layout.bytes_per_row.unwrap_or(0) as u64;
            let bytes_per_image = copy
                .buffer_layout
                .rows_per_image
                .map_or(0, |v| v as u64 * bytes_per_row);
            unsafe {
                encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                    &src.raw,
                    copy.texture_base.array_layer as usize,
                    copy.texture_base.mip_level as usize,
                    src_origin,
                    conv::map_copy_extent(&extent),
                    &dst.raw,
                    copy.buffer_layout.offset as usize,
                    bytes_per_row as usize,
                    bytes_per_image as usize,
                    conv::get_blit_option(src.format, copy.texture_base.aspect),
                )
            };
        }
    }

    unsafe fn copy_acceleration_structure_to_acceleration_structure(
        &mut self,
        src: &super::AccelerationStructure,
        dst: &super::AccelerationStructure,
        copy: wgt::AccelerationStructureCopy,
    ) {
        // Earth Online change (`frame_order.rs`).
        self.note_copied(&*src.raw);
        self.note_copied(&*dst.raw);
        let command_encoder = self.enter_acceleration_structure_builder();
        self.state.hazards.resource(
            hazard_log::COPY,
            ProtocolObject::from_ref(&*src.raw),
            Access::Read,
            "copy",
        ); // Earth Online change.
        self.state.hazards.resource(
            hazard_log::COPY,
            ProtocolObject::from_ref(&*dst.raw),
            Access::Write,
            "copy",
        );
        match copy {
            wgt::AccelerationStructureCopy::Clone => unsafe {
                command_encoder
                    .copyAccelerationStructure_toAccelerationStructure(&src.raw, &dst.raw);
            },
            wgt::AccelerationStructureCopy::Compact => {
                command_encoder.copyAndCompactAccelerationStructure_toAccelerationStructure(
                    &src.raw, &dst.raw,
                );
            }
        };
    }

    unsafe fn begin_query(&mut self, set: &super::QuerySet, index: u32) {
        match set.ty {
            wgt::QueryType::Occlusion => {
                self.state
                    .render
                    .as_ref()
                    .unwrap()
                    .setVisibilityResultMode_offset(
                        MTLVisibilityResultMode::Boolean,
                        index as usize * crate::QUERY_SIZE as usize,
                    );
            }
            _ => {}
        }
    }
    unsafe fn end_query(&mut self, set: &super::QuerySet, index: u32) {
        match set.ty {
            wgt::QueryType::Occlusion => {
                self.state
                    .render
                    .as_ref()
                    .unwrap()
                    .setVisibilityResultMode_offset(
                        MTLVisibilityResultMode::Disabled,
                        index as usize * crate::QUERY_SIZE as usize,
                    );
            }
            _ => {}
        }
    }
    unsafe fn write_timestamp(&mut self, set: &super::QuerySet, index: u32) {
        let support = self.shared.private_caps.timestamp_query_support;
        debug_assert!(
            support.contains(TimestampQuerySupport::STAGE_BOUNDARIES),
            "Timestamp queries are not supported"
        );
        let sample_buffer = set.counter_sample_buffer.as_ref().unwrap();
        let with_barrier = true;
        self.note_sample(set, Some(index)); // Earth Online change (`sample_gate.rs`).

        // Try to use an existing encoder for timestamp query if possible.
        // This works only if it's supported for the active encoder.
        if let (true, Some(encoder)) = (
            support.contains(TimestampQuerySupport::ON_BLIT_ENCODER),
            self.state.blit.as_ref(),
        ) {
            unsafe {
                encoder.sampleCountersInBuffer_atSampleIndex_withBarrier(
                    sample_buffer,
                    index as _,
                    with_barrier,
                )
            };
        } else if let (true, Some(encoder)) = (
            support.contains(TimestampQuerySupport::ON_RENDER_ENCODER),
            self.state.render.as_ref(),
        ) {
            unsafe {
                encoder.sampleCountersInBuffer_atSampleIndex_withBarrier(
                    sample_buffer,
                    index as _,
                    with_barrier,
                )
            };
        } else if let (true, Some(encoder)) = (
            support.contains(TimestampQuerySupport::ON_COMPUTE_ENCODER),
            self.state.compute.as_ref(),
        ) {
            unsafe {
                encoder.sampleCountersInBuffer_atSampleIndex_withBarrier(
                    sample_buffer,
                    index as _,
                    with_barrier,
                )
            };
        } else {
            // If we're here it means we either have no encoder open, or it's not supported to sample within them.
            // If this happens with render/compute open, this is an invalid usage!
            debug_assert!(self.state.render.is_none() && self.state.compute.is_none());

            // But otherwise it means we'll put defer this to the next created encoder.
            self.state.pending_timer_queries.push((set.clone(), index));

            // Ensure we didn't already have a blit open.
            self.leave_blit();
        };
    }

    unsafe fn reset_queries(&mut self, _set: &super::QuerySet, _range: Range<u32>) {}

    unsafe fn copy_query_results(
        &mut self,
        set: &super::QuerySet,
        range: Range<u32>,
        buffer: &super::Buffer,
        offset: wgt::BufferAddress,
        _: wgt::BufferSize, // Metal doesn't support queries that are bigger than a single element are not supported
    ) {
        if let Some(block) = &buffer.settled {
            block.lost(0, buffer.size); // Earth Online change.
        }
        if matches!(set.ty, wgt::QueryType::Timestamp) {
            self.gate_timestamp_resolve(set, &range); // Earth Online change.
        }
        // Earth Online change (`frame_order.rs`).
        self.note_copied(&*buffer.raw);
        let encoder = self.enter_blit();
        self.state.hazards.bytes(
            hazard_log::COPY,
            &buffer.raw,
            Access::Write,
            "queries",
            offset,
            u64::MAX,
        ); // Earth Online change.
        match set.ty {
            wgt::QueryType::Occlusion => {
                let size = (range.end - range.start) as u64 * crate::QUERY_SIZE;
                unsafe {
                    encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &set.raw_buffer,
                        range.start as usize * crate::QUERY_SIZE as usize,
                        &buffer.raw,
                        offset as usize,
                        size as usize,
                    )
                };
            }
            wgt::QueryType::Timestamp => {
                unsafe {
                    encoder.resolveCounters_inRange_destinationBuffer_destinationOffset(
                        set.counter_sample_buffer.as_ref().unwrap(),
                        NSRange::new(range.start as usize, (range.end - range.start) as usize),
                        &buffer.raw,
                        offset as usize,
                    )
                };
            }
            wgt::QueryType::PipelineStatistics(_) => todo!(),
        }
    }

    // render

    unsafe fn begin_render_pass(
        &mut self,
        desc: &crate::RenderPassDescriptor<super::QuerySet, super::TextureView>,
    ) -> Result<(), crate::DeviceError> {
        self.note_pass(desc.label);
        self.begin_pass();
        self.state.index = None;
        if super::indirect_check::enabled() {
            self.state.check.begin(desc.label);
        }

        assert!(self.state.blit.is_none());
        assert!(self.state.compute.is_none());
        assert!(self.state.render.is_none());
        // Earth Online change (`settled/order.rs`).
        self.state.settled.target(u64::from(desc.extent.width) * u64::from(desc.extent.height));
        self.ensure_command_buffer(Work::Render); // Earth Online change.
        self.chain.had_pass = true;
        // Earth Online change (`merge.rs`): a discarded attachment may be cleared again by a
        // later pass' Pre Pass.
        let discards = desc
            .color_attachments
            .iter()
            .flatten()
            .any(|at| !at.ops.contains(crate::AttachmentOps::STORE))
            || desc.depth_stencil_attachment.as_ref().is_some_and(|at| {
                let aspects = at.target.view.aspects;
                (aspects.contains(crate::FormatAspects::DEPTH)
                    && !at.depth_ops.contains(crate::AttachmentOps::STORE))
                    || (aspects.contains(crate::FormatAspects::STENCIL)
                        && !at.stencil_ops.contains(crate::AttachmentOps::STORE))
            });
        self.chain.discarded |= discards;
        // Earth Online change (`sample_gate.rs`).
        if let Some(writes) = &desc.timestamp_writes {
            self.note_sample(writes.query_set, writes.beginning_of_pass_write_index);
            self.note_sample(writes.query_set, writes.end_of_pass_write_index);
        }

        autoreleasepool(|_| {
            let descriptor = MTLRenderPassDescriptor::new();

            for (i, at) in desc.color_attachments.iter().enumerate() {
                if let Some(at) = at.as_ref() {
                    let at_descriptor =
                        unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(i) };
                    at_descriptor.setTexture(Some(&at.target.view.raw));
                    if let Some(depth_slice) = at.depth_slice {
                        at_descriptor.setDepthPlane(depth_slice as usize);
                    }
                    if let Some(ref resolve) = at.resolve_target {
                        //Note: the selection of levels and slices is already handled by `TextureView`
                        at_descriptor.setResolveTexture(Some(&resolve.view.raw));
                    }
                    let load_action = if at.ops.contains(crate::AttachmentOps::LOAD) {
                        MTLLoadAction::Load
                    } else if at.ops.contains(crate::AttachmentOps::LOAD_DONT_CARE) {
                        MTLLoadAction::DontCare
                    } else if at.ops.contains(crate::AttachmentOps::LOAD_CLEAR) {
                        at_descriptor.setClearColor(conv::map_clear_color(&at.clear_value));
                        MTLLoadAction::Clear
                    } else {
                        unreachable!()
                    };
                    let store_action = conv::map_store_action(
                        at.ops.contains(crate::AttachmentOps::STORE),
                        at.resolve_target.is_some(),
                    );
                    at_descriptor.setLoadAction(load_action);
                    at_descriptor.setStoreAction(store_action);
                }
            }

            if let Some(ref at) = desc.depth_stencil_attachment {
                if at.target.view.aspects.contains(crate::FormatAspects::DEPTH) {
                    let at_descriptor = descriptor.depthAttachment();
                    at_descriptor.setTexture(Some(&at.target.view.raw));

                    let load_action = if at.depth_ops.contains(crate::AttachmentOps::LOAD) {
                        MTLLoadAction::Load
                    } else if at.depth_ops.contains(crate::AttachmentOps::LOAD_DONT_CARE) {
                        MTLLoadAction::DontCare
                    } else if at.depth_ops.contains(crate::AttachmentOps::LOAD_CLEAR) {
                        at_descriptor.setClearDepth(at.clear_value.0 as f64);
                        MTLLoadAction::Clear
                    } else {
                        unreachable!();
                    };
                    let store_action = if at.depth_ops.contains(crate::AttachmentOps::STORE) {
                        MTLStoreAction::Store
                    } else {
                        MTLStoreAction::DontCare
                    };
                    at_descriptor.setLoadAction(load_action);
                    at_descriptor.setStoreAction(store_action);
                }
                if at
                    .target
                    .view
                    .aspects
                    .contains(crate::FormatAspects::STENCIL)
                {
                    let at_descriptor = descriptor.stencilAttachment();
                    at_descriptor.setTexture(Some(&at.target.view.raw));

                    let load_action = if at.stencil_ops.contains(crate::AttachmentOps::LOAD) {
                        MTLLoadAction::Load
                    } else if at
                        .stencil_ops
                        .contains(crate::AttachmentOps::LOAD_DONT_CARE)
                    {
                        MTLLoadAction::DontCare
                    } else if at.stencil_ops.contains(crate::AttachmentOps::LOAD_CLEAR) {
                        at_descriptor.setClearStencil(at.clear_value.1);
                        MTLLoadAction::Clear
                    } else {
                        unreachable!()
                    };
                    let store_action = if at.stencil_ops.contains(crate::AttachmentOps::STORE) {
                        MTLStoreAction::Store
                    } else {
                        MTLStoreAction::DontCare
                    };
                    at_descriptor.setLoadAction(load_action);
                    at_descriptor.setStoreAction(store_action);
                }
            }

            let mut sba_index = 0;
            let mut next_sba_descriptor = || {
                let sba_descriptor = unsafe {
                    descriptor
                        .sampleBufferAttachments()
                        .objectAtIndexedSubscript(sba_index)
                };

                unsafe { sba_descriptor.setEndOfVertexSampleIndex(MTLCounterDontSample) };
                unsafe { sba_descriptor.setStartOfFragmentSampleIndex(MTLCounterDontSample) };

                sba_index += 1;
                sba_descriptor
            };

            for (set, index) in self.state.pending_timer_queries.drain(..) {
                let sba_descriptor = next_sba_descriptor();
                sba_descriptor.setSampleBuffer(Some(set.counter_sample_buffer.as_ref().unwrap()));
                unsafe { sba_descriptor.setStartOfVertexSampleIndex(index as _) };
                unsafe { sba_descriptor.setEndOfFragmentSampleIndex(MTLCounterDontSample) };
            }

            if let Some(ref timestamp_writes) = desc.timestamp_writes {
                let sba_descriptor = next_sba_descriptor();
                sba_descriptor.setSampleBuffer(Some(
                    timestamp_writes
                        .query_set
                        .counter_sample_buffer
                        .as_ref()
                        .unwrap(),
                ));

                unsafe {
                    sba_descriptor.setStartOfVertexSampleIndex(
                        timestamp_writes
                            .beginning_of_pass_write_index
                            .map_or(MTLCounterDontSample, |i| i as _),
                    )
                };
                unsafe {
                    sba_descriptor.setEndOfFragmentSampleIndex(
                        timestamp_writes
                            .end_of_pass_write_index
                            .map_or(MTLCounterDontSample, |i| i as _),
                    )
                };
            }

            if let Some(occlusion_query_set) = desc.occlusion_query_set {
                descriptor.setVisibilityResultBuffer(Some(occlusion_query_set.raw_buffer.as_ref()))
            }
            // This strangely isn't mentioned in https://developer.apple.com/documentation/metal/improving-rendering-performance-with-vertex-amplification.
            // The docs for [`renderTargetArrayLength`](https://developer.apple.com/documentation/metal/mtlrenderpassdescriptor/rendertargetarraylength)
            // also say "The number of active layers that all attachments must have for layered rendering," implying it is only for layered rendering.
            // However, when I don't set this, I get undefined behavior in nonzero layers, and all non-apple examples of vertex amplification set it.
            // So this is just one of those undocumented requirements.
            if let Some(mv) = desc.multiview_mask {
                descriptor.setRenderTargetArrayLength(32 - mv.leading_zeros() as usize);
            } else {
                // Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): layers without a
                // mask are for the vertex functions of LAYER_OUTPUT_LABEL_MARK.
                let colors = desc.color_attachments.iter().flatten().map(|at| &at.target);
                let depth = desc.depth_stencil_attachment.iter().map(|at| &at.target);
                let layers = colors.chain(depth).map(|at| at.view.layers).max();
                if let Some(layers @ 2..) = layers {
                    descriptor.setRenderTargetArrayLength(layers as usize);
                }
            }
            // Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md). Memoryless
            // textures come with the GPUs that draw in tiles.
            if self.shared.private_caps.supports_memoryless_storage
                && desc
                    .label
                    .is_some_and(|label| label.contains(super::SMALL_TILES_LABEL_MARK))
            {
                descriptor.setTileWidth(16);
                descriptor.setTileHeight(16);
                super::SMALL_TILE_PASSES.fetch_add(1, atomic::Ordering::Relaxed);
            }
            let raw = self.raw_cmd_buf.as_ref().unwrap();
            let encoder = raw.renderCommandEncoderWithDescriptor(&descriptor).unwrap();
            if let Some(mv) = desc.multiview_mask {
                // Most likely the API just wasn't thought about enough. It's not like they ever allow you
                // to use enough views to overflow a 32-bit bitmask.
                let mv = mv.get();
                let msb = 32 - mv.leading_zeros();
                let mut maps: SmallVec<[MTLVertexAmplificationViewMapping; 32]> = SmallVec::new();
                for i in 0..msb {
                    if (mv & (1 << i)) != 0 {
                        maps.push(MTLVertexAmplificationViewMapping {
                            renderTargetArrayIndexOffset: i,
                            viewportArrayIndexOffset: i,
                        });
                    }
                }
                unsafe {
                    encoder.setVertexAmplificationCount_viewMappings(
                        mv.count_ones() as usize,
                        maps.as_ptr(),
                    )
                };
            }
            if let Some(label) = desc.label {
                encoder.setLabel(Some(&NSString::from_str(label)));
            }
            self.state.hazards.render(desc, &encoder); // Earth Online change.
            self.state.render = Some(encoder);
        });

        Ok(())
    }

    unsafe fn end_render_pass(&mut self) {
        self.state.render.take().unwrap().endEncoding();
        self.state.hazards.close(); // Earth Online change.
        self.check_indirect();
        // Earth Online change: see `indirect_commands`.
        self.state.indirect_pipeline = None;
        self.state.indirect.passes += 1;
    }

    unsafe fn set_bind_group(
        &mut self,
        layout: &super::PipelineLayout,
        group_index: u32,
        group: &super::BindGroup,
        dynamic_offsets: &[wgt::DynamicOffset],
    ) {
        self.state.settled.group(group_index, group); // Earth Online change.
        self.note_bound(group); // Earth Online change (`frame_order.rs`).
        let bg_info = layout.bind_group_infos[group_index as usize]
            .as_ref()
            .unwrap();
        let render_encoder = self.state.render.clone();
        let compute_encoder = self.state.compute.clone();
        if let Some(encoder) = render_encoder {
            self.update_bind_group_state(
                Encoder::Vertex(&encoder),
                // All zeros, as vs comes first
                super::ResourceData::default(),
                bg_info,
                dynamic_offsets,
                group_index,
                group,
            );
            self.update_bind_group_state(
                Encoder::Task(&encoder),
                // All zeros, as ts comes first
                super::ResourceData::default(),
                bg_info,
                dynamic_offsets,
                group_index,
                group,
            );
            self.update_bind_group_state(
                Encoder::Mesh(&encoder),
                group.counters.ts.clone(),
                bg_info,
                dynamic_offsets,
                group_index,
                group,
            );
            self.update_bind_group_state(
                Encoder::Fragment(&encoder),
                super::ResourceData {
                    buffers: group.counters.vs.buffers
                        + group.counters.ts.buffers
                        + group.counters.ms.buffers,
                    textures: group.counters.vs.textures
                        + group.counters.ts.textures
                        + group.counters.ms.textures,
                    samplers: group.counters.vs.samplers
                        + group.counters.ts.samplers
                        + group.counters.ms.samplers,
                },
                bg_info,
                dynamic_offsets,
                group_index,
                group,
            );
            // Call useResource on all textures and buffers used indirectly so they are alive
            for (resource, use_info) in group.resources_to_use.iter() {
                encoder.useResource_usage_stages(
                    unsafe { resource.as_ref() },
                    use_info.uses,
                    use_info.stages,
                );
                self.state.hazards.declared(
                    Some(use_info.stages),
                    unsafe { resource.as_ref() },
                    use_info.uses,
                ); // Earth Online change.
            }
        }
        if let Some(encoder) = compute_encoder {
            self.update_bind_group_state(
                Encoder::Compute(&encoder),
                super::ResourceData {
                    buffers: group.counters.vs.buffers
                        + group.counters.ts.buffers
                        + group.counters.ms.buffers
                        + group.counters.fs.buffers,
                    textures: group.counters.vs.textures
                        + group.counters.ts.textures
                        + group.counters.ms.textures
                        + group.counters.fs.textures,
                    samplers: group.counters.vs.samplers
                        + group.counters.ts.samplers
                        + group.counters.ms.samplers
                        + group.counters.fs.samplers,
                },
                bg_info,
                dynamic_offsets,
                group_index,
                group,
            );
            // Call useResource on all textures and buffers used indirectly so they are alive
            for (resource, use_info) in group.resources_to_use.iter() {
                if !use_info.visible_in_compute {
                    continue;
                }
                encoder.useResource_usage(unsafe { resource.as_ref() }, use_info.uses);
                self.state
                    .hazards
                    .declared(None, unsafe { resource.as_ref() }, use_info.uses);
                // Earth Online change.
            }
        }
    }

    unsafe fn set_immediates(
        &mut self,
        layout: &super::PipelineLayout,
        offset_bytes: u32,
        data: &[u32],
    ) {
        let state_pc = &mut self.state.immediates;
        if state_pc.len() < layout.total_immediates as usize {
            state_pc.resize(layout.total_immediates as usize, 0);
        }
        debug_assert_eq!(offset_bytes as usize % WORD_SIZE, 0);

        let offset_words = offset_bytes as usize / WORD_SIZE;
        state_pc[offset_words..offset_words + data.len()].copy_from_slice(data);

        let bytes = NonNull::new(state_pc.as_ptr().cast_mut().cast()).unwrap();
        if let Some(ref compute) = self.state.compute {
            unsafe {
                compute.setBytes_length_atIndex(
                    bytes,
                    layout.total_immediates as usize * WORD_SIZE,
                    layout.immediates_infos.cs.unwrap().buffer_index as usize,
                )
            };
        }
        if let Some(ref render) = self.state.render {
            if let Some(vs) = layout.immediates_infos.vs {
                unsafe {
                    render.setVertexBytes_length_atIndex(
                        bytes,
                        layout.total_immediates as usize * WORD_SIZE,
                        vs.buffer_index as _,
                    )
                }
            }
            if let Some(fs) = layout.immediates_infos.fs {
                unsafe {
                    render.setFragmentBytes_length_atIndex(
                        bytes,
                        layout.total_immediates as usize * WORD_SIZE,
                        fs.buffer_index as _,
                    )
                }
            }
            if let Some(ts) = layout.immediates_infos.ts {
                if self.shared.private_caps.mesh_shaders {
                    unsafe {
                        render.setObjectBytes_length_atIndex(
                            bytes,
                            layout.total_immediates as usize * WORD_SIZE,
                            ts.buffer_index as _,
                        )
                    }
                }
            }
            if let Some(ms) = layout.immediates_infos.ms {
                if self.shared.private_caps.mesh_shaders {
                    unsafe {
                        render.setMeshBytes_length_atIndex(
                            bytes,
                            layout.total_immediates as usize * WORD_SIZE,
                            ms.buffer_index as _,
                        )
                    }
                }
            }
        }
    }

    unsafe fn insert_debug_marker(&mut self, label: &str) {
        if let Some(encoder) = self.active_encoder() {
            encoder.insertDebugSignpost(&NSString::from_str(label));
        }
    }
    unsafe fn begin_debug_marker(&mut self, group_label: &str) {
        self.ensure_command_buffer(Work::Own); // Earth Online change.
        if let Some(encoder) = self.active_encoder() {
            encoder.pushDebugGroup(&NSString::from_str(group_label));
        } else if let Some(ref buf) = self.raw_cmd_buf {
            buf.pushDebugGroup(&NSString::from_str(group_label));
        }
    }
    unsafe fn end_debug_marker(&mut self) {
        if let Some(encoder) = self.active_encoder() {
            encoder.popDebugGroup();
        } else if let Some(ref buf) = self.raw_cmd_buf {
            buf.popDebugGroup();
        }
    }

    unsafe fn set_render_pipeline(&mut self, pipeline: &super::RenderPipeline) {
        self.state.settled.render(pipeline); // Earth Online change.
        if super::indirect_check::enabled() {
            self.state.check.pipeline(&pipeline.vertex_steps);
        }
        self.state.raw_primitive_type = pipeline.raw_primitive_type;
        match pipeline.vs_info {
            Some(ref info) => self.state.stage_infos.vs.assign_from(info),
            None => self.state.stage_infos.vs.clear(),
        }
        match pipeline.fs_info {
            Some(ref info) => self.state.stage_infos.fs.assign_from(info),
            None => self.state.stage_infos.fs.clear(),
        }
        match pipeline.ts_info {
            Some(ref info) => self.state.stage_infos.ts.assign_from(info),
            None => self.state.stage_infos.ts.clear(),
        }
        match pipeline.ms_info {
            Some(ref info) => self.state.stage_infos.ms.assign_from(info),
            None => self.state.stage_infos.ms.clear(),
        }

        // Earth Online change: see `indirect_commands`.
        self.state.indirect_varied = false;
        self.state.indirect_pipeline = pipeline
            .indirect
            .as_ref()
            .map(|p| (Arc::clone(p), pipeline.raw.clone()));
        let encoder = self.state.render.as_ref().unwrap();
        encoder.setRenderPipelineState(&pipeline.raw);
        self.state
            .hazards
            .pipeline(Retained::as_ptr(&pipeline.raw) as usize); // Earth Online change.
        encoder.setFrontFacingWinding(pipeline.raw_front_winding);
        encoder.setCullMode(pipeline.raw_cull_mode);
        encoder.setTriangleFillMode(pipeline.raw_triangle_fill_mode);
        if let Some(depth_clip) = pipeline.raw_depth_clip_mode {
            encoder.setDepthClipMode(depth_clip);
        }
        if let Some((ref state, bias)) = pipeline.depth_stencil {
            encoder.setDepthStencilState(Some(state));
            encoder.setDepthBias_slopeScale_clamp(
                bias.constant as f32,
                bias.slope_scale,
                bias.clamp,
            );
        }

        self.state.sizes_dirty = self.state.stage_infos.map_ref(|info| info.sizes_slot.is_some());
        if let Some(ts_info) = &pipeline.ts_info {
            // update the threadgroup memory sizes
            while self.state.stage_infos.ms.work_group_memory_sizes.len()
                < ts_info.work_group_memory_sizes.len()
            {
                self.state.stage_infos.ms.work_group_memory_sizes.push(0);
            }
            for (index, (cur_size, pipeline_size)) in self
                .state
                .stage_infos
                .ms
                .work_group_memory_sizes
                .iter_mut()
                .zip(ts_info.work_group_memory_sizes.iter())
                .enumerate()
            {
                let size = pipeline_size.next_multiple_of(16);
                if *cur_size != size {
                    *cur_size = size;
                    unsafe { encoder.setObjectThreadgroupMemoryLength_atIndex(size as _, index) };
                }
            }
        }
    }

    unsafe fn set_index_buffer<'a>(
        &mut self,
        binding: crate::BufferBinding<'a, super::Buffer>,
        format: wgt::IndexFormat,
    ) {
        let (stride, raw_type) = conv::map_index_format(format);
        self.state.index = Some(super::IndexState {
            buffer_ptr: NonNull::from(&*binding.buffer.raw),
            offset: binding.offset,
            size: binding.resolve_size(),
            stride,
            raw_type,
        });
    }

    unsafe fn set_vertex_buffer<'a>(
        &mut self,
        index: u32,
        binding: crate::BufferBinding<'a, super::Buffer>,
    ) {
        let buffer_index = MAX_BUFFERS - 1 - index;
        let encoder = self.state.render.as_ref().unwrap();
        unsafe {
            encoder.setVertexBuffer_offset_atIndex(
                Some(&binding.buffer.raw),
                binding.offset as usize,
                buffer_index as usize,
            )
        };

        let buffer_size = binding.resolve_size();
        self.state.hazards.buffer(
            naga::ShaderStage::Vertex,
            buffer_index,
            NonNull::from(&*binding.buffer.raw),
            binding.offset,
            Some(buffer_size),
        ); // Earth Online change.
        if buffer_size > 0 {
            self.state.vertex_buffer_size_map.insert(
                buffer_index,
                core::num::NonZeroU64::new(buffer_size).unwrap(),
            );
        } else {
            self.state.vertex_buffer_size_map.remove(&buffer_index);
        }

        self.state.sizes_dirty.vs = self.state.stage_infos.vs.sizes_slot.is_some();
    }

    unsafe fn set_viewport(&mut self, rect: &crate::Rect<f32>, depth_range: Range<f32>) {
        let zfar = if self.shared.disabilities.broken_viewport_near_depth {
            depth_range.end - depth_range.start
        } else {
            depth_range.end
        };
        let encoder = self.state.render.as_ref().unwrap();
        self.state.settled.viewport((rect.w * rect.h).abs() as u64); // Earth Online change.
        encoder.setViewport(MTLViewport {
            originX: rect.x as _,
            originY: rect.y as _,
            width: rect.w as _,
            height: rect.h as _,
            znear: depth_range.start as _,
            zfar: zfar as _,
        });
    }
    unsafe fn set_scissor_rect(&mut self, rect: &crate::Rect<u32>) {
        //TODO: support empty scissors by modifying the viewport
        let scissor = MTLScissorRect {
            x: rect.x as _,
            y: rect.y as _,
            width: rect.w as _,
            height: rect.h as _,
        };
        let encoder = self.state.render.as_ref().unwrap();
        encoder.setScissorRect(scissor);
        self.state.settled.scissor(u64::from(rect.w) * u64::from(rect.h)); // Earth Online change.
    }
    unsafe fn set_stencil_reference(&mut self, value: u32) {
        let encoder = self.state.render.as_ref().unwrap();
        encoder.setStencilFrontReferenceValue_backReferenceValue(value, value);
    }
    unsafe fn set_blend_constants(&mut self, color: &[f32; 4]) {
        let encoder = self.state.render.as_ref().unwrap();
        encoder.setBlendColorRed_green_blue_alpha(color[0], color[1], color[2], color[3]);
    }

    unsafe fn draw(
        &mut self,
        first_vertex: u32,
        vertex_count: u32,
        first_instance: u32,
        instance_count: u32,
    ) {
        self.flush_render_sizes();
        // Earth Online change (`settled/order.rs`).
        let buffers = !self.state.stage_infos.vs.vertex_buffer_mappings.is_empty();
        self.state.settled.drew_direct(vertex_count, instance_count, buffers);
        let encoder = self.state.render.as_ref().unwrap();
        if first_instance != 0 {
            unsafe {
                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    self.state.raw_primitive_type,
                    first_vertex as _,
                    vertex_count as _,
                    instance_count as _,
                    first_instance as _,
                )
            };
        } else if instance_count != 1 {
            unsafe {
                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                    self.state.raw_primitive_type,
                    first_vertex as _,
                    vertex_count as _,
                    instance_count as _,
                )
            };
        } else {
            unsafe {
                encoder.drawPrimitives_vertexStart_vertexCount(
                    self.state.raw_primitive_type,
                    first_vertex as _,
                    vertex_count as _,
                )
            };
        }
    }

    unsafe fn draw_indexed(
        &mut self,
        first_index: u32,
        index_count: u32,
        base_vertex: i32,
        first_instance: u32,
        instance_count: u32,
    ) {
        self.flush_render_sizes();
        self.state.settled.drew(1, false); // Earth Online change.
        let encoder = self.state.render.as_ref().unwrap();
        let index = self.state.index.as_ref().unwrap();
        self.state.hazards.index(index); // Earth Online change.
        let offset = (index.offset + index.stride * first_index as wgt::BufferAddress) as usize;
        if base_vertex != 0 || first_instance != 0 {
            unsafe {
                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                    self.state.raw_primitive_type,
                    index_count as _,
                    index.raw_type,
                    index.buffer_ptr.as_ref(),
                    offset,
                    instance_count as _,
                    base_vertex as _,
                    first_instance as _,
                )
            };
        } else if instance_count != 1 {
            unsafe {
                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                    self.state.raw_primitive_type,
                    index_count as _,
                    index.raw_type,
                    index.buffer_ptr.as_ref(),
                    offset,
                    instance_count as _,
                )
            };
        } else {
            unsafe {
                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
                    self.state.raw_primitive_type,
                    index_count as _,
                    index.raw_type,
                    index.buffer_ptr.as_ref(),
                    offset,
                )
            };
        }
    }

    unsafe fn draw_mesh_tasks(
        &mut self,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) {
        self.flush_render_sizes();
        self.state.settled.drew(1, false); // Earth Online change.
        let encoder = self.state.render.as_ref().unwrap();
        let size = MTLSize {
            width: group_count_x as usize,
            height: group_count_y as usize,
            depth: group_count_z as usize,
        };
        encoder.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
            size,
            self.state.stage_infos.ts.raw_wg_size,
            self.state.stage_infos.ms.raw_wg_size,
        );
    }

    unsafe fn draw_indirect(
        &mut self,
        buffer: &super::Buffer,
        mut offset: wgt::BufferAddress,
        draw_count: u32,
    ) {
        self.watch_draw(&buffer.raw, offset, draw_count, false);
        self.flush_render_sizes();
        self.state.settled.drew(draw_count, false); // Earth Online change.
        self.state.hazards.bytes(
            hazard_log::VERTEX,
            &buffer.raw,
            Access::Read,
            "indirect",
            offset,
            offset + draw_count as u64 * size_of::<wgt::DrawIndirectArgs>() as u64,
        ); // Earth Online change.
        let encoder = self.state.render.as_ref().unwrap();
        for _ in 0..draw_count {
            unsafe {
                encoder.drawPrimitives_indirectBuffer_indirectBufferOffset(
                    self.state.raw_primitive_type,
                    &buffer.raw,
                    offset as usize,
                )
            };
            offset += size_of::<wgt::DrawIndirectArgs>() as wgt::BufferAddress;
        }
    }

    unsafe fn draw_indexed_indirect(
        &mut self,
        buffer: &super::Buffer,
        mut offset: wgt::BufferAddress,
        draw_count: u32,
    ) {
        self.watch_draw(&buffer.raw, offset, draw_count, true);
        self.flush_render_sizes();
        self.state.settled.drew(draw_count, false); // Earth Online change.
        let encoder = self.state.render.as_ref().unwrap();
        let index = self.state.index.as_ref().unwrap();
        self.state.hazards.index(index); // Earth Online change.
        self.state.hazards.bytes(
            hazard_log::VERTEX,
            &buffer.raw,
            Access::Read,
            "indirect",
            offset,
            offset + draw_count as u64 * size_of::<wgt::DrawIndexedIndirectArgs>() as u64,
        );
        // Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md).
        // A relay event (strict event sync) gates each command buffer at its
        // start; the kernel's own would not be gated.
        if super::indirect_commands::active()
            && !self.state.indirect_varied
            && self.queue_shared.relay.get().is_none()
            && self.state.raw_primitive_type == MTLPrimitiveType::Triangle
        {
            if let Some((pipeline, direct)) = &self.state.indirect_pipeline {
                let draws = super::indirect_commands::Draws {
                    args: &buffer.raw,
                    offset,
                    count: draw_count,
                    // SAFETY: the index buffer set on this pass is alive for it.
                    indices: unsafe { index.buffer_ptr.as_ref() },
                    index_offset: index.offset,
                    wide_indices: index.raw_type == objc2_metal::MTLIndexType::UInt32,
                };
                if self.state.indirect.draw(
                    &self.shared.indirect,
                    &self.shared.device,
                    &self.queue_shared.raw,
                    &self.queue_shared.command_buffer_created_not_submitted,
                    encoder,
                    pipeline,
                    direct,
                    draws,
                ) {
                    return;
                }
            }
        }
        for _ in 0..draw_count {
            unsafe {
                encoder.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                    self.state.raw_primitive_type,
                    index.raw_type,
                    index.buffer_ptr.as_ref(),
                    index.offset as usize,
                    &buffer.raw,
                    offset as usize,
                )
            };
            offset += size_of::<wgt::DrawIndexedIndirectArgs>() as wgt::BufferAddress;
        }
    }

    unsafe fn draw_mesh_tasks_indirect(
        &mut self,
        buffer: &<Self::A as crate::Api>::Buffer,
        mut offset: wgt::BufferAddress,
        draw_count: u32,
    ) {
        self.flush_render_sizes();
        self.state.settled.drew(draw_count, false); // Earth Online change.
        let encoder = self.state.render.as_ref().unwrap();
        for _ in 0..draw_count {
            unsafe {
                encoder.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                    &buffer.raw,
                    offset as usize,
                    self.state.stage_infos.ts.raw_wg_size,
                    self.state.stage_infos.ms.raw_wg_size,
                )
            };
            offset += size_of::<wgt::DispatchIndirectArgs>() as wgt::BufferAddress;
        }
    }

    unsafe fn draw_indirect_count(
        &mut self,
        _buffer: &super::Buffer,
        _offset: wgt::BufferAddress,
        _count_buffer: &super::Buffer,
        _count_offset: wgt::BufferAddress,
        _max_count: u32,
    ) {
        //TODO
    }
    unsafe fn draw_indexed_indirect_count(
        &mut self,
        _buffer: &super::Buffer,
        _offset: wgt::BufferAddress,
        _count_buffer: &super::Buffer,
        _count_offset: wgt::BufferAddress,
        _max_count: u32,
    ) {
        //TODO
    }

    unsafe fn draw_mesh_tasks_indirect_count(
        &mut self,
        _buffer: &<Self::A as crate::Api>::Buffer,
        _offset: wgt::BufferAddress,
        _count_buffer: &<Self::A as crate::Api>::Buffer,
        _count_offset: wgt::BufferAddress,
        _max_count: u32,
    ) {
        unreachable!()
    }

    // compute

    unsafe fn begin_compute_pass(&mut self, desc: &crate::ComputePassDescriptor<super::QuerySet>) {
        self.begin_pass();
        self.note_pass(desc.label);

        debug_assert!(self.state.blit.is_none());
        debug_assert!(self.state.compute.is_none());
        debug_assert!(self.state.render.is_none());
        if super::indirect_check::enabled() {
            self.state.check.begin(desc.label);
        }

        self.ensure_command_buffer(Work::Compute); // Earth Online change.
        self.chain.had_pass = true;
        // Earth Online change (`sample_gate.rs`).
        if let Some(writes) = &desc.timestamp_writes {
            self.note_sample(writes.query_set, writes.beginning_of_pass_write_index);
            self.note_sample(writes.query_set, writes.end_of_pass_write_index);
        }
        let raw = self.raw_cmd_buf.as_ref().unwrap();

        autoreleasepool(|_| {
            // TimeStamp Queries and ComputePassDescriptor were both introduced in Metal 2.3 (macOS 11, iOS 14)
            // and we currently only need ComputePassDescriptor for timestamp queries
            let encoder = if self.shared.private_caps.timestamp_query_support.is_empty() {
                raw.computeCommandEncoder().unwrap()
            } else {
                let descriptor = MTLComputePassDescriptor::new();

                let mut sba_index = 0;
                let mut next_sba_descriptor = || {
                    let sba_descriptor = unsafe {
                        descriptor
                            .sampleBufferAttachments()
                            .objectAtIndexedSubscript(sba_index)
                    };
                    sba_index += 1;
                    sba_descriptor
                };

                for (set, index) in self.state.pending_timer_queries.drain(..) {
                    let sba_descriptor = next_sba_descriptor();
                    sba_descriptor
                        .setSampleBuffer(Some(set.counter_sample_buffer.as_ref().unwrap()));
                    unsafe { sba_descriptor.setStartOfEncoderSampleIndex(index as _) };
                    unsafe { sba_descriptor.setEndOfEncoderSampleIndex(MTLCounterDontSample) };
                }

                if let Some(timestamp_writes) = desc.timestamp_writes.as_ref() {
                    let sba_descriptor = next_sba_descriptor();
                    sba_descriptor.setSampleBuffer(Some(
                        timestamp_writes
                            .query_set
                            .counter_sample_buffer
                            .as_ref()
                            .unwrap(),
                    ));

                    unsafe {
                        sba_descriptor.setStartOfEncoderSampleIndex(
                            timestamp_writes
                                .beginning_of_pass_write_index
                                .map_or(MTLCounterDontSample, |i| i as _),
                        )
                    };
                    unsafe {
                        sba_descriptor.setEndOfEncoderSampleIndex(
                            timestamp_writes
                                .end_of_pass_write_index
                                .map_or(MTLCounterDontSample, |i| i as _),
                        )
                    };
                }

                raw.computeCommandEncoderWithDescriptor(&descriptor)
                    .unwrap()
            };

            if let Some(label) = desc.label {
                encoder.setLabel(Some(&NSString::from_str(label)));
            }

            self.state.compute = Some(encoder.to_owned());
        });
        self.state.hazards.open("compute", desc.label); // Earth Online change.
    }
    unsafe fn end_compute_pass(&mut self) {
        self.state.compute.take().unwrap().endEncoding();
        self.state.hazards.close(); // Earth Online change.
        self.check_indirect();
    }

    unsafe fn set_compute_pipeline(&mut self, pipeline: &super::ComputePipeline) {
        self.state.settled.compute(pipeline); // Earth Online change.
        self.take_compute_pipeline(pipeline);
    }

    unsafe fn dispatch_workgroups(&mut self, count: [u32; 3]) {
        self.flush_compute_sizes();
        if count[0] > 0 && count[1] > 0 && count[2] > 0 {
            // Earth Online change (`settled/order.rs`): what the pipeline is worth.
            let group = self.state.stage_infos.cs.raw_wg_size;
            let threads = count.iter().map(|&n| u64::from(n)).product::<u64>()
                * (group.width * group.height * group.depth) as u64;
            self.state.settled.dispatched(Some(threads));
            let encoder = self.state.compute.as_ref().unwrap();
            let raw_count = MTLSize {
                width: count[0] as usize,
                height: count[1] as usize,
                depth: count[2] as usize,
            };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                raw_count,
                self.state.stage_infos.cs.raw_wg_size,
            );
        }
    }

    unsafe fn dispatch_workgroups_indirect(
        &mut self,
        buffer: &super::Buffer,
        offset: wgt::BufferAddress,
    ) {
        if super::indirect_check::enabled() {
            self.state.check.record(
                &buffer.raw,
                offset,
                1,
                super::indirect_check::Limits::Dispatch,
            );
        }
        self.flush_compute_sizes();
        self.state.settled.dispatched(None); // Earth Online change.
        self.state.hazards.bytes(
            hazard_log::COMPUTE,
            &buffer.raw,
            Access::Read,
            "indirect",
            offset,
            offset + 12,
        ); // Earth Online change.
        // Earth Online change (`frame_order.rs`).
        if super::frame_order::on() {
            self.held.bound.push(&*buffer.raw as *const _ as *const u8 as usize);
        }
        let encoder = self.state.compute.as_ref().unwrap();
        unsafe {
            encoder
                .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &buffer.raw,
                    offset as usize,
                    self.state.stage_infos.cs.raw_wg_size,
                )
        };
    }

    unsafe fn build_acceleration_structures<'a, T>(
        &mut self,
        _descriptor_count: u32,
        descriptors: T,
    ) where
        super::Api: 'a,
        T: IntoIterator<
            Item = crate::BuildAccelerationStructureDescriptor<
                'a,
                super::Buffer,
                super::AccelerationStructure,
            >,
        >,
    {
        // Earth Online change: small builds take scratch buffers in turn, so that Metal may run
        // them side by side, and a build of instances waits for them (`parallel_builds.rs`).
        let descriptors: SmallVec<[_; 32]> = descriptors.into_iter().collect();
        let instances = descriptors
            .iter()
            .any(|d| matches!(d.entries, crate::AccelerationStructureEntries::Instances(_)));
        if instances && self.state.builds_apart {
            self.leave_acceleration_structure_builder();
        }
        let shared = Arc::clone(&self.shared);
        let ways = parallel_builds::ways().filter(|_| {
            !instances && descriptors.len() > 1 && shared.structure_order.keeps(&shared.device)
        });
        let ends: SmallVec<[u64; 32]> = descriptors
            .iter()
            .skip(1)
            .map(|d| d.scratch_buffer_offset)
            .chain(descriptors.last().map(|d| d.scratch_buffer.size))
            .collect();
        let command_encoder = self.enter_acceleration_structure_builder();
        for (descriptor, end) in descriptors.into_iter().zip(ends) {
            let own = ways.and_then(|ways| {
                let size = end.checked_sub(descriptor.scratch_buffer_offset)?;
                shared.scratch_ring.take(&shared.device, size, ways)
            });
            self.state.builds_apart |= own.is_some();
            let (scratch, scratch_offset) = match &own {
                Some(own) => (own, 0),
                None => (
                    &descriptor.scratch_buffer.raw,
                    descriptor.scratch_buffer_offset as usize,
                ),
            };
            // Earth Online change (`frame_order.rs`).
            self.note_copied(&**scratch);
            self.note_copied(&*descriptor.destination_acceleration_structure.raw);
            match &descriptor.entries {
                crate::AccelerationStructureEntries::Instances(instances) => {
                    if let Some(buffer) = instances.buffer {
                        self.note_copied(&*buffer.raw);
                    }
                }
                crate::AccelerationStructureEntries::Triangles(all) => {
                    for t in all {
                        if let Some(buffer) = t.vertex_buffer {
                            self.note_copied(&*buffer.raw);
                        }
                        if let Some(indices) = t.indices.as_ref().and_then(|i| i.buffer) {
                            self.note_copied(&*indices.raw);
                        }
                        if let Some(transform) = &t.transform {
                            self.note_copied(&*transform.buffer.raw);
                        }
                    }
                }
                crate::AccelerationStructureEntries::AABBs(all) => {
                    for boxes in all {
                        if let Some(buffer) = boxes.buffer {
                            self.note_copied(&*buffer.raw);
                        }
                    }
                }
            }
            self.state.hazards.build(&descriptor, scratch); // Earth Online change.
            let acceleration_structure_descriptor =
                conv::map_acceleration_structure_descriptor(descriptor.entries, descriptor.flags);
            // Earth Online change: a build the caller marked is a refit in place.
            let refit = descriptor
                .destination_acceleration_structure
                .refit_next
                .take()
                && descriptor
                    .flags
                    .contains(wgt::AccelerationStructureFlags::ALLOW_UPDATE);
            match descriptor.mode {
                crate::AccelerationStructureBuildMode::Build if refit => unsafe {
                    super::REFITS.fetch_add(1, atomic::Ordering::Relaxed);
                    command_encoder.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                        &descriptor.destination_acceleration_structure.raw,
                        &acceleration_structure_descriptor,
                        None,
                        Some(scratch),
                        scratch_offset,
                    );
                },
                crate::AccelerationStructureBuildMode::Build => {
                    command_encoder
                        .buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                            &descriptor.destination_acceleration_structure.raw,
                            &acceleration_structure_descriptor,
                            scratch,
                            scratch_offset,
                        );
                }
                crate::AccelerationStructureBuildMode::Update => unsafe {
                    command_encoder.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                        &descriptor.source_acceleration_structure.unwrap().raw,
                        &acceleration_structure_descriptor,
                        Some(&descriptor.destination_acceleration_structure.raw),
                        Some(scratch),
                        scratch_offset,
                    );
                },
            }
        }
    }

    unsafe fn place_acceleration_structure_barrier(
        &mut self,
        _barriers: crate::AccelerationStructureBarrier,
    ) {
    }

    unsafe fn read_acceleration_structure_compact_size(
        &mut self,
        acceleration_structure: &super::AccelerationStructure,
        buffer: &super::Buffer,
    ) {
        let command_encoder = self.enter_acceleration_structure_builder();
        self.state
            .hazards
            .bytes(hazard_log::COPY, &buffer.raw, Access::Write, "size", 0, 8); // Earth Online change.
        command_encoder.writeCompactedAccelerationStructureSize_toBuffer_offset(
            &acceleration_structure.raw,
            &buffer.raw,
            0,
        );
    }

    unsafe fn set_acceleration_structure_dependencies(
        command_buffers: &[&super::CommandBuffer],
        dependencies: &[&super::AccelerationStructure],
    ) {
        // Earth Online change: a buffer that was never made reads nothing.
        let Some(first) = command_buffers.iter().find_map(|b| b.raw.as_ref()) else {
            return;
        };
        let make = |members: &mut dyn Iterator<Item = &&super::AccelerationStructure>| {
            super::RESIDENCY_SETS_MADE.fetch_add(1, atomic::Ordering::Relaxed);
            let desc = MTLResidencySetDescriptor::new();
            desc.setLabel(first.label().as_deref());
            let set = first
                .device()
                .newResidencySetWithDescriptor_error(&desc)
                .unwrap();
            let mut structures = Vec::new();
            for dependency in members {
                set.addAllocation(ProtocolObject::from_ref(&*dependency.raw));
                structures.push(dependency.raw.clone());
            }
            set.commit();
            super::RESIDENCY_USE[1].fetch_add(structures.len() as u64, atomic::Ordering::Relaxed);
            super::KeptSet {
                set,
                _structures: structures,
            }
        };
        let buffers = || command_buffers.iter().filter_map(|b| b.raw.as_ref());
        // Earth Online change (`set_keep_residency_set`, `residency_kept.rs`): a set of the
        // structures that stay and a small one of the rest, each made again only when its
        // members change. A committed set is never changed.
        let Some(holder) = command_buffers.iter().find(|b| b.raw.is_some()) else {
            return;
        };
        let mut kept = holder.queue_shared.residency.lock();
        if !super::keep_residency_set() {
            *kept = Default::default();
            drop(kept);
            let all = make(&mut dependencies.iter());
            for raw in buffers() {
                raw.useResidencySet(&all.set);
            }
            return;
        }
        let key = |d: &&super::AccelerationStructure| {
            Retained::as_ptr(&d.raw).cast::<u8>() as usize
        };
        let parts = kept.steady.split(dependencies.iter().map(key));
        if parts.base_changed {
            let base = kept.steady.base();
            // (one of each: a list may name a structure twice)
            let mut taken = alloc::collections::BTreeSet::new();
            let made = make(&mut dependencies.iter().filter(|d| {
                base.binary_search(&key(d)).is_ok() && taken.insert(key(d))
            }));
            kept.base = (!made._structures.is_empty()).then(|| Arc::new(made));
        }
        super::RESIDENCY_USE[0].fetch_add(1, atomic::Ordering::Relaxed);
        super::RESIDENCY_USE[2]
            .store(kept.steady.base().len() as u64, atomic::Ordering::Relaxed);
        super::RESIDENCY_USE[3].store(parts.rest.len() as u64, atomic::Ordering::Relaxed);
        let base = kept.base.clone();
        let rest = (!parts.rest.is_empty()).then(|| {
            kept.rest.get(parts.rest.iter().copied(), || {
                let mut taken = alloc::collections::BTreeSet::new();
                make(&mut dependencies.iter().filter(|d| {
                    parts.rest.binary_search(&key(d)).is_ok() && taken.insert(key(d))
                }))
            })
        });
        drop(kept);
        for set in base.iter().chain(rest.iter()) {
            for raw in buffers() {
                raw.useResidencySet(&set.set);
            }
        }
        // Held until wgpu-core lets this buffer go, which is after the GPU is done with the
        // submission, however soon the lists change.
        let _ = holder.kept.set([base, rest]);
    }

    unsafe fn begin_ray_tracing_pass(&mut self, _desc: &crate::RayTracingPassDescriptor) {
        unreachable!("Ray tracing pipelines not supported")
    }

    unsafe fn end_ray_tracing_pass(&mut self) {
        unreachable!("Ray tracing pipelines not supported")
    }

    unsafe fn set_ray_tracing_pipeline(
        &mut self,
        _pipeline: &<Self::A as crate::Api>::RayTracingPipeline,
    ) {
        unreachable!("Ray tracing pipelines not supported")
    }

    unsafe fn trace_rays(
        &mut self,
        _count: [u32; 3],
        _ray_generation_group_data: crate::PipelineGroupData<super::Buffer>,
        _miss_group_data: crate::PipelineGroupData<super::Buffer>,
        _intersection_group_data: crate::PipelineGroupData<super::Buffer>,
    ) {
        unreachable!("Ray tracing pipelines not supported")
    }
}

impl Drop for super::CommandEncoder {
    fn drop(&mut self) {
        // Metal raises an assert when a MTLCommandEncoder is deallocated without a call
        // to endEncoding. This isn't documented in the general case at
        // https://developer.apple.com/documentation/metal/mtlcommandencoder, but for the
        // more-specific MTLComputeCommandEncoder it is stated as a requirement at
        // https://developer.apple.com/documentation/metal/mtlcomputecommandencoder. It
        // appears to be a requirement for all MTLCommandEncoder objects. Failing to call
        // endEncoding causes a crash with the message 'Command encoder released without
        // endEncoding'. To prevent this, we explicitiy call discard_encoding, which
        // calls endEncoding on any still-held MTLCommandEncoders.
        unsafe {
            self.discard_encoding();
        }
        self.counters.command_encoders.sub(1);
    }
}

impl Drop for super::CommandBuffer {
    fn drop(&mut self) {
        // `command_buffer_created_not_submitted` is usually decremented when the command
        // buffer is submitted. But if we're dropping a command buffer that was never
        // submitted, we need to decrement the count here.
        // Earth Online change: `indirect_commands`' own buffer is counted apart.
        if let Some(prelude) = &self.prelude {
            if prelude.status() == MTLCommandBufferStatus::NotEnqueued {
                self.queue_shared
                    .command_buffer_created_not_submitted
                    .fetch_sub(1, atomic::Ordering::AcqRel);
            }
        }
        // Earth Online change: one never made was counted out in `end_encoding`.
        let Some(raw) = self.raw.as_ref() else { return };
        let status = raw.status();
        if status == MTLCommandBufferStatus::NotEnqueued
            || status == MTLCommandBufferStatus::Enqueued
        {
            let previous = self
                .queue_shared
                .command_buffer_created_not_submitted
                .fetch_sub(1, atomic::Ordering::AcqRel);
            debug_assert!(previous > 0);
        }
    }
}
