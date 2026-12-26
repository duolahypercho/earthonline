//! (`--local-light-updates`) Revoked probes are traced before the turn order.
//!
//! The motion guard revokes on the card, so the processor does not know which probes are empty.
//! Keeping their old value instead would show light through a wall that has just appeared, so
//! they stay empty, and a small kernel (`radiance_holes.wgsl`) puts them into the same frame's
//! update list. The processor leaves room for them for some frames after a static change: it
//! picks its turn order for the rest, and fills the room with the next in turn without counting
//! them as traced. The list and the dispatch sizes stay the processor's.
//!
//! The kernel also counts the empty probes, read back a few frames later for the status row.
//! Its own bind group holds four buffers; nothing of the light kernels' stage budget.
use super::{CASCADE_DIMS, CASCADE_OFFSETS, CASCADES, MAX_ACTIVE_PROBES};

/// Room left for revoked probes a frame, and while the last count showed more than that.
const ROOM: usize = 256;
const ROOM_FULL: usize = 512;
/// Frames the room is left open after a static change, at most (all probes at `ROOM`).
const OPEN_FRAMES: u32 = 64;

/// The processor's side: how long room is left, and what the counts that came back said.
#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Window {
    open: u32,
    frame: u32,
    /// The first frame of the newest static change, until its count arrived.
    change: Option<u32>,
    newest: u32,
    pub revoked: u64,
    pub traced_first: u64,
    pub still_empty: u32,
    pub most_still_empty: u32,
    pub frames_with_holes: u64,
}

impl Window {
    /// The frame about to be scheduled is the first to see a changed static set.
    pub fn changed(&mut self) {
        self.open = OPEN_FRAMES;
        self.change = Some(self.frame.wrapping_add(1));
    }

    /// Everything is dropped and refilled in turn: no room to leave.
    pub fn close(&mut self) {
        (self.open, self.change) = (0, None);
    }

    /// The next frame's number and the room to leave in an update list of `budget`.
    pub fn next(&mut self, budget: usize) -> (u32, usize) {
        self.frame = self.frame.wrapping_add(1);
        let room = if self.open == 0 {
            0
        } else if self.still_empty > 0 {
            ROOM_FULL
        } else {
            ROOM
        };
        self.open = self.open.saturating_sub(1);
        (self.frame, room.min(budget / 2))
    }

    /// The count of `frame`'s kernel came back: `found` empty probes, room for `room` of them.
    pub fn counted(&mut self, frame: u32, found: u32, room: u32) {
        if frame <= self.newest {
            return;
        }
        self.newest = frame;
        let taken = found.min(room);
        self.traced_first += u64::from(taken);
        self.still_empty = found - taken;
        self.most_still_empty = self.most_still_empty.max(self.still_empty);
        self.frames_with_holes += u64::from(self.still_empty > 0);
        if self.change.is_some_and(|c| frame >= c) {
            self.change = None;
            self.revoked += u64::from(found);
        } else if self.change.is_none() && self.still_empty == 0 {
            // every hole has had its turn
            self.open = 0;
        }
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "revoked": self.revoked,
            "traced_first": self.traced_first,
            "still_empty": self.still_empty,
            "most_still_empty": self.most_still_empty,
            "frames_with_still_empty": self.frames_with_holes,
            "scope": "Counted on the card, sampled frames only. revoked: empty probes found on the first counted frame of a static change (moving bodies' revocations with them)."
        })
    }
}

pub(super) fn source() -> String {
    crate::look::sf_select(crate::wgsl!("radiance_holes.wgsl"))
}

/// The kernel and its four buffers.
pub(super) struct Gpu {
    pipes: [wgpu::ComputePipeline; CASCADES],
    group: wgpu::BindGroup,
    found: wgpu::Buffer,
    counts: crate::city_counts::Ring,
}

impl Gpu {
    pub fn new(device: &wgpu::Device, state: &wgpu::Buffer, list: &wgpu::Buffer) -> Self {
        use wgpu::util::DeviceExt;
        let grids: [[u32; 4]; CASCADES] = std::array::from_fn(|c| [CASCADE_DIMS[c][0], CASCADE_DIMS[c][1], CASCADE_DIMS[c][2], CASCADE_OFFSETS[c]]);
        let grids = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rc-holes-grids"), contents: bytemuck::cast_slice(&grids), usage: wgpu::BufferUsages::UNIFORM });
        let found = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rc-holes-found"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("radiance_holes.wgsl"), source: wgpu::ShaderSource::Wgsl(source().into()) });
        let entries: [wgpu::BindGroupLayoutEntry; 4] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match i {
                    0 => wgpu::BufferBindingType::Uniform,
                    1 => wgpu::BufferBindingType::Storage { read_only: true },
                    _ => wgpu::BufferBindingType::Storage { read_only: false },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("rc-holes"), entries: &entries });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rc-holes"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipes = ["holes_near", "holes_middle", "holes_far"].map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&pipeline_layout), module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None,
            })
        });
        let bound = [&grids, state, list, &found];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-holes"),
            layout: &layout,
            entries: &std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry { binding: i as u32, resource: bound[i].as_entire_binding() }),
        });
        Self { pipes, group, found, counts: crate::city_counts::Ring::new(device, 4) }
    }

    /// Before the frame's encode: the count at zero, and the room in the list of `active` entries.
    pub fn begin(&self, queue: &wgpu::Queue, window: &mut Window, frame: u32, room: usize, active: usize) {
        if let Some((_, words)) = self.counts.latest() {
            window.counted(words[3], words[0], words[1]);
        }
        let room = room.min(active).min(MAX_ACTIVE_PROBES);
        queue.write_buffer(&self.found, 0, bytemuck::cast_slice(&[0u32, room as u32, (active - room) as u32, frame]));
    }

    /// After the guard, before the trace. It takes bind group 0: the caller sets its own again.
    pub fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.group, &[]);
        for (pipe, dims) in self.pipes.iter().zip(CASCADE_DIMS) {
            pass.set_pipeline(pipe);
            pass.dispatch_workgroups((dims[0] * dims[1] * dims[2]).div_ceil(64), 1, 1);
        }
    }

    pub fn read_back(&self, enc: &mut wgpu::CommandEncoder) {
        self.counts.record(enc, &[(&self.found, 0, 16)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn lumen_radiance_cache_holes_kernel_is_valid_with_both_probe_layouts() {
        for dynamic_lighting in [false, true] {
            let features = crate::look::ShaderFeatures { dynamic_lighting, radiance_cache: true, rt_gi: true, ..crate::look::ShaderFeatures::NONE };
            crate::look::with_shader_features(features, || {
                let src = source();
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let (_, probe) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Probe")).unwrap();
                // (`radiance_cache.rs` sizes the state buffer by the same rule)
                assert_eq!(probe.inner.size(module.to_ctx()), if dynamic_lighting { 32 } else { 16 });
            });
        }
    }

    #[test]
    fn lumen_radiance_cache_holes_window_opens_on_a_change_and_closes_when_counted_empty() {
        let mut w = Window::default();
        assert_eq!(w.next(1024), (1, 0));
        w.changed();
        assert_eq!(w.next(1024), (2, ROOM));
        // 900 revoked: all counted once, 256 taken, the rest still empty
        w.counted(2, 900, 256);
        assert_eq!((w.revoked, w.traced_first, w.still_empty), (900, 256, 644));
        assert_eq!(w.next(1024).1, ROOM_FULL);
        w.counted(3, 644, 512);
        w.counted(3, 644, 512);
        assert_eq!((w.revoked, w.traced_first, w.still_empty), (900, 768, 132), "a frame counts once");
        w.counted(4, 132, 512);
        assert_eq!((w.still_empty, w.next(1024).1), (0, 0), "closed");
        // never more than half the list, and never open for good
        w.changed();
        assert_eq!(w.next(100).1, 50);
        (0..OPEN_FRAMES).for_each(|_| drop(w.next(1024)));
        assert_eq!(w.next(1024).1, 0);
    }
}
