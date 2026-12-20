//! Optional posed brick cut for an already resident prop. Both camera lists
//! (including late Hi-Z), the first sun cascade and velocity consume one
//! immutable visibility result. No new world ownership or lighting path.
mod packet;
mod readback;
pub(crate) mod trace_source;
mod view;

use crate::{
    camera::Camera,
    cluster_geometry::{PAGE_INDICES, brick::Entry},
    look::LookGpu,
    props::{LAMP_CAPACITY, PropsInit},
    props_lib::{PropLibrary, PropVertex},
    rigid_vegetation::{
        assembly::voxel::material,
        draw::{BrickView, Poses},
    },
};
use packet::Packet;
use std::sync::Mutex;
use view::Params;
use wgpu::{Buffer, BufferUsages as U, Device, Queue, util::DeviceExt};

// One owner, single-sample coverage. Insufficient space disables the cut,
// never a partial output or an overwrite into the other view.
const PIXELS: u32 = 131_072;
const POINT_WORDS: u32 = 32;
const GEOMETRY_WORDS: u32 = 1_048_576;
// One four-word cut receipt, then two non-indexed indirect commands.
pub(crate) const COMMAND_BYTES: u64 = 3 * 16;
const POINT_TAG: u32 = 0x5e00_0000;

fn source(visible_normals: bool) -> String {
    let (projection, _) = crate::wgsl!("../cluster_geometry/nanite_pages/lod.wgsl")
        .split_once("fn evaluate_lod(")
        .expect("shared projected edge function");
    [
        projection,
        &format!("const FIG_VISIBLE_NORMALS: bool = {visible_normals};"),
        crate::wgsl!("../cluster_geometry/nanite_pages/visibility.wgsl"),
        crate::wgsl!("../cluster_geometry/nanite_pages/brick_raster.wgsl"),
        crate::wgsl!("../cluster_geometry/brick/ray.wgsl"),
        material::hit_wgsl(),
        crate::wgsl!("brick/raster.wgsl"),
    ]
    .join("\n")
}

/// The assembly uses a size trailer so its start stays independent of the
/// lamp array. Keep that start and every original word offset unchanged.
pub(crate) struct Output {
    pub(crate) buffer: Buffer,
    points: [u32; 2],
    pose: u32,
}

impl Output {
    pub(crate) fn allocate(pi: &PropsInit, lib: &PropLibrary) -> Option<Self> {
        if pi.sample_count != 1 || !lib.fig_bricks_active() {
            return None;
        }
        let words = &lib.fig.as_ref()?.words;
        let size = u32::try_from(words.len()).ok()?;
        if size < 17 || words.last() != Some(&size) {
            return None;
        }
        let pose = LAMP_CAPACITY.checked_add(words[6])?;
        let header = LAMP_CAPACITY.checked_add(size - 1)?;
        let start = header.checked_add(4)?;
        let second = start.checked_add(PIXELS * POINT_WORDS)?;
        let trailer = second.checked_add(PIXELS * POINT_WORDS)?;
        let n = trailer.checked_add(2)?;
        let limits = pi.device.limits();
        let bytes = u64::from(n) * 4;
        if bytes
            > limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size as u64)
            || limits.max_storage_buffers_per_shader_stage < 5
            || limits.max_compute_invocations_per_workgroup < 64
        {
            return None;
        }
        let buffer = pi.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prop lamps, rig and winning brick samples"),
            size: bytes,
            usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
            mapped_at_creation: false,
        });
        let put = |at: u32, data: &[u32]| {
            pi.queue
                .write_buffer(&buffer, u64::from(at) * 4, bytemuck::cast_slice(data))
        };
        put(LAMP_CAPACITY, &words[..words.len() - 1]);
        put(header, &[start, second, 0, 0]);
        put(trailer, &[header, n - LAMP_CAPACITY]);
        Some(Self {
            buffer,
            points: [start, second],
            pose,
        })
    }
}

struct Scene {
    packet: Packet,
    source: [u32; 4],
    range: [u32; 4],
    run_word: u32,
    pool_word: u32,
}

impl Scene {
    fn new(
        queue: &Queue,
        geo: &Buffer,
        first_id: u32,
        material_count: u32,
        v: &BrickView<'_>,
    ) -> Option<Self> {
        let packet = Packet::new(first_id, material_count, v)?;
        let range = [
            u32::try_from(packet.schedule.len()).ok()?,
            u32::try_from(packet.runs.len()).ok()?,
            u32::try_from(packet.attributes.len()).ok()?,
            u32::try_from(v.palette.current().len()).ok()?,
        ];
        // The private tie reduction packs six extra bits below the logical
        // visibility value. Restrict this batch to 18-bit one-based slots.
        if range.contains(&0) || range[0] > 65_535 || range[1] >= (1 << 18) {
            return None;
        }
        let mut data = Vec::<u32>::new();
        let mut append = |slice: &[u32]| -> Option<u32> {
            let start = u32::try_from(data.len()).ok()?;
            if slice.len().checked_add(data.len())? > GEOMETRY_WORDS as usize {
                return None;
            }
            data.extend_from_slice(slice);
            Some(start)
        };
        let source = [
            append(bytemuck::cast_slice(&packet.schedule))?,
            append(&packet.attributes)?,
            append(bytemuck::cast_slice(&v.baked.samples))?,
            append(bytemuck::cast_slice(&v.baked.mapped))?,
        ];
        // Per-frame run records reference slots. Each physical slot also
        // owns a tag written only when its payload is uploaded. An old run
        // must fail even after its page returns to the same physical slot.
        let slots = u32::try_from(packet.page_count()).ok()?;
        data.extend([slots, PAGE_INDICES as u32]);
        let run_word = u32::try_from(data.len()).ok()?;
        let pool_word = (run_word + 16 * range[1] + 4 * slots).next_multiple_of(4);
        if pool_word as usize + packet.page_count() * PAGE_INDICES > GEOMETRY_WORDS as usize {
            return None;
        }
        queue.write_buffer(geo, 0, bytemuck::cast_slice(&data));
        Some(Self {
            packet,
            source,
            range,
            run_word,
            pool_word,
        })
    }

    fn publish(
        &mut self,
        queue: &Queue,
        geo: &Buffer,
        view: &BrickView<'_>,
        serial: u64,
    ) -> Option<Vec<Entry>> {
        let pool = self.pool_word as usize;
        let slot_tags = self.run_word + 16 * self.range[1];
        let slots = self.packet.page_count();
        let entries = self.packet.submit(view, serial, |slot, page| {
            if slot as usize >= slots || page.words.len() != PAGE_INDICES {
                return 0;
            }
            let word = pool + slot as usize * PAGE_INDICES;
            let tag = [
                page.page,
                page.words.len() as u32,
                page.generation as u32,
                (page.generation >> 32) as u32,
            ];
            queue.write_buffer(geo, word as u64 * 4, bytemuck::cast_slice(page.words));
            queue.write_buffer(
                geo,
                u64::from(slot_tags + 4 * slot) * 4,
                bytemuck::cast_slice(&tag),
            );
            page.words.len()
        })?;
        let mut records = Vec::with_capacity(entries.len() * 16);
        if entries.len() != self.packet.runs.len() {
            return None;
        }
        for (i, e) in entries.iter().enumerate() {
            let mapping = self.packet.runs[i];
            let p = self.packet.producers.get(mapping[0] as usize)?;
            if e.cluster_id as usize != i
                || e.material_id != p.resolved_material
                || e.scene_id != p.scene_id
                || e.frame_serial != serial
                || e.deformation_key != view.deformation_key
                || e.slot as usize >= self.packet.page_count()
            {
                return None;
            }
            let start = e.slot * PAGE_INDICES as u32 + e.first_word;
            records.extend([e.scene_id, e.material_id, start, u32::from(e.brick_count)]);
            records.extend(mapping);
            records.extend(stamp(serial, view.deformation_key));
            records.extend([
                e.cluster_id,
                e.page,
                e.generation as u32,
                (e.generation >> 32) as u32,
            ]);
        }
        queue.write_buffer(
            geo,
            u64::from(self.run_word) * 4,
            bytemuck::cast_slice(&records),
        );
        Some(entries)
    }
}

fn stamp(frame: u64, pose: u64) -> [u32; 4] {
    [
        frame as u32,
        (frame >> 32) as u32,
        pose as u32,
        (pose >> 32) as u32,
    ]
}

#[derive(Default)]
struct Frame {
    serial: u64,
    scene: Option<Scene>,
    entries: Vec<Entry>,
    dispatch: Option<[Params; 2]>,
}

pub(crate) struct Raster {
    state: Mutex<Frame>,
    visible_normals: bool,
    first_id: u32,
    material_count: u32,
    geo: Buffer,
    bins: Buffer,
    uniforms: [Buffer; 2],
    groups: [wgpu::BindGroup; 2],
    pipelines: [wgpu::ComputePipeline; 4],
    corners: Buffer,
    output: Output,
}

impl Raster {
    pub(crate) fn new(
        pi: &PropsInit,
        lib: &PropLibrary,
        output: Output,
        instances: &Buffer,
        stats: &Buffer,
    ) -> Self {
        let device = &pi.device;
        let geo = empty(
            device,
            "Nanite brick page table and resident payload",
            u64::from(GEOMETRY_WORDS) * 4,
            U::STORAGE | U::COPY_DST,
        );
        let bins = empty(
            device,
            "Nanite brick depth and winner",
            u64::from(PIXELS) * 8,
            U::STORAGE | U::COPY_DST,
        );
        let uniforms = std::array::from_fn(|_| {
            empty(
                device,
                "Nanite brick view",
                size_of::<Params>() as u64,
                U::UNIFORM | U::COPY_DST,
            )
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Nanite brick buffers"),
            entries: &std::array::from_fn::<_, 6, _>(|i| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: i == 1 || i == 5,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let groups = std::array::from_fn(|i| {
            let buffers = [&uniforms[i], &geo, &output.buffer, &bins, stats, instances];
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Nanite brick view"),
                layout: &layout,
                entries: &std::array::from_fn::<_, 6, _>(|j| wgpu::BindGroupEntry {
                    binding: j as u32,
                    resource: buffers[j].as_entire_binding(),
                }),
            })
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Nanite brick visibility"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let visible_normals = lib.fig.as_ref().is_some_and(|f| f.visible_normals);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Nanite brick selection, traversal and resolve"),
            source: wgpu::ShaderSource::Wgsl(source(visible_normals).into()),
        });
        let pipelines = ["locate", "nearest", "choose", "resolve_brick"].map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let corners = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nanite single pixel triangle"),
            contents: bytemuck::cast_slice(&[0, 1, 2].map(|n| PropVertex {
                pad: POINT_TAG | n,
                ..Default::default()
            })),
            usage: U::VERTEX,
        });
        Self {
            state: Mutex::default(),
            visible_normals,
            first_id: pi.first_prop_id,
            material_count: lib.materials.len() as u32,
            geo,
            bins,
            uniforms,
            groups,
            pipelines,
            corners,
            output,
        }
    }

    pub(crate) fn update(
        &self,
        queue: &Queue,
        poses: &Poses,
        camera: &Camera,
        look: &LookGpu,
        high_water: u32,
    ) {
        let mut state = self.state.lock().unwrap();
        state.dispatch = None;
        state.entries.clear();
        let Some(serial) = state.serial.checked_add(1) else {
            return;
        };
        state.serial = serial;
        if high_water == 0 {
            return;
        }
        // Match the camera's temporal seed even after a cold page, an
        // invisible frame, or a capture that aligned the renderer's clock.
        let phase = if self.visible_normals {
            look.sky.frame_index() % crate::CAPTURE_PHASE_PERIOD
        } else {
            0
        };
        poses.with_bricks(|v| {
            let mut views = view::build(&v, camera, look, high_water)?;
            if state.scene.is_none() {
                state.scene = Scene::new(queue, &self.geo, self.first_id, self.material_count, &v);
            }
            let scene = state.scene.as_mut()?;
            let entries = scene.publish(queue, &self.geo, &v, serial)?;
            for (i, b) in views.iter_mut().enumerate() {
                b.source = scene.source;
                b.range = scene.range;
                b.storage = [
                    self.output.pose,
                    self.output.points[i],
                    scene.run_word,
                    scene.pool_word,
                ];
                b.stamp = stamp(serial, v.deformation_key);
                b.phase = phase;
                queue.write_buffer(&self.uniforms[i], 0, bytemuck::bytes_of(b));
            }
            state.entries = entries;
            state.dispatch = Some(views);
            Some(())
        });
    }

    /// Return whether this pass wrote the beginning of the prop cull interval.
    pub(crate) fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        commands: &Buffer,
        timestamps: Option<&(wgpu::QuerySet, u32)>,
    ) -> bool {
        // Clear even for an absent/invalidated owner, partial upload or frame
        // cut. Otherwise last frame's valid indirect count would still draw.
        enc.clear_buffer(
            commands,
            commands.size() - COMMAND_BYTES,
            Some(COMMAND_BYTES),
        );
        let Some(views) = self.state.lock().unwrap().dispatch else {
            return false;
        };
        for (i, v) in views.iter().enumerate() {
            let [_, _, w, h] = v.rect;
            if i != 0 && (w == 0 || h == 0) {
                continue;
            }
            if w != 0 && h != 0 {
                enc.clear_buffer(&self.bins, 0, Some(u64::from(w) * u64::from(h) * 8));
            }
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(if i == 0 {
                    "Nanite camera bricks"
                } else {
                    "Nanite sun bricks"
                }),
                timestamp_writes: timestamps.filter(|_| i == 0).map(|(q, base)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: q,
                        beginning_of_pass_write_index: Some(*base),
                        end_of_pass_write_index: None,
                    }
                }),
            });
            pass.set_bind_group(0, &self.groups[i], &[]);
            if i == 0 {
                pass.set_pipeline(&self.pipelines[0]);
                pass.dispatch_workgroups(v.instance[0].div_ceil(64), 1, 1);
            }
            if w != 0 && h != 0 {
                for p in &self.pipelines[1..3] {
                    pass.set_pipeline(p);
                    pass.dispatch_workgroups(v.range[0], 1, 1);
                }
                pass.set_pipeline(&self.pipelines[3]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
        }
        timestamps.is_some()
    }

    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        commands: &Buffer,
        vertices: &Buffer,
        shadow: bool,
    ) {
        pass.set_vertex_buffer(0, self.corners.slice(..));
        pass.draw_indirect(commands, commands.size() - 32 + if shadow { 16 } else { 0 });
        pass.set_vertex_buffer(0, vertices.slice(..));
    }

    pub(crate) fn extras_bytes(&self) -> u64 {
        self.corners.size()
            + self.geo.size()
            + self.bins.size()
            + self.uniforms.iter().map(Buffer::size).sum::<u64>()
    }

    pub(crate) fn invalidate(&self) {
        let mut state = self.state.lock().unwrap();
        state.entries.clear();
        state.dispatch = None;
    }

    /// The trace scene can replace the donor only after the entire issued
    /// packet and its current pose have been published together.
    pub(crate) fn trace_frame(&self, poses: &Poses) -> Option<crate::rt_scene::posed::Frame> {
        let frame = self.state.lock().unwrap();
        let packet = &frame.scene.as_ref()?.packet;
        let views = frame.dispatch.as_ref()?;
        if packet.producers.len() != 6 || frame.entries.is_empty()
            || frame.entries.len() != packet.runs.len()
        {
            return None;
        }
        poses.with_bricks(|v| {
            if views.iter().any(|p| p.stamp != stamp(frame.serial, v.deformation_key))
                || packet.producers.iter().zip(v.materials).any(|(p, m)| {
                    p.resolved_material != m || p.revision != v.bricks.revision()
                })
            {
                return None;
            }
            let ids = std::array::from_fn(|i| packet.producers[i].scene_id);
            crate::rt_scene::posed::Frame::new(&v, frame.serial, ids)
        })?
    }

    pub(crate) fn shadow_rect(&self, compact: bool) -> Option<[u32; 4]> {
        let views = self.state.lock().unwrap().dispatch?;
        projected_c0_rect(&views, compact)
    }

    pub(crate) fn diagnostics(&self) -> serde_json::Value {
        let f = self.state.lock().unwrap();
        let views = f.dispatch;
        serde_json::json!({
            "frame":f.serial, "published_runs":f.entries.len(),
            "visible_normals":self.visible_normals,
            "normal_phase":views.filter(|_| self.visible_normals).map(|v|v[0].phase),
            "page_count":f.scene.as_ref().map(|s|s.packet.page_count()),
            "brick_count":f.scene.as_ref().map(|s|s.packet.schedule.len()),
            "pose":f.entries.first().map(|e|e.deformation_key),
            "objects":f.scene.as_ref().map(|s|s.packet.producers.iter().map(|p|[p.key.part,p.scene_id,p.resolved_material]).collect::<Vec<_>>()),
            "views":views.map(|pair|pair.map(|b|b.rect)),
        })
    }
}

fn empty(d: &Device, label: &str, size: u64, usage: U) -> Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

// This is a possible draw, never a readback of this frame's GPU cut.
fn projected_c0_rect(views: &[Params; 2], compact: bool) -> Option<[u32; 4]> {
    let [camera, sun] = views;
    if sun.rect[2..].contains(&0) {
        return None;
    }
    // Before compact receivers, any nonempty C0 crop disabled all pages.
    // A point command needs a fitting pair (locate) AND camera winners
    // (classify). A clipped or oversized camera can only use indexed casters.
    if compact && (camera.instance[3] == 0 || camera.rect[2..].contains(&0)) {
        return None;
    }
    Some(sun.rect)
}

#[test]
fn vsm_projected_c0_crop_keeps_legacy_rollback_and_requires_a_possible_pair() {
    let mut views = [Params::default(); 2];
    let rect = [8, 9, 30, 40];
    views[1].rect = rect;
    assert_eq!(projected_c0_rect(&views, false), Some(rect));
    assert_eq!(projected_c0_rect(&views, true), None);
    views[0].instance[3] = 1;
    assert_eq!(projected_c0_rect(&views, true), None);
    views[0].rect = [0, 0, 8, 4];
    assert_eq!(projected_c0_rect(&views, true), Some(rect));
    views[1].rect[2] = 0;
    for compact in [false, true] {
        assert_eq!(projected_c0_rect(&views, compact), None);
    }
}

#[cfg(test)]
#[test]
fn validate_brick_raster_pipeline() {
    validate_pipeline(false);
    validate_pipeline(true);
}

#[cfg(test)]
fn validate_pipeline(visible_normals: bool) {
    use wgpu::naga;
    let src = source(visible_normals);
    let m =
        naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let (_, uniform) = m
        .types
        .iter()
        .find(|(_, t)| t.name.as_deref() == Some("BrickViewParams"))
        .unwrap();
    let naga::TypeInner::Struct { span, members } = &uniform.inner else {
        panic!("brick uniform layout")
    };
    assert_eq!(*span as usize, size_of::<Params>());
    let site = members.iter().find(|m| m.name.as_deref() == Some("site")).unwrap();
    let naga::TypeInner::Struct { members: site_members, span: site_span } = &m.types[site.ty].inner else {
        panic!("missing site scale and frame phase")
    };
    assert_eq!((*site_span, site_members.len()), (16, 2));
    assert_eq!((site.offset + site_members[1].offset) as usize, std::mem::offset_of!(Params, phase));
    for (i, member) in members.iter().enumerate() {
        assert_eq!(
            member.offset as usize,
            if i == 0 { 0 } else { 64 + 16 * (i - 1) }
        );
    }
    let _info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    #[cfg(target_os = "macos")]
    {
        let opts = naga::back::msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        };
        let (_, receipt) =
            naga::back::msl::write_string(&m, &_info, &opts, &Default::default()).unwrap();
        assert!(receipt.entry_point_names.iter().all(Result::is_ok));
    }
}
