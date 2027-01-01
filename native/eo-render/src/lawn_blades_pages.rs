//! Procedural foliage has one shared topology per blade family.
//! Publish its exact faces through the native page planner. A single
//! resident refinement page suffices for every placement, including streamed
//! lawns. Only instance IDs and the two cut counts change each frame.
#[path = "lawn_blades_feedback.rs"]
mod feedback;
#[path = "lawn_blades_reach.rs"]
mod reach;
pub(super) use reach::Inputs as ReachInputs;
use super::{Camera, LbBendU, LookGpu};
use crate::cluster_geometry::{PAGE_INDICES, Residency, nanite_pages as pages};
use bytemuck::{Pod, Zeroable};
use std::sync::{Mutex, OnceLock};
use wgpu::util::DeviceExt;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Shape {
    Tuft(bool),
    Clump,
    Sward,
}

impl Shape {
    fn faces(self) -> (Vec<u16>, Vec<u16>) {
        let mut root = Vec::new();
        let mut detail = Vec::new();
        if self == Self::Sward {
            // The first two triangles are the optional thatch floor.
            let floor = [0, 1, 2, 1, 4, 2];
            root.extend(floor);
            detail.extend(floor);
            for blade in 0..4 {
                let base = 6 + blade * 18;
                // Lower/upper left and right corners at 0, .4, .75, 1.
                for (out, rows) in [
                    (&mut root, &[0, 2, 3][..]),
                    (&mut detail, &[0, 1, 2, 3][..]),
                ] {
                    for pair in rows.windows(2) {
                        let corners = [[0, 1], [2, 4], [8, 10], [14, 16]];
                        let [a, b] = corners[pair[0]];
                        let [c, d] = corners[pair[1]];
                        out.extend([a, b, c, b, d, c].map(|v| base + v));
                    }
                }
            }
        } else {
            let full = super::tuft_indices(self == Self::Tuft(true));
            for blade in 0..4 {
                let base = blade * 15;
                let src = &full[base..base + 15];
                let blade_ids =
                    [0, 1, 2, 1, 4, 2, 2, 4, 8, 4, 10, 8, 8, 10, 14].map(|v| base as u16 + v);
                // Clump species always use ribbons. Ordinary lawns may have
                // separate petals and fallen-leaf quads: never bridge those
                // disconnected surfaces with a reduced ribbon.
                let exact = if self == Self::Clump {
                    &blade_ids[..]
                } else {
                    src
                };
                detail.extend_from_slice(exact);
                if exact == blade_ids {
                    root.extend([0, 1, 8, 1, 10, 8, 8, 10, 14].map(|v| base as u16 + v));
                } else {
                    root.extend_from_slice(exact);
                }
            }
        }
        (root, detail)
    }

    pub(super) fn source(self, draw: String) -> String {
        let ty = if self == Self::Sward {
            "SwOut"
        } else {
            "LbOut"
        };
        let bend = if self == Self::Clump {
            ", LbBendU(grass_prev.impulse_params, grass_prev.impulses)"
        } else {
            ""
        };
        let passes = crate::wgsl!("lawn_blades_passes.wgsl");
        format!(
            "{draw}\nalias GrassOut = {ty};\n{passes}\nfn grass_prior_pose(vi: u32, ii: u32) -> GrassOut {{\n    return grass_pose(vi, ii, grass_prev.eye.xyz, grass_prev.clock.x, grass_prev.wind{bend});\n}}\n"
        )
    }
}

struct Topology {
    indices: Vec<u16>,
    root_count: u32,
    slot: u32,
}

fn topology(shape: Shape, slots: usize) -> Result<Topology, pages::Rejected> {
    let (mut indices, detail) = shape.faces();
    let root_count = indices.len() as u32;
    // Like cluster_geometry::shared, one word per exact face, addressing
    // the original triangle. Vertex IDs are the blade shader's UV domain.
    let source: Vec<_> = (0..detail.len() as u32).step_by(3).collect();
    let node = pages::Entry {
        object_id: match shape {
            Shape::Tuft(false) => 0,
            Shape::Tuft(true) => 1,
            Shape::Clump => 2,
            Shape::Sward => 3,
        },
        center: [0.0; 3],
        parent: 0,
        children: 0,
        coarse_count: root_count,
        fine_count: detail.len() as u32,
        address: pages::Address {
            page: 0,
            fine_first: 0,
            coarse_first: 0,
        },
    };
    let plan = pages::plan(
        &[node],
        &[source],
        pages::Limits {
            bytes: PAGE_INDICES as u32 * 4,
            clusters: 1,
        },
    )?;
    let mut residency = Residency::new(plan.pages.len(), slots);
    let addr = plan.addresses[0];
    for upload in residency.update(&[addr.page], 1) {
        let offset = addr.fine_first as usize;
        for &first in &plan.pages[upload.page as usize][offset..offset + detail.len() / 3] {
            indices.extend_from_slice(&detail[first as usize..first as usize + 3]);
        }
    }
    Ok(Topology {
        indices,
        root_count,
        slot: residency.slots()[addr.page as usize],
    })
}

fn selector() -> String {
    let (lod, _) = crate::wgsl!("cluster_geometry/nanite_pages/lod.wgsl")
        .split_once("fn evaluate_lod(")
        .expect("shared Nanite LOD functions");
    format!(
        "{lod}\n{}\n{}",
        crate::wgsl!("lawn_blades_pages.wgsl"),
        crate::wgsl!("occlusion.wgsl")
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Motion {
    pub eye: [f32; 4],
    pub wind: [f32; 4],
    pub clock: [f32; 4],
    pub bend: LbBendU,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Projection {
    vp: [[f32; 4]; 4],
    eye_near: [f32; 4],
    forward_focal: [f32; 4],
    shape: [u32; 4],
}

// Enclose the camera frustum and its extrusion toward the sun. Otherwise
// even a tuft just outside the image loses its contact shadow on a turn.
pub(super) fn caster_planes(cam: &Camera, key: glam::Vec3, height: f32) -> [[f32; 4]; 6] {
    let extrusion = key * (height / key.y.max(0.04));
    super::frustum_planes(cam.view_proj()).map(|mut p| {
        p.w += (-p.truncate().dot(extrusion)).max(0.0);
        p.to_array()
    })
}

pub(super) fn vertex_buffers(active: bool) -> Vec<Option<wgpu::VertexBufferLayout<'static>>> {
    if !active {
        return vec![];
    }
    vec![Some(wgpu::VertexBufferLayout {
        array_stride: 4,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Uint32,
            offset: 0,
            shader_location: 0,
        }],
    })]
}

pub(super) struct GrassPages {
    pub bytes: u64,
    feedback: feedback::Feedback,
    shape: [u32; 4],
    indices: wgpu::Buffer,
    cuts: wgpu::Buffer,
    ids: wgpu::Buffer,
    projection: wgpu::Buffer,
    select: wgpu::ComputePipeline,
    camera: wgpu::ComputePipeline,
    selection: wgpu::BindGroup,
    shadow: wgpu::RenderPipeline,
    view_layout: wgpu::BindGroupLayout,
    view: OnceLock<wgpu::BindGroup>,
    motion: wgpu::Buffer,
    previous: Mutex<Option<Motion>>,
    history: wgpu::BindGroup,
    velocity: Option<wgpu::RenderPipeline>,
    // (`--posed-page-cull`) the clump grass' own list per sun page
    reach: Option<reach::ReachCull>,
}

impl GrassPages {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &wgpu::Device,
        shape: Shape,
        roots: &wgpu::Buffer,
        emitted: &wgpu::Buffer,
        frame: &wgpu::BindGroupLayout,
        main: &wgpu::BindGroupLayout,
        data: &wgpu::BindGroupLayout,
        hzb: &wgpu::BindGroupLayout,
        velocity_enabled: bool,
    ) -> Option<Self> {
        if !crate::rigid_vegetation::foliage_enabled() {
            return None;
        }
        let page = topology(shape, 1)
            .map_err(|why| {
                eprintln!("grass {shape:?}: page layout rejected {why:?}, using ordinary blades")
            })
            .ok()?;
        let stride = if shape == Shape::Sward {
            48
        } else {
            super::TUFT_BYTES
        };
        let capacity = roots.size() / stride;
        use wgpu::BufferUsages as U;
        let init = |label: &str, contents: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let empty = |label: &str, size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let indices = init(
            "grass cluster indices",
            bytemuck::cast_slice(&page.indices),
            U::INDEX,
        );
        let detail = page.indices.len() as u32 - page.root_count;
        let args = [
            page.root_count,
            0,
            0,
            0,
            0,
            detail,
            0,
            page.root_count,
            0,
            0,
        ];
        let cuts = init(
            "grass cut draws",
            bytemuck::cast_slice(&[args, args]),
            U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC,
        );
        let ids = empty("grass source IDs", 8 * capacity, U::STORAGE | U::VERTEX);
        let projection = empty(
            "grass projection",
            size_of::<Projection>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let motion = empty(
            "previous grass pose",
            size_of::<Motion>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let select_module =
            crate::pipeline_threads::module(d, Some("grass projected refinement"), &selector());
        let slot = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
            ty: wgpu::BindingType::Buffer {
                ty: if binding == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: binding < 3,
                    }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        };
        let selection_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass projected refinement"),
            entries: &[slot(0), slot(1), slot(2), slot(3), slot(4)],
        });
        let pipeline = |name, groups: &[Option<&wgpu::BindGroupLayout>]| {
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &select_module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let select = pipeline("grass_select", &[Some(&selection_layout)]);
        let camera = pipeline("grass_camera", &[Some(&selection_layout), Some(hzb)]);
        fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let selection = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grass projected refinement"),
            layout: &selection_layout,
            entries: &[
                binding(0, &projection),
                binding(1, roots),
                binding(2, emitted),
                binding(3, &cuts),
                binding(4, &ids),
            ],
        });
        let uniform = |binding, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            count: None,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
        };
        // Binding the look's main group here would sample the shadow array
        // being written. Only the look and sky uniform buffers are needed.
        let view_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass caster view"),
            entries: &[uniform(0, false), uniform(6, false), uniform(100, true)],
        });
        let shadow_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grass caster"),
            bind_group_layouts: &[Some(frame), Some(&view_layout), Some(data)],
            immediate_size: 0,
        });
        let history_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass history"),
            entries: &[uniform(0, false)],
        });
        let history = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grass history"),
            layout: &history_layout,
            entries: &[binding(0, &motion)],
        });
        let vel_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grass velocity"),
            bind_group_layouts: &[Some(frame), Some(main), Some(data), Some(&history_layout)],
            immediate_size: 0,
        });
        let src = if shape == Shape::Sward {
            super::sward::draw_wgsl()
        } else {
            super::draw_wgsl()
        };
        let mut drawn = shape.source(src);
        if shape == Shape::Clump && crate::one_lawn::detail::relief() {
            drawn = crate::one_lawn::detail::casters(&drawn);
        }
        let module = crate::pipeline_threads::module(d, Some("grass shared pose"), &drawn);
        let reach = (shape == Shape::Clump && crate::props_page_cull::asked())
            .then(|| reach::ReachCull::new(d, &drawn, capacity as u32));
        let buffers = vertex_buffers(true);
        let make = |velocity| {
            let color = [Some(wgpu::ColorTargetState {
                format: crate::sky::vel_format(),
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })];
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if velocity {
                    "grass velocity"
                } else {
                    "grass caster"
                }),
                layout: Some(if velocity {
                    &vel_layout
                } else {
                    &shadow_layout
                }),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(if velocity {
                        "grass_velocity_vs"
                    } else {
                        "grass_shadow_vs"
                    }),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: if velocity {
                        crate::DEPTH_FORMAT
                    } else {
                        crate::look::SHADOW_FORMAT
                    },
                    depth_write_enabled: Some(!velocity),
                    depth_compare: Some(if velocity {
                        wgpu::CompareFunction::GreaterEqual
                    } else {
                        wgpu::CompareFunction::Less
                    }),
                    stencil: Default::default(),
                    bias: if velocity {
                        wgpu::DepthBiasState {
                            constant: 4,
                            slope_scale: 1.0,
                            clamp: 0.0,
                        }
                    } else {
                        Default::default()
                    },
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(if velocity {
                        "grass_velocity_fs"
                    } else {
                        "grass_shadow_fs"
                    }),
                    compilation_options: Default::default(),
                    targets: if velocity { &color } else { &[] },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let shadow = make(false);
        let velocity = velocity_enabled.then(|| make(true));
        let bytes = [&indices, &cuts, &ids, &projection, &motion]
            .iter()
            .map(|b| b.size())
            .sum::<u64>()
            + feedback::bytes()
            + reach.as_ref().map_or(0, reach::ReachCull::bytes);
        eprintln!(
            "grass {shape:?}: Nanite root {} faces, page {} faces, {} placements max, {} bytes",
            page.root_count / 3,
            detail / 3,
            capacity,
            bytes
        );
        Some(Self {
            shape: [(stride / 16) as u32, capacity as u32, page.slot, 0],
            bytes,
            feedback: feedback::Feedback::new(d, shape),
            indices,
            cuts,
            ids,
            projection,
            select,
            camera,
            selection,
            shadow,
            view_layout,
            view: OnceLock::new(),
            motion,
            previous: Mutex::new(None),
            history,
            velocity,
            reach,
        })
    }

    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, current: Motion) {
        self.feedback
            .begin(queue, current.clock[0], cam.eye.to_array());
        let focal =
            look.render_size().1.max(1) as f32 * 0.5 / (cam.fov_y_deg.to_radians() * 0.5).tan();
        let p = Projection {
            vp: cam.view_proj().to_cols_array_2d(),
            eye_near: cam.eye.extend(cam.near.max(f32::EPSILON)).to_array(),
            forward_focal: cam.forward().extend(focal).to_array(),
            shape: self.shape,
        };
        queue.write_buffer(&self.projection, 0, bytemuck::bytes_of(&p));
        let previous = self
            .previous
            .lock()
            .unwrap()
            .replace(current)
            .unwrap_or(current);
        queue.write_buffer(&self.motion, 0, bytemuck::bytes_of(&previous));
    }

    pub fn leave(&self) {
        self.previous.lock().unwrap().take();
    }

    pub fn diagnostics(&self, active: bool) -> serde_json::Value {
        self.feedback.diagnostics(active, self.shape[1], self.bytes)
    }

    pub fn observe_grass(&self, frame: crate::cluster_draw::PresentedFrame, active: bool) -> Option<serde_json::Value> {
        self.feedback.observe_grass(frame, active, self.shape[1])
    }

    pub fn feedback(
        &self, enc: &mut wgpu::CommandEncoder, visibility: Option<&wgpu::Buffer>,
        origin: Option<crate::cluster_draw::PresentedFrame>,
    ) {
        self.feedback.copy(enc, &self.cuts, visibility, origin);
    }

    pub fn reset_camera(&self, enc: &mut wgpu::CommandEncoder) {
        enc.clear_buffer(&self.cuts, 44, Some(4));
        enc.clear_buffer(&self.cuts, 64, Some(4));
    }

    pub fn camera(&self, pass: &mut wgpu::ComputePass<'_>, hzb: &wgpu::BindGroup) {
        if !self.feedback.camera() {
            return;
        }
        pass.set_pipeline(&self.camera);
        pass.set_bind_group(0, &self.selection, &[]);
        pass.set_bind_group(1, hzb, &[]);
        pass.dispatch_workgroups(self.shape[1].div_ceil(64), 1, 1);
    }

    pub fn select(&self, enc: &mut wgpu::CommandEncoder) {
        self.feedback.selected();
        enc.clear_buffer(&self.cuts, 4, Some(4));
        enc.clear_buffer(&self.cuts, 24, Some(4));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("grass page selection"),
            timestamp_writes: crate::pass_stamps::stamp("grass page selection").compute(),
        });
        pass.set_pipeline(&self.select);
        pass.set_bind_group(0, &self.selection, &[]);
        pass.dispatch_workgroups(self.shape[1].div_ceil(64), 1, 1);
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(camera) = self.feedback.camera_cut(true) {
            self.issue(pass, camera);
        }
    }

    fn issue(&self, pass: &mut wgpu::RenderPass<'_>, camera: bool) {
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        let stride = self.shape[1] as u64 * 4;
        for cut in 0..2 {
            pass.set_vertex_buffer(0, self.ids.slice(cut * stride..(cut + 1) * stride));
            pass.draw_indexed_indirect(&self.cuts, u64::from(camera) * 40 + cut * 20);
        }
    }

    pub fn shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: usize,
        look: &LookGpu,
        frame: &wgpu::BindGroup,
        data: &wgpu::BindGroup,
        page: Option<usize>,
    ) {
        if !self.feedback.caster(view) {
            return;
        }
        let bg = self.view.get_or_init(|| {
            look.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grass caster view"),
                layout: &self.view_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: look.look_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: look.sky.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 100,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: look.shadow_view_buffer(),
                            offset: 0,
                            size: std::num::NonZeroU64::new(80),
                        }),
                    },
                ],
            })
        });
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, bg, &[(view as u32) * 256]);
        pass.set_bind_group(2, data, &[]);
        match (page, &self.reach) {
            (Some(slot), Some(reach)) => {
                pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
                reach.issue(pass, slot);
            }
            _ => self.issue(pass, false),
        }
    }

    /// (`--posed-page-cull`) The sun pages' lists, from this frame's selection.
    /// False when this grass has none (then each page draws the whole selection).
    pub fn encode_page_cull(&self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, at: &ReachInputs<'_>, pages: u32) -> bool {
        let Some(reach) = &self.reach else { return false };
        reach.encode(device, queue, enc, at, &self.ids, &self.cuts, pages);
        true
    }

    pub fn page_counts(&self) -> Option<Vec<serde_json::Value>> {
        self.reach.as_ref().map(reach::ReachCull::pages)
    }

    pub fn velocity(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        look: &LookGpu,
        frame: &wgpu::BindGroup,
        data: &wgpu::BindGroup,
    ) {
        let Some(pipe) = &self.velocity else {
            return;
        };
        let Some(camera) = self.feedback.camera_cut(false) else {
            return;
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, frame, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, data, &[]);
        pass.set_bind_group(3, &self.history, &[]);
        self.issue(pass, camera);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{NATURE_ALL, ShaderFeatures, with_shader_features};
    use wgpu::naga;

    const SHAPES: [Shape; 4] = [
        Shape::Tuft(false),
        Shape::Tuft(true),
        Shape::Clump,
        Shape::Sward,
    ];

    #[test]
    fn nanite_grass_refinement_is_exact_and_misses_preserve_every_blade() {
        for shape in SHAPES {
            let page = topology(shape, 1).unwrap();
            let miss = topology(shape, 0).unwrap();
            let root = &page.indices[..page.root_count as usize];
            let fine = &page.indices[page.root_count as usize..];
            assert_eq!(miss.slot, pages::MISSING);
            assert_eq!(miss.indices, root);
            assert_eq!(page.slot, 0);
            assert!(root.len() < fine.len());
            let sward = shape == Shape::Sward;
            let (offset, length) = if sward { (6u16, 18u16) } else { (0, 15) };
            assert_eq!(fine.len(), (offset + 4 * length) as usize);
            // Compare the original procedural vertex parameters, not just
            // triangle counts: split flower heads cannot share stem vertices.
            let corner = |id: u16| {
                if sward {
                    if id < 6 {
                        return [0, 1, 2, 1, 3, 2][id as usize];
                    }
                    let local = (id - 6) % 18;
                    return 4
                        + ((id - 6) / 18) * 8
                        + (local / 6) * 2
                        + [0, 1, 2, 1, 3, 2][(local % 6) as usize];
                }
                if shape == Shape::Clump {
                    return 7 * (id / 15)
                        + [0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6][(id % 15) as usize];
                }
                super::super::tuft_indices(shape == Shape::Tuft(true))[id as usize]
            };
            for (i, &v) in fine.iter().enumerate() {
                assert_eq!(corner(v), corner(i as u16), "{shape:?} source corner {i}");
            }
            for cut in [root, fine] {
                for blade in 0..4 {
                    let start = offset + blade * length;
                    let faces: Vec<_> = cut
                        .chunks_exact(3)
                        .filter(|face| (start..start + length).contains(&face[0]))
                        .collect();
                    assert!(faces.len() >= 3);
                    assert!(
                        faces
                            .iter()
                            .all(|face| face.iter().all(|i| (start..start + length).contains(i)))
                    );
                    assert!(faces.iter().any(|face| face.contains(&start)));
                    assert!(
                        faces
                            .iter()
                            .any(|face| face.contains(&(start + length - 1 - u16::from(sward))))
                    );
                }
            }
        }
    }

    #[test]
    fn nanite_grass_turns_retain_offscreen_roots_casting_into_view() {
        use glam::{Vec3, Vec4};
        for yaw in [0.0, 1.8, 3.2] {
            for fov in [20.0, 50.0, 95.0] {
                let mut cam =
                    Camera::new(Vec3::new(-6318.79, 46.31, 1373.76), yaw, 0.0, 16.0 / 9.0);
                cam.fov_y_deg = fov;
                let key = (cam.right() + Vec3::Y * 0.15).normalize();
                let receiver = cam.eye
                    + cam.forward() * 5.0
                    + cam.right() * ((0.5 * fov.to_radians()).tan() * cam.aspect * 4.99);
                let caster = receiver + key * (0.3 / key.y);
                assert!(
                    super::super::frustum_planes(cam.view_proj())
                        .iter()
                        .any(|p| p.dot(caster.extend(1.0)) < -0.1)
                );
                let planes = caster_planes(&cam, key, 0.36);
                for point in [caster, receiver] {
                    assert!(
                        planes
                            .iter()
                            .all(|&p| Vec4::from_array(p).dot(point.extend(1.0)) >= -0.002)
                    );
                }
            }
        }
    }

    // ALL leaves VSM and interior volumes off. Request the market through
    // its launch flags so the shared receiver includes those volumes.
    fn compact_receiver_source(shape: Shape) -> String {
        let features = ShaderFeatures {
            nature: NATURE_ALL,
            turf_sward: shape == Shape::Sward,
            clump_sward: shape == Shape::Clump,
            natural_grass: true,
            virtual_shadow_maps: true,
            vsm_compact_receivers: true,
            rt_shadows: true,
            supermarket: true,
            interior_pbr: true,
            ..ShaderFeatures::ALL
        };
        with_shader_features(features, || {
            super::super::sward::with_lawn_photoreal(true, || {
                shape.source(if shape == Shape::Sward {
                    super::super::sward::draw_wgsl()
                } else {
                    super::super::draw_wgsl()
                })
            })
        })
    }

    #[test]
    fn nanite_grass_compact_receivers_keep_sun_cloud_and_interior_inputs() {
        for shape in [Shape::Tuft(true), Shape::Clump, Shape::Sward] {
            let source = compact_receiver_source(shape);
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{shape:?}: {}", e.emit_to_string(&source)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{shape:?}: {}", e.emit_to_string(&source)));
            #[cfg(target_os = "macos")]
            let (_, metal) = naga::back::msl::write_string(
                &module,
                &info,
                &naga::back::msl::Options {
                    lang_version: (2, 4),
                    ..Default::default()
                },
                &Default::default(),
            )
            .unwrap();
            let (vs, fs, ids) = if shape == Shape::Sward {
                ("sward_vs", "sward_fs", "sward_fs_ids")
            } else {
                ("lawn_vs", "lawn_fs", "lawn_fs_ids")
            };
            for name in [vs, "grass_page_vs", fs, ids] {
                let index = module
                    .entry_points
                    .iter()
                    .position(|e| e.name == name)
                    .unwrap_or_else(|| panic!("{shape:?} missing {name}"));
                #[cfg(target_os = "macos")]
                metal.entry_point_names[index].as_ref().expect("Metal translation");
                if name == fs || name == ids {
                    let fragment = info.get_entry_point(index);
                    for binding in [1, 7, 25] {
                        assert!(
                            module.global_variables.iter().any(|(handle, var)| {
                                var.binding.is_some_and(|b| b.group == 1 && b.binding == binding)
                                    && !fragment[handle].is_empty()
                            }),
                            "{shape:?} {name} lost lighting binding {binding}"
                        );
                    }
                }
            }
        }
    }

    // MSL translation succeeded even when the device compiler aborted. Build
    // one clump pipeline with inferred bindings and no world allocation.
    #[cfg(target_os = "macos")]
    #[test]
    fn nanite_grass_compact_receivers_compile_on_metal() {
        use crate::{GpuContext, GpuOptions};
        let opts = GpuOptions {
            backends: wgpu::Backends::METAL,
            ..Default::default()
        };
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
        let device = &ctx.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lawn_blades_draw.wgsl"),
            source: wgpu::ShaderSource::Wgsl(compact_receiver_source(Shape::Clump).into()),
        });
        let _pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lb-draw"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("grass_page_vs"),
                compilation_options: Default::default(),
                buffers: &vertex_buffers(true),
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("lawn_fs"),
                compilation_options: Default::default(),
                targets: &[Some(crate::look::HDR_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
    }

    #[test]
    fn nanite_grass_passes_validate_every_source() {
        let validate = |source: &str| {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            #[cfg(target_os = "macos")]
            naga::back::msl::write_string(
                &module,
                &info,
                &naga::back::msl::Options {
                    lang_version: (2, 4),
                    ..Default::default()
                },
                &naga::back::msl::PipelineOptions::default(),
            )
            .unwrap();
            for (index, entry) in module
                .entry_points
                .iter()
                .enumerate()
                .filter(|(_, e)| e.name == "grass_shadow_vs" || e.name == "grass_shadow_fs")
            {
                let function = info.get_entry_point(index);
                for (handle, var) in module.global_variables.iter() {
                    if function[handle].is_empty() {
                        continue;
                    }
                    if let Some(b) = &var.binding {
                        assert!(
                            matches!((b.group, b.binding), (0, 0) | (1, 0 | 6 | 100) | (2, 0 | 1)),
                            "{} reads unbound resource {b:?}",
                            entry.name
                        );
                    }
                }
            }
        };
        validate(&selector());
        for shape in SHAPES {
            for natural_grass in [false, true] {
                let features = ShaderFeatures {
                    nature: NATURE_ALL,
                    turf_sward: shape == Shape::Sward,
                    clump_sward: shape == Shape::Clump,
                    natural_grass,
                    ..ShaderFeatures::ALL
                };
                with_shader_features(features, || {
                    super::super::sward::with_lawn_photoreal(shape != Shape::Tuft(false), || {
                        let src = if shape == Shape::Sward {
                            super::super::sward::draw_wgsl()
                        } else {
                            super::super::draw_wgsl()
                        };
                        if shape == Shape::Clump {
                            let lawn = crate::one_lawn::blades(&src);
                            for fine in [false, true] {
                                let close = crate::one_lawn::detail::blade_shader(&lawn, true, fine);
                                validate(&crate::one_lawn::detail::casters(&shape.source(close)));
                            }
                        }
                        validate(&shape.source(src));
                    })
                });
            }
        }
    }
}
