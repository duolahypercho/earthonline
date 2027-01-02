//! Near-field sky blockers on devices without hardware scene queries.
//! Mip zero remains the authored static bake. Mip one carries only the
//! current frame's four height samples, addressed in a stable world window.
use crate::{GpuContext, look::LookGpu};
use eo_agents::library::Library;
use glam::{Vec3, Vec3Swizzles};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use wgpu::util::DeviceExt;

#[path = "ambient/vehicle_evidence.rs"]
mod evidence;
#[path = "ambient/vehicle_grid.rs"]
mod grid;

const SIDE: u32 = 64;
const MASK_BYTES: u64 = (SIDE * SIDE * 4) as u64;

pub(super) fn requested(ctx: &GpuContext, look: &LookGpu) -> bool {
    !ctx.ray_query && look.options.lighting.rt_gi && look.options.lighting.ambient_volume > 0
}

// Use the actual opaque index range. Decorative rigid entities and rail
// stock are not road vehicles. A broken span never falls back to a guessed
// body size. The registered draw model and position indices are shared.
fn opaque<'a>(
    lib: &'a Library,
    model: &eo_agents::GpuModel,
) -> Option<(&'a eo_agents::GpuMesh, &'a [u32])> {
    if !model.is_road_vehicle() {
        return None;
    }
    let mesh = model
        .meshes
        .iter()
        .filter_map(|&i| lib.meshes.get(i as usize))
        .find(|m| m.index_count >= 3)?;
    let first = mesh.first_index as usize;
    let indices = lib
        .indices
        .get(first..first.checked_add(mesh.index_count as usize)?)?;
    Some((mesh, indices))
}

fn bounds(lib: &Library, model: &eo_agents::GpuModel) -> Option<[f32; 8]> {
    let (mesh, indices) = opaque(lib, model)?;
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &i in indices {
        let slot = usize::try_from(i64::from(mesh.base_vertex) + i64::from(i)).ok()?;
        let p = Vec3::from(lib.vertices.get(slot)?.pos);
        if !p.is_finite() {
            return None;
        }
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let c = (lo + hi) * 0.5;
    let h = (hi - lo) * 0.5;
    (c.is_finite() && h.is_finite() && h.min_element() > 0.)
        .then_some([c.x, c.y, c.z, 1., h.x, h.y, h.z, 0.])
}

// The volume's existing resident flag holds a packed 32 m tile only
// when this frame had an active actor feed. Keep the window centred on
// that tile even when a secondary camera shades the scene.
pub(super) fn window(eye: Vec3) -> Option<([f32; 2], f32)> {
    let tile = (eye.xz() / 32.).floor();
    if !tile.is_finite() || tile.min_element() < -512. || tile.max_element() >= 512. {
        return None;
    }
    let tag = super::pack((tile.x as i32, tile.y as i32)) + super::bake::PLANE_CELL_M as f32 + 1.;
    Some(((tile * 32. - glam::Vec2::splat(16.)).to_array(), tag))
}

pub(super) struct Vehicles {
    actors: wgpu::Buffer,
    bodies: wgpu::Buffer,
    pass: OnceLock<Pass>,
    pending: AtomicU32,
    pub(super) registered: u32,
    pub(super) mesh_models: u32,
    pub(super) openings: grid::Openings,
}

impl Vehicles {
    pub(super) fn new(d: &wgpu::Device, actors: &wgpu::Buffer, lib: &Library) -> Option<Self> {
        let limits = d.limits();
        let table = grid::table(
            lib,
            limits
                .max_buffer_size
                .min(u64::from(limits.max_storage_buffer_binding_size)),
        )?;
        let bodies = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ambient road vehicle bounds and surface masks"),
            contents: bytemuck::cast_slice(&table.rows),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Some(Self {
            actors: actors.clone(),
            bodies,
            pass: OnceLock::new(),
            pending: AtomicU32::new(0),
            registered: table.registered,
            mesh_models: table.mesh_models,
            openings: table.openings,
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.bodies.size()
            + if self.pass.get().is_some() {
                MASK_BYTES + 16
            } else {
                0
            }
    }

    pub(super) fn matches(&self, actors: &wgpu::Buffer) -> bool {
        *actors == self.actors
    }

    pub(super) fn pending(&self) -> bool {
        self.pending.load(Ordering::Relaxed) > 0
    }
    pub(super) fn cancel(&self) {
        self.pending.store(0, Ordering::Relaxed);
    }

    pub(super) fn prepare(
        &self,
        renderer: &crate::Renderer,
        q: &wgpu::Queue,
        r: &super::Res,
        eye: Vec3,
    ) -> Option<f32> {
        let agents = renderer.agents.get()?;
        let (actors, _, count) = agents.sky_buffers();
        if !self.matches(actors)
            || count == 0
            || !renderer.look.options.lighting.rt_gi
            || r.volume.mip_level_count() < 2
        {
            return None;
        }
        let (start, tag) = window(eye)?;
        let pass = self.pass.get_or_init(|| {
            Pass::new(
                &renderer.look.device,
                actors,
                &self.bodies,
                &r.plane,
                agents.opening_bones(),
                crate::rt_scene::lumen_evidence::enabled(),
            )
        });
        pass.position(q, start, [r.map.min[0] as f32, r.map.min[1] as f32]);
        self.pending.store(count, Ordering::Relaxed);
        Some(tag)
    }

    pub(super) fn retire_survey(&self) {
        if let Some(survey) = self.pass.get().and_then(|p| p.survey.as_ref()) {
            survey.lock().unwrap().retire();
        }
    }

    pub(super) fn coverage(&self) -> Option<serde_json::Value> {
        self.pass.get()?.survey.as_ref()?.lock().unwrap().report()
    }

    pub(super) fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        volume: &wgpu::Texture,
        draw: Option<(&wgpu::Queue, crate::cluster_draw::PresentedFrame)>,
    ) -> bool {
        let count = self.pending.swap(0, Ordering::Relaxed);
        if count == 0 {
            self.retire_survey();
            return false;
        }
        let pass = self.pass.get().unwrap();
        pass.encode(enc, volume, count);
        if let Some(survey) = &pass.survey {
            let mut survey = survey.lock().unwrap();
            if let Some((queue, frame)) = draw {
                survey.record(queue, enc, &pass.mask, frame, count);
            } else {
                survey.retire();
            }
        }
        true
    }
}

struct Pass {
    trace: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    input: wgpu::BindGroup,
    mask: wgpu::Buffer,
    params: wgpu::Buffer,
    output: wgpu::BindGroup,
    survey: Option<Box<std::sync::Mutex<evidence::Survey>>>,
}

impl Pass {
    fn source() -> String {
        let types = include_str!("agents_types.wgsl");
        let agent = &types[types.find("struct AgAgent {").unwrap()..];
        let agent = &agent[..agent.find("};").unwrap() + 2];
        use eo_agents::occupants::openings;
        let draw = include_str!("agents_common.wgsl");
        let function = |name: &str| {
            let src = &draw[draw.find(name).unwrap()..];
            &src[..src.find("\n}").unwrap() + 2]
        };
        format!(
            "{agent}\nconst CELL:f32={:.1};\nconst GRID:u32={}u;\n\
            const GRID_ROWS={}u; const SPLIT={}u; const OPEN_SLOTS={}u; const OPEN_CARS={}u;\n\
            const OPEN_ROWS={}u; const CLIP_SHIFT={}u; const DRIVER_DOOR={}u;\n{}\n{}\n{}",
            super::bake::PLANE_CELL_M,
            grid::SIDE,
            grid::ROWS,
            grid::SPLIT,
            openings::SLOTS,
            openings::CARS,
            openings::ROWS,
            openings::CLIP_SHIFT,
            eo_agents::PART_DRIVER_DOOR,
            function("fn ag_rotate_axis("),
            function("fn ag_opening_row("),
            include_str!("ambient_vehicles.wgsl")
        )
    }
    fn new(
        d: &wgpu::Device,
        actors: &wgpu::Buffer,
        bodies: &wgpu::Buffer,
        plane: &wgpu::Texture,
        bones: &wgpu::Buffer,
        observe: bool,
    ) -> Self {
        use wgpu::BufferUsages as B;
        let source = Self::source();
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ambient moving blockers"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = |entry| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let trace = pipeline("trace");
        let resolve = pipeline("resolve");
        let make = |size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let mask = make(MASK_BYTES, B::STORAGE | B::COPY_SRC | B::COPY_DST);
        let params = make(16, B::UNIFORM | B::COPY_DST);
        let samp = d.create_sampler(&wgpu::SamplerDescriptor {
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let view = plane.create_view(&Default::default());
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let input = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &trace.get_bind_group_layout(0),
            entries: &[
                entry(0, actors.as_entire_binding()),
                entry(1, bodies.as_entire_binding()),
                entry(2, params.as_entire_binding()),
                entry(3, mask.as_entire_binding()),
                entry(4, wgpu::BindingResource::TextureView(&view)),
                entry(5, wgpu::BindingResource::Sampler(&samp)),
                entry(6, bones.as_entire_binding()),
            ],
        });
        let output = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &resolve.get_bind_group_layout(0),
            entries: &[entry(3, mask.as_entire_binding())],
        });
        Self {
            trace,
            resolve,
            input,
            mask,
            params,
            output,
            survey: observe.then(|| Box::new(std::sync::Mutex::new(evidence::Survey::new(d)))),
        }
    }

    fn position(&self, q: &wgpu::Queue, start: [f32; 2], plane_min: [f32; 2]) {
        q.write_buffer(&self.params, 0, bytemuck::cast_slice(&[start, plane_min]));
        if let Some(survey) = &self.survey {
            survey.lock().unwrap().position(start);
        }
    }

    fn encode(&self, enc: &mut wgpu::CommandEncoder, volume: &wgpu::Texture, count: u32) {
        enc.clear_buffer(&self.mask, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ambient road vehicle visibility"),
                timestamp_writes: crate::pass_stamps::stamp("ambient road vehicle visibility").compute(),
            });
            pass.set_pipeline(&self.trace);
            pass.set_bind_group(0, &self.input, &[]);
            pass.dispatch_workgroups(count, 1, 1);
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &self.output, &[]);
            pass.dispatch_workgroups(SIDE * SIDE / 64, 1, 1);
        }
        enc.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.mask,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIDE * 4),
                    rows_per_image: Some(SIDE),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: volume,
                mip_level: 1,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: SIDE,
                height: SIDE,
                depth_or_array_layers: 1,
            },
        );
    }
}

#[derive(Default)]
pub(super) struct Status {
    pub(super) requested: bool,
    pub(super) hardware: bool,
    pub(super) regional: bool,
    pub(super) level: u8,
    pub(super) allocated: usize,
    pub(super) agents: Option<u32>,
    pub(super) compatible: bool,
    pub(super) pending: bool,
    pub(super) mesh_models: u32,
    pub(super) openings: grid::Openings,
    pub(super) stats: super::AmbientStats,
}

impl Status {
    pub(super) fn json(&self) -> serde_json::Value {
        let s = &self.stats;
        let unavailable = if self.hardware {
            Some("hardware_queries_enabled")
        } else if self.regional {
            Some("regional_view")
        } else if self.level == 0 {
            Some("ambient_volume_off")
        } else if self.allocated == 0 {
            Some("ambient_not_attached")
        } else if s.vehicle_overlay_bytes == 0 {
            Some("software_overlay_not_allocated")
        } else if self.agents.is_none() {
            Some("agents_not_attached")
        } else if s.vehicle_models == 0 {
            Some("no_road_vehicle_models")
        } else if !self.compatible {
            Some("agent_library_changed")
        } else {
            None
        };
        let fallback = if !self.requested {
            Some("rt_gi_off")
        } else if unavailable.is_some() {
            unavailable
        } else if !s.plane_ready {
            Some("ambient_plane_loading")
        } else if self.agents == Some(0) {
            Some("no_live_agents")
        } else if s.vehicle_window_valid == Some(false) {
            Some("outside_vehicle_window_range")
        } else if self.pending {
            Some("awaiting_encode")
        } else if !s.vehicle_active || s.vehicle_frames == 0 {
            Some("no_current_dispatch")
        } else {
            None
        };
        serde_json::json!({
            "requested":self.requested,"available":unavailable.is_none(),"active":fallback.is_none(),
            "fallback":fallback,"hardware_queries":self.hardware,
            "registered_models":s.vehicle_models,"agent_instances":self.agents.unwrap_or(0),
            "mesh_models":self.mesh_models,
            "box_fallback_models":s.vehicle_models.saturating_sub(self.mesh_models),
            "grid_side":grid::SIDE,"grid_bytes":self.mesh_models as usize * grid::SIDE.pow(3) / 8,
            "opening_models":self.openings.models,"opening_grids":self.openings.leaves,
            "opening_bytes":self.openings.bytes(),
            "frames":s.vehicle_frames,"overlay_bytes":s.vehicle_overlay_bytes,"buffer_bytes":s.vehicle_buffer_bytes,
            "volume":{"level":self.level,"attached":self.allocated>0,"allocated_levels":self.allocated,
                "plane_ready":s.plane_ready,"resident_tiles":s.tiles_resident,
                "volume_bytes":s.volume_bytes,"plane_bytes":s.plane_bytes},
            "scope":"Opaque road vehicle grids in city sky visibility. Opening grids follow rigid palette leaves and driver hinges. Unsupported poses keep closed coverage. Incomplete bodies use measured boxes. Active means encoded. Counts describe registered grids, not moved leaves or receiver hits. Volume bytes include the overlay."
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::{AgentVertex, GpuAgent, GpuMesh, GpuModel};
    use wgpu::naga;

    fn fixture() -> Library {
        let mut lib = Library::default();
        lib.vertices.extend(
            [[99.; 3], [-0.5, 0., -3.], [0.5, 2., -3.], [0., 1., 3.]].map(|pos| AgentVertex {
                pos,
                ..Default::default()
            }),
        );
        lib.indices.extend([99, 0, 1, 2]);
        lib.meshes.push(GpuMesh {
            base_vertex: 1,
            first_index: 1,
            index_count: 3,
            ..Default::default()
        });
        lib.models.push(GpuModel {
            meshes: [0; 4],
            wheel_radius: 0.3,
            class: eo_agents::CLASS_VEHICLE,
            ..Default::default()
        });
        lib.models.push(GpuModel {
            wheel_radius: 0.,
            ..lib.models[0]
        });
        lib
    }

    // An opening between two thin opaque sides. The top is glazing, so its
    // triangles are present in the same draw mesh but absent from sky masks.
    fn open_body() -> Library {
        let mut lib = fixture();
        lib.vertices.truncate(1);
        for x in [-2.5, 2.5] {
            for (y, z) in [(0., -2.5), (2., -2.5), (2., 2.5), (0., 2.5)] {
                lib.vertices.push(AgentVertex {
                    pos: [x, y, z],
                    ..Default::default()
                });
            }
        }
        lib.indices = vec![99, 0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 1, 5, 6, 1, 6, 2];
        lib.meshes[0].index_count = 12;
        lib.meshes[0].glass_first = 13;
        lib.meshes[0].glass_count = 6;
        lib
    }

    fn moving_panels() -> Library {
        let mut lib = open_body();
        // Two independent, paper-thin leaves. Glazing still never enters
        // the sky mask, including the space between the panels.
        for v in &mut lib.vertices[1..5] {
            v.tag = eo_agents::tag(0, eo_agents::occupants::openings::PART_FIRST);
        }
        for v in &mut lib.vertices[5..] {
            v.tag = eo_agents::tag(0, eo_agents::PART_DRIVER_DOOR);
        }
        lib.models[0].driver_door = [2.5, 1., -1.25, std::f32::consts::FRAC_PI_2];
        lib.meshes[0].pad = Vec3::Y.to_array().map(f32::to_bits);
        lib
    }

    #[test]
    fn lumen_software_vehicle_openings_preserve_closed_cells_and_only_spend_spare_bytes() {
        let mut lib = moving_panels();
        let capacity = 64 + 4 * 512 + 32;
        let closed = grid::table(&open_body(), capacity).unwrap();
        let split = grid::table(&lib, capacity).unwrap();
        assert_eq!(split.openings.models, 1);
        assert_eq!(split.openings.leaves, 2);
        assert_eq!(split.openings.bytes(), capacity - 64 - 512);
        assert_eq!(split.rows.len() * 32, capacity as usize);
        let header = 2 + grid::ROWS;
        assert_eq!(&split.rows[2..header], &closed.rows[2..]);
        assert_eq!(split.rows[header][7], 3);
        // A binding one byte too small keeps the entire original closed mesh.
        assert_eq!(grid::table(&lib, capacity - 1).unwrap().rows, closed.rows);
        // The body without its two leaves is empty. Each leaf has exactly
        // one occupied layer even though the mesh itself is paper thin.
        let occupancy = |i: usize| {
            split.rows[header + 1 + i * grid::ROWS..][..grid::ROWS]
                .iter()
                .flatten()
                .map(|x| x.count_ones())
                .sum::<u32>()
        };
        assert_eq!([occupancy(0), occupancy(1), occupancy(2)], [0, 256, 256]);

        // Malformed standalone motion cannot inject NaNs, arbitrary scale
        // or unbounded translation into an otherwise valid mesh.
        for axis in [Vec3::NAN, Vec3::ZERO, Vec3::Y * 2.] {
            lib.meshes[0].pad = axis.to_array().map(f32::to_bits);
            assert_eq!(
                grid::table(&lib, capacity).unwrap().rows[header][..7],
                [0; 7]
            );
        }
        lib = moving_panels();
        lib.models[0].driver_door[0] = f32::MAX;
        assert_eq!(
            grid::table(&lib, capacity).unwrap().rows[header][..7],
            [0; 7]
        );
        lib.vertices[5].tag = 0;
        assert_eq!(grid::table(&lib, capacity).unwrap().rows, closed.rows);

        // Never subtract a static wall that shares cells with a moving
        // leaf. Those cells must survive in both masks.
        let mut lib = moving_panels();
        lib.vertices.extend_from_within(5..9);
        for vertex in &mut lib.vertices[9..] {
            vertex.tag = 0;
        }
        lib.indices.truncate(13);
        lib.indices.extend([8, 9, 10, 8, 10, 11]);
        lib.meshes[0].index_count += 6;
        lib.meshes[0].glass_count = 0;
        let layered = grid::table(&lib, capacity).unwrap();
        let first = header + 1;
        assert_eq!(
            layered.rows[first..first + grid::ROWS],
            split.rows[first + grid::ROWS..first + 2 * grid::ROWS]
        );

        let mut lib = moving_panels();
        lib.models[1] = lib.models[0];
        let both = grid::table(&lib, capacity).unwrap();
        assert_eq!(both.mesh_models, 2);
        assert_eq!(
            both.openings.models, 0,
            "never displace the next vehicle's body"
        );
        assert_eq!(both.rows.len(), 2 + 2 * grid::ROWS);
    }

    #[test]
    fn lumen_software_vehicle_surface_keeps_open_glazing_and_respects_binding_limits() {
        let mut lib = open_body();
        let full = grid::table(&lib, 64 + 512).unwrap();
        assert_eq!((full.registered, full.mesh_models), (1, 1));
        assert_eq!(full.rows[0][3], 2);
        assert_eq!(full.rows[0][7], 2);
        assert_eq!(full.rows.len(), 2 + 16);
        let occupied = |rows: &[[u32; 8]]| {
            rows[2..]
                .iter()
                .flatten()
                .map(|w| w.count_ones())
                .sum::<u32>()
        };
        assert_eq!(occupied(&full.rows), 2 * 16 * 16);
        let limited = grid::table(&lib, 64 + 511).unwrap();
        assert_eq!((limited.registered, limited.mesh_models), (1, 0));
        assert_eq!(limited.rows[0][7], 0);
        assert_eq!(limited.rows.len(), 2);
        assert!(grid::table(&lib, 63).is_none());
        lib.meshes[0].index_count += 6;
        lib.meshes[0].glass_count = 0;
        let roofed = grid::table(&lib, 64 + 512).unwrap();
        assert_eq!(occupied(&roofed.rows), 2 * 16 * 16 + 14 * 16);
        lib.indices[1] = 90;
        assert!(grid::table(&lib, 64 + 512).is_none());
    }

    #[test]
    fn lumen_software_vehicle_status_requires_available_volume_and_current_dispatch() {
        let mut status = Status::default();
        assert_eq!(status.json()["fallback"], "rt_gi_off");
        status.requested = true;
        assert_eq!(status.json()["fallback"], "ambient_volume_off");
        status.level = 1;
        assert_eq!(status.json()["fallback"], "ambient_not_attached");
        status.allocated = 1;
        assert_eq!(status.json()["fallback"], "software_overlay_not_allocated");
        status.stats.vehicle_overlay_bytes = 786432;
        assert_eq!(status.json()["fallback"], "agents_not_attached");
        status.agents = Some(0);
        assert_eq!(status.json()["fallback"], "no_road_vehicle_models");
        status.stats.vehicle_models = 4;
        status.mesh_models = 3;
        assert_eq!(status.json()["mesh_models"], 3);
        assert_eq!(status.json()["box_fallback_models"], 1);
        assert_eq!(status.json()["grid_bytes"], 3 * 512);
        assert_eq!(status.json()["fallback"], "agent_library_changed");
        status.compatible = true;
        assert_eq!(status.json()["available"], true);
        assert_eq!(status.json()["fallback"], "ambient_plane_loading");
        status.stats.plane_ready = true;
        assert_eq!(status.json()["fallback"], "no_live_agents");
        status.agents = Some(9);
        status.stats.vehicle_window_valid = Some(false);
        assert_eq!(status.json()["fallback"], "outside_vehicle_window_range");
        status.stats.vehicle_window_valid = Some(true);
        status.pending = true;
        assert_eq!(status.json()["fallback"], "awaiting_encode");
        status.pending = false;
        status.stats.vehicle_frames = 17;
        assert_eq!(status.json()["active"], false);
        status.stats.vehicle_active = true;
        status.stats.tiles_resident = 23;
        let active = status.json();
        assert_eq!(active["active"], true);
        assert!(active["fallback"].is_null());
        assert_eq!(active["volume"]["resident_tiles"], 23);
        assert_eq!(active["frames"], 17);
        assert_eq!(active["registered_models"], 4);
        assert_eq!(active["agent_instances"], 9);
        status.regional = true;
        assert_eq!(status.json()["fallback"], "regional_view");
        status.hardware = true;
        assert_eq!(status.json()["available"], false);
        assert_eq!(status.json()["fallback"], "hardware_queries_enabled");
        status.requested = false;
        assert_eq!(status.json()["active"], false);
    }

    #[test]
    fn lumen_software_vehicle_uses_opaque_bounds_and_valid_window() {
        let mut lib = fixture();
        assert_eq!(
            bounds(&lib, &lib.models[0]),
            Some([0., 1., 0., 1., 0.5, 1., 3., 0.])
        );
        assert_eq!(bounds(&lib, &lib.models[1]), None);
        lib.indices[1] = 99;
        assert_eq!(bounds(&lib, &lib.models[0]), None);
        assert_eq!(window(Vec3::ZERO).unwrap().0, [-16.; 2]);
        assert_eq!(window(Vec3::new(-0.1, 0., 32.)).unwrap().0, [-48., 16.]);
        assert!(window(Vec3::X * 16384.).is_none());
        assert!(window(Vec3::splat(f32::NAN)).is_none());
        assert_eq!(MASK_BYTES, 16384);
        let src = Pass::source();
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    #[ignore = "requires a real GPU device without ray queries enabled"]
    fn lumen_software_vehicle_gpu_follows_live_library_swaps() {
        let opts = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
        assert_ne!(ctx.info.backend, wgpu::Backend::Noop);
        assert!(!ctx.ray_query);
        let mut renderer = crate::pipeline_threads::defer(|| {
            crate::Renderer::from_parts(&ctx, &[], &[], &[], wgpu::TextureFormat::Rgba8UnormSrgb, 1)
        })
        .unwrap();
        let mut options = renderer.look.options;
        options.lighting.ambient_volume = 1;
        options.lighting.rt_gi = false;
        renderer.look.set_options(&ctx.device, options);
        assert!(!requested(&ctx, &renderer.look));
        options.lighting.rt_gi = true;
        renderer.look.set_options(&ctx.device, options);
        assert!(requested(&ctx, &renderer.look));

        let car = |height, radius| {
            let mut lib = crate::agents_swap_test::library(height);
            lib.models[0].wheel_radius = radius;
            lib.vertices[2].pos[2] = 1.;
            lib
        };
        let current = |r: &crate::Renderer| {
            let v = r.ambient.vehicles.get().unwrap().clone();
            assert!(v.matches(r.agents.get().unwrap().sky_buffers().0));
            assert!(!v.pending());
            v
        };
        crate::pipeline_threads::defer(|| renderer.attach_agents(&ctx, &car(1., 0.3))).unwrap();
        let first = current(&renderer);
        assert_eq!(first.mesh_models, 1);
        let mut imported =
            crate::pipeline_threads::defer(|| renderer.agents_set(&ctx, &car(2., 0.4), 0)).unwrap();
        // Preparing a replacement must not affect the still-displayed model.
        assert_eq!(current(&renderer).bodies, first.bodies);
        first.pending.store(1, Ordering::Relaxed);
        assert!(renderer.swap_agents(&mut imported));
        let replacement = current(&renderer);
        assert_ne!(replacement.bodies, first.bodies);
        assert!(!first.pending());
        assert!(renderer.swap_agents(&mut imported));
        assert_eq!(current(&renderer).bodies, first.bodies);

        let mut decoration =
            crate::pipeline_threads::defer(|| renderer.agents_set(&ctx, &car(1., 0.), 0)).unwrap();
        assert!(renderer.swap_agents(&mut decoration));
        assert!(renderer.ambient.vehicles.get().is_none());
        assert_eq!(renderer.ambient.stats().vehicle_models, 0);
        assert!(renderer.swap_agents(&mut decoration));
        assert_eq!(current(&renderer).bodies, first.bodies);
    }

    #[test]
    #[ignore = "requires a real GPU device without ray queries enabled"]
    fn lumen_software_vehicle_gpu_replaces_moved_rotated_and_retired_proxies() {
        use wgpu::BufferUsages as B;
        let opts = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
        let (d, q) = (&ctx.device, &ctx.queue);
        assert_ne!(ctx.info.backend, wgpu::Backend::Noop);
        assert!(
            !ctx.ray_query
                && !d
                    .features()
                    .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        );
        let texture = |width, depth, dimension, mip_level_count, format| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height: width,
                    depth_or_array_layers: depth,
                },
                mip_level_count,
                sample_count: 1,
                dimension,
                format,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let volume = texture(
            256,
            24,
            wgpu::TextureDimension::D3,
            2,
            wgpu::TextureFormat::Rgba8Snorm,
        );
        let plane = texture(
            16,
            1,
            wgpu::TextureDimension::D2,
            1,
            wgpu::TextureFormat::Rgba16Float,
        );
        let actors = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (2 * std::mem::size_of::<GpuAgent>()) as u64,
            usage: B::STORAGE | B::COPY_DST,
            mapped_at_creation: false,
        });
        use eo_agents::occupants::openings;
        let mut poses = vec![[0f32; 4]; openings::ROWS + 2];
        let bones = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&poses),
            usage: B::STORAGE | B::COPY_DST,
        });
        let vehicles = Vehicles::new(d, &actors, &fixture()).unwrap();
        assert_eq!(vehicles.registered, 1);
        vehicles
            .pass
            .get_or_init(|| Pass::new(d, &actors, &vehicles.bodies, &plane, &bones, true));
        assert_eq!(vehicles.mesh_models, 0);
        assert_eq!(vehicles.bytes(), MASK_BYTES + 16 + 64);
        let ambient = include_str!("ambient.wgsl");
        let func = &ambient[ambient.find("fn amb_vehicle_share(").unwrap()..];
        let mut src = String::from(&func[..func.find("\n}").unwrap() + 2]);
        src += r#"
const AMB_SHADER_LEVELS=2u;
const AMB_PLANE_CELL_M=8.;
const AMB_VOLUME_TEXELS=256u;
const AMB_OL_STREET=true;
struct Look { lx:array<vec4f,12> }
var<private> look:Look;
@group(0) @binding(0) var lx_ambient_volume:texture_3d<f32>;
@group(0) @binding(1) var sky_rep:sampler;
@group(0) @binding(2) var<storage,read_write> result:array<f32>;
@compute @workgroup_size(1)
fn sample_receivers() {
    look.lx[11]=vec4f(0.,0.,result[0],1./24.);
    let p=array<vec3f,5>(vec3f(.5,.5,.5),vec3f(6.5,.5,.5),vec3f(.5,3.5,.5),vec3f(2.5,1.5,.5),vec3f(64.5,.5,.5));
    for(var i=0u;i<5u;i++) { result[i]=amb_vehicle_share(p[i],0.); }
}
"#;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let reader = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("sample_receivers"),
            compilation_options: Default::default(),
            cache: None,
        });
        let saved = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 20,
            usage: B::STORAGE | B::COPY_SRC | B::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 20,
            usage: B::MAP_READ | B::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let view = volume.create_view(&Default::default());
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &reader.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: saved.as_entire_binding(),
                },
            ],
        });
        let frame = std::cell::Cell::new(1u64 << 32);
        let sample_pose = |vehicles: &Vehicles,
                           x: f32,
                           yaw: f32,
                           n: u32,
                           model: u32,
                           eye: Vec3,
                           clip_phase: f32,
                           clip: u32|
         -> [f32; 5] {
            let pass = vehicles
                .pass
                .get_or_init(|| Pass::new(d, &actors, &vehicles.bodies, &plane, &bones, true));
            let a = GpuAgent {
                model,
                pos: [x, 0., 0.5],
                scale: 1.,
                rot: glam::Quat::from_rotation_y(yaw).to_array(),
                clip_phase,
                clip,
                ..Default::default()
            };
            q.write_buffer(&actors, 0, bytemuck::cast_slice(&[a, a]));
            let (origin, tag) = window(eye).unwrap();
            pass.position(q, origin, [-64.; 2]);
            let tag = if n == 0 { 8. } else { tag };
            q.write_buffer(&saved, 0, bytemuck::bytes_of(&tag));
            let mut enc = d.create_command_encoder(&Default::default());
            vehicles.pending.store(n, Ordering::Relaxed);
            frame.set(frame.get() + 1);
            let revision = frame.get() / 2;
            let source = crate::cluster_draw::PresentedFrame {
                frame: frame.get(),
                revision: Some((0xabc, revision)),
            };
            assert_eq!(vehicles.encode(&mut enc, &volume, Some((q, source))), n > 0);
            if frame.get() % 2 == 0 {
                assert!(vehicles.coverage().is_none(), "old revision survived an edit");
            }
            assert!(!vehicles.pending());
            {
                let mut compute = enc.begin_compute_pass(&Default::default());
                compute.set_pipeline(&reader);
                compute.set_bind_group(0, &group, &[]);
                compute.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&saved, 0, &readback, 0, 20);
            q.submit([enc.finish()]);
            let out = bytemuck::pod_read_unaligned(&crate::read_mapped(&ctx, &readback).unwrap());
            if n == 0 {
                assert!(vehicles.coverage().is_none(), "stale mask after retirement");
            } else {
                let sample = vehicles.coverage().expect("resolved mask readback");
                assert_eq!(sample["source_revision"], format!("abc-{revision}"));
                assert_eq!(sample["source_frame"], frame.get());
                assert_eq!(sample["age_frames"], 0);
                assert_eq!(sample["agent_instances"], n);
                assert_eq!(sample["window_xz_m"], serde_json::json!(origin));
                let blocked = sample["blocked_sectors"].as_u64().unwrap();
                assert_eq!(blocked > 0, model == 0 && x < 64., "{sample}");
            }
            eprintln!("software vehicle x={x} yaw={yaw} n={n} model={model} sky={out:?}");
            out
        };
        let sample =
            |v: &Vehicles, x, yaw, n, model, eye| sample_pose(v, x, yaw, n, model, eye, 0., 0);
        let run = |x, yaw, n, model, eye| sample(&vehicles, x, yaw, n, model, eye);
        let first = run(0.5, 0., 1, 0, Vec3::ZERO);
        assert_eq!(first, [0., 1., 1., 1., 1.]);
        assert_eq!(run(0.5, 0., 2, 0, -Vec3::X), first);
        assert_eq!(
            run(0.5, std::f32::consts::FRAC_PI_2, 1, 0, Vec3::ZERO)[3],
            0.
        );
        let moved = run(6.5, 0., 1, 0, Vec3::ZERO);
        assert_eq!(&moved[..3], &[1., 0., 1.]);
        assert_eq!(run(6.5, 0., 0, 0, Vec3::ZERO), [1.; 5]);
        assert_eq!(run(0.5, 0., 1, 1, Vec3::ZERO), [1.; 5]);
        assert_eq!(run(64.5, 0., 1, 0, Vec3::ZERO), [1.; 5]);

        let mut lib = open_body();
        let open = Vehicles::new(d, &actors, &lib).unwrap();
        assert_eq!(open.mesh_models, 1);
        let through = sample(&open, 0.5, 0., 1, 0, Vec3::ZERO);
        let single = open.coverage().unwrap();
        assert_eq!(through[0], 1., "the center sees through the glazed roof");
        assert!(
            through[3] > 0. && through[3] < 1.,
            "only the rays towards the panel hit"
        );
        assert_eq!(open.bytes(), MASK_BYTES + 16 + 64 + 512);
        assert_eq!(
            sample(&open, 0.5, std::f32::consts::FRAC_PI_2, 1, 0, Vec3::ZERO)[3],
            1.
        );
        assert_eq!(sample(&open, 0.5, 0., 2, 0, Vec3::ZERO), through);
        let duplicate = open.coverage().unwrap();
        assert_eq!(duplicate["resolved_sha256"], single["resolved_sha256"]);
        assert_eq!(duplicate["blocked_sectors"], single["blocked_sectors"]);
        // A model ID must never index the appended surface rows.
        assert_eq!(sample(&open, 0.5, 0., 1, 2, Vec3::ZERO), [1.; 5]);

        let hinged = Vehicles::new(d, &actors, &moving_panels()).unwrap();
        let pose = |phase, clip| sample_pose(&hinged, 0.5, 0., 1, 0, Vec3::ZERO, phase, clip);
        assert_eq!(pose(0., 0), through);
        let closed_mask = hinged.coverage().unwrap()["resolved_sha256"].clone();
        let swung = pose(1., 0);
        assert_ne!(hinged.coverage().unwrap()["resolved_sha256"], closed_mask);
        assert_eq!(swung[3], 1., "the released opening still occludes");
        assert!(swung[1] < 1., "a ray passed through the moved thin panel");
        assert_eq!(
            pose(0., 0),
            through,
            "closing must retire the swung occupancy"
        );
        assert_eq!(hinged.coverage().unwrap()["resolved_sha256"], closed_mask);
        assert_eq!(pose(2., 0), through, "invalid phase uses the closed mesh");
        assert_eq!(hinged.bytes(), MASK_BYTES + 16 + 64 + 4 * 512 + 32);

        // The palette overrides the standalone hinge. The driver panel
        // stays closed while only the opposite panel translates.
        let place = 1u32 << openings::CLIP_SHIFT;
        assert_eq!(pose(1., place), through, "missing opening palette");
        for m in poses[1..=openings::ROWS].chunks_exact_mut(3) {
            m.copy_from_slice(&[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]);
        }
        poses[4][3] = 9.;
        poses.last_mut().unwrap()[2..].copy_from_slice(&[27041., 1.]);
        q.write_buffer(&bones, 0, bytemuck::cast_slice(&poses));
        let moved_panel = pose(1., place);
        assert!(moved_panel[1] < 1.);
        assert_eq!(
            moved_panel[3], through[3],
            "palette has priority over clip_phase"
        );
        assert_eq!(
            pose(1., place * (openings::CARS as u32 + 1)),
            through,
            "invalid place"
        );
        poses[4][0] = 0.;
        q.write_buffer(&bones, 0, bytemuck::cast_slice(&poses));
        assert_eq!(pose(1., place), through, "invalid rigid matrix");
        poses[4][0] = 1.;
        poses.last_mut().unwrap()[3] = 2.;
        q.write_buffer(&bones, 0, bytemuck::cast_slice(&poses));
        assert_eq!(pose(1., place), through, "palette overruns footer");
        assert_eq!(pose(1., 0), swung, "releasing palette restores the hinge");
        lib.meshes[0].index_count += 6;
        lib.meshes[0].glass_count = 0;
        let roofed = Vehicles::new(d, &actors, &lib).unwrap();
        assert_eq!(sample(&roofed, 0.5, 0., 1, 0, Vec3::ZERO)[0], 0.);
        assert_eq!(&sample(&roofed, 6.5, 0., 1, 0, Vec3::ZERO)[..2], &[1., 0.]);
        assert_eq!(sample(&roofed, 6.5, 0., 0, 0, Vec3::ZERO), [1.; 5]);
    }
}
