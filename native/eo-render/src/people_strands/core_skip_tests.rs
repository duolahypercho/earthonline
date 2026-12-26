//! The measured core draw on the GPU with the real shader, either side of the
//! distance at which its fragments die and at which `--strand-core-skip` drops it.
use super::*;
use crate::look::LookInit;
use crate::{GpuContext, GpuOptions, read_mapped};
use wgpu::util::DeviceExt;

pub(super) const SIZE: (u32, u32) = (1920, 1080);
const RADIUS_MM: f32 = 0.1;
/// How far the synthetic knots sit from the head centre towards the camera:
/// just inside `MEASURED_KNOT_REACH`, far outside the pinned groom's 0.214 m.
const KNOT_OFFSET: f32 = 0.44;
/// Nearer than the game camera's plane, which at 0.5 m would clip every shaft
/// wide enough to survive before the coverage test sees it.
const CLOSE_NEAR: f32 = 0.05;

#[test]
fn core_skip_bound_needs_a_positive_distance_and_a_finite_radius() {
    let f = 1107.0;
    assert!(measured_core_is_empty(1.5, 1.0, RADIUS_MM, f));
    assert!(!measured_core_is_empty(0.5, 1.0, RADIUS_MM, f));
    // The camera inside the knot reach, and a larger head reaching further.
    assert!(!measured_core_is_empty(0.3, 1.0, 1e-9, f));
    assert!(measured_core_is_empty(0.8, 1.0, RADIUS_MM, f));
    assert!(!measured_core_is_empty(0.8, 1.6, RADIUS_MM, f));
    // A longer lens keeps the draw further out.
    assert!(!measured_core_is_empty(1.5, 1.0, RADIUS_MM, f * 8.0));
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(!measured_core_is_empty(bad, 1.0, RADIUS_MM, f) || bad.is_infinite());
        assert!(!measured_core_is_empty(1.5, 1.0, bad, f));
        assert!(!measured_core_is_empty(1.5, 1.0, RADIUS_MM, bad));
    }
    assert!(accepts("--strand-core-skip") && accepts("--no-strand-core-skip") && !accepts("--strand-core"));
}

/// Stand-ins for the hero resources of bind group 0, typed from the shader
/// itself; the strand buffers that decide coverage are the real ones.
fn hero_group(d: &wgpu::Device, source: &str) -> (wgpu::BindGroupLayout, Vec<(u32, Stand)>) {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let mut entries = Vec::new();
    let mut stands = Vec::new();
    for (_, var) in module.global_variables.iter() {
        let Some(bound) = var.binding.filter(|b| b.group == 0) else { continue };
        let name = var.name.as_deref().unwrap_or("");
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let (ty, stand) = match (var.space, &module.types[var.ty].inner) {
            (naga::AddressSpace::Uniform, _) => (buffer(wgpu::BufferBindingType::Uniform), Stand::Buffer),
            (naga::AddressSpace::Storage { .. }, _) => (buffer(wgpu::BufferBindingType::Storage { read_only: true }), Stand::Buffer),
            (_, naga::TypeInner::Sampler { comparison }) => {
                let kind = if *comparison { wgpu::SamplerBindingType::Comparison } else { wgpu::SamplerBindingType::Filtering };
                (wgpu::BindingType::Sampler(kind), Stand::Sampler)
            }
            (_, naga::TypeInner::Image { dim, arrayed, class }) => {
                assert_eq!(*dim, naga::ImageDimension::D2, "{name}");
                let depth = matches!(class, naga::ImageClass::Depth { .. });
                let view_dimension = if *arrayed { wgpu::TextureViewDimension::D2Array } else { wgpu::TextureViewDimension::D2 };
                let sample_type = if depth { wgpu::TextureSampleType::Depth } else { wgpu::TextureSampleType::Float { filterable: true } };
                (wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false }, Stand::Texture(depth, view_dimension))
            }
            other => panic!("unexpected hero binding {name}: {other:?}"),
        };
        let visibility = if name == "hframe" || name == "h_instances" { wgpu::ShaderStages::VERTEX_FRAGMENT } else { wgpu::ShaderStages::FRAGMENT };
        entries.push(wgpu::BindGroupLayoutEntry { binding: bound.binding, visibility, ty, count: None });
        stands.push((bound.binding, stand));
    }
    (d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries }), stands)
}

enum Stand {
    Buffer,
    Sampler,
    Texture(bool, wgpu::TextureViewDimension),
}

pub(super) struct Rig {
    pub(super) ctx: GpuContext,
    pub(super) look: LookGpu,
    pub(super) strands: PeopleStrandsGpu,
    pub(super) hero_bgl: wgpu::BindGroupLayout,
    pub(super) hero_bg: wgpu::BindGroup,
    pub(super) frame: wgpu::Buffer,
    pub(super) color: wgpu::Texture,
    pub(super) depth: wgpu::Texture,
}

struct Picture {
    covered: usize,
    color: Vec<u8>,
    depth: Vec<u8>,
}

pub(super) const HEAD: Vec3 = Vec3::new(0.0, 1.6, 0.0);

impl Rig {
    pub(super) fn new() -> Option<Self> {
        Self::with_actor(instance())
    }

    fn with_actor(actor: HeroInstanceData) -> Option<Self> {
        let opt = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opt), None, opt) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP strand core skip GPU test: {e}");
                return None;
            }
            Err(e) => panic!("GPU context: {e}"),
        };
        let d = &ctx.device;
        let storage = |contents: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let empty = storage(&[0; 256]);
        let look = LookGpu::new(d, LookInit {
            object_buf: &empty,
            group_buf: &empty,
            object_count: 1,
            compact: false,
            counts: None,
            bounded: false,
            output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            sample_count: 1,
            debug_ids: false,
            vertex_stride: 20,
        });
        // One root triangle at the head centre with the identity frame, so a
        // knot's local offset is its world offset.
        let mut skinned = [[0f32; 20]; 3];
        for (v, p) in skinned.iter_mut().zip([HEAD, HEAD + Vec3::X, HEAD + Vec3::Y]) {
            v[..3].copy_from_slice(&p.to_array());
        }
        let hero_out = storage(bytemuck::cast_slice(&skinned));
        let indices = storage(bytemuck::cast_slice(&[0u32, 1, 2]));
        let instance = storage(bytemuck::bytes_of(&actor));
        let features = HeroPeopleFeatures::ALL;
        let (bgl, stands) = hero_group(d, &draw_shader_source(features, false));
        let strands = PeopleStrandsGpu::new(d, &ctx.queue, features, &bgl, look.main_bind_group_layout(),
            &hero_out, &indices, &instance, 1, false, true, false);
        strands.upload_grooms(d, &ctx.queue, &[groom()]);

        let frame = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let zero = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 65536,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let texture = |format, layers| d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let flat = texture(wgpu::TextureFormat::Rgba8Unorm, 1);
        let flat_depth = texture(wgpu::TextureFormat::Depth32Float, 1);
        let views: Vec<(u32, wgpu::TextureView)> = stands.iter().filter_map(|(binding, stand)| {
            let Stand::Texture(depth, dimension) = stand else { return None };
            let source = if *depth { &flat_depth } else { &flat };
            Some((*binding, source.create_view(&wgpu::TextureViewDescriptor { dimension: Some(*dimension), ..Default::default() })))
        }).collect();
        let linear = d.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let compare = d.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::Less),
            ..Default::default()
        });
        let entries: Vec<wgpu::BindGroupEntry> = stands.iter().map(|(binding, stand)| {
            let resource = match (*binding, stand) {
                (0, _) => frame.as_entire_binding(),
                (1, _) => instance.as_entire_binding(),
                (26, _) => wgpu::BindingResource::TextureView(&strands.dom_depth_view),
                (27, _) => wgpu::BindingResource::TextureView(&strands.dom_slab_view),
                (28, _) => strands.dom_u_buf.as_entire_binding(),
                (_, Stand::Buffer) => zero.as_entire_binding(),
                (16, Stand::Sampler) | (15, Stand::Sampler) => wgpu::BindingResource::Sampler(&linear),
                (_, Stand::Sampler) => wgpu::BindingResource::Sampler(&compare),
                (_, Stand::Texture(..)) => wgpu::BindingResource::TextureView(&views.iter().find(|v| v.0 == *binding).unwrap().1),
            };
            wgpu::BindGroupEntry { binding: *binding, resource }
        }).collect();
        let hero_bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bgl, entries: &entries });

        let target = |format, more| d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING | more,
            view_formats: &[],
        });
        let color = target(HDR_FORMAT, wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_DST);
        let depth = target(DEPTH_FORMAT, wgpu::TextureUsages::empty());
        Some(Self { ctx, look, strands, hero_bgl: bgl, hero_bg, frame, color, depth })
    }

    /// Prepares the frame for a camera `distance` from the head centre.
    /// Returns whether the preparation marked the core draw empty.
    fn prepare(&self, distance: f32) -> bool {
        self.prepare_near(distance, CLOSE_NEAR)
    }

    pub(super) fn prepare_near(&self, distance: f32, near: f32) -> bool {
        let q = &self.ctx.queue;
        let mut cam = Camera::new(HEAD + Vec3::Z * distance, 0.0, 0.0, SIZE.0 as f32 / SIZE.1 as f32);
        cam.near = near;
        let mut hframe = [0f32; 20];
        hframe[..16].copy_from_slice(&cam.view_proj().to_cols_array());
        hframe[16..19].copy_from_slice(&cam.eye.to_array());
        q.write_buffer(&self.frame, 0, bytemuck::cast_slice(&hframe));
        self.look.update(q, &cam, 0.0);
        let job = HeroStrandInstance { hero_slot: 0, face_first_index: 0, groom_id: 0, ..Default::default() };
        self.strands.prepare_frame(q, &cam, Vec3::new(0.3, 0.9, 0.3), [0.0; 3], 0.0, 1.0 / 60.0, SIZE.1,
            [0.0; 2], &[instance()], &[0], &[job], &[Some(HEAD)]);
        let st = self.strands.state.lock().unwrap();
        assert_eq!(st.measured_dom_slot, Some(0), "the measured path is not live");
        let [draw] = st.active_draws.as_slice() else { panic!("expected one measured draw") };
        draw.core_empty
    }

    fn draw(&self, skip_empty: bool) -> Picture {
        self.draw_with(|pass| self.strands.draw_core_with(pass, &self.hero_bg, &self.look, false, skip_empty))
    }

    fn draw_with(&self, render: impl FnOnce(&mut wgpu::RenderPass<'_>)) -> Picture {
        let d = &self.ctx.device;
        let mut enc = d.create_command_encoder(&Default::default());
        self.strands.encode_sim_and_dom(&mut enc);
        {
            let color = self.color.create_view(&Default::default());
            let depth = self.depth.create_view(&Default::default());
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            render(&mut pass);
        }
        let stage = |bytes: u32| d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(bytes) * u64::from(SIZE.0 * SIZE.1),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (color, depth) = (stage(8), stage(4));
        for (texture, buffer, bytes, aspect) in [
            (&self.color, &color, 8, wgpu::TextureAspect::All),
            (&self.depth, &depth, 4, wgpu::TextureAspect::DepthOnly),
        ] {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect },
                wgpu::TexelCopyBufferInfo {
                    buffer,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE.0 * bytes), rows_per_image: Some(SIZE.1) },
                },
                texture.size(),
            );
        }
        self.ctx.queue.submit([enc.finish()]);
        let color = read_mapped(&self.ctx, &color).unwrap();
        let depth = read_mapped(&self.ctx, &depth).unwrap();
        // A surviving core fragment writes alpha 1 over the cleared 0.
        let covered = color.chunks_exact(8).filter(|p| p[6..8] != [0, 0]).count();
        Picture { covered, color, depth }
    }
}

fn instance() -> HeroInstanceData {
    HeroInstanceData { pos_scale: [0.0, 0.0, 0.0, 1.0], rot: [0.0, 0.0, 0.0, 1.0], ..bytemuck::Zeroable::zeroed() }
}

/// Fifty slanted curves, so shafts cross the pixel grid at every phase.
fn groom() -> StrandGroomInput {
    let curves = 50;
    let strand = EoHairStrand { bary_u: 1.0, root_radius: 0.0001, tip_radius: 0.0001, stiffness: 1.0, ..Default::default() };
    StrandGroomInput {
        kind: STRAND_KIND_SCALP,
        flags: 3,
        verts_per_strand: 16,
        default_color_lin: [0.1; 3],
        strands: vec![strand; curves],
        control_verts: (0..curves * 16).map(|i| {
            let (curve, k) = ((i / 16) as f32, (i % 16) as f32);
            [(curve - 24.5) * 0.0004 + k / 15.0 * 0.001, -0.015 + 0.002 * k, KNOT_OFFSET, RADIUS_MM]
        }).collect(),
    }
}

#[test]
fn measured_core_draw_gpu_is_empty_wherever_it_is_skipped() {
    let Some(rig) = Rig::new() else { return };
    let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let focal = 0.5 * SIZE.1 as f32 / (cam.fov_y_deg.to_radians() * 0.5).tan();
    // The head distance that puts the knots' radius at `px` pixels.
    let at_radius = |px: f32| KNOT_OFFSET + RADIUS_MM * 0.001 * focal / px;

    // Coverage is at most twice the radius and the core keeps it from 0.99.
    assert!(!rig.prepare(at_radius(0.51)));
    let near = rig.draw(true);
    assert!(near.covered > 0, "the test cannot see surviving core fragments");
    assert!(!rig.prepare(at_radius(0.48)));
    assert_eq!(rig.draw(false).covered, 0);

    // The game's own near plane removes even the surviving shafts.
    rig.prepare_near(at_radius(0.51), crate::camera::GAME_NEAR_M);
    assert_eq!(rig.draw(false).covered, 0);

    // The distance at which the switch starts to drop the draw.
    let gate = MEASURED_KNOT_REACH + 2.0 * RADIUS_MM * 0.001 * focal / CORE_SKIP_MAX_COVERAGE;
    assert!(!rig.prepare(gate - 0.002));
    assert_eq!(rig.draw(false).covered, 0);
    for distance in [gate + 0.002, 1.0, 3.0] {
        assert!(rig.prepare(distance), "not marked empty at {distance} m");
        let drawn = rig.draw(false);
        let skipped = rig.draw(true);
        assert_eq!(drawn.covered, 0, "the skipped draw would have produced fragments at {distance} m");
        assert!(drawn.color == skipped.color && drawn.depth == skipped.depth, "targets differ at {distance} m");
    }
    eprintln!("strand core skip: {} pixels survive at 0.51 px radius, 0 at 0.48 px; gate at {gate:.3} m", near.covered);
}

#[test]
fn measured_portrait_core_and_fringe_match_in_both_draw_orders() {
    let mut actor = instance();
    actor.rig_info[1] = crate::people_hero::HERO_JOB_PORTRAIT;
    let Some(rig) = Rig::with_actor(actor) else { return };
    let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let focal = 0.5 * SIZE.1 as f32 / (cam.fov_y_deg.to_radians() * 0.5).tan();

    // The parallel shafts are separated by more than their supports. They
    // cannot change blend order, even when submitted as four sections each.
    for (radius, expects_core) in [(0.48, false), (0.51, true)] {
        rig.prepare(KNOT_OFFSET + RADIUS_MM * 0.001 * focal / radius);
        let core = rig.draw(false);
        assert_eq!(core.covered > 0, expects_core);
        let both = || rig.draw_with(|pass| {
            rig.strands.draw_core_with(pass, &rig.hero_bg, &rig.look, false, false);
            rig.strands.draw_resolved(pass, &rig.hero_bg, &rig.look, None);
        });
        assert!(rig.strands.state.lock().unwrap().active_draws[0].ordered);
        let ordered = both();
        rig.strands.state.lock().unwrap().active_draws[0].ordered = false;
        let unordered = both();
        assert!(ordered.color == unordered.color && ordered.depth == unordered.depth, "radius {radius}");
        assert!(ordered.depth == core.depth, "the fringe wrote depth");
        assert!(ordered.color != core.color, "the fringe contributed no light");
        for (opaque, combined) in core.color.chunks_exact(8).zip(ordered.color.chunks_exact(8)) {
            if opaque[6..8] != [0, 0] {
                assert_eq!(opaque, combined, "the fringe shaded a core sample");
            }
        }
    }
}

/// What a compute port of the resolved scalp fragment has to bind, and that
/// nothing in the module depends on pixel derivatives.
#[test]
fn resolved_scalp_fragment_takes_no_derivatives() {
    use wgpu::naga;
    let source = draw_shader_source(HeroPeopleFeatures::ALL, false);
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap();
    let functions = module.functions.iter().map(|f| f.1).chain(module.entry_points.iter().map(|e| &e.function));
    for function in functions {
        for (_, expression) in function.expressions.iter() {
            let implicit = matches!(expression, naga::Expression::Derivative { .. }
                | naga::Expression::ImageSample { level: naga::SampleLevel::Auto | naga::SampleLevel::Bias(_), .. });
            assert!(!implicit, "derivative in {:?}", function.name);
        }
    }
    let entry = module.entry_points.iter().position(|e| e.name == "strand_fringe_fs").unwrap();
    let usage = info.get_entry_point(entry);
    let mut used: Vec<(u32, u32, String)> = module.global_variables.iter()
        .filter(|(id, _)| !usage[*id].is_empty())
        .filter_map(|(_, v)| v.binding.map(|b| (b.group, b.binding, v.name.clone().unwrap_or_default())))
        .collect();
    used.sort();
    eprintln!("strand_fringe_fs bindings: {used:?}");
}
