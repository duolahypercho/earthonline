//! Sun shadows past the cascades (`LightingOptions::far_shadows`: 1 one
//! ring, 2 two rings): a cached depth map a ring, sampled past the cascades
//! through group 1 binding 12 (`LookGpu::set_far_shadow_map`), its fits and
//! params in `Look.lx[LX_FAR_SHADOW_VP..=LX_FAR_SHADOW_PARAMS]` (far_shadow.wgsl).
//!
//! Rings (eo-look `shadow::fit_far_ring`): ring 1 is 2 km across round a
//! street-level eye and grows with its height (`far_ring_radius`: about 6.7
//! times the height, up to the far plane), ring 2 (hyper) reaches the far
//! plane; each a `FAR_MAP_SIZE`
//! square Depth16 map fitted in light space (across the sun the disc's
//! diameter, up the light's frame the disc foreshortened plus the scene's
//! heights), its centre snapped to whole texels.
//!
//! Each ring has two layers: the front, which the frame samples, and the
//! back, which a redraw fills one tile a frame (`TILES` x `TILES` scissored
//! tiles, each culled to its own part of the box) and which becomes the front
//! once its last tile is drawn. A ring is redrawn only when the key light has
//! turned `SUN_TURN_DEG` from its fit or the camera has moved `RECENTRE_SHARE`
//! of the ring's radius from it; otherwise the front is kept frame after
//! frame. At most one tile is drawn a frame (ring 1 first).
//!
//! Casters (far_shadow_cull.wgsl): each building once, as its footprint prism
//! or, while the far layer holds it, its cell's mesh (hlod_far_shadow.wgsl,
//! the far layer's vertex layout); the terrain as the camera draws it; the
//! grade-separated roads' concrete at its coarse level; landmarks' far items.
//! Far trees and the far shore do not cast, but for the far trees' impostors
//! (`--tree-impostors`, tree_impostors_shadow.wgsl). The casters' depth gets a
//! slope-scaled bias in the rasterizer (`CASTER_SLOPE_SCALE`), the receivers
//! a normal offset and a pull-back (eo-look `recommend_bias` at the ring's
//! texel).
//!
//! Only the scheduled tile is culled. On adapters with emulated draw
//! counts, delayed feedback can report an incomplete tile while another
//! tile is being drawn. Retry that ring with the updated draw bounds.
//! The far map passes are timed in `lighting::Q_FAR_SHADOW`.
//!
//! (`--bounce-color`, `ShaderFeatures::bounce_color`) Ring 1 is also a
//! reflective shadow map's flux layer (Dachsbacher and Stamminger, I3D 2005):
//! an `ALBEDO_FORMAT` layer beside each of its two depth layers, written in
//! the same tile passes by colour variants of its casters' pipelines
//! (far_shadow_albedo.wgsl, hlod_far_shadow.wgsl's and
//! tree_impostors_shadow.wgsl's albedo entry points), each texel the diffuse
//! albedo of the surface the sun meets there. The sun bounce's gather reads it
//! (look.rs `set_far_albedo_map`, surfaces_ao_sun.wgsl) in place of the walls'
//! constant. Ring 2 stays depth only. Without the feature compiled in nothing
//! of it is made and ring 1 draws as before.

use crate::camera::Camera;
use crate::lighting::{self, Ts};
use crate::look::{LX_FAR_SHADOW_PARAMS, LX_FAR_SHADOW_VP};
use eo_look::shadow::{self as fit, FarRing};
/// The maps' size and the rings' radii (eo-look `shadow`).
pub use eo_look::shadow::{FAR_MAP_SIZE, FAR_RING_RADIUS_M};
use std::sync::{Mutex, OnceLock};

/// The lookup (look_light.wgsl `lk_shadow` and water.wgsl `w_shadow` call it).
pub const WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("far_shadow.wgsl"));
const CULL_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("far_shadow_cull.wgsl"));
const CELL_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("hlod_far_shadow.wgsl"));
const OBJECT_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("look_shadow_draw.wgsl"));
/// (`--bounce-color`) the objects' albedo entry points, appended to `OBJECT_WGSL`.
const ALBEDO_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("far_shadow_albedo.wgsl"));

/// The maps' depth format (the cascades', 16-bit: 8 km of light-space depth in
/// steps under 0.2 m against texels of 0.2-2 m and their bias).
pub const FORMAT: wgpu::TextureFormat = crate::look::SHADOW_FORMAT;
/// (`--bounce-color`) Ring 1's albedo layer: linear albedo stored as sRGB bytes
/// (the hardware encodes on write and decodes on read: steps under 1 % of the
/// value from 0.05 up), alpha 1 where the caster knew its albedo, 0 cleared.
pub const ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// (`--bounce-color`) Whether ring 1's albedo layer is compiled in (`// sf:BOUNCE_COLOR+`:
/// the feature with the sun bounce that reads it).
pub fn albedo_compiled() -> bool {
    let f = crate::look::shader_features();
    f.bounce_color && f.sun_bounce
}

/// (`--bounce-color`) The constants the casters' albedo shaders read (eo-look `sun_bounce`).
pub fn albedo_constants() -> String {
    let p = eo_look::sun_bounce::PANE_ALBEDO;
    format!("\nconst FA_PANE_ALBEDO: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n", p[0], p[1], p[2])
}

/// (`--bounce-color`) The objects' module with its albedo entry points (`shadow_albedo_vs`, `shadow_albedo_fs`).
pub fn object_albedo_source() -> String {
    format!("{OBJECT_WGSL}\n{}{ALBEDO_WGSL}", albedo_constants())
}

/// The far layer's cells' module: with `--bounce-color` compiled in its albedo
/// entry points too (`// sf:BOUNCE_COLOR+`); without, the file as it was.
pub fn cell_source() -> String {
    let src = crate::look::sf_select(&CELL_WGSL);
    if albedo_compiled() { format!("{}{src}", albedo_constants()) } else { src }
}

/// (`--bounce-color`) Ring 1's albedo layers and the casters' colour pipelines.
struct Albedo {
    map: wgpu::Texture,
    /// One view a layer of ring 1 (its depth layers' indices, 0 and 1).
    layers: Vec<wgpu::TextureView>,
    objects_bg: wgpu::BindGroup,
}
/// A redraw's tiles a side: `SLICES` frames a map.
pub const TILES: u32 = 2;
pub const SLICES: u32 = TILES * TILES;
/// A ring is redrawn once the key light has turned this far from its fit
/// (degrees; at the clock's pace about every 12 s). A 50 m building's shadow
/// tip at a 10 degree sun moves 1.4 m when the new map takes over.
pub const SUN_TURN_DEG: f64 = 0.05;
/// ... or the camera has moved this share of the ring's radius on the ground
/// (the texel grid stays put under a still sun, so only the ring's edge moves).
pub const RECENTRE_SHARE: f64 = 0.125;
/// A redraw under way starts again from this frame's fit when its own fit is
/// this far out (a cut, a clock jump): a share of the radius, degrees.
pub const RESTART_SHARE: f64 = 0.5;
pub const RESTART_TURN_DEG: f64 = 2.0;
/// A ring fades out with the ground distance from the eye, from this share of
/// its fade-out distance ((1 - RECENTRE_SHARE) x its radius: 875 m for the
/// 1 km ring) to all of it, to the next ring or to unshadowed: a long, soft
/// end with no line, which moves with the eye (no step when the map is
/// redrawn round a new centre).
pub const FADE_START_SHARE: f32 = 0.6;
/// The edge fade of a ring's box, a share of its map's uv (a safety net past the radial fade).
pub const EDGE_FADE_UV: f32 = 0.02;
/// The lookup's tap offset, texels (four bilinear compares: a 4 x 4 texel tent).
pub const TAP_TEXELS: f32 = 1.0;
/// The casters' slope-scaled depth bias (wgpu `DepthBiasState`, in depth
/// slopes a texel) and its clamp (depth units; 0.003 of the 6-15 km range).
pub const CASTER_SLOPE_SCALE: f32 = 2.0;
pub const CASTER_BIAS_CLAMP: f32 = 0.003;
const SLOT: u64 = 256;
/// Counter words: per ring object commands, object triangles, cell commands, cell triangles.
const COUNTER_WORDS: u64 = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CullParams {
    planes: [[f32; 4]; 6],
    cam: [f32; 4],
    object_count: u32,
    compact: u32,
    cell_count: u32,
    ring: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct View {
    view_proj: [[f32; 4]; 4],
    copy_step: [f32; 4],
}

/// What the far maps did since they were attached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FarStats {
    /// Redraws started (a ring's fit went stale), finished (its back became the front), tiles drawn.
    pub redraws_started: u64,
    pub maps_completed: u64,
    pub tiles_drawn: u64,
    /// Redraws started because of the sun, the camera, a first fit, an overflow of the emulated lists.
    pub for_sun: u64,
    pub for_camera: u64,
    pub for_first: u64,
    pub for_overflow: u64,
    /// Redraws for changed or newly available far tree casters.
    pub for_trees: u64,
}

#[derive(Clone, Copy, Default)]
struct Ring {
    /// The fit the frame samples and its layer.
    front: Option<(FarRing, u32)>,
    /// A redraw under way: its fit, the next tile, its layer.
    back: Option<(FarRing, u32, u32)>,
    /// A delayed count exceeded the number of draws issued for a tile.
    retry: bool,
    /// Object and cell counts needed to complete the replacement map.
    retry_floor: [u32; 2],
    /// Tree updates can arrive every frame. Finish a current pass before
    /// applying the latest revision so a moving camera cannot starve it.
    trees_dirty: bool,
}

#[derive(Clone, Copy)]
struct Plan {
    ring: usize,
    tile: u32,
    layer: u32,
    rect: [u32; 4],
    /// the tile's cull box (shadow_bounds.rs).
    planes: [[f32; 4]; 6],
}

#[derive(Default)]
struct State {
    rings: [Ring; 2],
    /// What the coming encode culls and draws (set by `update`; None = idle frame, zero work).
    plan: Option<Plan>,
    frozen: bool,
    stats: FarStats,
}

impl State {
    fn refresh(&mut self, k: usize, now: FarRing, to_sun: [f64; 3]) {
        if self.frozen {
            return;
        }
        let was = self.stats;
        let ring = &mut self.rings[k];
        if ring.retry {
            // The first tile clears the back layer. Leave the sampled front
            // untouched and redo every tile, including the incomplete one.
            self.stats.for_overflow += 1;
        } else if let Some((b, _, _)) = ring.back {
            if b.moved_m(now.eye) <= RESTART_SHARE * now.radius && b.sun_turn_deg(to_sun) <= RESTART_TURN_DEG && b.radius == now.radius {
                return;
            }
        } else {
            match ring.front {
                None => self.stats.for_first += 1,
                Some(_) if ring.trees_dirty => self.stats.for_trees += 1,
                Some((f, _)) if f.sun_turn_deg(to_sun) > SUN_TURN_DEG => self.stats.for_sun += 1,
                Some((f, _)) if f.moved_m(now.eye) > RECENTRE_SHARE * now.radius || f.radius != now.radius => self.stats.for_camera += 1,
                _ => return,
            }
        }
        let layer = ring.front.map_or(2 * k as u32, |(_, layer)| layer ^ 1);
        ring.back = Some((now, 0, layer));
        ring.retry = false;
        ring.trees_dirty = false;
        self.stats.redraws_started += 1;
        let s = &self.stats;
        let cause = if s.for_overflow > was.for_overflow {
            "list overflow"
        } else if s.for_first > was.for_first {
            "first map"
        } else if s.for_trees > was.for_trees {
            "tree casters"
        } else if s.for_sun > was.for_sun {
            "sun turned"
        } else if s.for_camera > was.for_camera {
            "camera moved"
        } else {
            "restarted under way"
        };
        crate::cache_log::note("far_sun_maps", cause, u64::from(TILES * TILES));
    }
}

struct Res {
    rings: usize,
    _map: wgpu::Texture,
    layers: Vec<wgpu::TextureView>,
    cull_buf: wgpu::Buffer,
    view_buf: wgpu::Buffer,
    draws: wgpu::Buffer,
    cell_draws: wgpu::Buffer,
    counts: wgpu::Buffer,
    /// One count-emulation entry per ring (`far-shadow-0`, `far-shadow-1`), activated
    /// only on frames when that ring draws a tile so idle rings do zero clears/culls/readbacks
    /// and never inflate bounds with whole-box (4-tile) counts.
    lists: Vec<crate::counted::CountedLists>,
    cull_bgl: wgpu::BindGroupLayout,
    obj_bgl: wgpu::BindGroupLayout,
    pipes: FarPipes,
    depth_bg: wgpu::BindGroup,
    cell_bgl: wgpu::BindGroupLayout,
    /// (`--bounce-color`) ring 1's albedo layers and the casters' colour pipelines.
    albedo: Option<Albedo>,
    dummy: wgpu::Buffer,
    /// The cull's bind group and the cells' depth bind group, made for the far layer as it is (attached or not).
    binds: Mutex<Option<(bool, wgpu::BindGroup, Option<wgpu::BindGroup>)>>,
    object_count: u32,
    compact: bool,
    bytes: u64,
}

pub struct FarShadowGpu {
    device: wgpu::Device,
    /// The scene's lowest and highest point (the rings' receivers and the casters' reach).
    scene_y: (f32, f32),
    res: OnceLock<Res>,
    state: Mutex<State>,
}

/// The rings' height range: the lowest ground to the highest point of anything
/// drawn (the rings' receivers reach from the one to the other, and a caster's
/// reach toward the sun is the difference over the sun's altitude). The
/// terrain's lowest point is the floor (the sea floor included; every object's
/// when there is no terrain): what lies under the ground (a station's halls, a
/// tunnel, or a part a model put kilometres down by mistake) has no sun to
/// shadow, while the floor sets ring 0's radius by the eye's height over it.
/// On 2026-12-09 a station model's escalator joints at y -1704 m made every
/// view from the air take the far plane's ring, and the city's far shadows
/// faded; the city's own floor is the bay's, about -116 m.
pub fn scene_heights(objects: &[crate::scene::GpuObject]) -> (f32, f32) {
    let terrain = crate::scene::ObjectKind::Terrain as u32;
    let (mut lo, mut hi, mut ground) = (f32::MAX, f32::MIN, f32::MAX);
    for o in objects.iter().filter(|o| o.index_count > 0) {
        lo = lo.min(o.min[1]);
        hi = hi.max(o.max[1]);
        if o.object_kind() == terrain {
            ground = ground.min(o.min[1]);
        }
    }
    if lo > hi {
        return (0.0, 1.0);
    }
    let lo = if ground <= hi { ground } else { lo };
    (lo, hi)
}

/// The far shadow's pipelines: the culls, the depth passes of the objects and the far layer's
/// cells and (`--bounce-color`) their colour twins; made from the WGSL in force (`attach`, and
/// again in the resident lab: `lab_pipes_build`).
pub(crate) struct FarPipes {
    cull_objects: wgpu::ComputePipeline,
    cull_cells: wgpu::ComputePipeline,
    depth_objects: wgpu::RenderPipeline,
    depth_cells: wgpu::RenderPipeline,
    /// the objects' and the cells' colour pipelines.
    albedo: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
}

fn far_pipes(d: &wgpu::Device, cull_bgl: &wgpu::BindGroupLayout, obj_bgl: &wgpu::BindGroupLayout, cell_bgl: &wgpu::BindGroupLayout, a_bgl: Option<&wgpu::BindGroupLayout>) -> FarPipes {
    let cull_src = format!("{CULL_WGSL}\nconst FAR_MAX_CELLS: u32 = {}u;\n", crate::hlod::MAX_CELLS);
    let cull_module = crate::pipeline_threads::module(d, Some("far_shadow_cull.wgsl"), &cull_src);
    let cull_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far-shadow-cull-layout"), bind_group_layouts: &[Some(cull_bgl)], immediate_size: 0 });
    let compute = |entry: &str| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&cull_layout), module: &cull_module, entry_point: Some(entry), compilation_options: Default::default(), cache: None })
    };
    let (cull_objects, cull_cells) = (compute("far_cull_objects"), compute("far_cull_cells"));
    let bias = wgpu::DepthBiasState { constant: 0, slope_scale: CASTER_SLOPE_SCALE, clamp: CASTER_BIAS_CLAMP };
    let depth_state = wgpu::DepthStencilState { format: FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias };
    let obj_module = crate::pipeline_threads::module(d, Some("look_shadow_draw.wgsl (far)"), &OBJECT_WGSL);
    let obj_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far-shadow-depth-layout"), bind_group_layouts: &[Some(obj_bgl)], immediate_size: 0 });
    let pos_only = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 }];
    let depth_pipeline = |label: &str, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str, stride: u64, attrs: &[wgpu::VertexAttribute]| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState { module, entry_point: Some(entry), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: attrs })] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(depth_state.clone()),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        })
    };
    let depth_objects = depth_pipeline("far-shadow-depth", &obj_layout, &obj_module, "shadow_vs", std::mem::size_of::<crate::scene::Vertex>() as u64, &pos_only);
    let cell_module = crate::pipeline_threads::module(d, Some("hlod_far_shadow.wgsl"), &cell_source());
    let cell_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far-shadow-cells-layout"), bind_group_layouts: &[Some(cell_bgl)], immediate_size: 0 });
    let cell_attrs = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: std::mem::offset_of!(crate::hlod_bake::HlodVertex, group) as u64, shader_location: 1 },
    ];
    let depth_cells = depth_pipeline("far-shadow-cells", &cell_layout, &cell_module, "far_cell_vs", std::mem::size_of::<crate::hlod_bake::HlodVertex>() as u64, &cell_attrs);
    let albedo = a_bgl.map(|a_bgl| {
        let target = [Some(wgpu::ColorTargetState { format: ALBEDO_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })];
        let colour_pipeline = |label: &str, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, vs_entry: &str, fs_entry: &str, stride: u64, attrs: &[wgpu::VertexAttribute]| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module, entry_point: Some(vs_entry), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: attrs })] },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(depth_state.clone()),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module, entry_point: Some(fs_entry), compilation_options: Default::default(), targets: &target }),
                multiview_mask: None,
                cache: None,
            })
        };
        let a_module = crate::pipeline_threads::module(d, Some("far_shadow_albedo.wgsl"), &object_albedo_source());
        let a_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far-shadow-albedo-layout"), bind_group_layouts: &[Some(a_bgl)], immediate_size: 0 });
        let obj_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x4, offset: std::mem::offset_of!(crate::scene::Vertex, normal) as u64, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: std::mem::offset_of!(crate::scene::Vertex, color) as u64, shader_location: 2 },
        ];
        let objects = colour_pipeline("far-shadow-albedo", &a_layout, &a_module, "shadow_albedo_vs", "shadow_albedo_fs", std::mem::size_of::<crate::scene::Vertex>() as u64, &obj_attrs);
        // the cells: their position and group as the depth pass's, and their colour and uv words.
        let cell_colour_attrs = [
            cell_attrs[0],
            cell_attrs[1],
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: std::mem::offset_of!(crate::hlod_bake::HlodVertex, color) as u64, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: std::mem::offset_of!(crate::hlod_bake::HlodVertex, uv) as u64, shader_location: 3 },
        ];
        let cells = colour_pipeline("far-shadow-cells-albedo", &cell_layout, &cell_module, "far_cell_albedo_vs", "far_cell_albedo_fs", std::mem::size_of::<crate::hlod_bake::HlodVertex>() as u64, &cell_colour_attrs);
        (objects, cells)
    });
    FarPipes { cull_objects, cull_cells, depth_objects, depth_cells, albedo }
}

impl FarShadowGpu {
    pub fn new(device: &wgpu::Device, scene_y: (f32, f32)) -> Self {
        Self { device: device.clone(), scene_y, res: OnceLock::new(), state: Mutex::new(State::default()) }
    }

    /// (the resident lab) The pipelines built again from the WGSL in force (None before the maps are made).
    pub(crate) fn lab_pipes_build(&self) -> Option<FarPipes> {
        let res = self.res.get()?;
        let a_bgl = res.pipes.albedo.as_ref().map(|(o, _)| o.get_bind_group_layout(0));
        Some(far_pipes(&self.device, &res.cull_bgl, &res.obj_bgl, &res.cell_bgl, a_bgl.as_ref()))
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now
    /// (`p` itself when the maps are gone).
    pub(crate) fn lab_pipes_swap(&mut self, p: FarPipes) -> FarPipes {
        match self.res.get_mut() {
            Some(res) => std::mem::replace(&mut res.pipes, p),
            None => p,
        }
    }

    /// Whether the maps exist (`Renderer::attach_far_shadows`).
    pub fn attached(&self) -> bool {
        self.res.get().is_some()
    }

    /// GPU bytes allocated (the maps, lists and uniforms).
    pub fn bytes(&self) -> u64 {
        self.res.get().map(|r| r.bytes).unwrap_or(0)
    }

    pub fn stats(&self) -> FarStats {
        self.state.lock().unwrap().stats
    }

    /// Rings attached (0 without the maps).
    pub fn rings(&self) -> usize {
        self.res.get().map(|r| r.rings).unwrap_or(0)
    }

    /// Hold the maps as they are: no redraw, no swap (the occlusion check's
    /// two renders of one camera must see the same maps).
    pub fn set_frozen(&self, on: bool) {
        self.state.lock().unwrap().frozen = on;
    }

    /// Every ring in use has a front and no redraw is under way.
    pub fn settled(&self, level: u8) -> bool {
        let Some(res) = self.res.get() else { return true };
        let st = self.state.lock().unwrap();
        st.rings.iter().take((level as usize).min(res.rings)).all(|r| r.front.is_some() && r.back.is_none() && !r.retry && !r.trees_dirty)
    }

    /// Whether the coming encode draws a tile (the probe waits for the next frame).
    pub fn draws_this_frame(&self) -> bool {
        self.state.lock().unwrap().plan.is_some()
    }

    /// The fronts' fits (ring order), for tests and reports.
    pub fn fronts(&self) -> Vec<Option<FarRing>> {
        self.state.lock().unwrap().rings.iter().map(|r| r.front.map(|f| f.0)).collect()
    }

    /// Make the maps (`rings` 1 or 2), their lists, pipelines and bind group 12. Returns the bytes allocated.
    pub(crate) fn attach(&self, r: &crate::Renderer, rings: u8) -> u64 {
        if self.res.get().is_some() {
            return 0;
        }
        let d = &self.device;
        let rings = rings.clamp(1, 2) as usize;
        let size = fit::FAR_MAP_SIZE;
        let map = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("far-sun-shadow"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 2 * rings as u32 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let layers: Vec<wgpu::TextureView> = (0..2 * rings as u32)
            .map(|l| map.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: l, array_layer_count: Some(1), ..Default::default() }))
            .collect();
        let array = map.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let n = r.object_count.max(1) as u64;
        let cells = crate::hlod::MAX_CELLS as u64;
        let buf = |label: &str, size: u64, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false });
        use wgpu::BufferUsages as U;
        let cull_buf = buf("far-shadow-cull", SLOT * rings as u64, U::UNIFORM | U::COPY_DST);
        let view_buf = buf("far-shadow-views", SLOT * rings as u64, U::UNIFORM | U::COPY_DST);
        let draws = buf("far-shadow-draws", rings as u64 * n * crate::DRAW_ARGS_BYTES, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let cell_draws = buf("far-shadow-cell-draws", rings as u64 * cells * crate::DRAW_ARGS_BYTES, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let counts = buf("far-shadow-counts", COUNTER_WORDS * 4, U::STORAGE | U::INDIRECT | U::COPY_SRC | U::COPY_DST);
        let dummy = buf("far-shadow-no-cells", 64, U::STORAGE);
        let lists: Vec<crate::counted::CountedLists> = r
            .counts
            .as_ref()
            .filter(|_| r.compact)
            .map(|c| {
                const LABELS: [&str; 2] = ["far-shadow-0", "far-shadow-1"];
                (0..rings)
                    .map(|k| {
                        let ku = k as u64;
                        // each active frame draws another tile: the peak floors it (counted.rs).
                        let cl = c.register_with(
                            LABELS[k],
                            &counts,
                            vec![
                                crate::counted::List { word: 4 * k as u32, draws: draws.clone(), offset: ku * n * crate::DRAW_ARGS_BYTES, stride: crate::DRAW_ARGS_BYTES, max: n as u32, floor: None },
                                crate::counted::List { word: 4 * k as u32 + 2, draws: cell_draws.clone(), offset: ku * cells * crate::DRAW_ARGS_BYTES, stride: crate::DRAW_ARGS_BYTES, max: cells as u32, floor: None },
                            ],
                            crate::counted::EntryOptions { floor_peak: true, ..Default::default() },
                        );
                        cl.set_active(false);
                        cl
                    })
                    .collect()
            })
            .unwrap_or_default();
        // the culls.
        let cs = wgpu::ShaderStages::COMPUTE;
        let vs = wgpu::ShaderStages::VERTEX;
        let e = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf_dyn = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("far-shadow-cull-bgl"),
            entries: &[e(0, cs, ubuf_dyn), e(1, cs, sbuf(true)), e(2, cs, sbuf(false)), e(3, cs, sbuf(false)), e(4, cs, sbuf(true)), e(5, cs, sbuf(true)), e(6, cs, sbuf(true)), e(7, cs, sbuf(false))],
        });
        // the depth passes: the city's objects (look_shadow_draw.wgsl) and the far layer's cells.
        let obj_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("far-shadow-depth-bgl"), entries: &[e(0, vs, ubuf_dyn), e(1, vs, sbuf(true))] });
        let view_entry = |b: u32| wgpu::BindGroupEntry { binding: b, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &view_buf, offset: 0, size: Some(std::num::NonZeroU64::new(std::mem::size_of::<View>() as u64).unwrap()) }) };
        let depth_bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("far-shadow-depth-bg"), layout: &obj_bgl, entries: &[view_entry(0), wgpu::BindGroupEntry { binding: 1, resource: r.object_buf.as_entire_binding() }] });
        let cell_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("far-shadow-cells-bgl"), entries: &[e(0, vs, ubuf_dyn), e(1, vs, sbuf(true)), e(2, vs, sbuf(true)), e(3, vs, sbuf(true))] });
        let a_bgl = albedo_compiled().then(|| d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("far-shadow-albedo-bgl"), entries: &[e(0, vs, ubuf_dyn), e(1, vs, sbuf(true)), e(2, vs, sbuf(true))] }));
        let pipes = far_pipes(d, &cull_bgl, &obj_bgl, &cell_bgl, a_bgl.as_ref());
        // (`--bounce-color`) ring 1's albedo layers and the casters' colour variants (the same
        // positions, bias and depth test; a fragment stage writing the albedo).
        let albedo = a_bgl.as_ref().map(|a_bgl| {
            let map = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("far-sun-albedo"),
                size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 2 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: ALBEDO_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let layers: Vec<wgpu::TextureView> = (0..2)
                .map(|l| map.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: l, array_layer_count: Some(1), ..Default::default() }))
                .collect();
            // the objects: their position, normal word and colour (draw.wgsl's layout), the material table.
            let objects_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("far-shadow-albedo-bg"),
                layout: a_bgl,
                entries: &[view_entry(0), wgpu::BindGroupEntry { binding: 1, resource: r.object_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: r._material_buf.as_entire_binding() }],
            });
            Albedo { map, layers, objects_bg }
        });
        let albedo_bytes = if albedo.is_some() { size as u64 * size as u64 * 4 * 2 } else { 0 };
        let bytes = size as u64 * size as u64 * 2 * 2 * rings as u64 + albedo_bytes + cull_buf.size() + view_buf.size() + draws.size() + cell_draws.size() + counts.size() + dummy.size();
        let res = Res {
            rings,
            _map: map,
            layers,
            cull_buf,
            view_buf,
            draws,
            cell_draws,
            counts,
            lists,
            cull_bgl,
            obj_bgl,
            pipes,
            depth_bg,
            cell_bgl,
            albedo,
            dummy,
            binds: Mutex::new(None),
            object_count: r.object_count,
            compact: r.compact,
            bytes,
        };
        if self.res.set(res).is_err() {
            return 0;
        }
        r.look.set_far_shadow_map(Some(&array));
        // (`--bounce-color`) the occlusion pass's gather reads ring 1's albedo layer.
        if let Some(a) = self.res.get().and_then(|res| res.albedo.as_ref()) {
            r.look.set_far_albedo_map(Some(&a.map.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })));
        }
        bytes
    }

    /// The fit ring `k` would take now.
    /// The fit ring `k` would take now, its radius by the eye's height (eo-look `far_ring_radius`, from the map's own).
    fn fit_now(&self, k: usize, cam: &Camera, to_sun: [f64; 3], current: Option<f64>) -> FarRing {
        let eye = [cam.eye.x as f64, cam.eye.y as f64, cam.eye.z as f64];
        let radius = fit::far_ring_radius(k, eye[1] - self.scene_y.0 as f64, cam.far as f64, current);
        fit::fit_far_ring(eye, radius, to_sun, fit::FAR_MAP_SIZE, (self.scene_y.0 as f64, self.scene_y.1 as f64))
    }

    /// The CPU side, before the look's uniform takes its rows: which ring is
    /// stale, which tile the coming encode draws, the culls' boxes, the rows.
    pub(crate) fn update(&self, r: &crate::Renderer, queue: &wgpu::Queue, cam: &Camera, copy_step: f32) {
        let Some(res) = self.res.get() else { return };
        let level = r.look.options.lighting.far_shadows as usize;
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        st.plan = None;
        let rings = level.min(res.rings);
        if rings == 0 || !r.look.shadows_on() {
            for l in &res.lists {
                l.set_active(false);
            }
            return;
        }
        for (ring, list) in st.rings.iter_mut().zip(&res.lists) {
            if let Some(counts) = list.take_overflow_counts() {
                ring.retry = true;
                for (floor, count) in ring.retry_floor.iter_mut().zip(counts) {
                    *floor = (*floor).max(count);
                }
            }
        }
        if r.hlod_trees.get().is_some_and(|t| t.take_shadow_stale()) {
            for ring in &mut st.rings {
                ring.trees_dirty = true;
            }
        }
        let to_sun = r.look.frame().key_dir;
        let frozen = st.frozen;
        for k in 0..rings {
            let ring = &st.rings[k];
            let current = ring.back.map(|b| b.0.radius).or(ring.front.map(|f| f.0.radius));
            st.refresh(k, self.fit_now(k, cam, to_sun, current), to_sun);
        }
        // at most one tile a frame, ring 0 first; only cull and activate the ring being drawn.
        let mut active_ring = None;
        if !frozen {
            if let Some(k) = (0..rings).find(|&k| st.rings[k].back.is_some()) {
                let (f, tile, layer) = st.rings[k].back.unwrap();
                let (rect, planes) = f.tile(tile, TILES);
                st.plan = Some(Plan { ring: k, tile, layer, rect, planes });
                active_ring = Some(k);
                let v = View { view_proj: f.view_proj, copy_step: [copy_step, 0.0, 0.0, 0.0] };
                queue.write_buffer(&res.view_buf, k as u64 * SLOT, bytemuck::bytes_of(&v));
                let cell_count = if r.hlod.get().is_some() { crate::hlod::MAX_CELLS } else { 0 };
                let p = CullParams {
                    planes,
                    cam: [cam.eye.x, cam.eye.y, cam.eye.z, crate::TERRAIN_LOD_DISTANCE_M],
                    object_count: res.object_count,
                    compact: res.compact as u32,
                    cell_count,
                    ring: k as u32,
                };
                queue.write_buffer(&res.cull_buf, k as u64 * SLOT, bytemuck::bytes_of(&p));
            }
        }
        for (k, l) in res.lists.iter().enumerate() {
            l.set_active(active_ring == Some(k));
            if active_ring == Some(k) {
                // A cold recovery measurement only sees the scheduled tile.
                // A retry must also cover the busiest tile already observed.
                for (i, count) in st.rings[k].retry_floor.into_iter().enumerate() {
                    if count != 0 {
                        l.raise_bound(i, count);
                    }
                }
            }
        }
        // the rows the frame samples: the fronts.
        let mut rows = [[0f32; 4]; LX_FAR_SHADOW_PARAMS - LX_FAR_SHADOW_VP + 1];
        let mut drawn = 0;
        for k in 0..rings {
            if let Some((f, layer)) = st.rings[k].front {
                for (i, row) in f.rows.iter().enumerate() {
                    rows[4 * k + i] = row.map(|v| v as f32);
                }
                // w: where the ring has faded out, metres on the ground from the eye (the eye stays within RECENTRE_SHARE of its centre).
                rows[4 * k + 3] = [layer as f32, f.normal_bias as f32, TAP_TEXELS / f.map_size as f32, ((1.0 - RECENTRE_SHARE) * f.radius) as f32];
                drawn += 1;
            }
        }
        let n = rows.len();
        rows[n - 1] = [if drawn > 0 { rings as f32 } else { 0.0 }, EDGE_FADE_UV, FADE_START_SHARE, 0.0];
        drop(guard);
        r.look.set_lighting_params(LX_FAR_SHADOW_VP, &rows);
    }

    /// The bind groups for the far layer as it is now.
    fn binds(&self, res: &Res, r: &crate::Renderer) -> (wgpu::BindGroup, Option<wgpu::BindGroup>) {
        let hlod = r.hlod.get();
        let mut b = res.binds.lock().unwrap();
        if b.as_ref().is_none_or(|(h, _, _)| *h != hlod.is_some()) {
            let d = &self.device;
            let cells = hlod.map(|h| &h.cell_buf).unwrap_or(&res.dummy);
            let ent = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let cull = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("far-shadow-cull-bg"),
                layout: &res.cull_bgl,
                entries: &[
                    ent(0, wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &res.cull_buf, offset: 0, size: Some(std::num::NonZeroU64::new(std::mem::size_of::<CullParams>() as u64).unwrap()) })),
                    ent(1, r.object_buf.as_entire_binding()),
                    ent(2, res.draws.as_entire_binding()),
                    ent(3, res.counts.as_entire_binding()),
                    ent(4, r.hlod_map_buf.as_entire_binding()),
                    ent(5, r.hlod_flags_buf.as_entire_binding()),
                    ent(6, cells.as_entire_binding()),
                    ent(7, res.cell_draws.as_entire_binding()),
                ],
            });
            let cell_depth = hlod.map(|h| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("far-shadow-cells-bg"),
                    layout: &res.cell_bgl,
                    entries: &[
                        ent(0, wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &res.view_buf, offset: 0, size: Some(std::num::NonZeroU64::new(std::mem::size_of::<View>() as u64).unwrap()) })),
                        ent(1, h.cell_buf.as_entire_binding()),
                        ent(2, r.hlod_map_buf.as_entire_binding()),
                        ent(3, r.hlod_flags_buf.as_entire_binding()),
                    ],
                })
            });
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1 + cell_depth.is_some() as u64);
            *b = Some((hlod.is_some(), cull, cell_depth));
        }
        let (_, c, cd) = b.as_ref().unwrap();
        (c.clone(), cd.clone())
    }

    /// The cull of the single ring being drawn (also the count emulation's recovery cull).
    fn encode_cull_ring(&self, res: &Res, r: &crate::Renderer, enc: &mut wgpu::CommandEncoder, ring: usize, tw: Option<wgpu::ComputePassTimestampWrites<'_>>) {
        enc.clear_buffer(&res.counts, ring as u64 * 16, Some(16));
        let (cull_bg, _) = self.binds(res, r);
        let cells = r.hlod.get().is_some();
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("far-shadow-cull"), timestamp_writes: tw });
        pass.set_bind_group(0, &cull_bg, &[(ring as u64 * SLOT) as u32]);
        pass.set_pipeline(&res.pipes.cull_objects);
        pass.dispatch_workgroups(res.object_count.div_ceil(64).max(1), 1, 1);
        if cells {
            pass.set_pipeline(&res.pipes.cull_cells);
            pass.dispatch_workgroups(crate::hlod::MAX_CELLS.div_ceil(64), 1, 1);
        }
    }

    /// The count emulation's recovery: this frame's active tile cull, untimed.
    pub(crate) fn encode_recovery_cull(&self, r: &crate::Renderer, enc: &mut wgpu::CommandEncoder) {
        let Some(res) = self.res.get() else { return };
        if let Some(p) = self.state.lock().unwrap().plan {
            self.encode_cull_ring(res, r, enc, p.ring, None);
        }
    }

    /// The far maps' passes for this frame: after `LookGpu::encode_shadows`
    /// (the cascades) and before anything that samples group 1: the active tile's
    /// cull, then the tile `update` planned (if any). Timed in `lighting::Q_FAR_SHADOW`.
    pub(crate) fn encode(&self, enc: &mut wgpu::CommandEncoder, r: &crate::Renderer, ts: Ts<'_>) {
        if r.look.options.lighting.far_shadows == 0 {
            lighting::empty_span(enc, ts, lighting::Q_FAR_SHADOW, "far shadow (off)");
            return;
        }
        let Some(res) = self.res.get() else {
            lighting::empty_span(enc, ts, lighting::Q_FAR_SHADOW, "far shadow (not attached)");
            return;
        };
        let Some(p) = self.state.lock().unwrap().plan else {
            lighting::empty_span(enc, ts, lighting::Q_FAR_SHADOW, "far shadow (idle)");
            return;
        };
        let begin = ts.map(|(q, b)| (q, b + lighting::Q_FAR_SHADOW));
        let ctw = begin.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: None });
        self.encode_cull_ring(res, r, enc, p.ring, ctw);
        let rtw = begin.map(|(q, b)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(b + 1) });
        let (_, cell_bg) = self.binds(res, r);
        let ring_lists = res.lists.get(p.ring);
        // (`--bounce-color`) ring 1's tile writes its albedo layer too (the first tile clears it, alpha 0: unknown).
        let albedo = res.albedo.as_ref().filter(|_| p.ring == 0);
        let albedo_target = albedo.map(|a| wgpu::RenderPassColorAttachment {
            view: &a.layers[p.layer as usize],
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: if p.tile == 0 { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store },
        });
        let colour_attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = albedo_target.into_iter().map(Some).collect();
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("far-shadow-depth"),
                color_attachments: &colour_attachments,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &res.layers[p.layer as usize],
                    // the first tile clears the whole back layer (nothing samples it until it is whole).
                    depth_ops: Some(wgpu::Operations { load: if p.tile == 0 { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: rtw,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_scissor_rect(p.rect[0], p.rect[1], p.rect[2], p.rect[3]);
            let k = p.ring as u64;
            let n = res.object_count.max(1);
            match albedo {
                Some(a) => {
                    pass.set_pipeline(&res.pipes.albedo.as_ref().expect("with the albedo layers").0);
                    pass.set_bind_group(0, &a.objects_bg, &[(k * SLOT) as u32]);
                }
                None => {
                    pass.set_pipeline(&res.pipes.depth_objects);
                    pass.set_bind_group(0, &res.depth_bg, &[(k * SLOT) as u32]);
                }
            }
            pass.set_vertex_buffer(0, r.vertex_buf.slice(..));
            pass.set_index_buffer(r.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            let offset = k * n as u64 * crate::DRAW_ARGS_BYTES;
            if res.compact {
                let commands = r.far_cap(&p.planes, ring_lists.map_or(n, |l| l.bound(0).min(n)), n);
                crate::counted::draw_indexed(&mut pass, ring_lists, 0, &res.draws, offset, &res.counts, k * 16, commands);
            } else {
                pass.multi_draw_indexed_indirect(&res.draws, offset, n);
            }
            if let (Some(h), Some(bg)) = (r.hlod.get(), cell_bg.as_ref()) {
                pass.set_pipeline(match (albedo, &res.pipes.albedo) {
                    (Some(_), Some((_, cells))) => cells,
                    _ => &res.pipes.depth_cells,
                });
                pass.set_bind_group(0, bg, &[(k * SLOT) as u32]);
                pass.set_vertex_buffer(0, h.vertex_buf.slice(..));
                pass.set_index_buffer(h.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                let cells = crate::hlod::MAX_CELLS;
                crate::counted::draw_indexed(&mut pass, ring_lists, 1, &res.cell_draws, k * cells as u64 * crate::DRAW_ARGS_BYTES, &res.counts, k * 16 + 8, cells);
            }
            // (`--tree-impostors`) the far trees' impostors cast too
            if let Some(t) = r.hlod_trees.get() {
                t.encode_far_shadow(&self.device, &mut pass, &res.view_buf, std::mem::size_of::<View>() as u64, (k * SLOT) as u32, albedo.is_some());
            }
        }
        let mut st = self.state.lock().unwrap();
        st.stats.tiles_drawn += 1;
        st.plan = None;
        let ring = &mut st.rings[p.ring];
        if let Some((f, tile, layer)) = ring.back {
            if tile + 1 >= SLICES {
                ring.front = Some((f, layer));
                ring.back = None;
                ring.retry_floor = [0; 2];
                st.stats.maps_completed += 1;
            } else {
                ring.back = Some((f, tile + 1, layer));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::scene_heights;
    use crate::scene::{GpuObject, ObjectKind};

    #[test]
    fn delayed_overflow_retries_only_the_damaged_ring_after_unfreezing() {
        let sun = [0.0, 1.0, 0.0];
        let fit = super::fit::fit_far_ring([0.; 3], 1000., sun, super::FAR_MAP_SIZE, (-10., 100.));
        let mut state = super::State::default();
        state.rings[0].front = Some((fit, 0));
        state.rings[0].back = Some((fit, super::SLICES - 1, 1));
        state.rings[1].front = Some((fit, 3));
        state.rings[0].retry = true;
        state.frozen = true;
        state.refresh(0, fit, sun);
        assert_eq!(state.rings[0].back.unwrap().1, super::SLICES - 1);
        state.frozen = false;
        state.refresh(0, fit, sun);
        state.refresh(1, fit, sun);
        assert_eq!(state.rings[0].front.unwrap().1, 0);
        let (_, tile, layer) = state.rings[0].back.unwrap();
        assert_eq!((tile, layer), (0, 1));
        assert!(state.rings[1].back.is_none());
        state.rings[0].back.as_mut().unwrap().1 += 1;
        state.refresh(0, fit, sun);
        assert_eq!(state.rings[0].back.unwrap().1, 1);
        assert_eq!(state.stats.for_overflow, 1);
        assert_eq!(state.stats.redraws_started, 1);
    }

    #[test]
    fn changed_trees_schedule_one_followup_without_restarting_each_tile() {
        let sun = [0.0, 1.0, 0.0];
        let fit = super::fit::fit_far_ring([0.; 3], 1000., sun, super::FAR_MAP_SIZE, (-10., 100.));
        let mut state = super::State::default();
        state.rings[1].back = Some((fit, 2, 2));
        state.rings[1].trees_dirty = true;
        state.refresh(1, fit, sun);
        assert_eq!(state.rings[1].back.unwrap().1, 2);
        state.rings[1].back = None;
        state.rings[1].front = Some((fit, 2));
        state.refresh(1, fit, sun);
        let (_, tile, layer) = state.rings[1].back.unwrap();
        assert_eq!((tile, layer), (0, 3));
        assert!(!state.rings[1].trees_dirty);
        assert_eq!(state.stats.for_trees, 1);
        assert_eq!(state.stats.for_overflow, 0);
    }

    fn object(kind: ObjectKind, y0: f32, y1: f32) -> GpuObject {
        GpuObject::new(kind, [0.0, y0, 0.0], [1.0, y1, 1.0], 0, 3, 0)
    }

    #[test]
    fn the_floor_is_the_terrains_and_the_top_is_anythings() {
        let city = [
            object(ObjectKind::Terrain, -116.0, 395.0),
            object(ObjectKind::Building, -10.0, 306.0),
            object(ObjectKind::Landmark, -13.9, 551.4),
            // a station's halls under the street, and a part built kilometres down
            object(ObjectKind::Model, -15.0, 1.3),
            object(ObjectKind::Model, -1704.4, -1581.4),
        ];
        assert_eq!(scene_heights(&city), (-116.0, 551.4));
        assert_eq!(scene_heights(&city[..4]), scene_heights(&city), "the deep part changes nothing");
    }

    #[test]
    fn without_terrain_every_object_sets_the_floor() {
        let stage = [object(ObjectKind::Road, -0.5, 0.0), object(ObjectKind::Building, 0.0, 40.0)];
        assert_eq!(scene_heights(&stage), (-0.5, 40.0));
        assert_eq!(scene_heights(&[]), (0.0, 1.0));
        let empty = GpuObject::new(ObjectKind::Terrain, [0.0, -900.0, 0.0], [1.0, 0.0, 1.0], 0, 0, 0);
        assert_eq!(scene_heights(&[empty, stage[0], stage[1]]), (-0.5, 40.0), "an object with nothing to draw counts for nothing");
    }

    fn validate(label: &str, src: &str) {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    /// (`--bounce-color`) Ring 1's casters with the albedo layer (objects, cells, tree
    /// impostors) and the sun bounce's gather reading it validate with the feature;
    /// without it, none of the new code is in and the gather is the one before.
    #[test]
    fn the_bounce_colour_casters_and_gather_validate_and_off_is_the_old_code() {
        use crate::look::{self, ShaderFeatures};
        let none = ShaderFeatures::NONE;
        let on = ShaderFeatures { sun_bounce: true, bounce_color: true, ..none };
        let old = "e = e + max(wall - stand_in / cs, vec3<f32>(0.0)) * w;";
        for (name, f) in [
            ("bounce colour", on),
            ("bounce colour, every lighting part", ShaderFeatures { screen_gi: true, ao_albedo: true, occluder_light: true, lx_bits: u32::MAX, ..on }),
            ("sun bounce alone", ShaderFeatures { sun_bounce: true, ..none }),
            ("bounce colour without the sun bounce", ShaderFeatures { bounce_color: true, ..none }),
            ("all", ShaderFeatures::ALL),
        ] {
            look::with_shader_features(f, || {
                let compiled = f.bounce_color && f.sun_bounce;
                assert_eq!(super::albedo_compiled(), compiled, "{name}");
                let ao = look::ao_shader_source();
                validate(&format!("{name}: occlusion pass"), &ao);
                assert!(!ao.contains("// sf:"), "{name}: no marker is left");
                assert_eq!(ao.contains("var ao_far_albedo"), compiled, "{name}: the layer's binding with the feature only");
                assert_eq!(ao.contains(&format!("@group(0) @binding({}) var ao_far_albedo", look::B_AO_FAR_ALBEDO)), compiled, "{name}: at B_AO_FAR_ALBEDO");
                assert_eq!(ao.contains(old), f.sun_bounce && !compiled, "{name}: the old constant wall without it");
                assert_eq!(ao.contains("lit = rho.rgb * look.key.xyz;"), compiled, "{name}: the wall's own albedo with it");
                let cells = super::cell_source();
                validate(&format!("{name}: far cells"), &cells);
                assert!(!cells.contains("// sf:"), "{name}");
                assert_eq!(cells.contains("fn far_cell_albedo_vs("), compiled, "{name}: the cells' albedo entry with the feature only");
                if !compiled {
                    // the block closes the file: without the feature, the file before it, line for line
                    assert_eq!(cells, super::CELL_WGSL.split("// sf:BOUNCE_COLOR+").next().unwrap(), "{name}: without it the file before the block");
                }
                let trees = crate::tree_impostors::shadow_source();
                validate(&format!("{name}: tree impostor casters"), &trees);
                assert_eq!(trees.contains("fn ti_shadow_albedo_fs("), compiled, "{name}: the trees' albedo entry with the feature only");
                assert!(!trees.contains("// sf:"), "{name}");
                if compiled {
                    validate(&format!("{name}: object casters"), &super::object_albedo_source());
                }
            });
        }
    }

    /// (`--bounce-color`) The pane eo-look's sun bounce mixes into a facade's glazed share
    /// is far_box.wgsl's dark room and blind, at its home blind share once a window is far.
    #[test]
    fn the_pane_albedo_is_the_far_boxes_room_and_blind() {
        use eo_look::sun_bounce as sb;
        let wgsl = crate::wgsl!("far_box.wgsl");
        let v = |c: [f64; 3], p: usize| format!("vec3<f32>({:.p$}, {:.p$}, {:.p$})", c[0], c[1], c[2]);
        assert!(wgsl.contains(&format!("const FB_ROOM: vec3<f32> = {};", v(sb::ROOM_ALBEDO, 3))), "the room");
        assert!(wgsl.contains(&format!("const FB_BLIND_ALBEDO: vec3<f32> = {};", v(sb::BLIND_ALBEDO, 2))), "the blind");
        assert!(wgsl.contains("const FB_BLIND_SHARE_HOME: f32 = 0.45;") && wgsl.contains("share * 0.675"), "the share drawn far");
        assert!((sb::BLIND_SHARE - 0.45 * 0.675).abs() < 1e-12);
        assert!(super::albedo_constants().contains(&format!("{:.6}", sb::PANE_ALBEDO[0])), "the shaders read eo-look's pane");
    }
}
