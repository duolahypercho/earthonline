//! (`--strand-stacks` / `--no-strand-stacks`, off) The measured scalp without an ordered blend.
//!
//! The ordered draw shades every strand fragment in the few tiles a head covers and blends
//! them one after another, so most of the GPU waits for those tiles. Here instead:
//!
//! 1. a compute pass keeps the triangles that may own a fragment (`strand_stack_cull_cs`);
//! 2. the raster records their fragments and shades nothing (`strand_stack_fs`);
//! 3. a compute pass puts each pixel's records in the order of the ordered draw;
//! 4. a pass over a plain texture shades one record per texel, on every core (`strand_texel_fs`);
//! 5. a compute pass blends each pixel with the blend unit's own arithmetic (`over`).
//!
//! The vertices, the raster, the depth test, the coverage and the shading are the ordered
//! draw's, so the picture is too (tests.rs compares the bytes). When more fragments arrive
//! than the lists hold, nothing is blended here and the GPU issues the ordered draw.
//!
//! (`--strand-record-early` / `--no-strand-record-early`, off) The records take milliseconds in
//! a few tiles while most of the GPU waits. With this switch steps 1 to 3 run right after the
//! opaque scene, against a copy of its depth, so the traced passes run beside them. Draws after
//! that only bring the depth nearer: step 4 leaves out what they hid. The picture stays the same.
//!
//! (`--strand-spread` / `--no-strand-spread`, off) Step 2 draws the triangles in turn into the
//! layers of one target. A small head then covers that many times as many tiles, and more of the
//! GPU records it at once. Every fragment and its record are the same, only their order in the
//! lists is not, and step 3 sorts them anyway.
use super::order::{MAX_SECTIONS, Order};
use crate::look::LookGpu;
use std::sync::{Mutex, OnceLock};
use wgpu::{BufferUsages as U, ShaderStages as S, TextureUsages as T};

pub const SWITCHES: [&str; 2] = ["--strand-stacks", "--no-strand-stacks"];

/// The switch: the buffers and pipelines exist only with it.
pub(super) fn switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().filter(|a| SWITCHES.contains(&a.as_str())).last().is_some_and(|a| a == SWITCHES[0]))
}

/// Whether this frame draws by stacks: the lab's `strand_stacks` picks while it is set.
pub(super) fn wanted() -> bool {
    crate::lab::toggle_bool("strand_stacks", switch())
}

pub const EARLY_SWITCHES: [&str; 2] = ["--strand-record-early", "--no-strand-record-early"];

/// Whether this frame records before the traced passes: the lab's `strand_record_early` picks
/// while it is set.
pub(super) fn early_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::args().filter(|a| EARLY_SWITCHES.contains(&a.as_str())).last().is_some_and(|a| a == EARLY_SWITCHES[0]));
    wanted() && crate::lab::toggle_bool("strand_record_early", on)
}

pub const SPREAD_SWITCHES: [&str; 2] = ["--strand-spread", "--no-strand-spread"];

/// Layers asked for: 0 none, 1 as many as suit the target and the head, more are used whatever
/// the head. The lab's `strand_spread` picks while it is set.
pub(super) fn spread_wanted() -> u32 {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(asked) = ASKED.get() {
        return asked;
    }
    let on = *ON.get_or_init(|| std::env::args().filter(|a| SPREAD_SWITCHES.contains(&a.as_str())).last().is_some_and(|a| a == SPREAD_SWITCHES[0]));
    crate::lab::toggle_u32("strand_spread", on.into())
}

#[cfg(test)]
thread_local! {
    static ASKED: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// wgpu-hal's `metal::LAYER_OUTPUT_LABEL_MARK` (a test holds them equal): location 15 of a vertex
/// function is the layer of its triangle.
const LAYER_MARK: &str = "[layer-at-15]";
/// The most tiles of 32 x 32 pixels in all layers together: more cost more than they bring.
const MOST_TILES: u32 = 34_000;
/// The longest side in pixels of a head that uses every layer.
const REACH: u32 = 400;

/// Layers for `size`, `(0, 0)` without any, and the longest side of a head that uses them.
fn layers(d: &wgpu::Device, size: (u32, u32), asked: u32) -> (u32, u32) {
    let most = d.limits().max_multiview_view_count;
    if asked == 0 || most < 2 || !d.features().contains(wgpu::Features::MULTIVIEW) {
        return (0, 0);
    }
    if asked > 1 {
        return (asked.min(most), u32::MAX);
    }
    let tiles = size.0.div_ceil(32) * size.1.div_ceil(32);
    [8, 4, 2].into_iter().find(|n| *n <= most && n * tiles <= MOST_TILES).map_or((0, 0), |n| (n, REACH))
}

/// Lists the fragments are spread over, one for each place in an 8 x 8 block of pixels.
const LISTS: u32 = 64;
/// Words from one list's counter to the next, so that no two share a cache line.
const COUNTER_STRIDE: u32 = 32;
/// Records one list holds. The pinned groom fills 11,300 of them at 1 m.
pub(super) const LIST: u32 = 32_768;
const RECORD_WORDS: u32 = 12;
/// Texels in a row of the shaded records.
const WIDTH: u32 = 2048;

// First words of the indirect arguments in `args`, then the records to blend and those found.
const PLACE: u32 = 0;
const RANK: u32 = 3;
const TEXELS: u32 = 6;
const BLEND: u32 = 10;
const ORDERED: u32 = 13;
const TOTAL: u32 = 17;
const FOUND: u32 = 18;
const TILES: u32 = 19;
const ARGS: u32 = TILES + 3;

/// The constants both shaders of the pass start with.
pub(super) fn constants(list: u32) -> String {
    [
        ("LISTS", LISTS),
        ("COUNTER_STRIDE", COUNTER_STRIDE),
        ("WIDTH", WIDTH),
        ("ROWS", rows(list)),
        ("PLACE", PLACE),
        ("RANK", RANK),
        ("TEXELS", TEXELS),
        ("BLEND", BLEND),
        ("ORDERED", ORDERED),
        ("TOTAL", TOTAL),
        ("FOUND", FOUND),
        ("TILES", TILES),
    ]
    .iter()
    .map(|(name, value)| format!("const SK_{name}: u32 = {value}u;\n"))
    .collect()
}

fn rows(list: u32) -> u32 {
    (LISTS * list).div_ceil(WIDTH)
}

/// The measured scalp of this frame, and the depth it is tested against.
pub(super) struct Scalp<'a> {
    pub(super) look: &'a LookGpu,
    pub(super) hero_frame: &'a wgpu::Buffer,
    /// Jobs, strands, live knots and the draw uniform: bindings 0 to 3 of `draw_bg`.
    pub(super) strands: [&'a wgpu::Buffer; 4],
    pub(super) order: &'a Order,
    pub(super) sections: u32,
    pub(super) depth: &'a wgpu::TextureView,
    /// The preparation the strands come from.
    pub(super) frame: u32,
}

/// What the ordered draw of this frame binds, and where it draws.
pub(super) struct Frame<'a> {
    pub(super) scalp: Scalp<'a>,
    pub(super) hero_bg: &'a wgpu::BindGroup,
    pub(super) draw_bg: &'a wgpu::BindGroup,
    pub(super) ordered: &'a wgpu::RenderPipeline,
    pub(super) color: &'a wgpu::TextureView,
    pub(super) stamps: Option<wgpu::RenderPassTimestampWrites<'a>>,
}

/// What depends on the size of the target.
struct Target {
    size: (u32, u32),
    pixels: wgpu::Buffer,
    bytes: u64,
    record: wgpu::BindGroup,
    order: wgpu::BindGroup,
    /// (`--strand-record-early`) The depth the records are tested against.
    then: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// (`--strand-spread`) Each layer's own copy of that depth, and how many layers there are.
    own: Option<(u32, wgpu::TextureView)>,
}

/// (`--strand-spread`) Steps 1 and 2 for several layers.
struct Spread {
    cull: wgpu::ComputePipeline,
    plan: wgpu::ComputePipeline,
    fill: wgpu::RenderPipeline,
    record: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
}

/// The records made early in a frame: of which strands, and in which depth.
#[derive(PartialEq)]
struct Early {
    frame: u32,
    sections: u32,
    depth: wgpu::Texture,
}

pub(super) struct Stacks {
    queue: wgpu::Queue,
    list: u32,
    cull: wgpu::ComputePipeline,
    record: wgpu::RenderPipeline,
    spread: Option<Spread>,
    /// `sum_pixels`, `sum_blocks`, `scan_tops`, `scan_blocks`, `scan_pixels`.
    scan: [wgpu::ComputePipeline; 5],
    plan: wgpu::ComputePipeline,
    place: wgpu::ComputePipeline,
    rank: wgpu::ComputePipeline,
    texels: wgpu::RenderPipeline,
    texels_early: wgpu::RenderPipeline,
    blend: wgpu::ComputePipeline,
    store: wgpu::ComputePipeline,

    /// The parts of bind groups 0 to 2 that place a vertex.
    lens: [wgpu::BindGroupLayout; 3],
    cull_bgl: wgpu::BindGroupLayout,
    record_bgl: wgpu::BindGroupLayout,
    texel_early_bgl: wgpu::BindGroupLayout,
    order_bgl: wgpu::BindGroupLayout,
    blend_bgl: wgpu::BindGroupLayout,
    store_bgl: wgpu::BindGroupLayout,
    plan_bg: wgpu::BindGroup,
    texel_bg: wgpu::BindGroup,

    size: wgpu::Buffer,
    counts: wgpu::Buffer,
    /// Triangles kept, as places in the ordered draw, and the draw's arguments.
    found: wgpu::Buffer,
    draw: wgpu::Buffer,
    tags: wgpu::Buffer,
    records: wgpu::Buffer,
    placed: wgpu::Buffer,
    sorted: wgpu::Buffer,
    args: wgpu::Buffer,
    samples: crate::city_counts::Ring,
    issued: std::sync::atomic::AtomicU64,
    shaded: wgpu::Texture,
    shaded_view: wgpu::TextureView,

    written: Mutex<[u32; SIZE_WORDS as usize]>,
    target: Mutex<Option<Target>>,
    early: Mutex<Option<Early>>,
}

/// Words of `StackSize`, whole rows of four.
const SIZE_WORDS: u32 = 8;
/// Words of `draw`: the records' draw, the depth fill's, and the pixels to fill.
const DRAW_WORDS: u32 = 12;

const UNIFORM: wgpu::BindingType =
    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };

const fn storage(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }
}

const fn texture(sample_type: wgpu::TextureSampleType) -> wgpu::BindingType {
    wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }
}

fn layout(d: &wgpu::Device, label: &str, entries: &[(u32, S, wgpu::BindingType)]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = entries
        .iter()
        .map(|&(binding, visibility, ty)| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None })
        .collect();
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
}

fn bind(d: &wgpu::Device, layout: &wgpu::BindGroupLayout, entries: &[(u32, wgpu::BindingResource<'_>)]) -> wgpu::BindGroup {
    let entries: Vec<_> =
        entries.iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() }).collect();
    d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("scalp stacks"), layout, entries: &entries })
}

fn words(d: &wgpu::Device, label: &str, words: u32, usage: U) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: u64::from(words) * 4, usage, mapped_at_creation: false })
}

// The last scan has one lane per 256 blocks. Respect its physical limit
// as well as the device's maximum dispatch and binding sizes. Edge pixels
// occupy a complete tile but never emit fragments.
fn tile_area(width: u32, height: u32) -> Option<u32> {
    width.div_ceil(8).checked_mul(height.div_ceil(8))?.checked_mul(LISTS)
}

fn supported(d: &wgpu::Device, depth: &wgpu::Texture) -> bool {
    let Some(area) = tile_area(depth.width(), depth.height()) else { return false };
    let limits = d.limits();
    let bytes = 4 * (u64::from(area) + 1);
    area > 0 && area.div_ceil(256) <= limits.max_compute_workgroups_per_dimension.min(256 * 256)
        && bytes <= limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)
}

impl super::PeopleStrandsGpu {
    pub(crate) fn curve_tiles(&self) -> serde_json::Value {
        use serde_json::json;
        let Some(stacks) = &self.stacks else {
            return json!({"encoded":false, "reason":"stack_pipeline_unavailable"});
        };
        let frame = self.state.lock().unwrap().frame_index;
        let submitted = stacks.issued.load(std::sync::atomic::Ordering::Acquire) == u64::from(frame);
        let sample = stacks.samples.latest().map(|(age, words)| {
            let [blended, found, tiles, source, limit] = words[..] else { unreachable!() };
            json!({
                "source_frame":source, "stack_draws_ago":age, "tile_capacity":limit,
                "tiles":tiles, "recorded":found, "blended":blended,
                "ordered_fallback":found > 0 && blended == 0,
            })
        });
        json!({"encoded":submitted, "frame":frame, "tile_side":8, "latest_completed":sample})
    }
}

// Match the fixed-function output of the reference geometry draw. The
// independent texel composite uses the shader's texture-source default.
fn ordered_blend_options() -> wgpu::PipelineCompilationOptions<'static> {
    let mut options = wgpu::PipelineCompilationOptions::default();
    if cfg!(target_vendor = "apple") {
        options.constants = &[("SK_ORDERED_PRODUCTS", 1.0)];
    }
    options
}

impl Stacks {
    /// `draw` and `order` are the pass's two shaders (`stacks_draw_source`, `stacks_order_source`)
    /// for lists of `list` records.
    pub(super) fn new(
        d: &wgpu::Device,
        q: &wgpu::Queue,
        (draw, order): (String, String),
        hero_bgl: &wgpu::BindGroupLayout,
        look_bgl: &wgpu::BindGroupLayout,
        list: u32,
    ) -> Self {
        let place_vertex = S::COMPUTE | S::VERTEX;
        let lens = [
            layout(d, "scalp stacks lens", &[(0, place_vertex, UNIFORM)]),
            layout(d, "scalp stacks look", &[(0, place_vertex, UNIFORM), (6, place_vertex, UNIFORM)]),
            layout(
                d,
                "scalp stacks strands",
                &[(0, place_vertex, storage(true)), (1, place_vertex, storage(true)), (2, place_vertex, storage(true)), (3, place_vertex, UNIFORM)],
            ),
        ];
        let cull_bgl = layout(
            d,
            "scalp stacks triangles",
            &[
                (0, S::COMPUTE, UNIFORM),
                (1, S::COMPUTE, storage(true)),
                (2, S::COMPUTE, storage(false)),
                (3, S::COMPUTE, storage(false)),
                (4, S::COMPUTE, texture(wgpu::TextureSampleType::Depth)),
            ],
        );
        let record_bgl = layout(
            d,
            "scalp stacks record",
            &[
                (0, S::FRAGMENT, UNIFORM),
                (1, S::VERTEX, storage(true)),
                (5, S::VERTEX, storage(true)),
                (6, S::FRAGMENT, storage(false)),
                (7, S::FRAGMENT, storage(false)),
                (8, S::FRAGMENT, storage(false)),
                (9, S::FRAGMENT, storage(false)),
            ],
        );
        let texel_bgl = layout(
            d,
            "scalp stacks texels",
            &[(10, S::VERTEX_FRAGMENT, storage(true)), (11, S::FRAGMENT, storage(true)), (12, S::FRAGMENT, storage(true))],
        );
        let texel_early_bgl = layout(
            d,
            "scalp stacks texels, recorded early",
            &[
                (0, S::FRAGMENT, UNIFORM),
                (4, S::FRAGMENT, texture(wgpu::TextureSampleType::Depth)),
                (10, S::VERTEX_FRAGMENT, storage(true)),
                (11, S::FRAGMENT, storage(true)),
                (12, S::FRAGMENT, storage(true)),
                (13, S::FRAGMENT, texture(wgpu::TextureSampleType::Depth)),
                (14, S::FRAGMENT, storage(true)),
            ],
        );
        let order_bgl = layout(
            d,
            "scalp stacks order",
            &[
                (0, S::COMPUTE, UNIFORM),
                (1, S::COMPUTE, storage(false)),
                (2, S::COMPUTE, storage(true)),
                (3, S::COMPUTE, storage(false)),
                (4, S::COMPUTE, storage(false)),
                (5, S::COMPUTE, storage(false)),
                (6, S::COMPUTE, storage(false)),
                (7, S::COMPUTE, storage(false)),
            ],
        );
        let plan_bgl = layout(d, "scalp stacks plan", &[(0, S::COMPUTE, storage(false))]);
        let plain = wgpu::TextureSampleType::Float { filterable: false };
        let blend_bgl = layout(d, "scalp stacks blend", &[(1, S::COMPUTE, texture(plain)), (2, S::COMPUTE, texture(plain))]);
        let store_bgl = layout(
            d,
            "scalp stacks store",
            &[(
                3,
                S::COMPUTE,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            )],
        );

        // A fragment that writes a buffer runs before the depth test unless it is told not to.
        let label = format!("{} {LAYER_MARK}", crate::early_tests::label("people_strands/stacks_draw.wgsl", true));
        let draw = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(&label), source: wgpu::ShaderSource::Wgsl(draw.into()) });
        let order = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_strands/stacks.wgsl"),
            source: wgpu::ShaderSource::Wgsl(order.into()),
        });
        let pipeline_layout = |groups: &[Option<&wgpu::BindGroupLayout>]| {
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("scalp stacks"), bind_group_layouts: groups, immediate_size: 0 })
        };
        let compute = |module, entry: &str, groups: &[Option<&wgpu::BindGroupLayout>]| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("scalp stacks {entry}")),
                layout: Some(&pipeline_layout(groups)),
                module,
                entry_point: Some(entry),
                compilation_options: if entry == "blend" { ordered_blend_options() } else { Default::default() },
                cache: None,
            })
        };
        let raster = |vertex: &str, fragment: &str, groups: &[Option<&wgpu::BindGroupLayout>], target: Option<wgpu::TextureFormat>, depth| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("scalp stacks {fragment}")),
                layout: Some(&pipeline_layout(groups)),
                vertex: wgpu::VertexState { module: &draw, entry_point: Some(vertex), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: depth,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &draw,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: target.map(|format| Some(format.into())).as_slice(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let place_vertices = [Some(&lens[0]), Some(&lens[1]), Some(&lens[2])];
        let cull = compute(&draw, "strand_stack_cull_cs", &[&place_vertices[..], &[Some(&cull_bgl)]].concat());
        // The ordered draw's depth test.
        let test = wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let record = raster("strand_stack_vs", "strand_stack_fs", &[&place_vertices[..], &[Some(&record_bgl)]].concat(), None, Some(test.clone()));
        let spread = d.features().contains(wgpu::Features::MULTIVIEW).then(|| {
            let bgl = layout(
                d,
                "scalp stacks record in layers",
                &[
                    (0, S::VERTEX_FRAGMENT, UNIFORM),
                    (1, S::VERTEX, storage(true)),
                    (4, S::FRAGMENT, texture(wgpu::TextureSampleType::Depth)),
                    (5, S::VERTEX, storage(true)),
                    (6, S::FRAGMENT, storage(false)),
                    (7, S::FRAGMENT, storage(false)),
                    (8, S::FRAGMENT, storage(false)),
                    (9, S::FRAGMENT, storage(false)),
                    (15, S::VERTEX, storage(true)),
                ],
            );
            let groups = [&place_vertices[..], &[Some(&bgl)]].concat();
            let fill = wgpu::DepthStencilState {
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                ..test.clone()
            };
            let cull_groups = [&place_vertices[..], &[Some(&cull_bgl)]].concat();
            Spread {
                cull: compute(&draw, "strand_spread_cull_cs", &cull_groups),
                plan: compute(&draw, "strand_spread_plan_cs", &cull_groups),
                fill: raster("strand_fill_vs", "strand_fill_fs", &groups, None, Some(fill)),
                record: raster("strand_spread_vs", "strand_stack_fs", &groups, None, Some(test)),
                bgl,
            }
        });
        let texels = |fragment, group| {
            let groups = [Some(hero_bgl), Some(look_bgl), None, Some(group)];
            raster("strand_texel_vs", fragment, &groups, Some(wgpu::TextureFormat::Rgba32Float), None)
        };
        let (texels, texels_early) = (texels("strand_texel_fs", &texel_bgl), texels("strand_texel_early_fs", &texel_early_bgl));
        let own = [Some(&order_bgl)];
        let scan = ["sum_pixels", "sum_blocks", "scan_tops", "scan_blocks", "scan_pixels"].map(|entry| compute(&order, entry, &own));
        let [place, rank] = ["place", "rank"].map(|entry| compute(&order, entry, &own));
        let plan = compute(&order, "plan", &[own[0], Some(&plan_bgl)]);
        let blend = compute(&order, "blend", &[own[0], Some(&blend_bgl)]);
        let store = compute(&order, "store", &[own[0], Some(&store_bgl)]);

        let held = LISTS * list;
        let args = words(d, "scalp stacks arguments", ARGS, U::STORAGE | U::INDIRECT | U::COPY_SRC);
        let records = words(d, "scalp stacks records", held * RECORD_WORDS, U::STORAGE);
        let sorted = words(d, "scalp stacks sorted", held, U::STORAGE);
        let shaded = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("scalp stacks shaded"),
            size: wgpu::Extent3d { width: WIDTH, height: rows(list), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: T::RENDER_ATTACHMENT | T::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            queue: q.clone(),
            list,
            cull,
            record,
            spread,
            scan,
            plan,
            place,
            rank,
            texels,
            texels_early,
            blend,
            store,
            lens,
            cull_bgl,
            record_bgl,
            texel_early_bgl,
            order_bgl,
            blend_bgl,
            store_bgl,
            plan_bg: bind(d, &plan_bgl, &[(0, args.as_entire_binding())]),
            texel_bg: bind(
                d,
                &texel_bgl,
                &[(10, args.as_entire_binding()), (11, records.as_entire_binding()), (12, sorted.as_entire_binding())],
            ),
            size: words(d, "scalp stacks size", SIZE_WORDS, U::UNIFORM | U::COPY_DST),
            counts: words(d, "scalp stacks counters", LISTS * COUNTER_STRIDE, U::STORAGE | U::COPY_DST),
            found: words(d, "scalp stacks triangles", MAX_SECTIONS * 8, U::STORAGE),
            draw: words(d, "scalp stacks draw", DRAW_WORDS, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC),
            tags: words(d, "scalp stacks tags", held * 2, U::STORAGE),
            records,
            placed: words(d, "scalp stacks placed", held * 2, U::STORAGE),
            sorted,
            args,
            shaded_view: shaded.create_view(&Default::default()),
            shaded,
            written: Mutex::new([0; SIZE_WORDS as usize]),
            samples: crate::city_counts::Ring::new(d, (ARGS - TOTAL) as usize),
            issued: std::sync::atomic::AtomicU64::new(u64::MAX),
            target: Mutex::new(None),
            early: Mutex::new(None),
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        let buffers = [&self.size, &self.counts, &self.found, &self.draw, &self.tags, &self.records, &self.placed, &self.sorted, &self.args];
        buffers.iter().map(|b| b.size()).sum::<u64>()
            + 3 * 4 * u64::from(ARGS - TOTAL)
            + u64::from(self.shaded.width() * self.shaded.height()) * 16
            + self.target.lock().unwrap().as_ref().map_or(0, |t| {
                let depths = u64::from(t.then.is_some()) + t.own.as_ref().map_or(0, |(layers, _)| u64::from(*layers));
                t.bytes + depths * u64::from(t.size.0 * t.size.1) * 4
            })
    }

    fn target(&self, d: &wgpu::Device, order: &Order, size: (u32, u32)) -> Target {
        let area = tile_area(size.0, size.1).expect("validated tile grid");
        let tops = area.div_ceil(256);
        let pixels = words(d, "scalp stacks pixels", area, U::STORAGE | U::COPY_DST);
        let bases = words(d, "scalp stacks bases", area + 1, U::STORAGE);
        let blocks = words(d, "scalp stacks blocks and tiles", tops + tops.div_ceil(256) + area / LISTS, U::STORAGE);
        let whole = wgpu::Buffer::as_entire_binding;
        Target {
            size,
            bytes: pixels.size() + bases.size() + blocks.size(),
            record: bind(
                d,
                &self.record_bgl,
                &[
                    (0, whole(&self.size)),
                    (1, whole(&order.stream)),
                    (5, whole(&self.found)),
                    (6, whole(&self.counts)),
                    (7, whole(&self.tags)),
                    (8, whole(&self.records)),
                    (9, whole(&pixels)),
                ],
            ),
            order: bind(
                d,
                &self.order_bgl,
                &[
                    (0, whole(&self.size)),
                    (1, whole(&self.counts)),
                    (2, whole(&self.tags)),
                    (3, whole(&pixels)),
                    (4, whole(&bases)),
                    (5, whole(&blocks)),
                    (6, whole(&self.placed)),
                    (7, whole(&self.sorted)),
                ],
            ),
            pixels,
            then: None,
            own: None,
        }
    }

    /// (`--strand-record-early`) Records the frame's scalp now, for `encode` later in the frame.
    pub(super) fn record_early(&self, enc: &mut wgpu::CommandEncoder, s: &Scalp<'_>) {
        let depth = s.depth.texture();
        *self.early.lock().unwrap() = None;
        if s.sections == 0 || depth.sample_count() != 1 || !depth.usage().contains(T::TEXTURE_BINDING | T::COPY_SRC) || !supported(&s.look.device, depth) {
            return;
        }
        let mut target = self.target.lock().unwrap();
        let target = self.sized(&mut target, s);
        let (copy, view) = target.then.get_or_insert_with(|| {
            let copy = s.look.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scalp stacks depth"),
                size: depth.size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: depth.format(),
                usage: T::RENDER_ATTACHMENT | T::TEXTURE_BINDING | T::COPY_DST,
                view_formats: &[],
            });
            let view = copy.create_view(&Default::default());
            (copy, view)
        });
        // A pass with the scene's own depth attached would hold up every pass that reads it.
        enc.copy_texture_to_texture(depth.as_image_copy(), copy.as_image_copy(), depth.size());
        let view = view.clone();
        self.record(enc, s, target, &view, None);
        *self.early.lock().unwrap() = Some(Early { frame: s.frame, sections: s.sections, depth: depth.clone() });
    }

    /// The buffers for the size of `s.depth`, and the sizes the shaders read.
    fn sized<'a>(&self, target: &'a mut Option<Target>, s: &Scalp<'_>) -> &'a mut Target {
        let size = (s.depth.texture().width(), s.depth.texture().height());
        let d = &s.look.device;
        if target.as_ref().is_none_or(|t| t.size != size) {
            *target = Some(self.target(d, s.order, size));
        }
        let held = target.as_mut().unwrap();
        let (layers, reach) = if self.spread.is_some() { layers(d, size, spread_wanted()) } else { (0, 0) };
        if held.own.as_ref().map_or(0, |(n, _)| *n) != layers {
            held.own = (layers > 1).then(|| {
                // Cleared and dropped in the pass that uses it, so it costs no memory traffic.
                let own = d.create_texture(&wgpu::TextureDescriptor {
                    label: Some("scalp stacks depth of each layer"),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: layers },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: crate::DEPTH_FORMAT,
                    usage: T::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                (layers, own.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }))
            });
        }
        let params = [size.0, size.1, s.sections, self.list, layers, reach, s.frame, 0];
        let mut written = self.written.lock().unwrap();
        if *written != params {
            self.queue.write_buffer(&self.size, 0, bytemuck::cast_slice(&params));
            *written = params;
        }
        held
    }

    /// Draws the frame's scalp, or returns false without a trace when the targets cannot be
    /// read and written by a compute pass.
    pub(super) fn encode(&self, enc: &mut wgpu::CommandEncoder, f: &Frame<'_>) -> bool {
        let s = &f.scalp;
        let (color, depth) = (f.color.texture(), s.depth.texture());
        let early = self.early.lock().unwrap().take();
        if color.format() != wgpu::TextureFormat::Rgba16Float
            || !color.usage().contains(T::TEXTURE_BINDING | T::STORAGE_BINDING)
            || !depth.usage().contains(T::TEXTURE_BINDING)
            || color.sample_count() != 1
            || depth.sample_count() != 1
            || color.size() != depth.size()
            || !supported(&s.look.device, depth)
            || s.sections == 0
        {
            return false;
        }
        let mut target = self.target.lock().unwrap();
        let target = self.sized(&mut target, s);
        let early = target.then.as_ref().filter(|_| early.is_some_and(|e| e == Early { frame: s.frame, sections: s.sections, depth: depth.clone() }));
        if early.is_none() {
            self.record(enc, s, target, s.depth, f.stamps.as_ref());
        }
        self.blend(enc, f, target, early.map(|(_, view)| view));
        self.samples.record(enc, &[(&self.args, 4 * u64::from(TOTAL), 4 * u64::from(ARGS - TOTAL))]);
        self.issued.store(u64::from(s.frame), std::sync::atomic::Ordering::Release);
        true
    }

    /// Steps 1 to 3, tested against `depth`.
    fn record(&self, enc: &mut wgpu::CommandEncoder, s: &Scalp<'_>, target: &Target, depth: &wgpu::TextureView, stamps: Option<&wgpu::RenderPassTimestampWrites<'_>>) {
        let d = &s.look.device;
        let size = target.size;
        let whole = wgpu::Buffer::as_entire_binding;
        let view = wgpu::BindingResource::TextureView;
        let lens = [
            bind(d, &self.lens[0], &[(0, whole(s.hero_frame))]),
            bind(d, &self.lens[1], &[(0, whole(s.look.look_buffer())), (6, whole(&s.look.sky.uniform))]),
            bind(d, &self.lens[2], &[(0, whole(s.strands[0])), (1, whole(s.strands[1])), (2, whole(s.strands[2])), (3, whole(s.strands[3]))]),
        ];
        let cull = bind(
            d,
            &self.cull_bgl,
            &[(0, whole(&self.size)), (1, whole(&s.order.stream)), (2, whole(&self.found)), (3, whole(&self.draw)), (4, view(depth))],
        );
        let at = |word: u32| u64::from(word) * 4;
        let spread = self.spread.as_ref().zip(target.own.as_ref());

        enc.clear_buffer(&self.counts, 0, None);
        enc.clear_buffer(&self.draw, 0, None);
        enc.clear_buffer(&target.pixels, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scalp stacks triangles"),
                timestamp_writes: stamps.map(|s| wgpu::ComputePassTimestampWrites {
                    query_set: s.query_set,
                    beginning_of_pass_write_index: s.beginning_of_pass_write_index,
                    end_of_pass_write_index: None,
                }),
            });
            pass.set_pipeline(spread.map_or(&self.cull, |(s, _)| &s.cull));
            for (group, bg) in lens.iter().chain([&cull]).enumerate() {
                pass.set_bind_group(group as u32, bg, &[]);
            }
            pass.dispatch_workgroups(s.sections.div_ceil(64), 1, 1);
            if let Some((spread, _)) = spread {
                pass.set_pipeline(&spread.plan);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        if let Some((spread, (_, own))) = spread {
            let record = bind(
                d,
                &spread.bgl,
                &[
                    (0, whole(&self.size)),
                    (1, whole(&s.order.stream)),
                    (4, view(depth)),
                    (5, whole(&self.found)),
                    (6, whole(&self.counts)),
                    (7, whole(&self.tags)),
                    (8, whole(&self.records)),
                    (9, whole(&target.pixels)),
                    (15, whole(&self.draw)),
                ],
            );
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scalp stacks record"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: own,
                    // The nearest depth: nothing passes where the fill did not reach.
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::pass_stamps::stamp("scalp stacks record").render(),
                ..Default::default()
            });
            for (group, bg) in lens.iter().chain([&record]).enumerate() {
                pass.set_bind_group(group as u32, bg, &[]);
            }
            pass.set_pipeline(&spread.fill);
            pass.draw_indirect(&self.draw, at(4));
            pass.set_pipeline(&spread.record);
            pass.draw_indirect(&self.draw, 0);
        } else {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scalp stacks record"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
                timestamp_writes: crate::pass_stamps::stamp("scalp stacks record").render(),
                ..Default::default()
            });
            pass.set_pipeline(&self.record);
            for (group, bg) in lens.iter().chain([&target.record]).enumerate() {
                pass.set_bind_group(group as u32, bg, &[]);
            }
            pass.draw_indirect(&self.draw, 0);
        }
        crate::frame_order::before(enc, crate::frame_order::SCALP_ORDER);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("scalp stacks order"), timestamp_writes: crate::pass_stamps::stamp("scalp stacks order").compute() });
            pass.set_bind_group(0, &target.order, &[]);
            let blocks = tile_area(size.0, size.1).expect("validated tile grid").div_ceil(256);
            let tops = blocks.div_ceil(256);
            for (pipe, groups) in self.scan.iter().zip([blocks, tops, 1, tops, blocks]) {
                pass.set_pipeline(pipe);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            pass.set_pipeline(&self.plan);
            pass.set_bind_group(1, &self.plan_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            for (pipe, word) in [(&self.place, PLACE), (&self.rank, RANK)] {
                pass.set_pipeline(pipe);
                pass.dispatch_workgroups_indirect(&self.args, at(word));
            }
        }
        crate::frame_order::after(enc, crate::frame_order::SCALP_ORDER);
    }

    /// Steps 4 and 5. `then` is the depth an early record was tested against.
    fn blend(&self, enc: &mut wgpu::CommandEncoder, f: &Frame<'_>, target: &Target, then: Option<&wgpu::TextureView>) {
        let s = &f.scalp;
        let d = &s.look.device;
        let view = wgpu::BindingResource::TextureView;
        let whole = wgpu::Buffer::as_entire_binding;
        let at = |word: u32| u64::from(word) * 4;
        let blend = bind(d, &self.blend_bgl, &[(1, view(&self.shaded_view)), (2, view(f.color))]);
        let store = bind(d, &self.store_bgl, &[(3, view(f.color))]);
        let tested = then.map(|then| {
            bind(
                d,
                &self.texel_early_bgl,
                &[
                    (0, whole(&self.size)),
                    (4, view(s.depth)),
                    (10, whole(&self.args)),
                    (11, whole(&self.records)),
                    (12, whole(&self.sorted)),
                    (13, view(then)),
                    (14, whole(&self.tags)),
                ],
            )
        });
        let (texels, texel_bg) = tested.as_ref().map_or((&self.texels, &self.texel_bg), |bg| (&self.texels_early, bg));
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scalp stacks shade"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.shaded_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                // Otherwise the pass over the triangles took the first stamp.
                timestamp_writes: f.stamps.as_ref().filter(|_| then.is_some()).map(|s| wgpu::RenderPassTimestampWrites {
                    query_set: s.query_set,
                    beginning_of_pass_write_index: s.beginning_of_pass_write_index,
                    end_of_pass_write_index: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(texels);
            pass.set_bind_group(0, f.hero_bg, &[]);
            s.look.bind_main_resolved(&mut pass);
            pass.set_bind_group(3, texel_bg, &[]);
            pass.draw_indirect(&self.args, at(TEXELS));
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("scalp stacks blend"), timestamp_writes: crate::pass_stamps::stamp("scalp stacks blend").compute() });
            pass.set_bind_group(0, &target.order, &[]);
            for (pipe, bg) in [(&self.blend, &blend), (&self.store, &store)] {
                pass.set_pipeline(pipe);
                pass.set_bind_group(1, bg, &[]);
                pass.dispatch_workgroups_indirect(&self.args, at(BLEND));
            }
        }
        // Only when a list overflowed: no instance otherwise.
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scalp stacks overflow"),
            timestamp_writes: f.stamps.as_ref().map(|s| wgpu::RenderPassTimestampWrites {
                query_set: s.query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: s.end_of_pass_write_index,
            }),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: f.color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: s.depth, depth_ops: None, stencil_ops: None }),
            ..Default::default()
        });
        pass.set_pipeline(f.ordered);
        pass.set_bind_group(0, f.hero_bg, &[]);
        s.look.bind_main_resolved(&mut pass);
        pass.set_bind_group(2, f.draw_bg, &[]);
        pass.set_vertex_buffer(0, s.order.stream.slice(..));
        pass.draw_indirect(&self.args, at(ORDERED));
    }
}

#[cfg(test)]
pub(super) mod tests;
