//! (`--lumen-haze`; lab toggle `lumen_haze_beams`) The sun's beams in the near air: a march a texel
//! of `factor` x `factor` render pixels (beams.wgsl) in place of the froxels' sun light out to `END_M`.
//!
//! Three dispatches in the lit fog's pass: `lhz_bm_march` (one ray a half pixel, `STEPS` shadow
//! looks), `lhz_bm_filter` (3 x 3 depth-aware tent and history), `lhz_bm_stamp`. The image for the
//! resolve lives behind the first `HEAD` words of the lit fog's state buffer, which the resolve already
//! binds, so no layout of the sky's changes.

/// Steps a ray; more are taken near the eye (depth goes as u^1.5).
pub(crate) const STEPS: u32 = 24;
/// Steps that share one reading of the medium.
pub(crate) const MEDIUM_EVERY: u32 = 4;
/// The view depth (m) from which the froxels take the sun's light over, and where the march ends.
pub(crate) const NEAR_M: f32 = 110.0;
pub(crate) const END_M: f32 = 150.0;
/// The new frame's weight in the history.
pub(crate) const NEW_WEIGHT: f32 = 0.1;
/// The history is held within this many standard deviations of the 3 x 3 neighbourhood.
pub(crate) const CLIP: f32 = 3.0;
/// The turn (rad) of a ray's middle point to the eye at which the new frame takes half. INFERRED.
pub(crate) const TURN_RAD: f32 = 0.01;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The bindings (all in group 0 of lit_fog.wgsl's module) each entry point takes.
pub(crate) const ENTRIES: [(&str, &[u32]); 3] = [
    ("lhz_bm_march", &[0, 1, 4, 5, 6, 7, 16, 17, 18, 19, 20, 22, 23]),
    ("lhz_bm_filter", &[0, 1, 11, 22, 24, 25, 26]),
    ("lhz_bm_stamp", &[0, 1, 11, 22]),
];

pub(crate) fn wanted() -> bool {
    crate::lab::toggle_bool("lumen_haze_beams", true)
}

/// The image holds at most this many lines above 1080 of render: 4 px texels at 2160, 3 at 1440.
pub(crate) const LINES: u32 = 540;

/// Render pixels to a texel each way, from the drawn (active) lines (beams.wgsl `lhz_bm_factor`).
pub(crate) fn factor(active_lines: u32) -> u32 {
    active_lines.div_ceil(LINES).max(2)
}

/// The image made for a depth texture's size: half of it up to 1080 lines. Above, `LINES` high and as
/// wide as the same shape at that height, one texel spare for dynamic resolution's even rounding:
/// room for every smaller drawn size too (beams.wgsl `lhz_bm_half`).
pub(crate) fn image_size(depth: [u32; 2]) -> [u32; 2] {
    let [w, h] = depth.map(|n| n.max(1));
    if h <= 2 * LINES { [w.div_ceil(2), h.div_ceil(2)] } else { [(w * LINES).div_ceil(h) + 1, LINES] }
}

/// The words before the image in the lit fog's state buffer: 0 the frame of the froxels, 1 the
/// frame of the image, 2 and 3 its size, 4 the haze at the ground (far.rs), 5 its `factor`, 6
/// and 7 the drawn pixels it was made for (the next frame reads the history at that size).
pub(crate) const HEAD: u32 = 8;

/// The lit fog's state buffer: its first words and two a half pixel.
pub(crate) fn state_bytes(half: [u32; 2]) -> u64 {
    4 * u64::from(HEAD) + 8 * u64::from(half[0]) * u64::from(half[1])
}

/// GPU bytes over the lit fog's own: three images and the buffer's part.
pub(crate) fn bytes(half: [u32; 2]) -> u64 {
    32 * u64::from(half[0]) * u64::from(half[1])
}

fn constants() -> String {
    format!(
        "\nconst LHZ_BM_HEAD: u32 = {HEAD}u;\nconst LHZ_BM_LINES: u32 = {LINES}u;\nconst LHZ_BM_STEPS: u32 = {STEPS}u;\nconst LHZ_BM_MEDIUM_EVERY: u32 = {MEDIUM_EVERY}u;\nconst LHZ_BM_NEAR_M: f32 = {NEAR_M:?};\nconst LHZ_BM_END_M: f32 = {END_M:?};\nconst LHZ_BM_NEW_WEIGHT: f32 = {NEW_WEIGHT:?};\nconst LHZ_BM_CLIP: f32 = {CLIP:?};\nconst LHZ_BM_TURN_RAD: f32 = {TURN_RAD:?};\n// 1 / k, exact at 2 whatever the card does with a division\nfn lhz_bm_scale(k: u32) -> f32 {{ return select(1. / f32(k), .5, k == 2u); }}\n"
    )
}

fn parts() -> (&'static str, &'static str) {
    let text = crate::wgsl!("beams.wgsl");
    let rest = text.split_once("// lhz:beams_fog\n").expect("beams.wgsl parts").1;
    rest.split_once("// lhz:beams_sky\n").expect("beams.wgsl parts")
}

/// What lit_fog.wgsl gets (lumen_haze.rs `fog`).
pub(crate) fn fog_part() -> String {
    format!("{}{}", constants(), parts().0)
}

/// The resolve's text with the marched light added to the lit fog's; as it is without the switch.
/// After lumen_haze.rs `resolve`.
pub(crate) fn resolve(mut text: String) -> String {
    if !super::launched() {
        return text;
    }
    super::swap(
        &mut text,
        "    let lhz_air = rs_lit_fog(uv, dist, ray);\n",
        "    var lhz_air = rs_lit_fog(uv, dist, ray);\n    lhz_air += vec4f(rs_lhz_beams(uv, dist, ray), 0.);\n",
    );
    text.push_str(&constants());
    text.push_str(parts().1);
    text
}

/// The layouts and pipelines, made with the lit fog's; the images at `image_size` of the depth's.
pub(crate) struct Beams {
    pub half: [u32; 2],
    passes: [(wgpu::BindGroupLayout, wgpu::ComputePipeline); 3],
    raw: wgpu::TextureView,
    hist: [wgpu::TextureView; 2],
    /// The groups by parity, and the views they were made with (the depth, the sun's maps).
    binds: Option<([wgpu::TextureView; 3], [[wgpu::BindGroup; 3]; 2])>,
}

/// What the groups bind besides the beams' own images.
pub(crate) struct Inputs<'a> {
    pub look: &'a crate::look::LookGpu,
    pub state: &'a wgpu::Buffer,
    pub params: &'a wgpu::Buffer,
    pub depth: &'a wgpu::TextureView,
    pub far_shadow: &'a wgpu::TextureView,
}

impl Beams {
    pub fn new(d: &wgpu::Device, module: &wgpu::ShaderModule, half: [u32; 2]) -> Self {
        let passes = ENTRIES.map(|(name, bindings)| {
            let entries: Vec<_> = bindings.iter().map(|&b| layout_entry(b)).collect();
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(name), entries: &entries });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(name), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&layout), module, entry_point: Some(name), compilation_options: Default::default(), cache: None });
            (bgl, pipe)
        });
        let image = |label: &str| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: half[0], height: half[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        Self { half, passes, raw: image("lumen-haze-march"), hist: [image("lumen-haze-beams-0"), image("lumen-haze-beams-1")], binds: None }
    }

    /// Makes the groups anew when the depth or a shadow map is another one.
    pub fn bind(&mut self, d: &wgpu::Device, i: Inputs<'_>) {
        let made_for = [i.depth.clone(), i.look.shadow_array.clone(), i.far_shadow.clone()];
        if self.binds.as_ref().is_some_and(|(m, _)| *m == made_for) {
            return;
        }
        let sky = &i.look.sky;
        let groups = std::array::from_fn(|p: usize| {
            std::array::from_fn(|k: usize| {
                let entries: Vec<_> = ENTRIES[k]
                    .1
                    .iter()
                    .map(|&binding| {
                        let view = |v| wgpu::BindingResource::TextureView(v);
                        let resource = match binding {
                            0 => i.look.look_buffer().as_entire_binding(),
                            1 => sky.uniform.as_entire_binding(),
                            4 => view(&sky.sheet_view),
                            5 => view(&sky.noise_view),
                            6 => view(&sky.clouds.base_view),
                            7 => wgpu::BindingResource::Sampler(&sky.rep),
                            11 => i.state.as_entire_binding(),
                            16 => wgpu::BindingResource::Sampler(&i.look.cmp_sampler),
                            17 => view(&i.look.shadow_array),
                            18 => view(i.far_shadow),
                            19 => view(&sky.clouds.shadow_view),
                            20 => i.params.as_entire_binding(),
                            22 => view(i.depth),
                            23 => view(&self.raw),
                            24 => view(&self.raw),
                            25 => view(&self.hist[p ^ 1]),
                            26 => view(&self.hist[p]),
                            _ => unreachable!("beams binding {binding}"),
                        };
                        wgpu::BindGroupEntry { binding, resource }
                    })
                    .collect();
                d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(ENTRIES[k].0), layout: &self.passes[k].0, entries: &entries })
            })
        });
        self.binds = Some((made_for, groups));
        crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 6);
    }

    pub fn draw(&self, pass: &mut wgpu::ComputePass<'_>, parity: usize) {
        let Some((_, groups)) = &self.binds else { return };
        let tiles = self.half.map(|n| n.div_ceil(8));
        for (k, (_, pipe)) in self.passes.iter().enumerate() {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &groups[parity][k], &[]);
            let [x, y] = if k == 2 { [1, 1] } else { tiles };
            pass.dispatch_workgroups(x, y, 1);
        }
    }
}

fn layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    use wgpu::{BindingType, BufferBindingType, SamplerBindingType, TextureSampleType, TextureViewDimension as Dim};
    let buffer = |ty| BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
    let texture = |sample_type, view_dimension| BindingType::Texture { sample_type, view_dimension, multisampled: false };
    let float = |filterable, dim| texture(TextureSampleType::Float { filterable }, dim);
    let ty = match binding {
        0 | 1 | 20 => buffer(BufferBindingType::Uniform),
        11 => buffer(BufferBindingType::Storage { read_only: false }),
        4 | 19 => float(true, Dim::D2),
        5 | 6 => float(true, Dim::D3),
        7 => BindingType::Sampler(SamplerBindingType::Filtering),
        16 => BindingType::Sampler(SamplerBindingType::Comparison),
        17 | 18 => texture(TextureSampleType::Depth, Dim::D2Array),
        22 => texture(TextureSampleType::Depth, Dim::D2),
        24 | 25 => float(false, Dim::D2),
        23 | 26 => BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: FORMAT, view_dimension: Dim::D2 },
        _ => unreachable!("beams binding {binding}"),
    };
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None }
}
