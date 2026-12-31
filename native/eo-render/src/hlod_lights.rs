//! stage 3, the far city's street lamps by night: one point sprite
//! per lamp of the citywide set the sky slice is given (`set_lamps`: the JS
//! fallback placement on the street contract's segments, standing on the
//! drawn surface), drawn past `NEAR_M` (where the frame's own gathered lights,
//! at most `sky::FRAME_LIGHT_CAP`, draw their luminaires and pools), faded in
//! to `FULL_M`. Energy-kept (the lamp's intensity over the area its pixels
//! cover), fogged as the city is, additive in the HDR target after the sky,
//! depth-tested against the city. The far cells' and districts' lit windows
//! are their own shader's (hlod_draw.wgsl `hl_windows`).
//!
//! `--lamp-ownership` (opt-in, off by default, works with `--source-lighting`):
//! one draw shows each static lamp's lens. The sky's gather decides per lamp
//! and frame (sky_lights.wgsl `lt_far_lens`, mirrored by `far_draws_lens`):
//! this sprite where it shows more of the lamp than the near lens would, the
//! near lens elsewhere, so each lamp is as bright as its brighter draw was
//! before the switch and the two are equal where the lamp changes hands. The
//! gather marks the lamps whose near lens draws and this draw skips them.
//! With the switch off the shader text, the bind layout and the lamp records
//! are the ones from before it.
//!
//! `--far-lamp-photometry` changes nothing here: its first law dimmed this
//! sprite to the near lens's level (about 1/50 for a cut-off head), which the
//! night overlook does not support, and was taken out. The two draws still
//! disagree about a cut-off head's intensity toward an eye outside its cone
//! (the near lens: `LT_EYE_LENS_FLOOR` of the nadir; this sprite: the nadir
//! intensity); which is right is a measurement, not a choice made here.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub const NEAR_M: f32 = 450.0;
pub const FULL_M: f32 = 650.0;
/// Sprite radius, pixels.
pub const RADIUS_PX: f32 = 1.6;

/// The near lens's disc is flat to this share of its radius, then falls to
/// the rim along a smoothstep (sky_fx.wgsl `sprite_fs`) ...
pub const LENS_DISC_INNER: f32 = 0.6;
/// ... so it shows this share of the intensity a flat disc would
/// (inner + 0.3 (1 - inner)^2). Copied: the near lens has no such constant;
/// the gather's copy is `LT_LENS_DISC`.
pub const LENS_DISC_SHARE: f32 = 0.648;

/// (`--lamp-ownership`) Whether this sprite, not the near lens, draws a
/// static lamp `distance_m` from the eye whose near lens would send the eye
/// `lens_eye` of its intensity (1, or a cut-off head's share with
/// `--night-photometry`). The gather's rule (sky_lights.wgsl `lt_far_lens`):
/// the sprite shows the intensity times its fade-in, the lens
/// `LENS_DISC_SHARE` of the intensity toward the eye, and the brighter draws.
pub fn far_draws_lens(distance_m: f32, lens_eye: f32) -> bool {
    let t = ((distance_m - NEAR_M) / (FULL_M - NEAR_M)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t) > LENS_DISC_SHARE * lens_eye
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FarLamp {
    pub pos: [f32; 3],
    pub candela: f32,
    pub color: [f32; 3],
    pub pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    range: [f32; 4],
    px: [f32; 4],
}

pub const WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("hlod_lights.wgsl"));

/// The far lamps' records, in the order of the sky's static lamps (the
/// ownership bits go by this index).
pub(crate) fn far_lamps(lamps: &[eo_sky::lights::LampLight]) -> Vec<FarLamp> {
    lamps
        .iter()
        .map(|l| FarLamp {
            pos: [l.pos[0] as f32, l.pos[1] as f32, l.pos[2] as f32],
            candela: l.candela as f32,
            color: [l.color[0] as f32, l.color[1] as f32, l.color[2] as f32],
            pad: 0.0,
        })
        .collect()
}

/// In the water's list a point lamp (a bridge's string, a tower's) says that it
/// shines all ways; a street lantern does not, however high its street stands.
pub(crate) fn mark_all_round(columns: &mut [FarLamp], lamps: &[eo_sky::lights::LampLight]) {
    for (c, l) in columns.iter_mut().zip(lamps) {
        if l.kind == eo_sky::lights::LampKind::Point {
            c.pad = crate::water_columns::ALL_ROUND;
        }
    }
}

/// Group 2's layout: the lamp records and the frame's parameters, and with
/// lamp ownership the sky's light counter (the vertex stage reads its bits).
pub(crate) fn layout_entries(lamp_ownership: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let mut entries = vec![
        wgpu::BindGroupLayoutEntry { binding: 0, visibility: vf, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
        wgpu::BindGroupLayoutEntry { binding: 1, visibility: vf, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
    ];
    if lamp_ownership {
        entries.push(wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX, ..entries[0] });
    }
    entries
}

/// Whether the sky's fx pass, which draws the near lenses, runs over this
/// depth target: it samples a single-sample depth (look.rs `depth_now`).
pub(crate) fn near_lenses_draw(samples: u32, usage: wgpu::TextureUsages, format: wgpu::TextureFormat) -> bool {
    samples == 1 && usage.contains(wgpu::TextureUsages::TEXTURE_BINDING) && format == crate::DEPTH_FORMAT
}

/// (`--lamp-ownership`) The bytes of the sky's light counter bound as the
/// ownership bits: all of it (None) where the near lenses draw. Elsewhere the
/// count words alone, so no lamp reads as owned and every far sprite stays.
pub(crate) fn claim_window(near_lenses: bool) -> Option<wgpu::BufferSize> {
    if near_lenses { None } else { wgpu::BufferSize::new(crate::sky::LIGHT_COUNTER_BYTES) }
}

/// This draw's shader: the far city's source, then this file's text with its
/// switch's blocks in or out.
pub(crate) fn shader_source() -> String {
    let src = format!("{}\n{}", crate::look::city_shader_source_far(), crate::look::sf_select(&WGSL));
    // (`--far-shore-lights`) the far shore's records keep their colours and depth
    if crate::far_shore_lights::on() { crate::far_shore_lights::patch(&src) } else { src }
}

/// The far lamps' draw, from the WGSL in force (`FarLights::new`, and again in the resident
/// lab: `lab_pipe_build`).
fn pipeline(d: &wgpu::Device, draw_bgl: &wgpu::BindGroupLayout, main_bgl: &wgpu::BindGroupLayout, bgl: &wgpu::BindGroupLayout, sample_count: u32, debug_ids: bool) -> wgpu::RenderPipeline {
    let module = crate::pipeline_threads::module(d, Some("hlod_lights.wgsl"), &shader_source());
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hlod-far-lamps-layout"), bind_group_layouts: &[Some(draw_bgl), Some(main_bgl), Some(bgl)], immediate_size: 0 });
    let add = wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    };
    let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: Some(add), write_mask: wgpu::ColorWrites::ALL };
    let ids = wgpu::ColorTargetState { format: crate::IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty() };
    let targets_ids = [Some(color.clone()), Some(ids)];
    let targets = [Some(color)];
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("hlod-far-lamps"),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("far_lamp_vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("far_lamp_fs"), compilation_options: Default::default(), targets: if debug_ids { &targets_ids } else { &targets } }),
        multiview_mask: None,
        cache: None,
    })
}

pub struct FarLights {
    pipeline: wgpu::RenderPipeline,
    /// (the resident lab) the draw's builder.
    lab: Option<Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>>,
    bg: wgpu::BindGroup,
    fallback: Option<wgpu::BindGroup>,
    params: wgpu::Buffer,
    pub count: u32,
    pub bytes: u64,
}

pub struct FarLightsInit<'a> {
    pub device: &'a wgpu::Device,
    pub draw_bgl: &'a wgpu::BindGroupLayout,
    pub main_bgl: &'a wgpu::BindGroupLayout,
    pub sample_count: u32,
    pub debug_ids: bool,
    pub sky: &'a crate::sky::SkyGpu,
    pub lamps: &'a [eo_sky::lights::LampLight],
}

impl FarLights {
    pub fn new(i: &FarLightsInit) -> Self {
        let d = i.device;
        // (`--lamp-ownership`) The counter has already been cleared and
        // written by this frame's sky gather. Do not rely on last frame's
        // depth eligibility.
        let claims = i.sky.lamp_ownership();
        debug_assert_eq!(claims, crate::look::shader_features().lamp_ownership_active(), "the sky and this draw are compiled for one feature set");
        let mut lamps = far_lamps(i.lamps);
        // The gather may leave a lamp's lens to these sprites only once they exist.
        i.sky.set_far_lamps(lamps.len() as u32);
        // (`--far-shore-lights`) after the city's, which the ownership bits index
        crate::far_shore_lights::append_to(&mut lamps);
        let data: Vec<FarLamp> = if lamps.is_empty() { vec![FarLamp::zeroed()] } else { lamps.clone() };
        let buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hlod-far-lamps"), contents: bytemuck::cast_slice(&data), usage: wgpu::BufferUsages::STORAGE });
        // (`--long-reflections`) their columns on the water, by position, with
        // the lights drawn as surfaces that have no lamp of their own
        if crate::long_reflections::on() {
            let mut columns = lamps.clone();
            mark_all_round(&mut columns, i.lamps);
            let gains = crate::natural_sky::lamp_gains();
            let mut extra = far_lamps(&crate::landmarks::sky_lamps(&eo_landmarks::lights::reflection_lights()));
            for l in &mut extra {
                l.pad = crate::water_columns::ALL_ROUND;
                if gains[3] > 0.0 {
                    l.color = crate::natural_sky::balanced(l.color.map(f64::from), gains).map(|c| c as f32);
                }
            }
            columns.extend(extra);
            i.sky.set_far_columns(columns);
        }
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("hlod-far-lamp-params"), size: std::mem::size_of::<Params>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hlod-far-lamps-bgl"), entries: &layout_entries(claims),
        });
        let bind = |size: Option<wgpu::BufferSize>| {
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
            ];
            if claims {
                entries.push(wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &i.sky.counter, offset: 0, size,
                    }),
                });
            }
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hlod-far-lamps-bg"), layout: &bgl, entries: &entries,
            })
        };
        let bg = bind(claim_window(true));
        let fallback = claims.then(|| bind(claim_window(false)));
        let make = {
            let (d, draw_bgl, main_bgl, sample_count, debug_ids) = (d.clone(), i.draw_bgl.clone(), i.main_bgl.clone(), i.sample_count, i.debug_ids);
            move || pipeline(&d, &draw_bgl, &main_bgl, &bgl, sample_count, debug_ids)
        };
        let pipeline = make();
        let lab: Option<Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>> = crate::lab::enabled().then(|| Box::new(make) as _);
        Self { pipeline, lab, bg, fallback, params, count: lamps.len() as u32, bytes: (data.len() * std::mem::size_of::<FarLamp>()) as u64 }
    }

    /// (the resident lab) The draw built again from the WGSL in force (None outside the lab).
    pub(crate) fn lab_pipe_build(&self) -> Option<wgpu::RenderPipeline> {
        self.lab.as_ref().map(|b| b())
    }

    /// (the resident lab) Draw with `p` from now on; returns the draw used until now.
    pub(crate) fn lab_pipe_swap(&mut self, p: wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        std::mem::replace(&mut self.pipeline, p)
    }

    /// The frame's pixel scale (2 tan(fov/2) / output height).
    pub fn update(&self, queue: &wgpu::Queue, fov_y_deg: f32, height: u32, on: bool) {
        let px = 2.0 * (fov_y_deg.to_radians() * 0.5).tan() / height.max(1) as f32;
        let p = Params { range: [NEAR_M, FULL_M, RADIUS_PX, if on { 1.0 } else { 0.0 }], px: [px, self.count as f32, 0.0, 0.0] };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
    }

    /// After the sky, in the city pass (groups 0 and 1 bound).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, depth: &wgpu::TextureView) {
        if self.count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        let dt = depth.texture();
        let near = near_lenses_draw(dt.sample_count(), dt.usage(), dt.format());
        let group = if near { &self.bg } else { self.fallback.as_ref().unwrap_or(&self.bg) };
        pass.set_bind_group(2, group, &[]);
        pass.draw(0..6, 0..self.count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, sf_select, with_shader_features};
    use eo_sky::lights::{LampKind, LampLight};
    use wgpu::naga;

    /// hlod_lights.wgsl's bytes before either switch (8f7704d5): what is left
    /// of the file with the switches' blocks cut out.
    const PRE_SWITCH_BYTES: usize = 5826; // 3917, plus the `--lamp-optics` block (run-time: off by its uniform)

    fn validate(label: &str, src: &str) -> naga::Module {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}:\n{}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        // wgpu builds naga's Metal writer on Apple targets only.
        #[cfg(target_os = "macos")]
        {
            let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                .unwrap_or_else(|e| panic!("{label} MSL: {e:?}"));
        }
        let _ = &info;
        m
    }

    /// The feature sets to hold: the four states of source lighting and the
    /// two switches, and the sets where a switch is asked for without what it
    /// works with. (name, set, lamp ownership live, far lamp photometry live)
    fn states() -> Vec<(&'static str, ShaderFeatures, bool, bool)> {
        let none = ShaderFeatures::NONE;
        let source = ShaderFeatures { source_lighting: true, night_photometry: true, ..none };
        vec![
            ("source lighting off", none, false, false),
            ("source lighting off, both switches asked", ShaderFeatures { lamp_ownership: true, far_lamp_photometry: true, ..none }, false, false),
            ("source lighting", source, false, false),
            ("source lighting, photometry asked without ownership", ShaderFeatures { far_lamp_photometry: true, ..source }, false, false),
            ("source lighting and lamp ownership", ShaderFeatures { lamp_ownership: true, ..source }, true, false),
            ("source lighting, lamp ownership and far lamp photometry", ShaderFeatures { lamp_ownership: true, far_lamp_photometry: true, ..source }, true, true),
            ("the same without night photometry", ShaderFeatures { lamp_ownership: true, far_lamp_photometry: true, night_photometry: false, ..source }, true, true),
        ]
    }

    /// The sky's light gather, composed as sky.rs composes it.
    fn gather_source() -> String {
        use crate::sky;
        format!(
            "{}\n{}\nconst LT_TILE_M: f32 = {:.1};\n{}{}",
            crate::wgsl!("sky_common.wgsl"),
            sky::sea_wgsl(),
            eo_street::STREET_TILE_M,
            crate::shop_lights::wgsl() + &sky::cine_lamps_wgsl(false) + &sky::night_photometry_wgsl() + &sky::lamp_bounce_wgsl() + &sky::lamp_units_wgsl(),
            sf_select(crate::wgsl!("sky_lights.wgsl"))
        )
    }

    /// hlod_lights.wgsl `fl_has_core` over the counter words bound as the bits.
    /// The first claim word: eight counts, two reaches and 2 x 64 distance bins come before it
    /// (sky_lights.wgsl `LT_HIST_WORD + 2 * LT_BINS`).
    const CLAIM_WORD: usize = 8 + 2 + 2 * 64;

    fn owned(words: &[u32], index: u32) -> bool {
        let word = CLAIM_WORD + (index >> 5) as usize;
        word < words.len() && words[word] & (1 << (index & 31)) != 0
    }

    /// The file's text with every switch block cut out, by hand (not `sf_select`).
    fn without_switch_blocks(src: &str) -> String {
        let mut out = String::new();
        let mut keep = true;
        for line in src.split_inclusive('\n') {
            match line.trim() {
                "// sf:LAMP_OWNERSHIP+" | "// sf:FAR_LAMP_PHOTOMETRY+" => keep = false,
                "// sf:end" => keep = true,
                t => {
                    assert!(!t.starts_with("// sf:"), "a marker this test does not know: {t}");
                    if keep {
                        out.push_str(line);
                    }
                }
            }
        }
        out
    }

    fn lamp(x: f64, kind: LampKind) -> LampLight {
        LampLight { pos: [x, 9.0, 4.0], candela: 480.0, color: [1.0, 0.9, 0.8], range: 13.6, dir: [0.0, -1.0, 0.0], cos_outer: 0.26, cos_inner: 0.5, kind }
    }

    #[test]
    fn switch_states_validate_at_1_and_4_samples() {
        for (name, f, ownership, photometry) in states() {
            with_shader_features(f, || {
                assert_eq!((f.lamp_ownership_active(), f.far_lamp_photometry_active()), (ownership, photometry), "{name}");
                let far = shader_source();
                let m = validate(&format!("far lamps, {name}"), &far);
                for entry in ["far_lamp_vs", "far_lamp_fs"] {
                    assert!(m.entry_points.iter().any(|e| e.name == entry), "{name}: {entry}");
                }
                assert!(!sf_select(&WGSL).contains("// sf:"), "{name}: a marker is left");
                assert_eq!(far.contains("fn fl_has_core("), ownership, "{name}: the ownership test");
                // (`--far-lamp-photometry` changes no text of this draw or of the gather)
                // The module's group 2 is the layout's, binding for binding.
                let mut bound: Vec<u32> = m.global_variables.iter().filter_map(|(_, g)| g.binding.as_ref()).filter(|b| b.group == 2).map(|b| b.binding).collect();
                bound.sort_unstable();
                assert_eq!(bound, layout_entries(ownership).iter().map(|e| e.binding).collect::<Vec<_>>(), "{name}: group 2");

                // The gather writes the bits the far draw reads, or neither holds them.
                let gather = gather_source();
                validate(&format!("light gather, {name}"), &gather);
                assert_eq!(gather.contains("fn lt_claim_core("), ownership, "{name}: the gather's mark");
                assert_eq!(gather.matches("lt_claim_core();").count(), if ownership { 2 } else { 0 }, "{name}: the gather's marks");
                assert_eq!(gather.contains("lt_static_id"), ownership, "{name}: the gather's lamp index");
                assert_eq!(gather.contains("fn lt_far_lens("), ownership, "{name}: the gather's choice of the draw");
                // The near lenses' pass leaves a lens to the far sprite only with ownership,
                // and validates either way (composed as cine_post.rs's glare test composes it).
                let fx = sf_select(crate::wgsl!("sky_fx.wgsl"));
                assert!(!fx.contains("// sf:"), "{name}: a marker is left in sky_fx.wgsl");
                assert_eq!(fx.contains("(u32(l.pad) & 8u) != 0u"), ownership, "{name}: the lens's stand-down");
                let fx_src = format!("{}\n{fx}", crate::look::look_common_source());
                let fx_module = naga::front::wgsl::parse_str(&fx_src).unwrap_or_else(|e| panic!("near lenses, {name}:\n{}", e.emit_to_string(&fx_src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&fx_module)
                    .unwrap_or_else(|e| panic!("near lenses, {name}: {e:?}"));
                let counter = crate::sky::light_counter_bytes(ownership);
                assert_eq!(counter, if ownership { 552 + 8192 } else { 552 }, "{name}: the counter");
                assert_eq!(crate::sky::LIGHT_COUNTER_BYTES as usize, 4 * CLAIM_WORD, "the claims follow the counts, reaches and bins");
                // The gather writes a claim where the far draw reads it.
                assert!(gather.contains("const LT_HIST_WORD: u32 = 10u;") && gather.contains("const LT_BINS: u32 = 64u;"), "{name}: the bins' place");
                assert_eq!(sf_select(&WGSL).contains(&format!("let word = {CLAIM_WORD}u + (index >> 5u);")), ownership, "{name}: the claims' first word");

                for samples in [1u32, 4] {
                    // The city pass's depth: single-sample and bindable (the fx pass
                    // draws the near lenses over it), or the multisampled target (no fx pass).
                    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
                    let near = near_lenses_draw(samples, usage, crate::DEPTH_FORMAT);
                    assert_eq!(near, samples == 1, "{name}, {samples} samples");
                    let bytes = claim_window(near).map_or(counter, |b| b.get());
                    assert!(bytes >= crate::sky::LIGHT_COUNTER_BYTES && bytes <= counter, "{name}, {samples} samples: the window is inside the counter");
                    // With every bit set: a far sprite is skipped only with ownership,
                    // where the near lenses draw, for a lamp the counter has a bit for.
                    let words = vec![u32::MAX; (bytes / 4) as usize];
                    for index in [0, 31, 32, crate::sky::LAMP_CAP - 1, crate::sky::LAMP_CAP] {
                        assert_eq!(owned(&words, index), ownership && near && index < crate::sky::LAMP_CAP, "{name}, {samples} samples, lamp {index}");
                    }
                }
            });
        }
        assert!(!near_lenses_draw(1, wgpu::TextureUsages::RENDER_ATTACHMENT, crate::DEPTH_FORMAT), "a depth the fx pass cannot bind");
    }

    #[test]
    fn switches_off_give_the_shader_layout_and_records_from_before_them() {
        let before = without_switch_blocks(&WGSL);
        assert_eq!(before.len(), PRE_SWITCH_BYTES, "hlod_lights.wgsl outside the switches' blocks is no longer the text from before them; if the change is meant, update PRE_SWITCH_BYTES");
        for word in ["fl_claims", "fl_has_core", "binding(2)"] {
            assert!(!before.contains(word), "{word} outside the switch's blocks");
        }
        let lamps = [lamp(3.0, LampKind::Street), lamp(5.0, LampKind::Point), lamp(4.0, LampKind::Street), lamp(6.0, LampKind::Point)];
        assert!(far_lamps(&lamps).iter().all(|l| l.pad == 0.0), "the records' spare field is unused");
        // The near lenses' and the gather's text outside the switch's blocks, cut by hand.
        let fx_before = without_switch_blocks(crate::wgsl!("sky_fx.wgsl"));
        assert!(!fx_before.contains("& 8u"), "the lens's stand-down outside the switch's block");
        for (name, f, ownership, _) in states() {
            with_shader_features(f, || {
                if !ownership {
                    assert_eq!(sf_select(&WGSL), before, "{name}: the far lamps' text");
                    assert_eq!(shader_source(), format!("{}\n{before}", crate::look::city_shader_source_far()), "{name}: the far lamps' module");
                    assert_eq!(sf_select(crate::wgsl!("sky_fx.wgsl")), fx_before, "{name}: the near lenses' text");
                    let gather = sf_select(crate::wgsl!("sky_lights.wgsl"));
                    for word in ["lt_far_lens", "lt_lens_eye", "LT_FLAG_FAR_LAMPS", "LT_LENS_DISC", "+ 8.0"] {
                        assert!(!gather.contains(word), "{name}: {word} in the gather without the switch");
                    }
                    assert_eq!(crate::sky::light_counter_bytes(f.lamp_ownership_active()), 552, "{name}: the counter is its counts, reaches and bins");
                }
            });
        }
        // The layout before the switches, written out.
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let layout_before = [
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: vf, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: vf, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ];
        assert_eq!(format!("{:?}", layout_entries(false).as_slice()), format!("{:?}", layout_before.as_slice()));
        let with_bits = layout_entries(true);
        assert_eq!(format!("{:?}", &with_bits[..2]), format!("{:?}", layout_before.as_slice()), "ownership adds a binding and changes none");
        assert_eq!((with_bits.len(), with_bits[2].binding, with_bits[2].visibility), (3, 2, wgpu::ShaderStages::VERTEX));
    }

    fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// The mean over the unit disc of a radial profile (its integral over pi).
    fn disc_mean(profile: impl Fn(f64) -> f64) -> f64 {
        let n = 20_000;
        (0..n).map(|i| (i as f64 + 0.5) / n as f64).map(|r| profile(r) * 2.0 * r / n as f64).sum()
    }

    /// A constant's value in a shader's text (`const NAME: f32 = value;`).
    fn wgsl_f32(src: &str, name: &str) -> f64 {
        let key = format!("const {name}: f32 = ");
        let at = src.find(&key).unwrap_or_else(|| panic!("{name} is not in the shader")) + key.len();
        let end = at + src[at..].find(';').unwrap();
        src[at..end].trim().parse().unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// The share of a cut-off head's intensity its near lens sends `eye`
    /// (sky_lights.wgsl `lt_eye_share`: eo-sky's luminaire shape, never under
    /// the lens floor; an eye over the head's plane gets the floor).
    fn lens_eye(eye: [f64; 3], head: [f64; 3], floor: f64) -> f64 {
        let d = [eye[0] - head[0], eye[1] - head[1], eye[2] - head[2]];
        let c = -d[1] / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if c <= 0.0 { floor } else { eo_sky::lit_fog::luminaire_shape(c).clamp(floor, 1.0) }
    }

    /// The near lens of a lamp of 1 cd, summed over its disc (sky_fx.wgsl
    /// `sprite_vs`: I x the eye's share over pi core^2; `sprite_fs`: the disc's profile).
    fn near_lens(lens_eye: f64) -> f64 {
        lens_eye * disc_mean(|r| 1.0 - smoothstep(LENS_DISC_INNER as f64, 1.0, r))
    }

    /// The far sprite of a lamp of 1 cd at `d` m, summed over its disc
    /// (hlod_lights.wgsl: I over 0.317 pi r^2 under exp(-3 r^2), faded in to
    /// `FULL_M`). The fog's transmittance is 1: the play look's atmosphere
    /// carries the aerial perspective, and the range fog is bound past 1e7 m
    /// (look.rs `fog`).
    fn far_sprite(d: f64) -> f64 {
        disc_mean(|r| (-3.0 * r * r).exp()) / 0.317 * smoothstep(NEAR_M as f64, FULL_M as f64, d)
    }

    #[test]
    fn the_gathers_copied_constants_match_both_draws() {
        let gather = crate::wgsl!("sky_lights.wgsl");
        assert_eq!(wgsl_f32(gather, "LT_FAR_LAMP_NEAR_M"), NEAR_M as f64, "the gather's copy of the far sprite's fade-in start");
        assert_eq!(wgsl_f32(gather, "LT_FAR_LAMP_FULL_M"), FULL_M as f64, "the gather's copy of the far sprite's fade-in end");
        assert!((wgsl_f32(gather, "LT_LENS_DISC") - LENS_DISC_SHARE as f64).abs() < 1e-6, "the gather's copy of the lens's disc share");
        assert!(crate::wgsl!("sky_fx.wgsl").contains(&format!("1.0 - smoothstep(core * {LENS_DISC_INNER:?}, core, r)")), "the near lens's disc changed: update LENS_DISC_INNER, LENS_DISC_SHARE and the gather's LT_LENS_DISC");
        let inner = LENS_DISC_INNER as f64;
        assert!((inner + 0.3 * (1.0 - inner) * (1.0 - inner) - LENS_DISC_SHARE as f64).abs() < 1e-6, "LENS_DISC_SHARE is the disc's closed form");
        assert!((disc_mean(|r| 1.0 - smoothstep(inner, 1.0, r)) - LENS_DISC_SHARE as f64).abs() < 1e-4, "and its integral");
        assert!(crate::wgsl!("hlod_lights.wgsl").contains("let fade = smoothstep(fl.range.x, fl.range.y, d);"), "the far sprite fades in another way: update `far_draws_lens` and the gather's `lt_far_lens`");
        // The props flags' bits: the far lamps' is the next free one (sky.rs `far_lamps_flag`).
        for (flag, bit) in [("LT_FLAG_TILES_ANY", 1), ("LT_FLAG_NEON_ON", 2), ("LT_FLAG_NEON_FAR", 4), ("LT_FLAG_VEH_SIGNALS", 8), ("LT_FLAG_FAR_LAMPS", 16)] {
            assert!(gather.contains(&format!("const {flag}: u32 = {bit}u;")), "{flag} is no longer bit {bit}");
        }
    }

    #[test]
    fn each_lamp_is_drawn_once_at_its_brighter_draws_level() {
        let gather = crate::wgsl!("sky_lights.wgsl");
        // The mirror stands on these: the share's shape is eo-sky's; its floor
        // and the reach of the near lenses are read from the gather.
        assert_eq!(wgsl_f32(gather, "LT_EYE_FULL_DEG"), eo_sky::lit_fog::LUMINAIRE_FULL_DEG);
        assert_eq!(wgsl_f32(gather, "LT_EYE_TAIL_POWER"), eo_sky::lit_fog::LUMINAIRE_TAIL_POWER);
        let floor = wgsl_f32(gather, "LT_EYE_LENS_FLOOR");
        let reach = wgsl_f32(gather, "LT_SPRITE_REACH");
        assert!(reach > FULL_M as f64, "the far sprite is at full strength where the near lenses end");

        // Capture B37, peaks-night, point 13: a cut-off head about 3.4 km from
        // an eye some 230 m over it. The eye is above the luminaire's plane, so
        // the lens shows its floor; the far sprite shows the lamp some fifty
        // times brighter and must stay the lamp's draw (the first ownership
        // rule gave every lamp inside the lens reach to the lens: -3.5 st there).
        let overlook = lens_eye([0.0, 261.0, 3400.0], [0.0, 30.0, 0.0], floor);
        assert_eq!(overlook, floor, "an eye over the luminaire's plane gets the lens floor");
        assert!(far_sprite(3400.0) / near_lens(overlook) > 10.0, "the far sprite is the brighter draw there");
        assert!(far_draws_lens(3400.0, overlook as f32), "and keeps the lamp");

        // Along the eye's distance, for a cut-off head 9 m up seen from 1.7 m
        // (down a long street) and for a source that is not one (a registered
        // light, or night photometry off): before the switch both draws showed
        // the lamp; with it only the brighter one does, and where the lamp
        // changes hands the two are within 0.2 stop of each other.
        let street = |d: f64| lens_eye([0.0, 1.7, d], [0.0, 9.0, 0.0], floor);
        let uncut = |_: f64| 1.0;
        assert!(street(3000.0) < 0.05 && street(30.0) > 0.5, "the share falls from near the pole to the far street: {} {}", street(30.0), street(3000.0));
        for (what, eye_of) in [("a cut-off head from the street", &street as &dyn Fn(f64) -> f64), ("an uncut source", &uncut as &dyn Fn(f64) -> f64)] {
            let mut change_over = None;
            let mut d = 1.0;
            while d < reach + 1000.0 {
                // (past the lens reach the gather has no sprite and marks nothing: the far sprite draws)
                let near = if d < reach { near_lens(eye_of(d)) } else { 0.0 };
                let far = far_sprite(d);
                let far_draws = d >= reach || far_draws_lens(d as f32, eye_of(d) as f32);
                let drawn = if far_draws { far } else { near };
                let brighter = near.max(far);
                assert!((drawn / brighter).log2().abs() < 0.02, "{what} at {d} m: drawn {drawn}, the brighter draw {brighter}");
                assert!(drawn <= near + far && drawn >= (near + far - near.min(far)) * 0.998, "{what} at {d} m: only the dimmer copy is gone");
                if far_draws && change_over.is_none() {
                    assert!((far / near).log2().abs() < 0.2, "{what}: a step of {:.2} st where the lamp changes hands at {d} m", (far / near).log2());
                    change_over = Some(d);
                }
                if change_over.is_some() {
                    assert!(far_draws, "{what} at {d} m: the lamp goes back to the lens");
                }
                d += 0.25;
            }
            let at = change_over.expect("the far sprite takes the lamp");
            assert!(at > NEAR_M as f64 && at < FULL_M as f64, "{what}: the lamp changes hands inside the far sprite's fade-in, at {at} m");
            eprintln!("{what}: near lens {:.4} per candela at the change-over, {at} m; far sprite 1.0 from {} m", near_lens(eye_of(at)), FULL_M);
        }
    }

    /// (`--source-lighting`; kept with the lamp switches that stand on it) A lit
    /// shop bay lights what stands in front of it as the Lambertian area it is:
    /// its luminance times its glazed area by a disc's form factor
    /// (sky_light.wgsl, the shop branch), on every receiver. With the switch off
    /// the two older lobes compile as before it.
    #[test]
    fn source_lighting_shop_bay_spills_by_its_form_factor() {
        const FORM: [&str; 2] = ["shape = max(ca, 0.0);", "d2_eff = d2 + area / LK_PI;"];
        const OLD: [&str; 2] = ["d2_eff = d2 + 1.15 * area + 1.5;", "d2_eff = d2 + 5.20 * area + 12.20;"];
        for photoreal in [false, true] {
            let text = |source_lighting: bool| {
                let f = ShaderFeatures { source_lighting, photoreal, ..ShaderFeatures::NONE };
                with_shader_features(f, || sf_select(crate::wgsl!("sky_light.wgsl")))
            };
            let (off, on) = (text(false), text(true));
            assert!(FORM.iter().all(|s| on.contains(s)) && OLD.iter().all(|s| !on.contains(s)), "photoreal {photoreal}: source lighting on");
            assert!(FORM.iter().all(|s| !off.contains(s)), "photoreal {photoreal}: source lighting off");
            assert_eq!(OLD.map(|s| off.contains(s)), [!photoreal, photoreal], "photoreal {photoreal}: the older lobe");
        }
        // the law (lux per cd/m2 of window): L A cos cos / (d^2 + A / pi).
        let spill = |area: f64, d: f64, cos_window: f64, cos_surface: f64| area * cos_window * cos_surface / (d * d + area / std::f64::consts::PI);
        for area in [0.5, 6.6, 20.0] {
            let r2 = area / std::f64::consts::PI;
            for d in [0.0, 0.1, 0.5, 2.0, 10.0, 100.0] {
                // on the axis it is the disc's exact form factor, pi L sin^2 of its half angle;
                let exact = std::f64::consts::PI * r2 / (r2 + d * d);
                assert!((spill(area, d, 1.0, 1.0) / exact - 1.0).abs() < 1e-12, "{area} m2 at {d} m");
                // never more than a whole hemisphere of the window's luminance (no light made).
                assert!(spill(area, d, 1.0, 1.0) <= std::f64::consts::PI * (1.0 + 1e-12));
            }
            // far off, the inverse square of its intensity L A.
            assert!((spill(area, 100.0, 1.0, 1.0) * 1e4 / area - 1.0).abs() < 1e-3);
        }
        // a walk 2 m out and 1.5 m under the middle of a 6.6 m2 bay aimed 0.18 rad down:
        // 0.42 lux per cd/m2, where the `--photoreal` lobe it replaces gave about 0.01.
        let (d, to) = (2.5f64, [0.8f64, -0.6]);
        let cos_window = to[0] * 0.18f64.cos() + -to[1] * 0.18f64.sin();
        let walk = spill(6.6, d, cos_window, -to[1]);
        assert!((walk - 0.424).abs() < 0.01, "{walk}");
        // the spill and the shop's interior read one record: the interior shows the light's
        // intensity over its glazed area (rooms.wgsl `rm_shop_light`), the spill is that intensity.
        assert!(crate::wgsl!("rooms.wgsl").contains("out = vec4<f32>(li.color * li.intensity / max(li.size, 0.25), 1.0);"));
        assert!(crate::wgsl!("sky_light.wgsl").contains("var e = li.intensity * shape * w2 / d2_eff * nl;"));
    }

    /// (`--pool-return`, `--cluster-fit`, `--true-lamp-colour`; kept with the lamp
    /// switches) Each works only with source lighting. Not asked for, or asked
    /// for without it, the gather's and the surfaces' text is the text without
    /// the switch; on, the gather and the city's shader validate.
    #[test]
    fn pool_return_and_cluster_fit_validate_and_leave_the_off_text_alone() {
        let none = ShaderFeatures::NONE;
        let source = ShaderFeatures { source_lighting: true, night_photometry: true, ..none };
        let asked = ShaderFeatures { pool_return: true, cluster_fit: true, true_lamp_colour: true, ..none };
        let on = ShaderFeatures { pool_return: true, cluster_fit: true, true_lamp_colour: true, ..source };
        assert!(!asked.pool_return_active() && !asked.cluster_fit_active() && !asked.true_lamp_colour_active());
        assert!(on.pool_return_active() && on.cluster_fit_active() && on.true_lamp_colour_active());
        let text = |f: ShaderFeatures| with_shader_features(f, || (gather_source(), sf_select(crate::wgsl!("look_light.wgsl"))));
        assert!(text(asked) == text(none), "asked for without source lighting: the text changed");
        let (gather_off, light_off) = text(source);
        const BUCKET: &str = "let bucket = bitcast<u32>(power) >> 21u;";
        assert!(["lt_fit_", "LT_FIT_"].iter().all(|s| !gather_off.contains(s)) && gather_off.matches(BUCKET).count() == 1, "the gather without the switch");
        assert!(["lk_pool_return", "LK_POOL_RETURN", "pool_back"].iter().all(|s| !light_off.contains(s)), "the surfaces without the switch");
        // one switch touches only its own text; the colour switch touches no text.
        assert!(text(ShaderFeatures { pool_return: true, true_lamp_colour: true, ..source }).0 == gather_off);
        assert!(text(ShaderFeatures { cluster_fit: true, true_lamp_colour: true, ..source }).1 == light_off);
        let (gather_on, light_on) = text(on);
        for s in ["fn lt_fit_cell(", "fn lt_fit_light(", "fn lt_fit_share(", "if (!lt_fit_light(l, lo, hi)) {", "if (!lt_fit_cell(v, rad, lo, hi)) {", "power * lt_fit_share(l, d2, lo, hi)"] {
            assert_eq!(gather_on.matches(s).count(), 1, "{s}");
        }
        assert!(!gather_on.contains(BUCKET));
        for s in ["fn lk_pool_return(", "var pool_back = lk_pool_return(world, n) * ao_d;", "local_lit += pool_back * (diffuse * diffuse_share / LK_PI);"] {
            assert_eq!(light_on.matches(s).count(), 1, "{s}");
        }
        with_shader_features(on, || {
            validate("light gather, cluster fit", &gather_source());
            let city = crate::look::city_shader_source();
            assert!(city.contains("fn lk_pool_return("), "the city's shader holds the pool return");
            let m = naga::front::wgsl::parse_str(&city).unwrap_or_else(|e| panic!("city, pool return:\n{}", e.emit_to_string(&city)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("city, pool return: {e:?}"));
        });
    }

    /// The constants the fit and the pool return copy are the shading's and the sky's.
    #[test]
    fn the_fits_and_the_pool_returns_copied_constants_match() {
        let (gather, shade, light) = (crate::wgsl!("sky_lights.wgsl"), crate::wgsl!("sky_light.wgsl"), crate::wgsl!("look_light.wgsl"));
        assert!(shade.contains("const SKY_NL_BEAM_SIDE_WIDEN: f32 = 1.5;") && gather.contains("const LT_FIT_HEAD_WIDEN: f32 = 1.5;"));
        assert!(shade.contains("const SKY_HEAD_STRAY: vec3<f32> = vec3<f32>(4.0, 10.0, 0.0031);") && shade.contains("vert = sky_head_glare(0.031, dep);"));
        assert!(gather.contains("const LT_FIT_HEAD_STRAY: vec4<f32> = vec4<f32>(4.0, 10.0, 0.0031, 0.031);"));
        assert!(shade.contains("let near = clamp(max(dist, 0.4) / 6.5, 0.0, 1.0);") && gather.contains("const LT_FIT_HEAD_NEAR_M2: f32 = 42.25;"));
        assert_eq!(6.5f32 * 6.5, 42.25);
        assert_eq!(eo_sky::lamp_bounce::GROUND_REFLECTANCE, 0.15);
        assert!(light.contains("const LK_POOL_RETURN_RHO: f32 = 0.15;"));
        assert!(light.contains(&format!("const LK_POOL_RETURN_NEAR_M: vec2<f32> = vec2<f32>({:.1}, {:.1});", crate::sky::BOUNCE_NEAR_M, crate::sky::BOUNCE_FAR_M)));
        assert!(light.contains(&format!("const LK_POOL_RETURN_BOUNCE_BIT: u32 = {}u;", crate::sky::SKY_LAMP_BOUNCE_BIT)));
    }

    /// The light cell of tile (`tx`, `ty`), slice `tz` as sky_lights.wgsl
    /// `lights_cluster` boxes it: (lo, hi, its side planes' slopes x0, x1, y0, y1).
    fn cell(tx: u32, ty: u32, tz: u32, sx: f64, sy: f64) -> ([f64; 3], [f64; 3], [f64; 4]) {
        let g = crate::sky::CLUSTERS;
        let (near, far) = (crate::sky::CLUSTER_NEAR_M as f64, crate::sky::CLUSTER_FAR_M as f64);
        let z = |k: u32| near * (far / near).powf(k as f64 / g[2] as f64);
        let (z0, z1) = (z(tz), z(tz + 1));
        let (x0, x1) = (-1.0 + 2.0 * tx as f64 / g[0] as f64, -1.0 + 2.0 * (tx + 1) as f64 / g[0] as f64);
        let (y1, y0) = (1.0 - 2.0 * ty as f64 / g[1] as f64, 1.0 - 2.0 * (ty + 1) as f64 / g[1] as f64);
        let lo = [(x0 * z0).min(x0 * z1) * sx, (y0 * z0).min(y0 * z1) * sy, z0];
        let hi = [(x1 * z0).max(x1 * z1) * sx, (y1 * z0).max(y1 * z1) * sy, z1];
        (lo, hi, [x0 * sx, x1 * sx, y0 * sy, y1 * sy])
    }

    /// sky_lights.wgsl `lt_fit_cell`.
    fn fit_cell(c: [f64; 3], r: f64, lo: [f64; 3], hi: [f64; 3]) -> bool {
        if c[2] + r < lo[2] || c[2] - r > hi[2] {
            return false;
        }
        (0..2).all(|i| {
            let k0 = lo[i] / if lo[i] < 0.0 { hi[2] } else { lo[2] };
            let k1 = hi[i] / if hi[i] < 0.0 { lo[2] } else { hi[2] };
            k0 * c[2] - c[i] <= r * (1.0 + k0 * k0).sqrt() && c[i] - k1 * c[2] <= r * (1.0 + k1 * k1).sqrt()
        })
    }

    /// sky_lights.wgsl `lt_fit_cone`, the ball's middle `v` from the apex.
    fn fit_cone(v: [f64; 3], a: [f64; 3], t: f64, r: f64) -> bool {
        let ax = v[0] * a[0] + v[1] * a[1] + v[2] * a[2];
        let perp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] - ax * ax).max(0.0).sqrt();
        perp * t.cos() - ax * t.sin() <= r
    }

    /// (`--cluster-fit`) The fit never leaves out a cell a light reaches: a
    /// sphere holding a point of the cell meets it, a ball holding a point of
    /// the cone meets it. And it is tighter than the box where the box is loose.
    #[test]
    fn the_cluster_fit_keeps_every_cell_a_light_reaches() {
        // a 60 degree field of view at 16:9
        let (sy, sx) = (30f64.to_radians().tan(), 30f64.to_radians().tan() * 16.0 / 9.0);
        let g = crate::sky::CLUSTERS;
        for (tx, ty, tz) in [(0, 0, 0), (7, 4, 0), (8, 4, 12), (15, 8, 12), (0, 8, 23), (15, 0, 23), (11, 2, 20)] {
            assert!(tx < g[0] && ty < g[1] && tz < g[2]);
            let (lo, hi, k) = cell(tx, ty, tz, sx, sy);
            for u in [0.02, 0.5, 0.98] {
                for v in [0.02, 0.5, 0.98] {
                    for w in [0.02, 0.5, 0.98] {
                        let z = lo[2] + (hi[2] - lo[2]) * w;
                        let p = [(k[0] + (k[1] - k[0]) * u) * z, (k[2] + (k[3] - k[2]) * v) * z, z];
                        assert!((0..3).all(|i| p[i] >= lo[i] - 1e-9 && p[i] <= hi[i] + 1e-9), "the cell lies in its box");
                        for axis in 0..3 {
                            for d in [-40.0, -3.0, -0.1, 0.1, 3.0, 40.0f64] {
                                let mut c = p;
                                c[axis] += d;
                                assert!(fit_cell(c, d.abs() * 1.001, lo, hi), "tile {tx} {ty} {tz}: a sphere {d} m along axis {axis} holds a point of the cell");
                            }
                        }
                    }
                }
            }
        }
        // the frame's right edge, 100-130 m out: the box reaches in to the cell's near width at
        // its far depth; a lamp there is 27 m off the cell's side plane and the box test takes it.
        let (lo, hi, k) = cell(15, 4, 20, sx, sy);
        let c = [lo[0] + 0.5, 0.0, hi[2] - 0.5];
        let outside = k[0] * c[2] - c[0];
        assert!(outside > 20.0 && outside < 30.0, "{outside}");
        assert!(!fit_cell(c, 15.0, lo, hi) && fit_cell(c, 30.0, lo, hi));
        // a cone of each half angle: every ball round a point inside it passes; one further
        // outside its side than its radius does not.
        let (a, side) = ([0.0, -0.6, 0.8], [1.0, 0.0, 0.0]);
        for t in [0.2f64, 0.63, 1.2, 1.5] {
            for share in [0.0, 0.5, 0.999] {
                for s in [0.5, 12.0, 45.0] {
                    let (ca, sa) = ((t * share).cos() * s, (t * share).sin() * s);
                    let q = [a[0] * ca + side[0] * sa, a[1] * ca + side[1] * sa, a[2] * ca + side[2] * sa];
                    for r in [0.05, 2.0, 30.0] {
                        for axis in 0..3 {
                            for d in [-0.999, 0.999] {
                                let mut c = q;
                                c[axis] += d * r;
                                assert!(fit_cone(c, a, t, r), "half angle {t}: a ball of {r} m round a point inside the cone");
                            }
                        }
                    }
                }
            }
            let off = (t + 0.3f64).min(1.57);
            let c = [a[0] * off.cos() * 30.0 + side[0] * off.sin() * 30.0, a[1] * off.cos() * 30.0, a[2] * off.cos() * 30.0];
            let gap = 30.0 * (off - t).sin();
            assert!(!fit_cone(c, a, t, gap * 0.95) && fit_cone(c, a, t, gap * 1.05), "half angle {t}: {gap} m outside the side");
        }
    }
}
