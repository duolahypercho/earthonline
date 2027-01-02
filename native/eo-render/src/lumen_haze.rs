//! `--lumen-haze` (`--no-lumen-haze`, the default; lab toggles `lumen_haze` and `lumen_haze_density`):
//! the air of a street or a room, lit by what the traced light finds there.
//!
//! The lit fog (lit_fog.rs) had the sun and the lamps but no bounced light, and its sun haze began
//! 32 m from the eye in clear weather, at a fifth of its strength. With the switch:
//!
//! 1. The air holds a thin street haze over the clear air the sky's tables hold, by the weather
//!    (eo-sky `lit_fog::street_haze_ext_per_km`): 25 km of visual range on a clear day, where the eye
//!    hardly sees it, the 2.4 km of San Francisco's thickest mist in the marine layer and in fog, and
//!    the 6.4 km of its median mist in drizzle. It hides as much of what is behind it as it scatters, but takes nothing from the sky:
//!    the light along that way is already what a whole atmosphere of such air sends.
//! 2. The sun lights that haze from the eye on, at its full strength, through the shadow maps the
//!    lit fog reads: shafts through leaves, between houses, in at a window. The strips of extra
//!    haze that stood in for it at 24 to 260 m (`lf_sun_scatter`'s rays, glow and dust) are not drawn.
//! 3. The traced light fills it: a coarse volume (lumen_haze.wgsl `lhz_light`) reads the two grids
//!    round the eye that hold the light of the gather's hit cells and the sky (sky_visibility.rs).
//!    A tunnel's haze is as dark as the tunnel, a red wall's is red. No ray is cast for it.
//!    A cell speaks for a point only if it sees it (sky_visibility/walls.wgsl: a plane a direction,
//!    kept from the fill's own rays; lab toggle `lumen_haze_walls`), so a street's light does not
//!    stand in a closed room.
//! 4. Lamps, signals and headlights light it as they light the fog, in the wider lobe of haze.
//!
//! The grids read the shared Lumen hit cells and need storable ray waves,
//! screen probes, the radiance cache and the light field. Without them, and in
//! a frame that did not fill them, the lit fog is drawn as without the switch. While the feed itself
//! does not read the grids (`one_light_cache` without bits 64 and 128) they are filled for the haze
//! alone, which is most of its cost then.
//!
//! Without the switch no shader text, layout or resource differs. With it and the toggle at 0 the
//! frame's numbers are the same as without.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

pub(crate) mod beams; // the sun's beams in the near air

pub const SWITCHES: [&str; 2] = ["--lumen-haze", "--no-lumen-haze"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Whether a command line asks for it (the last of the pair wins).
pub fn requested<S: AsRef<str>>(args: &[S]) -> bool {
    args.iter().rev().find(|a| accepts(a.as_ref())).is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// The launch asks for it: the shaders and the layouts hold it.
pub(crate) fn launched() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(&std::env::args().collect::<Vec<_>>()))
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) `body` as if launched with the switch (`on`) or without.
#[cfg(test)]
pub(crate) fn with_launched<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let before = FORCED.with(|f| f.replace(Some(on)));
    let out = body();
    FORCED.with(|f| f.set(before));
    out
}

/// Whether this frame's grids are to be filled for the haze.
pub(crate) fn wanted() -> bool {
    launched() && crate::lab::toggle_bool("lumen_haze", true)
}

/// The visual range (km, the bits) of this spell's mist, 0 when the weather is not the marine
/// layer's: `weather`, each frame.
static MIST_KM: AtomicU32 = AtomicU32::new(0);

/// The weather the frame is drawn in (sky.rs): in the marine layer the mist takes this spell's range.
pub(crate) fn weather(w: &eo_sky::WeatherState, seed: u32) {
    let km = if w.kind == eo_sky::Kind::Marine { eo_sky::weather::mist_spell_range_km(seed, w.clock_s) } else { 0.0 };
    MIST_KM.store((km as f32).to_bits(), Ordering::Relaxed);
}

/// The mist's visual range in force (km): lab toggle `lumen_haze_range` (in 100 m) pins it for
/// pictures; 0 when neither it nor the weather says.
fn mist_km() -> f32 {
    match crate::lab::toggle_u32("lumen_haze_range", 0) {
        0 => f32::from_bits(MIST_KM.load(Ordering::Relaxed)),
        pinned => pinned.min(1000) as f32 / 10.0,
    }
}

/// The street haze's extinction (1/m) on a clear day, in mist and in thick mist; the toggle is in per cent.
pub(crate) fn extinction() -> [f32; 3] {
    let k = crate::lab::toggle_u32("lumen_haze_density", 100).min(2000) as f32 / 100.0;
    let km = mist_km();
    let thick = if km > 0.0 { eo_sky::lit_fog::mist_ext_per_km(f64::from(km)) } else { eo_sky::lit_fog::THICK_MIST_EXT_PER_KM };
    [eo_sky::lit_fog::STREET_HAZE_EXT_PER_KM, eo_sky::lit_fog::MIST_EXT_PER_KM, thick].map(|e| e as f32 * 1e-3 * k)
}

/// Completed fog passes only. Availability of grids alone says nothing
/// about whether the sky resolve accepted a volume this frame.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub(crate) struct Activity {
    pub frames: u64,
    pub without: u64,
    pub skipped: u64,
    pub last: Option<&'static str>,
}

impl Activity {
    pub fn record(&mut self, requested: bool, filled: bool, integrated: bool) {
        self.record_feed(requested, filled.then_some(()).ok_or("no_current_light_field_grids"), integrated);
    }

    pub(crate) fn record_feed(&mut self, requested: bool, source: Result<(), &'static str>, integrated: bool) {
        self.last = Some(if !requested {
            "disabled"
        } else if !integrated {
            self.skipped += 1;
            "fog_pass_skipped"
        } else if let Err(reason) = source {
            self.without += 1;
            reason
        } else {
            self.frames += 1;
            "active"
        });
    }
}

/// Frames drawn with it and frames that had to go without; `null` without the switch.
pub fn status(fog: &crate::lit_fog::LitFogGpu) -> serde_json::Value {
    status_from(|| fog.stats().haze)
}

fn status_from(read_activity: impl FnOnce() -> Activity) -> serde_json::Value {
    if !launched() {
        return serde_json::Value::Null;
    }
    let activity = read_activity();
    let last = activity.last.unwrap_or("no_frame");
    serde_json::json!({
        "active": last == "active",
        "fallback_reason": (last != "active").then_some(last),
        "owner": "lit_fog_sky_resolve",
        "on": wanted(),
        "street_haze_per_km": extinction().map(|e| e * 1e3), // a clear day's, mist's, thick mist's
        "mist_range_km": mist_km(), // this spell's in the marine layer (0: not mist weather)
        "frames": activity.frames,
        "frames_without_grids": activity.without,
        "frames_skipped": activity.skipped,
        "needs": "--one-light-cache --bounce-by-ray --light-field --radiance-cache --rt-gi --lumen --lumen-screen-probes --lumen-hit-cache --ray-waves --surface-lighting --no-photoreal",
    })
}

/// Only the winning native shot reaches this path. The volume is cumulative
/// along each view ray. Report its own light and transmission separately from
/// the background, which is applied once by the sky resolve.
pub(crate) fn observation(
    ctx: &crate::GpuContext,
    fog: &crate::lit_fog::LitFogGpu,
) -> anyhow::Result<serde_json::Value> {
    if !launched() {
        return Ok(serde_json::json!({"state":"unavailable", "reason":"disabled"}));
    }
    let stats = fog.stats();
    observe_volume(stats.haze, stats.dims, || fog.integrated_bytes(ctx))
}

fn observe_volume(
    activity: Activity,
    dims: [u32; 3],
    read: impl FnOnce() -> Option<Vec<u8>>,
) -> anyhow::Result<serde_json::Value> {
    use anyhow::{Context, ensure};
    use serde_json::json;
    let last = activity.last.unwrap_or("no_frame");
    if last != "active" {
        return Ok(json!({"state":"unavailable", "reason":last}));
    }
    let bytes = read().context("could not read the active lit fog volume")?;
    let [width, height, depth] = dims.map(|n| n as usize);
    let cells = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(depth))
        .context("invalid lit fog size")?;
    ensure!(
        cells > 0 && cells.checked_mul(8) == Some(bytes.len()),
        "invalid lit fog readback"
    );
    let mut lit = 0usize;
    let mut attenuated = 0usize;
    let mut both = 0usize;
    let mut sample = None;
    let mut minimum = 1f32;
    let mut maximum = 0f32;
    for (i, raw) in bytes.chunks_exact(8).enumerate() {
        let [r, g, b, keep] = bytemuck::pod_read_unaligned::<[u16; 4]>(raw)
            .map(|v| eo_farshore::half::f16::from_bits(v).to_f32());
        ensure!(
            [r, g, b].iter().all(|v| v.is_finite() && *v >= 0.) && (0.0..=1.0).contains(&keep),
            "invalid integrated light or transmission in lit fog cell {i}"
        );
        let positive = r.max(g).max(b) > 0.;
        lit += usize::from(positive);
        attenuated += usize::from(keep < 1.);
        minimum = minimum.min(keep);
        maximum = maximum.max(keep);
        if positive && keep < 1. {
            both += 1;
            if sample.is_none() {
                sample = Some(
                    json!({"cell":[i % width, i / width % height, i / (width * height)],
                                     "transmission":keep, "linear_rgb":[r,g,b]}),
                );
            }
        }
    }
    Ok(
        json!({"state":"measured", "owner":"lit_fog_sky_resolve", "dims":dims, "cells":cells,
        "lit":lit, "attenuated":attenuated, "lit_and_attenuated":both, "sample":sample,
        "transmission_range":[minimum,maximum],
        "scope":"Integrated RGB and street transmission in the current volume before resolve. Receiver coverage and final image energy are separate."}),
    )
}

// ---- the shaders ----

fn part(from: &str, to: Option<&str>) -> &'static str {
    let text = crate::wgsl!("lumen_haze.wgsl");
    let rest = text.split_once(from).expect("lumen_haze.wgsl parts").1;
    to.map_or(rest, |to| rest.split_once(to).expect("lumen_haze.wgsl parts").0)
}

fn params() -> &'static str {
    crate::wgsl!("lumen_haze.wgsl").split_once("// lhz:light\n").expect("lumen_haze.wgsl parts").0
}

/// The coarse volume's pass.
pub(crate) fn light_source() -> String {
    crate::rt_scene::module_source(&format!(
        "{}\nconst LHZ_FACES_OVER_SPHERE: f32 = {:?};\n{}{}",
        format!("{}{}", crate::sky_visibility::read_source(), crate::sky_visibility::walls_source()),
        eo_sky::lit_fog::FACES_OVER_SPHERE as f32,
        params(),
        part("// lhz:light\n", Some("// lhz:sky\n")),
    ))
}

fn swap(text: &mut String, at: &str, to: &str) {
    assert_eq!(text.matches(at).count(), 1, "--lumen-haze: {at}");
    *text = text.replace(at, to);
}

/// lit_fog.wgsl with the haze in it; as it is without the switch.
pub(crate) fn fog(mut text: String) -> String {
    if !launched() {
        return text;
    }
    // the sun: the street haze in place of the strips that follow
    swap(
        &mut text,
        "    var in_scat = sun_rgb * (sigma * near_clean);\n",
        "    var in_scat = sun_rgb * (sigma * near_clean);
    if (lhz_on()) {
        return (in_scat + skyu.sun_rad.xyz * (vis_sun * cloud_t * sun_atten * day_sun * ph_sun * LF_ALBEDO * lhz_haze(p))) * lhz_bm_froxel(vd);
    }
",
    );
    // the lamps meet both, the sun's own pass takes the fog alone as before
    swap(&mut text, "    let sigma = di.x;\n", "    let street = lhz_haze(p);\n    let sigma = di.x + street;\n    lhz_set_grains(street, sigma);\n");
    swap(&mut text, "min(lf_phase(dot(lt, to_eye), tau_l + sigma * t_eye), phase_cap)", "min(lhz_lobe(dot(lt, to_eye), tau_l + sigma * t_eye), phase_cap)");
    swap(
        &mut text,
        "        let in_scat = lf_rgb * sigma + lf_sun_scatter(p, z, -to_eye, sigma, di.y, di.z);\n",
        "        var in_scat = lf_rgb * sigma + lf_sun_scatter(p, z, -to_eye, di.x, di.y, di.z);
        if (lhz_on()) { in_scat += lhz_room(ndc, z, street, di.x); }
",
    );
    // what the street haze lets through, for the resolve (1: none of it)
    swap(&mut text, "    var tr = 1.0;\n    var z0 = lf_depth(0.0, slices);\n", "    var tr = 1.0;\n    var street = 0.0;\n    let ray = lf_view(gid.xy, dims);\n    var z0 = lf_depth(0.0, slices);\n");
    swap(&mut text, "        tr = tr * t;\n", "        tr = tr * t;\n        street += lhz_haze(lf_world(ray, 0.5 * (z0 + z1))) * ds;\n");
    swap(&mut text, "vec4<f32>(l, tr));", "vec4<f32>(l, select(1.0, exp(-street), lhz_on())));");
    text.push_str(&format!("\nconst LHZ_G: f32 = {:?};\nconst LHZ_MIST_LAMP_HAZE: f32 = {:?};\nconst LHZ_THIN_LAMP_HAZE: f32 = {:?};\nconst LHZ_NO_THICK_RAIN: f32 = {:?};\n", eo_sky::lit_fog::HAZE_G as f32, eo_sky::lit_fog::MIST_LAMP_HAZE as f32, eo_sky::lit_fog::THIN_MIST_LAMP_HAZE as f32, eo_sky::lit_fog::NO_THICK_MIST_RAIN_MM_H as f32));
    text.push_str(params());
    text.push_str(part("// lhz:fog\n", None));
    text.push_str(&beams::fog_part());
    far::fog(&mut text);
    text
}

/// The resolve's text with the street haze over the scene; as it is without the switch.
pub(crate) fn resolve(text: String) -> String {
    if !launched() {
        return text;
    }
    let head = "fn rs_lit_fog(uv: vec2<f32>, dist: f32, ray: vec3<f32>) -> vec3<f32> {";
    let (before, rest) = text.split_once(head).expect("sky_resolve.wgsl rs_lit_fog");
    let (body, after) = rest.split_once("\n}\n").expect("sky_resolve.wgsl rs_lit_fog");
    let mut body = body.to_owned();
    swap(&mut body, "        return vec3<f32>(0.0);\n", "        return vec4f(0., 0., 0., 1.);\n");
    assert_eq!(body.matches(".rgb * (g").count(), 4, "--lumen-haze: rs_lit_fog's taps");
    body = body.replace(".rgb * (g", " * (g");
    swap(
        &mut body,
        "return select(max(l, vec3<f32>(0.0)), vec3<f32>(0.0), any(l != l));",
        "return select(max(l, vec4f(0.)), vec4f(0., 0., 0., 1.), any(l != l));",
    );
    let mut text = format!("{before}{}{}{body}\n}}\n{after}", part("// lhz:sky\n", Some("// lhz:fog\n")), head.replace("-> vec3<f32> {", "-> vec4f {"));
    // (`gl_in`: a garage kept clear of the fog's light, which is not shadowed by its walls; the
    // street haze's is, so with it the garage takes its own)
    swap(
        &mut text,
        "    let lit = rs_lit_fog(uv, dist, ray) * select(1.0, mix(1.0, smoothstep(180.0, 420.0, dist), gl_in), d > 0.0 && gl_in > 0.0);\n    c = c + lit;\n",
        "    let lhz_air = rs_lit_fog(uv, dist, ray);
    // (the spline's weights add up to 1 but for rounding; the volume's first step under 1 is 0.9995)
    var lhz_keep = select(lhz_air.a, 1.0, lhz_air.a > 0.9998);
    var lit = lhz_air.rgb * select(1.0, mix(1.0, smoothstep(180.0, 420.0, dist), gl_in), d > 0.0 && gl_in > 0.0 && lhz_keep >= 1.0);
    if (d <= 0.0 && lhz_keep < 1.0) { lit = rs_lhz_sky(c, lit, lhz_keep); }
    let lhz_bare = c;
    c = c * lhz_keep + lit;
",
    );
    // the pixels round it that the history is held to, and the ones an upscaled pixel is made of, lie
    // behind the same haze (which of these passes the text holds depends on the launch)
    text = text.replace("rs_tm(sn_rgb + lit + select(vec3<f32>(0.0), lunar_opt + sun_opt, ", "rs_tm(sn_rgb * lhz_keep + lit + select(vec3<f32>(0.0), (lunar_opt + sun_opt) * lhz_keep, ");
    text = text.replace(
        "let fullres_add = select(c - c_before_fullres, lit, ",
        "let fullres_add = select(lhz_bare * lhz_keep + lit - c_before_fullres * lhz_keep, lit, ",
    );
    // The upscaler rebuilds the pre-chroma scene. Its clear-air colour
    // correction must travel through the same haze as the native pixel.
    text = text.replace("let chroma_delta = c - c_before_chroma;", "let lhz_chroma = c - c_before_chroma;");
    let mut text = text.replace(
        "c_cur = max(u_acc / u_w, vec3<f32>(0.0)) + chroma_delta + fullres_add;",
        "let chroma_delta = lhz_chroma * lhz_keep;\n            c_cur = max(u_acc / u_w, vec3<f32>(0.0)) * lhz_keep + chroma_delta + fullres_add;",
    );
    far::resolve(&mut text);
    text
}

// ---- the coarse volume ----

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// What a frame gives the haze: the traced scene and the grids.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    pub scene: &'a crate::rt_scene::RtScene,
    pub grids: &'a crate::sky_visibility::SkyVisibility,
}

struct Pass {
    pipe: wgpu::ComputePipeline,
    /// The layouts it was made for: a rebuilt scene has new ones.
    made_for: (wgpu::BindGroupLayout, wgpu::BindGroupLayout),
}

/// The volume and its pass, held by the lit fog at its level.
pub(crate) struct Haze {
    dims: [u32; 3],
    pub params: wgpu::Buffer,
    pub view: wgpu::TextureView,
    layout: wgpu::BindGroupLayout,
    bind: wgpu::BindGroup,
    pass: Option<Pass>,
}

/// `LhzParams`.
const PARAMS_BYTES: u64 = 32;

/// Half the lit fog's froxels each way.
pub(crate) fn dims(fog: [u32; 3]) -> [u32; 3] {
    fog.map(|n| n.div_ceil(2))
}

pub(crate) fn bytes(fog: [u32; 3]) -> u64 {
    dims(fog).iter().map(|&n| u64::from(n)).product::<u64>() * 8 + PARAMS_BYTES
}

impl Haze {
    pub fn new(d: &wgpu::Device, sky: &wgpu::Buffer, fog: [u32; 3]) -> Self {
        let dims = dims(fog);
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("lumen-haze"), size: PARAMS_BYTES, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let view = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("lumen-haze-light"),
                size: wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let uniform = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lumen-haze"),
            entries: &[
                entry(0, uniform),
                entry(1, uniform),
                entry(2, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: FORMAT, view_dimension: wgpu::TextureViewDimension::D3 }),
            ],
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lumen-haze"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sky.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        Self { dims, params, view, layout, bind, pass: None }
    }

    /// Writes whether the haze is drawn this frame, and with which parts (`beams`: its near sun
    /// light by beams.rs), and makes its pipeline when it first is.
    pub fn prepare(&mut self, d: &wgpu::Device, queue: &wgpu::Queue, source: Option<Source<'_>>, beams: bool) {
        if let Some(s) = source {
            let layouts = (s.scene.bind_group_layout().clone(), s.grids.walls.as_ref().expect("made with the switch").layout.clone());
            if self.pass.as_ref().is_none_or(|p| p.made_for != layouts) {
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lumen_haze.wgsl"), source: wgpu::ShaderSource::Wgsl(light_source().into()) });
                let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("lumen-haze"),
                    bind_group_layouts: &[Some(&layouts.0), Some(&self.layout), Some(&layouts.1)],
                    immediate_size: 0,
                });
                let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("lhz_light"), layout: Some(&layout), module: &module, entry_point: Some("lhz_light"), compilation_options: Default::default(), cache: None });
                self.pass = Some(Pass { pipe, made_for: layouts });
            }
        }
        let [clear, mist, thick] = extinction();
        let on = |b: bool| if b && source.is_some() { 1.0 } else { 0.0 };
        let part = |toggle| on(crate::lab::toggle_bool(toggle, true));
        // LhzParams: whether it is drawn and its extinctions, then its parts
        let parts = [on(beams), part("lumen_haze_far"), part("lumen_haze_walls"), crate::natural_sky::far_haze_cut()];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&[[on(true), clear, mist, thick], parts]));
    }

    /// Fills the volume; the caller's pass then draws the fog that reads it.
    pub fn draw(&self, pass: &mut wgpu::ComputePass<'_>, s: Source<'_>) {
        let Some(p) = &self.pass else { return };
        pass.set_pipeline(&p.pipe);
        pass.set_bind_group(0, s.scene.bind_group(), &[]);
        pass.set_bind_group(1, &self.bind, &[]);
        pass.set_bind_group(2, &s.grids.walls.as_ref().expect("made with the switch").bind, &[]);
        let [x, y, z] = self.dims.map(|n| n.div_ceil(4));
        pass.dispatch_workgroups(x, y, z);
    }
}

/// The frame's source, if the haze is on and the grids were filled for it. Once a frame.
pub(crate) fn source<'a>(
    scene: Option<&'a crate::rt_scene::RtScene>,
    grids: Option<&'a crate::sky_visibility::SkyVisibility>,
) -> Result<Source<'a>, &'static str> {
    if !wanted() {
        return Err("disabled");
    }
    let scene = scene.ok_or("no traced scene for this view")?;
    let grids = grids.ok_or_else(|| missing_grid_reason(
        crate::bounce_by_ray::launched(),
        crate::one_light_cache::launched(),
        crate::rt_gi::lumen::speed::Experiment::hit_cache().active(),
        crate::rt_waves::build(),
    ))?;
    Ok(Source { scene, grids })
}

// A built pipeline cannot substitute for a grid the current draw filled.
// Preserve a distinct reason for an otherwise eligible but skipped feed.
fn missing_grid_reason(bounce: bool, shared: bool, cells: bool, waves: bool) -> &'static str {
    if !bounce {
        "requires --bounce-by-ray"
    } else if !shared {
        "requires --one-light-cache"
    } else if !cells {
        "requires --lumen-hit-cache"
    } else if !waves {
        "requires --ray-waves --surface-lighting --no-photoreal"
    } else {
        "no_current_light_field_grids"
    }
}

mod far;
pub(crate) mod receivers;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_beams;
#[cfg(test)]
mod tests_far;
#[cfg(test)]
mod tests_rooms;
