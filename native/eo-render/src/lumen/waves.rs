//! `--ray-waves` for the two Lumen ray passes. A ray kernel samples, asks the
//! screen, walks the structure and stores each committed intersection; a shade
//! kernel lights the stored hits. Both are the text of the one kernel, cut at
//! its `rt_hit` call, so the rays, the hits, the arithmetic and the order of
//! every sum are its own.
use super::hit_cache::{self, Cells};
use super::probe_share;
use super::speed;
use super::wide;
use crate::lab::{leaves_out, part};
use crate::rt_scene::{RtScene, lumen_evidence::probe::trace::dispatch as measure_trace};
use crate::rt_waves::{MATRIX_BYTES, RECORD_BYTES, split_query, swap};
use std::sync::{Arc, OnceLock};
use wgpu::util::DeviceExt;

/// A stored ray (`LpRay`): the hit record and the direction.
const RAY_BYTES: u64 = RECORD_BYTES + 16;
const LIST: u32 = 22;
const GROUPS: u32 = 23;
const RAYS: u32 = 24;
const MATRICES: u32 = 25;
const PROBES: u32 = 26;
const PROBE_GROUPS: u32 = 27;

const HARDWARE: &str = "    if (need_hw) {\n        let h = rt_hit(o, d, 0.0, rt.fwd.w);\n";
const QUERY: &str = "let h = rt_hit(o, d, 0.0, rt.fwd.w);";
/// The first line of the screen's candidate, where the launch has one.
const SCREEN: &str = "    if (need_hw) {\n        let candidate = lumen_trace_screen(";

pub(crate) fn once(source: &str, old: &str) -> usize {
    assert_eq!(source.matches(old).count(), 1, "ray wave boundary: {old}");
    source.find(old).expect("counted")
}

/// The end of the function that begins at `header`.
pub(crate) fn function_end(source: &str, header: &str) -> usize {
    let at = once(source, header);
    at + source[at..].find("\n}\n").expect("function end") + 3
}

/// The end of the block whose first line begins at `from`.
pub(crate) fn block_end(source: &str, from: usize) -> usize {
    let (mut at, mut depth) = (from, 0i32);
    for line in source[from..].split_inclusive('\n') {
        let code = line.split_once("//").map_or(line, |(code, _)| code);
        depth += code.matches('{').count() as i32 - code.matches('}').count() as i32;
        at += line.len();
        if depth == 0 { return at; }
    }
    panic!("ray wave block has no end");
}

/// Stored radiance in place of the screen's candidate.
fn screen_answer(source: &str) -> String {
    let lit = if source.contains("var lf_hit") { "        lf_hit = true;\n" } else { "" };
    // Without a screen route nothing is stored as the screen's, and `need_hw`
    // is a constant.
    if !source.contains(SCREEN) { return String::new(); }
    format!(
        "    if (lp_r.rec.hit.x == RT_REC_SCREEN) {{
        l = bitcast<vec3f>(lp_r.rec.ids.xyz);
        open = 0.;
        need_hw = false;
{lit}    }}
"
    )
}

fn parts(text: &'static str, at: &str) -> (&'static str, &'static str) {
    text.split_once(at).expect("wave parts")
}

pub(super) fn ray_declarations() -> &'static str {
    crate::wgsl!("wave_rays.wgsl")
}

/// The list of traced probes and a ray's place in it.
pub(super) fn probe_declarations() -> &'static str {
    parts(crate::wgsl!("probe_waves.wgsl"), "// wave:list\n").0
}

// ---- the probe trace ----

const PROBE_ENTRY: &str = "fn rt_trace(@builtin(global_invocation_id) gid: vec3<u32>) {\n    let tile = gid.xy / 8u;\n    if (any(tile >= lp_grid(rt.size.zw))) { return; }\n";
const PROBE_DIRECTION: &str = "    let d = lp_direction(gid.xy % 8u);\n";

/// The probe ray kernel (entry `rt_trace`), over the same grid as the one
/// kernel. With `cull`, the directions no receiver reads store no ray.
pub(crate) fn probe_rays(source: &str, cull: bool) -> String {
    let mut s = source.to_owned();
    swap(&mut s, PROBE_DIRECTION, &format!("    lp_list_probe(gid.xy);\n{PROBE_DIRECTION}"));
    if cull {
        s = speed::culled_trace(s);
        swap(&mut s, "if (!lp_cull_read(lp_lane)) { ",
            "if (!lp_cull_read(lp_lane)) { lp_keep_other(lp_ray_index(gid.xy), RT_REC_NONE, vec3f(0.), vec4f(0.)); ");
    }
    let from = once(&s, HARDWARE);
    let end = function_end(&s, "fn rt_trace(");
    s.replace_range(
        from..end,
        "    if (need_hw) {
        lp_keep(lp_ray_index(gid.xy), o, d, 0.0, rt.fwd.w, vec4f(d, 0.));
    } else {
        lp_keep_other(lp_ray_index(gid.xy), RT_REC_SCREEN, l, vec4f(d, 0.));
    }
}
",
    );
    s.push_str(ray_declarations());
    let (list, groups) = parts(crate::wgsl!("probe_waves.wgsl"), "// wave:list\n");
    s.push_str(list);
    s.push_str(groups);
    super::probe_filter::appended(split_query(s))
}

/// The header of a kernel over every ray of the listed probes.
pub(super) const PROBE_SHADE: &str = "@compute @workgroup_size(8, 8)
fn rt_wave_shade(@builtin(workgroup_id) lp_group: vec3<u32>, @builtin(local_invocation_id) lp_local_id: vec3<u32>) {
    let listed = lp_probes.items[lp_group.x];
    let tile = vec2u(listed & 0xffffu, listed >> 16u);
    let gid = vec3u(tile * 8u + lp_local_id.xy, 0u);
";

/// The probe trace under `header`, which names `gid` and `tile`, with the
/// stored hit in place of the screen and the query, and the module after it.
pub(super) fn stored_probe(source: &str, header: &str) -> (String, String) {
    let mut s = source.to_owned();
    let answer = screen_answer(&s);
    swap(&mut s, &format!("@compute @workgroup_size(8, 8)\n{PROBE_ENTRY}"), header);
    swap(&mut s, PROBE_DIRECTION, "    let lp_r = lp_rays[lp_ray_index(gid.xy)];
    if (lp_r.rec.hit.x == RT_REC_NONE) { return; }
    let d = lp_r.dir.xyz;
");
    let to = once(&s, HARDWARE);
    let from = if s.contains(SCREEN) { once(&s, SCREEN) } else { to };
    s.replace_range(from..to, &answer);
    swap(&mut s, QUERY, "let h = rt_hit_shade(lp_kept(lp_ray_index(gid.xy)), o, d, 0.0, rt.fwd.w, false, 0.0);");
    let end = function_end(&s, header);
    let tail = s.split_off(end);
    (s, tail)
}

/// The probe shade kernel (entry `rt_wave_shade`): one group a listed probe.
pub(crate) fn probe_shade(source: &str) -> String {
    let (mut s, tail) = stored_probe(source, PROBE_SHADE);
    s.push_str(&tail);
    s.push_str(ray_declarations());
    s.push_str(probe_declarations());
    super::probe_filter::appended(split_query(s))
}

// ---- the listed receivers ----

/// The receiver's header in `speed::fallback_integrate`'s kernel.
const ENTRY: &str = "@compute @workgroup_size(64)\nfn rt_fallback(@builtin(global_invocation_id) item: vec3<u32>) {\n    if (item.x >= atomicLoad(&lp_list.count)) { return; }\n    let listed = lp_list.items[item.x];\n";
const LOOP: &str = "for (var multi_index = 0u; multi_index < RT_ISOLATED_RAYS; multi_index++) {";
const SUM: &str = "        multi_total += vec4f(irr, open);\n    }\n";
/// The one kernel adds this product into its sum, which fast math may fuse into
/// one rounding. The waves keep the two factors, so the reduction multiplies and
/// adds in the same step.
const ANGULAR: &str = "multi_angular += vec2f(y * weight, y);";
const STORES: &str = "textureStore(rt_out_c, hp, vec4f(multi_angular / f32(RT_ISOLATED_RAYS), 0., 0.));";

/// The waves' list append: one group to eight receivers.
pub(super) fn defer_declarations() -> &'static str {
    parts(parts(crate::wgsl!("fallback_waves.wgsl"), "// wave:defer\n").1, "// wave:shade\n").0
}

/// The integrate pass that lists refused receivers for the waves.
pub(crate) fn fallback_defer(source: &str) -> String {
    let mut s = speed::deferring_integrate(source.to_owned());
    // The list's own count of groups gives way to one of eight receivers each.
    swap(&mut s, speed::list_declarations().1, "");
    s.push_str(defer_declarations());
    s
}

/// One proposal as a function body under `header`, and the module after it.
fn one_proposal(source: &str, header: &str) -> (String, String) {
    let mut s = speed::fallback_integrate(source.to_owned());
    swap(&mut s, ENTRY, header);
    swap(&mut s, LOOP, "for (var multi_index = lp_k; multi_index <= lp_k; multi_index++) {");
    let end = function_end(&s, header);
    let tail = s.split_off(end);
    (s, tail)
}

/// The ray kernel (entry `rt_wave_rays`): sample, screen, traverse, store.
pub(crate) fn fallback_rays(source: &str) -> String {
    let (mut s, tail) = one_proposal(source, "@compute @workgroup_size(64)\nfn rt_wave_rays(@builtin(global_invocation_id) item: vec3<u32>) {\n    if (item.x >= 8u * atomicLoad(&lp_list.count)) { return; }\n    let listed = lp_list.items[item.x / 8u];\n    let lp_k = item.x % 8u;\n");
    let from = once(&s, HARDWARE);
    s.truncate(from);
    s.push_str(
        "    if (need_hw) {
        lp_keep(item.x, o, d, 0.0, rt.fwd.w, vec4f(d, inv_pdf));
    } else {
        lp_keep_other(item.x, select(RT_REC_NONE, RT_REC_SCREEN, inv_pdf > 0.0), l, vec4f(d, inv_pdf));
    }
    }
}
",
    );
    s.push_str(&tail);
    s.push_str(ray_declarations());
    split_query(s)
}

/// One proposal under `header`, which names the ray `lp_item`, with the stored
/// hit in place of the sample, the screen and the query, and the module after it.
pub(super) fn stored_proposal(source: &str, header: &str) -> (String, String) {
    let (mut s, tail) = one_proposal(source, header);
    // The sample is the first text after the proposal's resets that declares
    // the direction: guided with a screen trace, a cosine sample without.
    let guided = "    let u_main = multi_u.xy;\n";
    let from = once(&s, if s.contains(guided) { guided } else { "    let d = rt_cosine(n, multi_u.xy);\n" });
    let to = once(&s, HARDWARE);
    let answer = screen_answer(&s);
    // `need_hw` is assigned only by the screen's answer.
    let kind = if answer.is_empty() { "let" } else { "var" };
    s.replace_range(
        from..to,
        &format!(
            "    let lp_r = lp_rays[lp_item];
    let d = lp_r.dir.xyz;
    let inv_pdf = lp_r.dir.w;
    {kind} need_hw = (lp_r.rec.hit.x & 255u) == RT_REC_TRACED;
{answer}"
        ),
    );
    swap(&mut s, QUERY, "let h = rt_hit_shade(lp_kept(lp_item), o, d, 0.0, rt.fwd.w, false, 0.0);");
    (s, tail)
}

/// The shade kernel (entry `rt_wave_shade_rays`): the stored hit, then the rest
/// of the proposal as it was.
pub(crate) fn fallback_shade(source: &str) -> String {
    let (mut s, tail) = stored_proposal(source, "fn lp_wave_one(lp_item: u32) -> LpWave {\n    var lp_factors = vec2f(0.);\n    let listed = lp_list.items[lp_item / 8u];\n    let lp_k = lp_item % 8u;\n");
    once(&s, SUM);
    swap(&mut s, ANGULAR, "lp_factors = vec2f(y, weight);");
    let from = once(&s, STORES);
    s.truncate(from);
    s.push_str("return LpWave(multi_total, lp_factors, hp, n, vd);\n}\n");
    // A listed receiver passed the sky test, so the early ways out are not taken.
    let at = once(&s, "fn lp_wave_one(");
    let body = s.split_off(at).replace("return;", "return LpWave();");
    s.push_str(&body);
    s.push_str(&tail);
    s.push_str(ray_declarations());
    let (_, shade) = parts(crate::wgsl!("fallback_waves.wgsl"), "// wave:shade\n");
    s.push_str(shade);
    split_query(s)
}

// ---- the listed receivers' guide lobes, once (`--lumen-list-once`) ----
//
// Eight rays of a receiver each ask the radiance cache for the same guide lobe.
// One kernel over the list asks once and keeps the four words; the ray kernel
// reads them. A receiver past the record's room asks for itself, as before.
// The record holds only the lobe: depth, normal and roughness are 12 bytes of
// textures to read again, fewer than a record of them would be.

const GUIDE: &str = "    let g_alpha = rt_guide_lobe(world, n);\n";
const RECORD: &str = "@group(2) @binding(38) var<storage, read_write> lo_record: array<vec4f>;\n";

/// Entry `lo_prepare`: the receiver's statements up to its guide lobe, which is
/// kept at its place in the list. None where the launch samples without a lobe.
pub(crate) fn list_prepare(source: &str) -> Option<String> {
    if !speed::fallback_integrate(source.to_owned()).contains(GUIDE) { return None; }
    let (mut s, tail) = one_proposal(source, "@compute @workgroup_size(8)\nfn lo_prepare(@builtin(global_invocation_id) item: vec3<u32>) {\n    if (item.x >= min(atomicLoad(&lp_list.count), arrayLength(&lo_record))) { return; }\n    let listed = lp_list.items[item.x];\n    let lp_k = 0u;\n");
    let at = once(&s, GUIDE) + GUIDE.len();
    s.truncate(at);
    s.push_str("    lo_record[item.x] = g_alpha;\n}\n");
    s.push_str(&tail);
    s.push_str(RECORD);
    Some(s)
}

/// The ray kernel with the kept lobe.
pub(crate) fn list_rays(source: &str) -> String {
    let mut s = fallback_rays(source);
    swap(&mut s, GUIDE, "    var g_alpha: vec4f;
    if (item.x / 8u < arrayLength(&lo_record)) { g_alpha = lo_record[item.x / 8u]; } else { g_alpha = rt_guide_lobe(world, n); }
");
    s.push_str(RECORD);
    s
}

const ONCE: u32 = 38;

struct Once {
    experiment: speed::Experiment,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    /// `lo_prepare` and the ray kernel.
    pipelines: [wgpu::ComputePipeline; 2],
}

fn once_pipelines(d: &wgpu::Device, layout: &wgpu::PipelineLayout, source: &str, width: Option<u32>)
    -> Option<[wgpu::ComputePipeline; 2]> {
    let widened = |text: String| match width {
        Some(width) => wide::source(&text, width),
        None => text,
    };
    let prepare = widened(list_prepare(source)?);
    Some([
        pipeline_of(d, layout, "lumen-list-once", "lo_prepare", &prepare),
        pipeline_of(d, layout, "lumen-list-rays-once", "rt_wave_rays", &widened(list_rays(source))),
    ])
}

/// The record's room for a list of at most `count`: half, at least one. About
/// twice the share a street view lists; the rest ask for themselves.
fn record_room(count: u64) -> u64 {
    #[cfg(test)]
    if let Some(room) = TEST_ROOM.with(std::cell::Cell::get) { return room; }
    (count / 2).max(1)
}

#[cfg(test)]
thread_local! { static TEST_ROOM: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) }; }

/// (tests) A record of `room` receivers inside `body`.
#[cfg(test)]
pub(crate) fn with_test_room<R>(room: u64, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) { TEST_ROOM.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(TEST_ROOM.with(|s| s.replace(Some(room))));
    body()
}

// ---- pipelines and buffers ----

pub(super) fn storage(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn layout(d: &wgpu::Device, outputs: &[wgpu::BindGroupLayoutEntry], buffers: &[u32]) -> wgpu::BindGroupLayout {
    let mut entries = outputs.to_vec();
    entries.extend(buffers.iter().copied().map(storage));
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("Lumen ray waves"), entries: &entries })
}

/// What every kernel of a pass binds besides its own group 2.
pub(crate) struct Shared<'a> {
    pub scene: &'a RtScene,
    pub frame: &'a wgpu::BindGroupLayout,
    pub cache: Option<&'a wgpu::BindGroupLayout>,
    /// (`--lumen-hit-cache`) the light of the hits, held in the world.
    pub cells: Option<&'a Arc<Cells>>,
}

impl Shared<'_> {
    /// `name` is the pipeline's label, which tells the kernels apart in a capture.
    pub(crate) fn pipeline(&self, d: &wgpu::Device, outputs: &wgpu::BindGroupLayout, name: &str, entry: &str,
        source: &str) -> wgpu::ComputePipeline {
        pipeline_of(d, &self.pipeline_layout(d, outputs, name), name, entry, source)
    }

    pub(crate) fn pipeline_layout(&self, d: &wgpu::Device, outputs: &wgpu::BindGroupLayout, name: &str)
        -> wgpu::PipelineLayout {
        let mut groups = vec![Some(self.scene.bind_group_layout()), Some(self.frame), Some(outputs)];
        if self.cache.is_some() {
            groups.push(self.cache);
        }
        d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(name),
            bind_group_layouts: &groups,
            immediate_size: 0,
        })
    }
}

/// `name` is the pipeline's label.
pub(crate) fn pipeline_of(d: &wgpu::Device, layout: &wgpu::PipelineLayout, name: &str, entry: &str, source: &str)
    -> wgpu::ComputePipeline {
    let label = Some(name);
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label,
        layout: Some(layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub(crate) fn buffer(d: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

fn group_args(d: &wgpu::Device) -> (wgpu::Buffer, wgpu::Buffer) {
    use wgpu::BufferUsages as U;
    let groups = buffer(d, "Lumen wave groups", 12, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
    let reset = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Lumen wave groups reset"),
        contents: bytemuck::cast_slice(&[0u32, 1, 1]),
        usage: U::COPY_SRC,
    });
    (groups, reset)
}

/// Bytes of the ray and matrix buffers for `rays` rays, or None where the
/// device cannot bind them.
pub(crate) fn ray_bytes(limits: &wgpu::Limits, rays: u64) -> Option<(u64, u64)> {
    let (held, matrices) = (rays * RAY_BYTES, rays * MATRIX_BYTES);
    let largest = held.max(matrices);
    (largest <= u64::from(limits.max_storage_buffer_binding_size) && largest <= limits.max_buffer_size)
        .then_some((held, matrices))
}

fn ray_buffers(d: &wgpu::Device, rays: u64) -> Option<(wgpu::Buffer, wgpu::Buffer)> {
    let (held, matrices) = ray_bytes(&d.limits(), rays)?;
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    Some((buffer(d, "Lumen wave rays", held, usage), buffer(d, "Lumen wave matrices", matrices, usage)))
}

pub(crate) struct ProbeWaves {
    /// Of the ray kernels and of the shade kernel, which may not bind the
    /// arguments of its own dispatch.
    layouts: [wgpu::BindGroupLayout; 2],
    rays: wgpu::ComputePipeline,
    culled: Option<wgpu::ComputePipeline>,
    shade: wgpu::ComputePipeline,
    /// (`--lumen-hit-cache`) in place of `shade`.
    hits: Option<hit_cache::Kernels>,
}

impl ProbeTargets {
    /// The traced probes, and the group count of one a probe.
    pub(super) fn list(&self) -> &wgpu::Buffer { &self.list }
    pub(super) fn groups(&self) -> &wgpu::Buffer { &self.groups }
}

pub(crate) struct ProbeTargets {
    list: wgpu::Buffer,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    bind: [wgpu::BindGroup; 2],
    hits: Option<hit_cache::Targets>,
    #[cfg(test)]
    rays: wgpu::Buffer,
}

impl ProbeWaves {
    pub(crate) fn new(d: &wgpu::Device, shared: &Shared<'_>, outputs: &[wgpu::BindGroupLayoutEntry],
        source: &str, cull: bool, stored: &'static hit_cache::Rays, window: fn(String) -> String) -> Self {
        let layouts = [&[RAYS, MATRICES, PROBES, PROBE_GROUPS][..], &[RAYS, MATRICES, PROBES]]
            .map(|buffers| layout(d, outputs, buffers));
        let rays = shared.pipeline(d, &layouts[0], "lumen-probe-rays", "rt_trace", &measure_trace(probe_rays(source, false)));
        let culled = cull.then(|| shared.pipeline(d, &layouts[0], "lumen-probe-rays-culled", "rt_trace", &measure_trace(window(probe_rays(source, true)))));
        let shade = shared.pipeline(d, &layouts[1], "lumen-probe-shade", "rt_wave_shade", &probe_shade(source));
        let hits = shared.cells.map(|cells| {
            hit_cache::Kernels::of(d, shared, cells, stored, outputs, &[RAYS, MATRICES, PROBES], source)
        });
        Self { layouts, rays, culled, shade, hits }
    }

    /// The ray kernel again, its module rewritten by `change` (`--probe-aim-rays`). `outputs` may
    /// hold more than the other kernels' do: Metal has no buffer left for the lighting ones.
    pub(super) fn rewrite_rays(&mut self, d: &wgpu::Device, shared: &Shared<'_>, outputs: &[wgpu::BindGroupLayoutEntry],
        source: &str, change: fn(String) -> String) {
        self.layouts[0] = layout(d, outputs, &[RAYS, MATRICES, PROBES, PROBE_GROUPS]);
        self.rays = shared.pipeline(d, &self.layouts[0], "lumen-probe-rays-aimed", "rt_trace", &measure_trace(change(probe_rays(source, false))));
    }

    /// Room for all 64 directions of every probe of `grid`. None where the
    /// device cannot hold or dispatch them (the one kernel then stays).
    pub(crate) fn targets(&self, d: &wgpu::Device, atlas: &wgpu::TextureView, grid: (u32, u32)) -> Option<ProbeTargets> {
        self.targets_with(d, atlas, grid, &[])
    }

    /// `targets` for a source that also binds `extra` buffers.
    pub(crate) fn targets_with(&self, d: &wgpu::Device, atlas: &wgpu::TextureView, grid: (u32, u32),
        extra: &[(u32, &wgpu::Buffer)]) -> Option<ProbeTargets> {
        self.targets_of(d, atlas, grid, extra, &[])
    }

    /// `targets_with`, and `of_rays` for the ray kernel alone (`rewrite_rays`).
    pub(super) fn targets_of(&self, d: &wgpu::Device, atlas: &wgpu::TextureView, grid: (u32, u32),
        extra: &[(u32, &wgpu::Buffer)], of_rays: &[(u32, &wgpu::Buffer)]) -> Option<ProbeTargets> {
        fn bound<'a>(list: &[(u32, &'a wgpu::Buffer)]) -> Vec<wgpu::BindGroupEntry<'a>> {
            list.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }).collect()
        }
        let extras = || bound(extra);
        let probes = u64::from(grid.0) * u64::from(grid.1);
        if probes > u64::from(d.limits().max_compute_workgroups_per_dimension) { return None; }
        let (rays, matrices) = ray_buffers(d, 64 * probes)?;
        let list = buffer(d, "Lumen traced probes", 4 + 4 * probes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let (groups, reset) = group_args(d);
        let bind = [0, 1].map(|stage| {
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(atlas) },
                wgpu::BindGroupEntry { binding: RAYS, resource: rays.as_entire_binding() },
                wgpu::BindGroupEntry { binding: MATRICES, resource: matrices.as_entire_binding() },
                wgpu::BindGroupEntry { binding: PROBES, resource: list.as_entire_binding() },
            ];
            if stage == 0 {
                entries.push(wgpu::BindGroupEntry { binding: PROBE_GROUPS, resource: groups.as_entire_binding() });
                entries.extend(bound(of_rays));
            }
            entries.extend(extras());
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lumen probe waves"),
                layout: &self.layouts[stage],
                entries: &entries,
            })
        });
        let mut own = [vec![
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(atlas) },
            wgpu::BindGroupEntry { binding: RAYS, resource: rays.as_entire_binding() },
            wgpu::BindGroupEntry { binding: MATRICES, resource: matrices.as_entire_binding() },
            wgpu::BindGroupEntry { binding: PROBES, resource: list.as_entire_binding() },
        ]];
        own[0].extend(extras());
        let hits = self.hits.as_ref().map(|k| k.targets(d, 64 * probes, &own));
        Some(ProbeTargets { list, groups, reset, bind, hits, #[cfg(test)] rays })
    }

    /// The hit cache's kernels and buffers when this frame runs them.
    fn hits<'a>(&'a self, t: &'a ProbeTargets) -> Option<(&'a hit_cache::Kernels, &'a hit_cache::Targets)> {
        self.hits.as_ref().zip(t.hits.as_ref()).filter(|(k, _)| k.active())
    }

    /// Encode before the pass of `dispatch`.
    pub(crate) fn reset(&self, enc: &mut wgpu::CommandEncoder, t: &ProbeTargets) {
        enc.copy_buffer_to_buffer(&t.reset, 0, &t.groups, 0, 12);
        enc.clear_buffer(&t.list, 0, Some(4));
        if let Some((_, hits)) = self.hits(t) { hits.reset(enc); }
    }

    /// (`--lumen-hit-cache`) the rays of a recent frame that were lit in full:
    /// hits and misses. Encode after the pass of `dispatch`.
    pub(crate) fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &ProbeTargets) -> Option<[u32; 2]> {
        self.hits(t).and_then(|(k, hits)| k.observe(enc, hits))
    }

    /// Both dispatches, with the shared groups 0, 1 and 3 already set.
    pub(crate) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &ProbeTargets, cull: bool, grid: (u32, u32)) {
        pass.set_pipeline(self.culled.as_ref().filter(|_| cull).unwrap_or(&self.rays));
        pass.set_bind_group(2, &t.bind[0], &[]);
        pass.dispatch_workgroups(grid.0, grid.1, 1);
        if leaves_out(part::PROBE_LIGHT) { return; }
        if let Some((k, hits)) = self.hits(t) {
            k.dispatch(pass, hits, 0, &t.groups);
            return;
        }
        pass.set_pipeline(&self.shade);
        pass.set_bind_group(2, &t.bind[1], &[]);
        pass.dispatch_workgroups_indirect(&t.groups, 0);
    }
}

pub(crate) struct FallbackWaves {
    /// Of the listing pass and of the two wave kernels.
    layouts: [wgpu::BindGroupLayout; 2],
    /// Listing, rays, shading.
    pipelines: [wgpu::ComputePipeline; 3],
    /// (`--lumen-hit-cache`) in place of the shading.
    hits: Option<hit_cache::Kernels>,
    pipeline_layouts: [wgpu::PipelineLayout; 2],
    /// The integrate source, for `wide`.
    source: String,
    /// The same three and the same hit kernels for a list of more than one row
    /// of groups, made when a picture first asks for them.
    wide: OnceLock<Wide>,
    /// (`--lumen-list-once`)
    once: Option<Once>,
    /// (`--lumen-probe-share`) in place of the listing pass.
    share: Option<(speed::Experiment, wgpu::ComputePipeline)>,
}

struct Wide {
    pipelines: [wgpu::ComputePipeline; 3],
    hits: Option<hit_cache::Kernels>,
    once: Option<[wgpu::ComputePipeline; 2]>,
    share: Option<wgpu::ComputePipeline>,
}

/// Listing, rays, shading: the label, the layout, the entry and the text.
fn listed_kernels(source: &str) -> [(&'static str, usize, &'static str, String); 3] {
    [
        ("lumen-list-defer", 0, "rt_trace", fallback_defer(source)),
        ("lumen-list-rays", 1, "rt_wave_rays", fallback_rays(source)),
        ("lumen-list-shade", 1, "rt_wave_shade_rays", fallback_shade(source)),
    ]
}

pub(crate) struct FallbackTargets {
    /// Whether the receivers need two dimensions of groups.
    wide: bool,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    bind: [[wgpu::BindGroup; 2]; 2],
    hits: Option<hit_cache::Targets>,
    /// (`--lumen-list-once`) its binding per parity, and the record.
    once: Option<([wgpu::BindGroup; 2], wgpu::Buffer)>,
}

impl FallbackTargets {
    pub(crate) fn groups(&self) -> &wgpu::Buffer { &self.groups }

    pub(crate) fn wide(&self) -> bool { self.wide }
}

impl FallbackWaves {
    pub(crate) fn new(d: &wgpu::Device, shared: &Shared<'_>, outputs: &[wgpu::BindGroupLayoutEntry], source: &str) -> Self {
        let layouts = [&[LIST, GROUPS][..], &[LIST, RAYS, MATRICES]].map(|buffers| layout(d, outputs, buffers));
        let pipeline_layouts = std::array::from_fn(|i| shared.pipeline_layout(d, &layouts[i], "lumen-list"));
        let pipelines = listed_kernels(source)
            .map(|(name, stage, entry, text)| pipeline_of(d, &pipeline_layouts[stage], name, entry, &text));
        let hits = shared.cells.map(|cells| {
            hit_cache::Kernels::of(d, shared, cells, &hit_cache::RECEIVERS, outputs, &[LIST, RAYS, MATRICES], source)
        });
        let experiment = speed::Experiment::list_once();
        let once = experiment.build().then(|| {
            let mut entries = outputs.to_vec();
            entries.extend([LIST, RAYS, MATRICES, ONCE].map(storage));
            let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Lumen list once"), entries: &entries,
            });
            let pipeline_layout = shared.pipeline_layout(d, &layout, "lumen-list-once");
            let pipelines = once_pipelines(d, &pipeline_layout, source, None)?;
            Some(Once { experiment, layout, pipeline_layout, pipelines })
        }).flatten();
        let experiment = speed::Experiment::probe_share();
        let share = experiment.build().then(|| {
            (experiment, probe_share::pipeline(d, &pipeline_layouts[0], &probe_share::source(&fallback_defer(source))))
        });
        Self { layouts, pipelines, hits, pipeline_layouts, source: source.to_owned(), wide: OnceLock::new(), once, share }
    }

    fn widened(&self, d: &wgpu::Device) -> &Wide {
        self.wide.get_or_init(|| {
            let width = wide::width();
            let pipelines = listed_kernels(&self.source).map(|(name, stage, entry, text)| {
                pipeline_of(d, &self.pipeline_layouts[stage], name, entry, &wide::source(&text, width))
            });
            let hits = self.hits.as_ref().map(|k| k.widened(d, &hit_cache::RECEIVERS, &self.source, width));
            let once = self.once.as_ref()
                .and_then(|o| once_pipelines(d, &o.pipeline_layout, &self.source, Some(width)));
            let share = self.share.as_ref().map(|_| {
                let text = wide::source(&probe_share::source(&fallback_defer(&self.source)), width);
                probe_share::pipeline(d, &self.pipeline_layouts[0], &text)
            });
            Wide { pipelines, hits, once, share }
        })
    }

    fn pipelines(&self, wide: bool) -> &[wgpu::ComputePipeline; 3] {
        match self.wide.get().filter(|_| wide) {
            Some(w) => &w.pipelines,
            None => &self.pipelines,
        }
    }

    /// Room for eight rays of every one of `receivers`. None where the device
    /// cannot hold or dispatch them (the list then runs in one kernel).
    pub(crate) fn targets(&self, d: &wgpu::Device, list: &wgpu::Buffer, receivers: (u32, u32),
        outputs: &[Vec<(u32, wgpu::TextureView)>; 2]) -> Option<FallbackTargets> {
        let count = u64::from(receivers.0) * u64::from(receivers.1);
        let (rays, matrices) = ray_buffers(d, 8 * count)?;
        let wide = wide::needed(count, 8);
        if wide { self.widened(d); }
        let (groups, reset) = group_args(d);
        let bind = [0, 1].map(|parity| {
            [0, 1].map(|stage| {
                let mut entries: Vec<wgpu::BindGroupEntry<'_>> = outputs[parity].iter()
                    .map(|(binding, view)| wgpu::BindGroupEntry {
                        binding: *binding, resource: wgpu::BindingResource::TextureView(view),
                    })
                    .collect();
                entries.push(wgpu::BindGroupEntry { binding: LIST, resource: list.as_entire_binding() });
                if stage == 0 {
                    entries.push(wgpu::BindGroupEntry { binding: GROUPS, resource: groups.as_entire_binding() });
                } else {
                    entries.push(wgpu::BindGroupEntry { binding: RAYS, resource: rays.as_entire_binding() });
                    entries.push(wgpu::BindGroupEntry { binding: MATRICES, resource: matrices.as_entire_binding() });
                }
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Lumen ray waves"),
                    layout: &self.layouts[stage],
                    entries: &entries,
                })
            })
        });
        let hits = self.hits.as_ref().map(|k| {
            let own = [0, 1].map(|parity: usize| {
                let mut entries: Vec<wgpu::BindGroupEntry<'_>> = outputs[parity].iter()
                    .map(|(binding, view)| wgpu::BindGroupEntry {
                        binding: *binding, resource: wgpu::BindingResource::TextureView(view),
                    })
                    .collect();
                entries.extend([(LIST, list), (RAYS, &rays), (MATRICES, &matrices)].map(|(binding, buffer)| {
                    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
                }));
                entries
            });
            k.targets(d, 8 * count, &own)
        });
        let once = self.once.as_ref().map(|o| {
            let record = buffer(d, "Lumen list record", 16 * record_room(count),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
            let bind = [0, 1].map(|parity: usize| {
                let mut entries: Vec<wgpu::BindGroupEntry<'_>> = outputs[parity].iter()
                    .map(|(binding, view)| wgpu::BindGroupEntry {
                        binding: *binding, resource: wgpu::BindingResource::TextureView(view),
                    })
                    .collect();
                entries.extend([(LIST, list), (RAYS, &rays), (MATRICES, &matrices), (ONCE, &record)]
                    .map(|(binding, buffer)| wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }));
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Lumen list once"), layout: &o.layout, entries: &entries,
                })
            });
            (bind, record)
        });
        Some(FallbackTargets { wide, groups, reset, bind, hits, once })
    }

    /// The hit cache's kernels and buffers when this frame runs them.
    fn hits<'a>(&'a self, t: &'a FallbackTargets) -> Option<(&'a hit_cache::Kernels, &'a hit_cache::Targets)> {
        let kernels = self.wide.get().filter(|_| t.wide).and_then(|w| w.hits.as_ref()).or(self.hits.as_ref());
        kernels.zip(t.hits.as_ref()).filter(|(k, _)| k.active())
    }

    pub(crate) fn reset(&self, enc: &mut wgpu::CommandEncoder, t: &FallbackTargets) {
        enc.copy_buffer_to_buffer(&t.reset, 0, &t.groups, 0, 12);
        if let Some((_, hits)) = self.hits(t) { hits.reset(enc); }
    }

    /// As `ProbeWaves::observe`.
    pub(crate) fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &FallbackTargets) -> Option<[u32; 2]> {
        self.hits(t).and_then(|(k, hits)| k.observe(enc, hits))
    }

    /// The listing pass and both waves, with groups 0, 1 and 3 already set.
    pub(crate) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &FallbackTargets, parity: usize, groups: (u32, u32)) {
        self.list(pass, &t.bind[parity][0], t.wide, groups);
        self.run(pass, t, parity);
    }

    /// The listing pass into whatever list and group count `bind` names.
    pub(crate) fn list(&self, pass: &mut wgpu::ComputePass<'_>, bind: &wgpu::BindGroup, wide: bool, groups: (u32, u32)) {
        let share = self.share.as_ref().filter(|(e, _)| e.active()).and_then(|(_, narrow)| {
            match self.wide.get().filter(|_| wide) {
                Some(w) => w.share.as_ref(),
                None => Some(narrow),
            }
        });
        pass.set_pipeline(share.unwrap_or(&self.pipelines(wide)[0]));
        pass.set_bind_group(2, bind, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }

    /// The layout of the listing pass.
    pub(crate) fn list_layout(&self) -> &wgpu::BindGroupLayout { &self.layouts[0] }

    /// Both waves over the fallback's list.
    pub(crate) fn run(&self, pass: &mut wgpu::ComputePass<'_>, t: &FallbackTargets, parity: usize) {
        pass.set_bind_group(2, &t.bind[parity][1], &[]);
        // (measuring) neither wave, or the rays alone
        let last = if leaves_out(part::LIST) { 1 } else if leaves_out(part::LIST_LIGHT) { 2 } else { 3 };
        let hits = self.hits(t).filter(|_| last == 3);
        let last = if hits.is_some() { 2 } else { last };
        let once = self.once.as_ref().filter(|o| o.experiment.active()).zip(t.once.as_ref())
            .and_then(|(o, (bind, _))| {
                let pipelines = match self.wide.get().filter(|_| t.wide) {
                    Some(w) => w.once.as_ref()?,
                    None => &o.pipelines,
                };
                Some((pipelines, &bind[parity]))
            });
        for (i, pipeline) in self.pipelines(t.wide).iter().enumerate().take(last).skip(1) {
            match once.filter(|_| i == 1) {
                // The lobes, then the rays that read them.
                Some(([prepare, rays], bind)) => {
                    pass.set_bind_group(2, bind, &[]);
                    pass.set_pipeline(prepare);
                    pass.dispatch_workgroups_indirect(&t.groups, 0);
                    pass.set_pipeline(rays);
                    pass.dispatch_workgroups_indirect(&t.groups, 0);
                    pass.set_bind_group(2, &t.bind[parity][1], &[]);
                }
                None => {
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups_indirect(&t.groups, 0);
                }
            }
        }
        if let Some((k, hits)) = hits { k.dispatch(pass, hits, parity, &t.groups); }
    }
}

#[cfg(test)]
impl ProbeTargets {
    pub(crate) fn rays_buffer(&self) -> &wgpu::Buffer { &self.rays }
}
