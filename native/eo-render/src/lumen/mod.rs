//! Earth launch controls and GPU resources for the Lumen final gather pilot.
pub(crate) mod adaptive;
pub(crate) mod aim;
pub(crate) mod fallback_list;
pub(crate) mod history;
pub(crate) mod hit_cache;
pub(crate) mod isolated;
pub(crate) mod jitter;
pub(crate) mod motion_guard;
pub(crate) mod probe_filter;
pub(crate) mod probe_share;
pub(crate) mod scene;
pub(crate) mod screen;
pub(crate) mod speed;
pub(crate) mod waves;
pub(crate) mod wide;
#[cfg(test)]
mod tests;
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

pub const LUMEN_SCREEN_PROBE_SWITCHES: [&str; 2] =
    ["--lumen-screen-probes", "--no-lumen-screen-probes"];

pub const LUMEN_PROBE_VISIBILITY_SWITCHES: [&str; 2] =
    ["--lumen-probe-visibility", "--no-lumen-probe-visibility"];
pub const LUMEN_SCREEN_TRACE_SWITCHES: [&str; 2] =
    ["--lumen-screen-trace", "--no-lumen-screen-trace"];

// Each switch specializes a pass at construction. Per-thread overrides keep
// independent test and bench renders from changing one another's settings.
macro_rules! launch {
    ($pair:ident, $flag:ident, $local:ident, $set:ident, $get:ident, $scope:ident) => {
        static $flag: AtomicU8 = AtomicU8::new(0);
        thread_local! { static $local: Cell<Option<bool>> = const { Cell::new(None) }; }

        pub fn $set(on: bool) {
            $flag.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        }

        pub fn $get() -> bool {
            $local
                .with(Cell::get)
                .unwrap_or_else(|| match $flag.load(Ordering::Relaxed) {
                    2 => true,
                    1 => false,
                    _ => super::process_args()
                        .iter()
                        .rev()
                        .find_map(|s| match s.as_str() {
                            "--lumen" => Some(true),
                            "--no-lumen" => Some(false),
                            name if $pair.contains(&name) => Some(name == $pair[0]),
                            _ => None,
                        })
                        .unwrap_or(false),
                })
        }

        pub fn $scope<R>(on: bool, body: impl FnOnce() -> R) -> R {
            struct Restore(Option<bool>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    $local.with(|s| s.set(self.0));
                }
            }
            let _restore = Restore($local.with(|s| s.replace(Some(on))));
            body()
        }
    };
}

launch!(
    LUMEN_SCREEN_PROBE_SWITCHES,
    PROBES,
    LOCAL_PROBES,
    set_lumen_screen_probes,
    lumen_screen_probes_enabled,
    with_lumen_screen_probes
);
launch!(
    LUMEN_PROBE_VISIBILITY_SWITCHES,
    VISIBILITY,
    LOCAL_VISIBILITY,
    set_lumen_probe_visibility,
    lumen_probe_visibility_enabled,
    with_lumen_probe_visibility
);
launch!(
    LUMEN_SCREEN_TRACE_SWITCHES,
    SCREEN,
    LOCAL_SCREEN,
    set_lumen_screen_trace,
    lumen_screen_trace_enabled,
    with_lumen_screen_trace
);
pub(super) struct Targets {
    pub bytes: u64,
    pub atlas: wgpu::TextureView,
    /// (`--room-window-rays`) the group that writes the rows below the probes, in what the gather reads.
    pub windows: Option<wgpu::BindGroup>,
    /// The atlas after the filter, and the group that makes it.
    pub filtered: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    pub trace: wgpu::BindGroup,
    pub full: (u32, u32),
    /// (`--ray-waves`) made on the first frame that traces in waves.
    pub waves: std::sync::OnceLock<Option<waves::ProbeTargets>>,
    /// (`--probe-aim-rays`) made on the first frame that aims.
    pub aim: std::sync::OnceLock<Option<aim::Targets>>,
}

// These boundaries live in Earth's production gather. Reuse the exact
// origin, hit/miss shading and firefly limit instead of forking their
// feature permutations. Ordinary shader assembly removes the boundaries.
fn between<'a>(src: &'a str, start: &str, end: &str) -> &'a str {
    let (_, body) = src
        .split_once(start)
        .expect("missing Earth GI start boundary");
    body.split_once(end)
        .expect("missing Earth GI end boundary")
        .0
}

// Preserve the native filter weights and center-only path. The third
// component carries the same-frame donor key and the fourth the full-rate
// receiver mask. Rejected full-rate pixels keep the forward estimate.
fn guarded_filter(mut stage: String) -> String {
    stage = stage.replace("// lp:filter ", "    ");
    for (from, to, expected) in [
        (
            "rt_out_c: texture_storage_2d<r32float",
            "rt_out_c: texture_storage_2d<rgba32float",
            1,
        ),
        (
            "rt_out_c: texture_storage_2d<rg32float",
            "rt_out_c: texture_storage_2d<rgba32float",
            1,
        ),
        ("if (step == 0) {", "if (step == 0 || lp_local == 0.) {", 1),
        (
            "vec4<f32>(g0.w)",
            "vec4f(g0.w, 1., lp_local, lp_ownership)",
            2,
        ),
        (
            "vec4f(g0.w, ratio, 0., 0.)",
            "vec4f(g0.w, ratio, lp_local, lp_ownership)",
            1,
        ),
        (
            "vec4f(g0.w, rt_direction_ratio(direction_sum), 0., 0.)",
            "vec4f(g0.w, rt_direction_ratio(direction_sum), lp_local, lp_ownership)",
            1,
        ),
    ] {
        assert_eq!(
            stage.matches(from).count(),
            expected,
            "GI output contract: {from}"
        );
        stage = stage.replace(from, to);
    }
    stage
}

pub(crate) fn guarded_composite(source: &mut String) {
    let key = "let depth_info = textureLoad(tz, q, 0);";
    assert_eq!(source.matches(key).count(), 1, "GI upsample contract");
    *source = source.replace(key, &format!("{key}
        if (project_lobe) {{
            let center = min(p / 2, hd - 1);
            if (any(q != center) && !lp_common(textureLoad(tz, center, 0).z, depth_info.z, vec2u(rc_view.size.zw))) {{
                continue;
            }}
        }}"));
    // The two RT_REFINE variants differ only by the normal argument.
    // Preserve both original stencils and the original depth response.
    let begin = "let s = rc_upsample(rc_gi, rc_gi_z, p, vd,";
    assert_eq!(source.matches(begin).count(), 1, "GI ownership contract");
    let a = source.find(begin).unwrap();
    let b = a + source[a..].find(';').expect("end of GI upsample") + 1;
    let call = &source[(a + "let ".len())..b];
    let defended = format!(
        "let lp_hp = min(p / 2, vec2i(rc_view.size.xy) - 1);
        let lp_owned = lp_owns(textureLoad(rc_gi_z, lp_hp, 0).w, vec2u(p), vec2u(rc_view.size.zw));
        var s = rc_value(vec4f(0.), 0.);
        if (lp_owned) {{
            {call}
        }} else {{
            // Claim the diffuse slot like preserved transfer. Neither a
            // half-rate sample nor the deferred cache owns this pixel.
            rt_gi_applied = true;
        }}"
    );
    source.replace_range(a..b, &defended);
    *source = source.replace("// lp:edge ", "");
    source.push_str(crate::wgsl!("support.wgsl"));
}

pub(super) fn shader(earth: &str, trace: bool, inspect: bool) -> String {
    let template = crate::wgsl!("probe_trace.wgsl");
    let (common, entry) = template
        .split_once("// lp:trace-only")
        .expect("probe entry");
    #[allow(unused_mut)]
    let mut body = if trace {
        let prefix = earth.split_once("// lp:entry").expect("Earth GI entry").0;
        let rays = between(earth, "// lp:radiance", "// lp:importance");
        let marker = "// lp:primary-hit";
        let (before, after) = rays.split_once(marker).expect("missing primary probe hit");
        assert!(!after.contains(marker), "ambiguous primary probe hit");
        let record = if inspect {
            "atomicAdd(&lp_counts[select(3u, 2u, h.hit)], 1u);
        lp_tag = select(3u, 2u, h.hit);"
        } else {
            ""
        };
        let rays = format!("{before}{record}{after}");
        let stage = entry
            .replace(
                "// lp:earth-origin",
                between(earth, "// lp:origin", "// lp:sample"),
            )
            .replace("// lp:earth-radiance", &rays)
            .replace(
                "// lp:earth-limit",
                between(earth, "// lp:limit", "// lp:store"),
            );
        let mut source = format!("{prefix}\n{common}\n{stage}");
        if lumen_probe_visibility_enabled() && lumen_screen_trace_enabled() {
            let origin = between(earth, "// lp:receiver", "    var l = vec3<f32>(0.0);");
            let visibility = crate::wgsl!("probe_visibility.wgsl");
            source.push_str(between(visibility, "// lp:ray-start", "// lp:ray-end"));
            source.push_str(&format!("\nfn lp_origin(c: vec3f, n: vec3f, vd: f32) -> vec3f {{\n{origin}\n    return o;\n}}\n"));
        }
        source
    } else {
        for marker in [
            "// lp:primary-route",
            "// lp:receiver-route",
            "// lp:receiver\n",
        ] {
            assert_eq!(
                earth.matches(marker).count(),
                1,
                "probe integration marker {marker}"
            );
        }
        let mut stage = earth
            .replace("// lp:prepare", "    lp_prepare(gid.xy);")
            .replace("// lp:primary-route","        // lp:observe lp_tag = select(3u, 2u, h.hit);")
            .replace("// lp:receiver-route","    // lp:observe if (lp_refused != 0u) { textureStore(lp_support, hp, vec4u(lp_observe_primary(need_hw, inv_pdf > 0.))); }")
            .replace(
                "// lp:clear",
                "    // lp:observe textureStore(lp_support, hp, vec4u(0u));",
            )
            .replace(
                "// lp:receiver",
                "    if (vd > 0. && lp_receiver(px, hp, c.xyz, n, vd)) { return; }",
            );
        let mut integration = crate::wgsl!("integrate.wgsl").to_owned();
        if lumen_probe_visibility_enabled() {
            let bias = between(earth, "// lp:receiver", "    var l = vec3<f32>(0.0);");
            let mut guard = crate::wgsl!("probe_visibility.wgsl").replace("// lp:earth-bias", bias);
            let key = "let stencil = lp_select(vec2u(pixel), c, n, depth);";
            assert_eq!(integration.matches(key).count(), 1);
            integration = integration.replace(
                key,
                "var stencil = lp_select(vec2u(pixel), c, n, depth);
    if (stencil.reason <= 2u && !lp_supported(stencil, pixel, c, n, depth)) { stencil.reason = 5u; }
    lp_save(stencil, hp, lp_owners(hp, pixel, c, n, depth));",
            );
            crate::probe_rest::apply(&mut guard, &mut integration);
            integration.push_str(crate::wgsl!("support.wgsl"));
            integration.push_str(&guard);
            stage = guarded_filter(stage);
        }
        format!("{stage}\n{common}\n{integration}")
    };
    // Earth packs a live person into the first nonzero RGB10A2 alpha
    // code. Both probe stages must admit that receiver just like rt_gi.
    // Adapt the native binding here, preserving the original port sources.
    let tag = ".a >= .5 && c.w > 0.";
    let at = body.find(tag).expect("probe receiver validity test");
    assert_eq!(body.rfind(tag), Some(at), "ambiguous probe validity test");
    body.replace_range(at..at + tag.len(), ".a >= .25 && c.w > 0.");
    if !trace && lumen_probe_visibility_enabled() && isolated::enabled() {
        body = isolated::specialize(body, inspect);
    }
    #[cfg(test)]
    if inspect {
        body = body
            .replace("// lp:observe ", "")
            .replace("&lp_counts[", "&lp_observed.counts[");
        body.push('\n');
        body.push_str(include_str!("../../tests/fixtures/probe_routes.wgsl"));
        if !trace {
            body.push_str(
                "@group(2) @binding(17) var lp_support: texture_storage_2d<r32uint, write>;\n",
            );
        }
    }
    body
}

use crate::rt_scene::RtScene;

pub(super) struct Pass {
    pub trace: wgpu::ComputePipeline,
    /// (`--lumen-probe-cull`) the same trace without the unread directions.
    pub culled: Option<wgpu::ComputePipeline>,
    pub cull: speed::Experiment,
    /// (`--ray-waves`) the trace as a ray kernel and a shade kernel (waves.rs).
    pub waves: Option<waves::ProbeWaves>,
    /// (`--probe-spatial-filter`) after the trace, before the gather.
    pub filter: Option<probe_filter::Filter>,
    /// (`--probe-aim-rays`) the ray waves with each probe's rays aimed (aim.rs).
    pub aim: Option<aim::Aim>,
    /// (`--room-window-rays`) a ray a probe at a window of its room (room_window_rays.rs).
    pub windows: Option<wgpu::ComputePipeline>,
    layout: wgpu::BindGroupLayout,
}

impl Pass {
    pub fn new(
        d: &wgpu::Device,
        scene: &RtScene,
        frame: &wgpu::BindGroupLayout,
        output: wgpu::BindGroupLayoutEntry,
        cache: Option<&wgpu::BindGroupLayout>,
        cells: Option<&std::sync::Arc<hit_cache::Cells>>,
    ) -> Self {
        let source = super::lumen_source(true, false);
        let filter = probe_filter::build().then(|| probe_filter::Filter::new(d, scene.bind_group_layout(), frame, output, &source));
        let mut pass = Self::build(d, scene, frame, &[output], cache, cells, &source, &hit_cache::PROBES,
            |culled| culled);
        pass.filter = filter;
        pass.aim = (aim::build() && pass.waves.is_some()).then(|| {
            let shared = waves::Shared { scene, frame, cache, cells };
            aim::Aim::new(d, &shared, output, &source)
        });
        pass
    }

    /// The probe trace of `source`, whose first output is the atlas. `rays`
    /// names its stored rays, `window` rewrites the culled text.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        d: &wgpu::Device,
        scene: &RtScene,
        frame: &wgpu::BindGroupLayout,
        outputs: &[wgpu::BindGroupLayoutEntry],
        cache: Option<&wgpu::BindGroupLayout>,
        cells: Option<&std::sync::Arc<hit_cache::Cells>>,
        source: &str,
        rays: &'static hit_cache::Rays,
        window: fn(String) -> String,
    ) -> Self {
        let label = Some("Lumen uniform probe traces");
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: outputs,
        });
        let mut groups = vec![Some(scene.bind_group_layout()), Some(frame), Some(&layout)];
        if cache.is_some() {
            groups.push(cache);
        }
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &groups,
            immediate_size: 0,
        });
        let pipeline = |source: String| {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label,
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("rt_trace"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let cull = speed::Experiment::probe_cull();
        let windows = (crate::room_window_rays::built() && source.contains("fn wr_left(")).then(|| pipeline(crate::room_window_rays::kernel(source)));
        let measured = crate::rt_scene::lumen_evidence::probe::trace::dispatch;
        let trace = pipeline(measured(source.to_owned()));
        let culled = cull.build().then(|| pipeline(measured(window(speed::culled_trace(source.to_owned())))));
        let waves = crate::rt_waves::build().then(|| {
            let shared = waves::Shared { scene, frame, cache, cells };
            waves::ProbeWaves::new(d, &shared, outputs, source, cull.build(), rays, window)
        });
        Self {
            trace,
            culled,
            cull,
            waves,
            filter: None,
            aim: None,
            windows,
            layout,
        }
    }

    /// What the gather reads.
    pub fn read<'a>(&self, t: &'a Targets) -> &'a wgpu::TextureView {
        t.filtered.as_ref().map_or(&t.atlas, |(view, _)| view)
    }

    pub fn targets(&self, d: &wgpu::Device, size: (u32, u32)) -> Targets {
        self.targets_with(d, size, &[])
    }

    /// `targets` for a source that also binds `extra` buffers.
    pub(crate) fn targets_with(&self, d: &wgpu::Device, size: (u32, u32), extra: &[(u32, &wgpu::Buffer)]) -> Targets {
        let label = Some("Lumen uniform probe atlas");
        let mut store = wgpu::TextureUsages::STORAGE_BINDING;
        // (tests) filled with another value before a pass that must write it all
        if cfg!(test) { store |= wgpu::TextureUsages::COPY_DST; }
        // A half-resolution size may correspond to an odd full-resolution
        // size. Include that last column and row only when actually needed.
        let atlas_size = crate::room_window_rays::atlas_size((size.0.div_ceil(16) * 8, size.1.div_ceil(16) * 8));
        let atlas = super::target(
            d,
            "Lumen incident radiance",
            atlas_size,
            super::GI_FORMAT,
            store,
        );
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::TextureView(&atlas),
        }];
        entries.extend(extra.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }));
        let ordinary = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &self.layout,
            entries: &entries,
        });
        let filtered = self.filter.as_ref().map(|filter| {
            let view = super::target(d, "Lumen filtered radiance", atlas_size, super::GI_FORMAT, store);
            let group = filter.group(d, &atlas, &view);
            (view, group)
        });
        let windows = self.windows.as_ref().filter(|_| extra.is_empty()).map(|_| {
            let view = filtered.as_ref().map_or(&atlas, |(view, _)| view);
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lumen window rays"),
                layout: &self.layout,
                entries: &[wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(view) }],
            })
        });
        let bytes = u64::from(atlas_size.0) * u64::from(atlas_size.1) * 8 * (1 + u64::from(filtered.is_some()));
        Targets {
            bytes,
            atlas,
            filtered,
            windows,
            trace: ordinary,
            full: size,
            waves: Default::default(),
            aim: Default::default(),
        }
    }
}
