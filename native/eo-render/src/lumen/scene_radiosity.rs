//! Earth host bindings for the isolated hardware radiosity option. The
//! projection and lighting kernels share the surface cache allocation.
use crate::rt_gi::LUMEN_RADIOSITY_SWITCHES;
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

static EXPLICIT: AtomicU8 = AtomicU8::new(0);
thread_local! { static SCOPED: Cell<Option<bool>> = const { Cell::new(None) }; }

pub fn set_lumen_radiosity(on: bool) {
    EXPLICIT.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}
pub fn lumen_radiosity_enabled() -> bool {
    SCOPED
        .with(Cell::get)
        .unwrap_or_else(|| match EXPLICIT.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => crate::rt_gi::process_args()
                .iter()
                .rev()
                .find(|s| LUMEN_RADIOSITY_SWITCHES.contains(&s.as_str()))
                .is_some_and(|s| s == LUMEN_RADIOSITY_SWITCHES[0]),
        })
}
pub fn with_lumen_radiosity<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SCOPED.with(|s| s.replace(Some(on))));
    body()
}

// Use the same source stratum for previous and current card samples.
pub(crate) fn jitter() -> [u32; 2] {
    [0, 0]
}

/// A point lookup in the GI pass consumes either the complete outgoing card
/// or all the original terms. In particular the irradiance-cache term is not
/// added a second time to a successful card sample.
pub(crate) fn select_receiver(raw: &str) -> std::borrow::Cow<'_, str> {
    if !super::requested(crate::look::shader_features()) || !lumen_radiosity_enabled() {
        return std::borrow::Cow::Borrowed(raw);
    }
    let s = raw
        .replace(
            "// lp:lc-radio-hit-begin",
            r#"
            let lr_sample = lc_surface(h,o+d*h.t,0.,2.*rt.fwd.w);
            if (lr_sample.a > 0.) {
                l = lr_sample.rgb;
            } else {"#,
        )
        .replace("// lp:lc-radio-hit-end", "            }");
    std::borrow::Cow::Owned(s)
}

// No approximate bounce multiplier or ambient floor in the direct input.
// Preserve the selected lights, their visibility and the existing emitter.
pub(crate) fn direct(s: String) -> String {
    s.replace("// lc:before-direct", "e = vec3f(0.);").replace(
        "// lc:after-direct",
        "out = clamp(h.albedo,vec3f(0.),vec3f(1.)) * (e/LK_PI);",
    )
}

pub(crate) fn capture(src: &str) -> String {
    // The diagnostic tap and the filter must sample the same ray, even
    // when a different jitter stratum is selected.
    let (_, tap) = crate::wgsl!("radiosity.wgsl").split_once("// lr:tap-begin").unwrap();
    let (tap, _) = tap.split_once("// lr:tap-end").unwrap();
    let mut module = src.replace(
        "// lr:invalidate",
        r#"
    let previous = lc.texels[dst];
    if (any(previous.lit_depth != value.lit_depth) || any(previous.sky != value.sky)
        || previous.geometry != value.geometry || any(previous.material != value.material)
        || any(previous.face != value.face)) {
        atomicOr(&lc.changed,2u);
        atomicOr(&lc.page_changes[id.z],2u);
    }
    // Reuse the missing probe's unused surface fields. No hit or
    // rejection changes the cached texel, its history or its lighting.
    if (lc.settings.y != 0u && value.lit_depth.w < 0. && all(id.xy == lr_probe_texel(vec2u(2u)))) {
        var reject = vec4u(1u, 0u, 0u, 0u);
        if (h.hit) {
            let depth = (h.t - near) / (2. * extent.z);
            var reason = 2u;
            if (h.card.x != 0u && h.card.x <= 8192u) {
                if (any(h.card.xy != m.owner.xy)) { reason = 3u; }
                else if (!lc_selectable(h)) { reason = 4u; }
                else if (dot(h.n,-d) <= 0.) { reason = 5u; }
                else { reason = 6u; }
            }
            reject = vec4u(reason,h.card.xy,bitcast<u32>(depth));
        }
        lc.sampled_probe[5u * id.z + 1u] = reject;
    }"#,
    );
    module.push_str(tap);
    module
}

pub(crate) fn layout(s: String, trace: bool) -> String {
    let mut source = s
        .replace(
            "struct LcAtlas {",
            r#"
struct LrRay { source:vec4f, prior:vec4f };
struct LrSH { red:vec4f, green:vec4f, blue:vec4f };
struct LcAtlas {"#,
        )
        .replace(
            "texels: array<LcTexel>,",
            r#"texels: array<LcTexel,76800>,
    changed: atomic<u32>,
    bank: u32, jitter: vec2u,
    rays: array<LrRay,76800>,
    sh: array<LrSH,4800>,
    indirect: array<vec4f,153600>,
    direct_history: array<LrSH,4800>,
    page_changes: array<atomic<u32>,300>,
    sampled_probe: array<vec4u,1500>,"#,
        );
    if super::card_lamps::bytes() != 0 {
        super::card_lamps::layout(&mut source);
    }
    if trace {
        source
            .replace(
                "fn lc_surface(h: RtHit, pos: vec3f, sky: f32, reach: f32)",
                "fn lc_projected(h:RtHit,pos:vec3f,sky:f32,reach:f32,prior:ptr<function,vec3f>)",
            )
            .replace(
                "fn lc_observe(i: u32) {",
                "fn lc_observe(i: u32) { if (i < 11u) {return;} if (i>=16u) { if (lc.settings.y != 0u) {atomicAdd(&lc.counts[i+8u],1u);} return;}",
            )
            .replace(
                "// lr:weighted",
                r#"
            let old = lc.indirect[(1u-lc.bank)*76800u + lc_texel(face,corner+delta)];
            *prior = *prior + weight*old.rgb;"#,
            )
            .replace("// lr:accepted", "*prior = *prior / sum.w;")
    } else {
        source.replace(
            "// lr:weighted",
            r#"
            let bounce = lc.indirect[lc.bank*76800u + lc_texel(face,corner+delta)];
            if (bounce.w <= 0.) {reason=23u; continue;}
            sum += vec4f(weight*bounce.xyz,0.);"#,
        )
    }
}

const TEXELS: u64 = super::MESHES as u64 * super::SIDES as u64 * 16 * 16;
const PROBES: u64 = TEXELS / 16;
pub(crate) const HISTORY_BYTES: u64 = PROBES * 48;
pub(crate) const CHANGE_BYTES: u64 = super::PAGES as u64 * 4;
pub(crate) const CHANGES_AT: u64 = 16 + TEXELS * 32 + PROBES * 48 + 2 * TEXELS * 16 + HISTORY_BYTES;
pub(super) const SAMPLE_AT: u64 = CHANGES_AT + CHANGE_BYTES;
pub(super) const SAMPLE_BYTES: u64 = super::PAGES as u64 * 5 * 16;
pub(super) fn sample_bytes() -> u64 {
    SAMPLE_BYTES + super::card_lamps::bytes()
}

pub(crate) fn extra_bytes() -> u64 {
    SAMPLE_AT + sample_bytes()
}
const _: () = assert!(TEXELS == 76_800 && super::RES == 16);

pub(crate) struct Pipelines {
    trace: wgpu::ComputePipeline,
    convert: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
}

pub(crate) fn source() -> String {
    crate::rt_scene::module_source(crate::wgsl!("radiosity.wgsl"))
}

impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device, layout: &wgpu::PipelineLayout) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Lumen card radiosity"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let build = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            trace: build("lr_trace"),
            convert: build("lr_convert"),
            integrate: build("lr_integrate"),
        }
    }

    pub(crate) fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        faces: u32,
        ts: crate::lighting::Ts<'_>,
    ) {
        for (entry, pipeline, groups, first, last) in [
            ("Lumen radiosity hardware rays", &self.trace, 2, true, false),
            ("Lumen radiosity SH", &self.convert, 1, false, false),
            (
                "Lumen radiosity integration",
                &self.integrate,
                2,
                false,
                true,
            ),
        ] {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: crate::lighting::compute_range_writes(
                    ts,
                    crate::lighting::Q_LUMEN_RADIOSITY,
                    first,
                    last,
                ),
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(groups, groups, faces);
        }
    }
}

#[test]
fn lumen_radiosity_filter_rejects_stale_light_and_motion_gpu() {
    use crate::look::{self, ShaderFeatures};
    use crate::rt_gi::lumen::speed::gpu::waves::read_buffer;
    use wgpu::BufferUsages as B;

    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let (d, q) = (&ctx.device, &ctx.queue);
    let shader = look::with_shader_features(
        ShaderFeatures {
            rt_gi: true,
            surface_lighting: true,
            ..ShaderFeatures::NONE
        },
        || super::with_lumen_surface_cache(true, || with_lumen_radiosity(true, source)),
    );

    // Inject a deterministic trace result into a single real card. The
    // neighboring samples alternate by +/-80% around a unit radiance.
    // Keep an intentionally bright prior even when the source turns off.
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("radiosity card filter"),
        source: wgpu::ShaderSource::Wgsl(
            (shader
                + r#"
@compute @workgroup_size(8,8)
fn lr_seed(@builtin(global_invocation_id) id:vec3u) {
    let mode = u32(look.key.x);
    let index = lc_texel(0u,id.xy);
    if (index == 0u) {
        lc.pages[0] = LcPage(vec3f(0.),5u << 16u,vec3f(1.),0u);
        lc.bank = 0u;
        lc.jitter = vec2u(0u,1u);
        atomicStore(&lc.changed,u32(look.key.y));
        atomicStore(&lc.page_changes[0],u32(look.key.y) & 6u);
        lc.settings.y = 1u;
        lc.settings.z = select(0u,2u,mode>=5u) | select(0u,0xffff0000u,mode==11u);
        lc.meshes[0].owner.z = u32(mode==7u);
    }
    let right = id.x >= 8u;
    var t: LcTexel;
    t.lit_depth.w = select(.5,-1.,(mode == 4u || mode == 8u) && !right);
    t.material = vec4u(pack2x16float(vec2f(1.)));
    t.face.x = lc_encode_normal(vec3f(0.,0.,1.));
    t.face.z = select(0u,1u,right && mode == 2u);
    lc.texels[index] = t;
    var energy = 1.;
    if (mode == 1u || mode==5u || mode==7u || mode==11u) { energy = select(.2,1.8,((id.x/4u + id.y/4u) & 1u) != 0u); }
    if (mode == 2u && right || mode == 3u || mode==6u) { energy = 0.; }
    let prior = select(0.,1.,mode == 3u || mode == 4u || mode == 10u);
    lc.rays[index] = LrRay(vec4f(vec3f(energy),1.),vec4f(vec3f(prior),1.));
}
"#)
            .into(),
        ),
    });
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                ..super::SurfaceCache::layout_entry()
            },
            // lr_position consults the same pose pool as capture and lookup.
            // No registered live body in this static filter fixture.
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                ..super::SurfaceCache::layout_entry()
            },
            super::SurfaceCache::layout_entry(),
        ],
    });
    let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let passes = ["lr_seed", "lr_convert", "lr_integrate"].map(|name| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(name),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let buffer = |size, usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            size,
            usage,
            label: None,
            mapped_at_creation: false,
        })
    };
    let look = buffer(look::LOOK_UNIFORM_BYTES as u64, B::UNIFORM | B::COPY_DST);
    let atlas = buffer(super::BYTES + extra_bytes(), B::STORAGE | B::COPY_SRC);
    let pose = buffer(16, B::STORAGE);
    let output = buffer(16 * 48 + 256 * 16 + 80, B::COPY_DST | B::COPY_SRC);
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: look.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: pose.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: super::BINDING,
                resource: atlas.as_entire_binding(),
            },
        ],
    });
    let solve = |mode: f32, invalidation: f32| {
        q.write_buffer(
            &look,
            16,
            bytemuck::cast_slice(&[mode, invalidation, 0., 1.]),
        );
        let mut enc = d.create_command_encoder(&Default::default());
        for (pipeline, groups) in passes.iter().zip([2, 1, 2]) {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups, groups, 1);
        }
        let sh = super::BYTES + 16 + TEXELS * 32;
        enc.copy_buffer_to_buffer(&atlas, sh, &output, 0, 16 * 48);
        enc.copy_buffer_to_buffer(&atlas, sh + PROBES * 48, &output, 16 * 48, 256 * 16);
        enc.copy_buffer_to_buffer(&atlas, super::BYTES + SAMPLE_AT, &output, 16 * 48 + 256 * 16, 80);
        q.submit([enc.finish()]);
        let values = bytemuck::pod_collect_to_vec::<u8, f32>(&read_buffer(&ctx, &output));
        let probes: Vec<_> = values[..16 * 12].chunks_exact(12).map(|t| t[0]).collect();
        let (colors, sample) = values[16 * 12..].split_at(256 * 4);
        let texels: Vec<_> = colors.chunks_exact(4).map(|t| t[0]).collect();
        // Fixed stratum at (9,10) belongs to probe (2,2). Compare with the
        // current outgoing bank including darkened and disoccluded frames.
        assert_eq!(&sample[16..], &colors[4 * 169..4 * 170]);
        (probes, texels)
    };
    let (steady, lit) = solve(0., 1.);
    assert!(steady[0] > 0. && lit.iter().all(|x| x.is_finite() && *x > 0.));
    assert_eq!(solve(0., 0.).1, lit);
    let (noisy, _) = solve(1., 0.);
    let mean = noisy.iter().sum::<f32>() / (16. * steady[0]);
    let mse = noisy
        .iter()
        .map(|x| (x / steady[0] - 1.).powi(2))
        .sum::<f32>()
        / 16.;
    eprintln!(
        "radiosity checker RMS 0.8 -> {:.4}, mean {:.4}",
        mse.sqrt(),
        mean
    );
    assert!((mean - 1.).abs() < 1e-4 && mse.sqrt() < 0.3);
    let (edge, _) = solve(2., 2.);
    assert!(
        edge.chunks_exact(4)
            .all(|row| row[..2].iter().all(|x| *x > 0.) && row[2..] == [0.; 2])
    );
    assert_eq!(
        solve(3., 0.).1,
        lit,
        "valid prior contributes the next bounce"
    );
    for invalidation in [1., 2., 4.] {
        assert!(
            solve(3., invalidation).1.iter().all(|x| *x == 0.),
            "stale light after change {invalidation}"
        );
    }
    let (_, moved) = solve(4., 1.);
    assert!(
        moved
            .chunks_exact(16)
            .all(|row| row[..8] == [0.; 8] && row[8..].iter().all(|x| *x > 0.))
    );

    // Same fixed strata in a persistent slot. Convergence can only come
    // from the original surface stencil operating on validated history.
    let rms =
        |p: &[f32]| (p.iter().map(|x| (x / steady[0] - 1.).powi(2)).sum::<f32>() / 16.).sqrt();
    let (raw, unfiltered) = solve(11., 0.);
    assert!((rms(&raw) - 0.8).abs() < 1e-4);
    assert!(unfiltered.iter().all(|v| *v > 0.));
    let cold = solve(5., 2.).0;
    let warm = solve(5., 0.).0;
    eprintln!(
        "radiosity stable RMS {:.5} -> {:.5}",
        rms(&cold),
        rms(&warm)
    );
    assert_eq!(cold, noisy);
    assert!(rms(&warm) < rms(&cold));
    assert!((warm.iter().sum::<f32>() / (16. * steady[0]) - 1.).abs() < 1e-4);
    // A moving owner may not reuse a spatially identical slot.
    assert_eq!(solve(7., 0.).0, cold);
    assert!(
        solve(6., 4.).1.iter().all(|x| *x == 0.),
        "one-frame stale source"
    );
    let _ = solve(5., 2.);
    assert_eq!(solve(8., 2.).1, moved, "first frame after a disocclusion");
    assert_eq!(solve(10., 2.).1, lit);
    assert!(solve(10., 0.).1.iter().zip(&lit).all(|(a, b)| a > b));
    // Another page changed, so our source is still eligible while the
    // whole-scene bounce is invalid. No previous bounce may be retained.
    assert_eq!(solve(10., 1.).1, lit);
}
