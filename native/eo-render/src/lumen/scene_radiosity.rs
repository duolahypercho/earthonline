//! Earth host bindings for the isolated hardware radiosity option. The
//! projection and lighting kernels share the surface cache allocation.
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

pub const LUMEN_RADIOSITY_SWITCHES: [&str; 2] = ["--lumen-radiosity", "--no-lumen-radiosity"];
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
    src.replace(
        "// lr:invalidate",
        r#"
    let previous = lc.texels[dst];
    if (any(previous.lit_depth != value.lit_depth) || any(previous.sky != value.sky)
        || previous.geometry != value.geometry || any(previous.material != value.material)
        || any(previous.face != value.face)) {
        atomicOr(&lc.changed,2u);
    }"#,
    )
}

pub(crate) fn layout(s: String, trace: bool) -> String {
    let source = s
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
    indirect: array<vec4f,153600>,"#,
        );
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
pub(crate) const EXTRA_BYTES: u64 = 16 + TEXELS * 32 + PROBES * 48 + 2 * TEXELS * 16;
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
