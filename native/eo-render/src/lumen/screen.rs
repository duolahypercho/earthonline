//! Shared closest-depth hierarchy and validated screen hits for ray consumers.
//! The pre-cull pyramid uses farthest depth and predates late opaques. Gather
//! from the final single-sample opaque depth exactly once per producer frame.
use wgpu::{BindGroupEntry, BindGroupLayoutEntry, TextureView};

#[cfg(test)]
#[path = "screen_tests.rs"]
mod tests;

pub(crate) fn layout_entries(first: u32) -> [BindGroupLayoutEntry; 3] {
    std::array::from_fn(|i| BindGroupLayoutEntry {
        binding: first + i as u32,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    })
}

pub(crate) struct Frame([TextureView; 3], Option<TextureView>);

/// Both the fixed-direction probe atlas and receiver fallback test the
/// same production hierarchy. Keep atlas and receiver accounting disjoint.
pub(crate) fn inject_gi(pass: &mut String, guided: bool, receiver: bool, guarded: Option<bool>) {
    fn swap(source: &mut String, marker: &str, insert: &str) {
        assert_eq!(
            source.matches(marker).count(),
            1,
            "missing or ambiguous screen-trace boundary"
        );
        *source = source.replacen(marker, insert, 1);
    }
    let candidate = "
    if (need_hw) {
        let candidate = lumen_trace_screen(o - rt.cam.xyz, d, rt.fwd.w, __jitter__);
        // INSPECTOR_LUMEN_SCREEN if (candidate.reason != 1u) { inspection_route(select(__reasons__ + candidate.reason, __unavailable__, candidate.reason == 0u), gid.xy, 1u); }
        if (candidate.reason == 1u) {
            l = candidate.radiance;
            open = 0.;
            need_hw = false;
// sf:LIGHT_FIELD+
            lf_hit = true;
// sf:end
        }
    }";
    let rand = if receiver && guided {
        "u_aux.x"
    } else {
        "rt_rand2(gid.xy, u32(rt.cam.w), 1u).x"
    };
    let candidate = candidate
        .replace("__jitter__", rand)
        .replace("__reasons__", if receiver { "7u" } else { "25u" })
        .replace("__unavailable__", if receiver { "8u" } else { "26u" });
    if guided {
        // Retain the legacy importance distribution and downstream filter
        // permutation, replacing only their candidate intersection.
        let a = pass
            .find("// Lumen-style Screen-Trace-First:")
            .expect("Earth screen trace");
        let b = pass
            .find("// Importance-sampled hemisphere guidance")
            .expect("Earth guide");
        pass.replace_range(a..b, "");
    } else {
        pass.push_str("\n@group(1) @binding(4) var rt_prev_hdr: texture_2d<f32>;\n");
    }
    if receiver && guided {
        let a = pass
            .find("    if (need_hw) {\n        let st_hit = rt_screen_trace(")
            .expect("Earth candidate");
        let b = pass
            .find("    if (need_hw) {\n        let h = rt_hit(")
            .expect("Earth hardware fallback");
        pass.replace_range(a..b, &format!("{candidate}\n"));
    } else {
        swap(pass, "    let need_hw = true;", "    var need_hw = true;");
        // Probe directions precede the captured Earth origin. Insert
        // after both are known and before the original hardware query.
        let marker = "    if (need_hw) {\n        let h = rt_hit(";
        swap(pass, marker, &format!("{candidate}\n{marker}"));
    }
    pass.push_str(&shader(false));
    if let Some(observed) = guarded {
        assert_eq!(
            pass.matches("fn lp_origin(").count(),
            1,
            "guarded surface bias"
        );
        // Only the guarded probe and per-receiver fallback carry this
        // Earth-specific eligibility check. The literal UE pilot and
        // ordinary receiver-only screen trace have no extra queries.
        pass.push_str(crate::wgsl!("screen_visibility.wgsl"));
        assert_eq!(
            pass.contains("var<storage, read_write> lp_observed:"),
            observed
        );
        swap(
            pass,
            "return LumenScreenHit(max(incident,",
            "lp_address = LpScreenAddress(p, xy, previous_depth);
    return LumenScreenHit(max(incident,",
        );
        let check = if observed {
            let offset = if receiver { 37 } else { 41 };
            format!(
                "let queries_before = inspection_queries;
            let checked = lp_screen_visibility(o);
            inspection_route({offset}u, gid.xy, 1u);
            inspection_route({}u, gid.xy, inspection_queries - queries_before);
            if (checked.status != 1u) {{
                inspection_route(select({}u, {}u, checked.status == 2u), gid.xy, 1u);
            }}",
                offset + 1,
                offset + 2,
                offset + 3
            )
        } else {
            "let checked = lp_screen_visibility(o);".to_owned()
        };
        swap(
            pass,
            "if (candidate.reason == 1u) {",
            &format!(
                "var accepted = false;
        if (candidate.reason == 1u) {{
            {check}
            accepted = checked.status == 1u;
        }}
        if (accepted) {{"
            ),
        );
    }
}

impl Frame {
    pub(in crate::rt_gi) fn prior_opaque(&self) -> Option<TextureView> {
        self.1.clone()
    }

    pub(crate) fn unavailable(device: &wgpu::Device) -> Self {
        let empty = zero(device);
        Self([empty.clone(), empty.clone(), empty], None)
    }

    pub(crate) fn entries(&self, first: u32) -> [BindGroupEntry<'_>; 3] {
        std::array::from_fn(|i| BindGroupEntry {
            binding: first + i as u32,
            resource: wgpu::BindingResource::TextureView(&self.0[i]),
        })
    }

    pub(crate) fn key(&self) -> [TextureView; 3] {
        self.0.clone()
    }
}

fn zero(device: &wgpu::Device) -> TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("Lumen no depth history"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

use crate::lighting;

pub(crate) fn shader(reflection: bool) -> String {
    let first = if reflection { 12 } else { 5 };
    let names = ["ls_closest", "ls_history_z", "ls_motion"];
    let bindings = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            format!(
                "@group(1) @binding({}) var {name}: texture_2d<f32>;",
                first + i
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    crate::wgsl!("screen_trace.wgsl")
        .replace("// ls:bindings", &bindings)
        .replace("LS_REFLECTION", if reflection { "true" } else { "false" })
        .replace("LS", if reflection { "rr" } else { "rt" })
}

use std::sync::Mutex;
use wgpu::util::DeviceExt;

pub(crate) struct Depths {
    device: wgpu::Device,
    save: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    empty: TextureView,
    pub frames: std::sync::atomic::AtomicU64,
    state: Mutex<Option<Targets>>,
}

struct Targets {
    size: (u32, u32),
    active: (u32, u32),
    saved: [TextureView; 2],
    closest: TextureView,
    copies: [wgpu::BindGroup; 2],
    source: TextureView,
    closest_base: TextureView,
    rest: Vec<wgpu::BindGroup>,
    parity: usize,
    ready: bool,
    opaque: Option<(TextureView, bool)>,
    bytes: u64,
}

fn sized_texture(d: &wgpu::Device, size: (u32, u32), levels: u32, label: &str) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

// UE's closest HZB starts at half resolution. Round *up* before padding
// each axis. A narrow viewport may reach one texel earlier on one axis.
fn pyramid(size: (u32, u32)) -> ((u32, u32), u32) {
    let pad = |n: u32| n.div_ceil(2).next_power_of_two();
    let extent = (pad(size.0), pad(size.1));
    (extent, extent.0.max(extent.1).ilog2() + 1)
}

fn groups(size: (u32, u32)) -> (u32, u32) {
    (size.0.div_ceil(8), size.1.div_ceil(8))
}

fn mip(size: (u32, u32), i: u32) -> (u32, u32) {
    ((size.0 >> i).max(1), (size.1 >> i).max(1))
}

impl Depths {
    pub(crate) fn new(d: &wgpu::Device) -> Self {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Lumen closest depth"),
            source: wgpu::ShaderSource::Wgsl(crate::wgsl!("closest.wgsl").into()),
        });
        let pipeline = |entry: &str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            device: d.clone(),
            save: pipeline("save_depth"),
            reduce: pipeline("reduce_depth"),
            state: Mutex::new(None),
            empty: zero(d),
            frames: Default::default(),
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        4 + self.state.lock().unwrap().as_ref().map_or(0, |t| t.bytes)
    }

    pub(crate) fn opaque_state(&self) -> (u64, bool) {
        let state = self.state.lock().unwrap();
        let Some(t) = state.as_ref() else {
            return (0, false);
        };
        t.opaque.as_ref().map_or((0, false), |(view, ready)| {
            let pixels = u64::from(view.texture().width()) * u64::from(view.texture().height());
            (pixels * 8, t.ready && *ready)
        })
    }

    /// Save the color attachment with exactly the depth and jitter used by
    /// the GI pass. The previous frame's single snapshot has been consumed.
    pub(crate) fn capture_opaque(&self, enc: &mut wgpu::CommandEncoder, source: &TextureView) {
        let mut state = self.state.lock().unwrap();
        let Some(t) = state.as_mut() else { return };
        if let Some((_, ready)) = &mut t.opaque {
            *ready = false;
        }
        let src = source.texture();
        let (w, h) = t.active;
        if !t.ready
            || src.sample_count() != 1
            || src.format() != crate::look::HDR_FORMAT
            || !src.usage().contains(wgpu::TextureUsages::COPY_SRC)
            || w > src.width()
            || h > src.height()
        {
            return;
        }
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let bytes =
            |v: &TextureView| u64::from(v.texture().width()) * u64::from(v.texture().height()) * 8;
        if t.opaque
            .as_ref()
            .is_none_or(|(v, _)| v.texture().size() != extent)
        {
            if let Some((v, _)) = t.opaque.take() {
                t.bytes -= bytes(&v);
            }
            let image = self
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Lumen prior opaque scene"),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: crate::look::HDR_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            t.bytes += bytes(&image);
            t.opaque = Some((image, false));
        }
        let (v, ready) = t.opaque.as_mut().unwrap();
        enc.copy_texture_to_texture(src.as_image_copy(), v.texture().as_image_copy(), extent);
        *ready = true;
    }

    /// A gap breaks the pairing between depth, the previous camera and
    /// opaque color. The first returning reader must start without history.
    pub(crate) fn for_receivers(&self, gi: bool, reflections: bool) -> Option<&Self> {
        if gi || reflections {
            Some(self)
        } else {
            self.invalidate();
            None
        }
    }

    pub(crate) fn invalidate(&self) {
        if let Some(t) = self.state.lock().unwrap().as_mut() {
            t.ready = false;
            if let Some((_, ready)) = &mut t.opaque {
                *ready = false;
            }
        }
    }

    fn copies(
        &self,
        source: &TextureView,
        saved: &[TextureView; 2],
        closest_base: &TextureView,
        active: (u32, u32),
    ) -> [wgpu::BindGroup; 2] {
        let extent = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Lumen active viewport"),
                contents: bytemuck::cast_slice(&[active.0, active.1]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let layout = self.save.get_bind_group_layout(0);
        std::array::from_fn(|i| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lumen save and reduce depth"),
                layout: &layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(closest_base),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: extent.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&saved[i]),
                    },
                ],
            })
        })
    }

    fn allocate(&self, source: &TextureView, size: (u32, u32), active: (u32, u32)) -> Targets {
        let (half, levels) = pyramid(size);
        let d = &self.device;
        let saved = std::array::from_fn(|_| {
            sized_texture(d, size, 1, "Lumen depth history").create_view(&Default::default())
        });
        let tex = sized_texture(d, half, levels, "Lumen closest depth");
        let view = |level: u32| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let layout = self.reduce.get_bind_group_layout(0);
        let group = |src: &TextureView, dst: &TextureView| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lumen reduce depth"),
                layout: &layout,
                entries: &[
                    BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(dst),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                ],
            })
        };
        let closest_base = view(0);
        let rest = (1..levels).map(|i| group(&view(i - 1), &view(i))).collect();
        let copies = self.copies(source, &saved, &closest_base, active);
        let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
        let bytes =
            8 + 8 * pixels(size) + 4 * (0..levels).map(|i| pixels(mip(half, i))).sum::<u64>();
        Targets {
            size,
            active,
            saved,
            closest: tex.create_view(&Default::default()),
            copies,
            source: source.clone(),
            closest_base,
            rest,
            parity: 0,
            ready: false,
            opaque: None,
            bytes,
        }
    }

    pub(crate) fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        source: &TextureView,
        active: (u32, u32),
        motion: Option<&TextureView>,
        ts: lighting::Ts<'_>,
        samples: Option<&crate::light_samples::Samples>,
    ) -> Frame {
        let dt = source.texture();
        let size = (dt.width(), dt.height());
        if dt.sample_count() != 1
            || dt.format() != crate::DEPTH_FORMAT
            || !dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
            || active.0 == 0
            || active.1 == 0
            || active.0 > size.0
            || active.1 > size.1
        {
            self.invalidate();
            return Frame(
                [self.empty.clone(), self.empty.clone(), self.empty.clone()],
                None,
            );
        }
        let mut state = self.state.lock().unwrap();
        if state.as_ref().is_none_or(|t| t.size != size) {
            *state = Some(self.allocate(source, size, active));
        }
        let t = state.as_mut().unwrap();
        if t.active != active || t.source != *source {
            if t.active != active {
                t.ready = false;
            }
            t.copies = self.copies(source, &t.saved, &t.closest_base, active);
            t.source = source.clone();
            t.active = active;
        }
        let p = t.parity;
        {
            // Each dispatch has its own resource scope. Later levels read the
            // preceding mip, so the whole chain can share one timed pass.
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Lumen closest depth"),
                timestamp_writes: lighting::compute_writes(ts, lighting::Q_LUMEN_HZB),
            });
            let (half, _) = pyramid(size);
            let (gx, gy) = groups(half);
            pass.set_pipeline(&self.save);
            pass.set_bind_group(0, &t.copies[p], &[]);
            pass.dispatch_workgroups(gx, gy, 1);
            if !t.rest.is_empty() {
                pass.set_pipeline(&self.reduce);
                for (i, group) in t.rest.iter().enumerate() {
                    let (gx, gy) = groups(mip(half, i as u32 + 1));
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(gx, gy, 1);
                }
            }
        }
        // Copy the current full-rate opaque depth, before the forward pass.
        // The closest pyramid is a half-resolution reduction and the screen
        // history belongs to the previous camera.
        if active == size
            && let Some(m) = samples.filter(|m| m.moving_gold_diagnostics())
        {
            m.capture(enc, "receiver_depth", &t.saved[p]);
        }
        let history = if t.ready {
            &t.saved[1 - p]
        } else {
            &self.empty
        };
        let opaque = t.opaque.as_mut().and_then(|(image, ready)| {
            let valid = t.ready
                && *ready
                && (image.texture().width(), image.texture().height()) == t.active;
            *ready = false;
            valid.then(|| image.clone())
        });
        let frame = Frame(
            [
                t.closest.clone(),
                history.clone(),
                motion.unwrap_or(&self.empty).clone(),
            ],
            opaque,
        );
        self.frames
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        t.ready = true;
        t.parity = 1 - p;
        frame
    }
}
