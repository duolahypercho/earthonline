//! Only an explicit scene-light + DevLogs + cluster-view proof asks for
//! this replay. It never feeds camera selection, material draws or residency.
use super::super::{Frame, material_source};
use super::{Raster, Shading};
use crate::cluster_draw::ClusterDraw;
use wgpu::{Buffer, BufferUsages as Usage, CommandEncoder, Device};

mod unculled;

// Original visibility bins, 16 material words per non-kit path, and
// the coverage partition, then 24 words for exact opaque bin attribution.
// Twelve model-factor words and the first invalid bin witness precede
// the optional unculled replay. All share the camera feedback submission.
// Keep all witness offsets. The final 12 words distinguish real UV0
// material returns from raw compute work and fragment fallback.
pub(in crate::cluster_draw) const ORIGINAL: usize = 140;
pub(in crate::cluster_draw) const WORDS: usize = ORIGINAL + unculled::WORDS;
const BYTES: u64 = (ORIGINAL * 4) as u64;

pub(super) struct Capture {
    pub(super) ready: bool,
    device: Device,
    reference: Frame,
    compare: [std::sync::OnceLock<wgpu::ComputePipeline>; 2],
    counts: Buffer,
    replay: Option<unculled::Replay>,
    replay_ready: bool,
}

fn source(draw_start: u64, binned: bool) -> String {
    let shader = crate::wgsl!("comparison.wgsl");
    let main = shader
        .split_once("// BEGIN CITY BINS")
        .expect("bin comparison")
        .0;
    format!(
        "const DRAW_START: u32 = {draw_start}u;\nconst UV_SUFFIX: u32 = {}u;\n{}\n{}\n{}",
        super::super::uv0::BYTES / 4,
        crate::wgsl!("../../../cluster_geometry/nanite_pages/visibility.wgsl"),
        material_source(),
        if binned { shader } else { main }
    )
}

fn pipeline(device: &Device, draw_start: u64, binned: bool) -> wgpu::ComputePipeline {
    let code = source(draw_start, binned);
    let label = Some("Nanite full hardware winner comparison");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label,
        layout: None,
        module: &module,
        entry_point: Some(if binned { "compare_bins" } else { "compare" }),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn compare(
    device: &Device,
    enc: &mut CommandEncoder,
    pipe: &wgpu::ComputePipeline,
    buffers: [&Buffer; 9],
    ids: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    size: (u32, u32),
    bins: Option<(&wgpu::TextureView, &Buffer)>,
) {
    let mut entries: Vec<_> = buffers
        .into_iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    for (binding, view) in [(9, ids), (10, depth)] {
        entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        });
    }
    if let Some((view, owners)) = bins {
        entries.push(wgpu::BindGroupEntry {
            binding: 11,
            resource: wgpu::BindingResource::TextureView(view),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 12,
            resource: owners.as_entire_binding(),
        });
    }
    let label = Some("Nanite measured visibility and camera depth");
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label,
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    });
    enc.clear_buffer(buffers[8], 0, None);
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label,
        timestamp_writes: crate::pass_stamps::stamp("Nanite measured visibility and camera depth").compute(),
    });
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
}

struct CameraProof<'a> {
    c: &'a ClusterDraw,
    r: &'a Raster,
    renderer: &'a crate::Renderer,
    live: &'a Frame,
    draw: &'a wgpu::BindGroup,
    depth: &'a wgpu::TextureView,
}

impl CameraProof<'_> {
    fn hardware(
        &self,
        enc: &mut CommandEncoder,
        full: &Frame,
        indices: &Buffer,
        commands: &Buffer,
    ) {
        let (renderer, r, live, draw) = (self.renderer, self.r, self.live, self.draw);
        let gpu = r.gpu.get().unwrap();
        enc.clear_buffer(&full.view.pixels, 0, None);
        // Same camera, projections, alpha rejection, depth tie reduction
        // and source buffers as the live draw. The caller selects the index stream and commands.
        for pipeline in &gpu.passes {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Nanite full hardware reference"),
                timestamp_writes: crate::pass_stamps::stamp("Nanite full hardware reference").render(),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &full.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, draw, &[]);
            renderer.look.bind_main(&mut pass);
            pass.set_bind_group(2, &full.raster, &[]);
            pass.set_vertex_buffer(0, renderer.vertex_buf.slice(..));
            pass.set_vertex_buffer(1, r.records.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.multi_draw_indexed_indirect(commands, r.first, live.view.slots.len() as u32);
        }
    }
}

impl Capture {
    fn new(device: &Device, reference: Frame) -> Self {
        Self {
            ready: false,
            replay: None,
            replay_ready: false,
            device: device.clone(),
            reference,
            compare: Default::default(),
            counts: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Nanite proof counters"),
                size: BYTES,
                usage: Usage::COPY_SRC | Usage::COPY_DST | Usage::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }
}

impl ClusterDraw {
    /// Run after both camera lists, before feedback is copied. The caller
    /// requires scene-light capture and DevLogs. Ordinary cluster views do
    /// not allocate a replay or issue an extra draw.
    pub(crate) fn audit_camera(
        &self,
        enc: &mut CommandEncoder,
        draw: &wgpu::BindGroup,
        renderer: &crate::Renderer,
        depth: &wgpu::TextureView,
        size: (u32, u32),
        opaque: Option<&wgpu::TextureView>,
    ) {
        let reference = self
            .reference_requested
            .swap(false, std::sync::atomic::Ordering::Relaxed);
        if !self.diagnostics.load(std::sync::atomic::Ordering::Relaxed)
            || !crate::scene_light::enabled()
            || !crate::devlog::enabled()
            || self.material_visibility_active() != Some(true)
            || depth.texture().sample_count() != 1
            || depth.texture().format() != crate::DEPTH_FORMAT
            || !depth
                .texture()
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
            || depth.texture().width() < size.0
            || depth.texture().height() < size.1
        {
            return;
        }
        let (Some(r), Some(s)) = (&self.raster, &self.shading) else {
            return;
        };
        let Some(gpu) = r.gpu.get() else { return };
        let Some(stamps) = s.audit.lock().unwrap().clone() else {
            return;
        };
        let current = r.frame.lock().unwrap();
        let Some(live) = current.as_ref() else { return };
        let Some(h) = live.hybrid.get().and_then(Option::as_ref) else {
            return;
        };
        let d = &renderer.look.device;
        if size != (live.view.width, live.view.height)
            || live.view.slots.is_empty()
            || stamps.size() < 4 * (16 + u64::from(size.0) * u64::from(size.1))
        {
            return;
        }
        if s.comparison.get().is_none() {
            let Some(frame) = r.create_frame(d, gpu, size.0, size.1) else {
                return;
            };
            let _ = s
                .comparison
                .set(std::sync::Mutex::new(Capture::new(d, frame)));
        }
        let mut state = s.comparison.get().unwrap().lock().unwrap();
        if (state.reference.view.width, state.reference.view.height) != size {
            let Some(frame) = r.create_frame(d, gpu, size.0, size.1) else {
                return;
            };
            state.reference = frame;
        }
        // The baseline shader remains available at nine storage bindings.
        // Never substitute a previous camera's bin texture or guess a tie.
        let bins = opaque
            .filter(|v| {
                let t = v.texture();
                (t.width(), t.height()) == size
                    && t.format() == crate::city_bins::IDS
                    && d.limits().max_storage_buffers_per_shader_stage >= 10
            })
            .map(|v| (v, &s.ownership.data));
        let pipe = state.compare[usize::from(bins.is_some())]
            .get_or_init(|| pipeline(d, r.first / 4, bins.is_some()));
        let full = &state.reference;
        let proof = CameraProof {
            c: self,
            r,
            renderer,
            live,
            draw,
            depth,
        };
        proof.hardware(enc, full, &renderer.index_buf, &r.commands);
        compare(
            d,
            enc,
            pipe,
            [
                &live.view.pixels,
                &full.view.pixels,
                &r.commands,
                &h.indirect,
                &r.records,
                &r.material_words,
                &stamps,
                &s.masks,
                &state.counts,
            ],
            &live.ids,
            depth,
            size,
            bins,
        );
        // The first comparison has consumed the hardware target. Its
        // counters remain independent when the scratch target is reused.
        state.replay_ready = false;
        if reference && depth.texture().width() == size.0 && depth.texture().height() == size.1 {
            if state.replay.is_none() {
                state.replay = unculled::Replay::new(self, renderer, r);
            }
            if let Some(replay) = &state.replay {
                replay.encode(enc, &proof, &state.reference);
                state.replay_ready = true;
            }
        }
        state.ready = true;
    }

    pub(in crate::cluster_draw) fn split_comparison<'a>(
        &self,
        words: &'a [u32],
    ) -> (&'a [u32], Option<[u32; WORDS]>) {
        let n = ((self.feedback.size() + self.camera_bytes()) / 4) as usize;
        if words.len() == n + ORIGINAL || words.len() == n + WORDS {
            let mut captured = [0; WORDS];
            captured[..words.len() - n].copy_from_slice(&words[n..]);
            return (&words[..n], Some(captured));
        }
        (words, None)
    }
}

impl Shading {
    /// Grow only the particular free proof slot. Keep its observation on
    /// the same serial and map, including recovery of a dropped still.
    pub(in crate::cluster_draw) fn append_comparison(
        &self,
        enc: &mut CommandEncoder,
        dst: &mut Buffer,
        offset: u64,
    ) -> u64 {
        let Some(state) = self.comparison.get() else {
            return 0;
        };
        let capture = state.lock().unwrap();
        if !capture.ready {
            return 0;
        }
        let bytes = BYTES
            + if capture.replay_ready {
                unculled::BYTES
            } else {
                0
            };
        if dst.size() < offset + bytes {
            *dst = capture.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Nanite proof readback"),
                size: offset + bytes,
                usage: Usage::COPY_DST | Usage::MAP_READ,
                mapped_at_creation: false,
            });
        }
        enc.copy_buffer_to_buffer(&capture.counts, 0, dst, offset, BYTES);
        if capture.replay_ready {
            let reference = capture.replay.as_ref().unwrap();
            enc.copy_buffer_to_buffer(&reference.result, 0, dst, offset + BYTES, unculled::BYTES);
        }
        bytes
    }
}

#[cfg(test)]
mod tests;
