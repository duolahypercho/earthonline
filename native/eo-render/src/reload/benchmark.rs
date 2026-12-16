//! Private, interleaved GPU trials. Each pair sees the same camera, light
//! buffers and draw lists. The game never waits for results on the CPU.
use super::*;
use std::sync::mpsc;

pub(super) type Resolve = Box<dyn FnOnce(&mut wgpu::CommandEncoder) + Send>;
type Replay<'a> = (
    &'a TextureView,
    &'a dyn Fn(
        &mut wgpu::CommandEncoder,
        &Targets,
        &Version,
        Option<(&wgpu::QuerySet, u32)>,
    ) -> bool,
);

impl Output {
    pub(crate) fn measure_models(&self, r: &Renderer, enc: &mut wgpu::CommandEncoder) {
        if let Some(m) = self.measurement.as_ref().filter(|m| !m.is_shader()) {
            let t = self.view.texture();
            m.encode(self, r, enc, (t.width(), t.height()), None);
        }
    }
}

#[derive(Clone)]
pub enum Work {
    Models {
        indices: Vec<usize>,
        baseline: Option<(Arc<Version>, usize)>,
        copies: u32,
    },
    Shader,
}

pub struct Sample {
    pub base_ms: f64,
    pub candidate_ms: f64,
    pub base_visible: Option<bool>,
    pub candidate_visible: Option<bool>,
}

pub struct Measurement {
    work: Work,
    reverse: bool,
    reply: mpsc::Sender<Result<Sample>>,
}

impl Work {
    pub fn validate(&self, v: &Version) -> Result<&'static str> {
        match self {
            Self::Models {
                indices,
                baseline,
                copies,
            } => {
                ensure!(
                    !indices.is_empty() && indices.len() <= 32,
                    "select 1 to 32 models"
                );
                ensure!((1..=1000).contains(copies), "use 1 to 1000 copies");
                let limits = |s: Inventory| -> Result<()> {
                    ensure!(
                        s.draws * u64::from(*copies) <= 4096
                            && s.triangles * u64::from(*copies) <= 8_000_000,
                        "reduce selection or copies (4096 draws and 8M triangles per side)"
                    );
                    Ok(())
                };
                limits(v.inventory(indices)?)?;
                if let Some((b, i)) = baseline {
                    limits(b.inventory(&[*i])?)?;
                }
                Ok("isolated_model_raster")
            }
            Self::Shader => {
                ensure!(
                    v.models.is_empty() && !v.programs.is_empty(),
                    "watch shaders alone for shader timing, or use asset timing for preview models"
                );
                Ok(if v.programs.iter().all(|p| p.post.is_some()) {
                    "post"
                } else if v.programs.iter().any(|p| p.post.is_some()) {
                    "raster_and_post"
                } else {
                    "raster"
                })
            }
        }
    }
}

fn writes(q: &wgpu::QuerySet, start: u32) -> wgpu::RenderPassTimestampWrites<'_> {
    wgpu::RenderPassTimestampWrites {
        query_set: q,
        beginning_of_pass_write_index: Some(start),
        end_of_pass_write_index: Some(start + 1),
    }
}

impl Measurement {
    pub(super) fn is_shader(&self) -> bool {
        matches!(self.work, Work::Shader)
    }
    pub fn new(work: Work, reverse: bool, reply: mpsc::Sender<Result<Sample>>) -> Self {
        Self {
            work,
            reverse,
            reply,
        }
    }

    pub(super) fn encode(
        &self,
        out: &Output,
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        replay: Option<Replay<'_>>,
    ) {
        let d = r.gpu_device();
        let v = &out.version;
        let scope = match self.work.validate(v) {
            Ok(s) if d.features().contains(wgpu::Features::TIMESTAMP_QUERY) => s,
            result => {
                let _ = self.reply.send(Err(result
                    .err()
                    .unwrap_or_else(|| anyhow::anyhow!("GPU timestamps unavailable"))));
                return;
            }
        };
        let queries = |ty, count| {
            d.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("preview A/B"),
                ty,
                count,
            })
        };
        // Up to two city passes and one post pass on each side.
        let times = queries(wgpu::QueryType::Timestamp, 12);
        let visibility = matches!(self.work, Work::Models { .. })
            .then(|| queries(wgpu::QueryType::Occlusion, 2));
        let stock = Version::default();
        let model_bg =
            (!self.is_shader()).then(|| r.draw_bg.lock().unwrap()[r.probe.front().0].clone());
        let mut ends = [0usize; 2];
        let mut count = 0;
        for (i, end) in ends.iter_mut().enumerate() {
            let candidate = (i == 1) != self.reverse;
            match &self.work {
                Work::Models {
                    indices,
                    baseline,
                    copies,
                } => {
                    let cache = out.scratch.target(r, size);
                    let t = cache.as_ref().unwrap();
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("isolated model trial"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &t.color,
                            depth_slice: None,
                            resolve_target: t.resolve.as_ref(),
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &t.depth,
                            stencil_ops: None,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0.),
                                store: wgpu::StoreOp::Discard,
                            }),
                        }),
                        timestamp_writes: Some(writes(&times, count)),
                        occlusion_query_set: visibility.as_ref(),
                        ..Default::default()
                    });
                    let (version, selected) = if candidate {
                        (v, indices.as_slice())
                    } else if let Some((base, index)) = baseline {
                        (base, std::slice::from_ref(index))
                    } else {
                        (v, &[][..])
                    };
                    let pipes = version
                        .programs
                        .iter()
                        .find_map(|p| p.model.as_ref())
                        .unwrap();
                    // Metal timestamps are taken at vertex start and fragment end.
                    // A clear-only pass can omit those stages. Draw the same
                    // one-pixel marker outside both visibility queries, including
                    // for a completely clipped model.
                    pass.set_scissor_rect(0, 0, 1, 1);
                    r.look.draw_sky(&mut pass);
                    pass.set_scissor_rect(0, 0, size.0, size.1);
                    pass.set_bind_group(0, model_bg.as_ref().unwrap(), &[]);
                    r.look.bind_main(&mut pass);
                    pass.begin_occlusion_query(i as u32);
                    // A tiled stress test keeps instances from depth-rejecting
                    // identical copies while preserving the actual shader.
                    let side = (*copies as f32).sqrt().ceil() as u32;
                    for (blend, pipe) in pipes.iter().enumerate() {
                        pass.set_pipeline(pipe);
                        for n in 0..*copies {
                            if side > 1 {
                                let cell = |k: u32, dim: u32| {
                                    let first = k * dim / side;
                                    (first as f32, (((k + 1) * dim / side) - first) as f32)
                                };
                                let (x, w) = cell(n % side, size.0);
                                let (y, h) = cell(n / side, size.1);
                                pass.set_viewport(x, y, w, h, 0., 1.);
                            }
                            for &j in selected {
                                version.models[j].draw(&mut pass, blend == 1);
                            }
                        }
                    }
                    pass.end_occlusion_query();
                    count += 2;
                }
                Work::Shader => {
                    let (source, draw) = replay.expect("shader trials follow the city pass");
                    let version = if candidate { v.as_ref() } else { &stock };
                    let post = version
                        .programs
                        .iter()
                        .find_map(|p| p.post.as_ref())
                        .unwrap_or(&r.look.post_pipeline);
                    if scope == "post" {
                        r.look.preview_post(
                            enc,
                            source,
                            &out.view,
                            post,
                            Some(writes(&times, count)),
                        );
                        count += 2;
                    } else {
                        let cache = out.scratch.target(r, size);
                        let t = cache.as_ref().unwrap();
                        let late = draw(enc, t, version, Some((&times, count)));
                        count += if late { 4 } else { 2 };
                        if scope == "raster_and_post" {
                            r.look.preview_post(
                                enc,
                                t.resolve.as_ref().unwrap_or(&t.color),
                                &out.view,
                                post,
                                Some(writes(&times, count)),
                            );
                            count += 2;
                        }
                    }
                }
            }
            *end = count as usize;
        }
        let buffer = |usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("preview timing readback"),
                size: 272,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as Usage;
        let resolve = buffer(Usage::QUERY_RESOLVE | Usage::COPY_SRC);
        let read = buffer(Usage::MAP_READ | Usage::COPY_DST);
        let period = r.queue.get_timestamp_period() as f64 / 1_000_000.;
        let reply = self.reply.clone();
        let reverse = self.reverse;
        let scratch = Arc::downgrade(&out.scratch);
        enc.on_submitted_work_done(move || {
            let Some(scratch) = scratch.upgrade() else {
                return;
            };
            scratch.completed.lock().unwrap().push(Box::new(move |enc| {
                enc.resolve_query_set(&times, 0..count, &resolve, 0);
                let length = if let Some(q) = &visibility {
                    enc.resolve_query_set(q, 0..2, &resolve, 256);
                    272
                } else {
                    u64::from(count) * 8
                };
                enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, length);
                let mapped = read.clone();
                enc.map_buffer_on_submit(&read, wgpu::MapMode::Read, 0..length, move |result| {
                    let sample = (|| -> Result<Sample> {
                        result?;
                        let bytes = mapped.slice(0..length).get_mapped_range()?;
                        let word = |i: usize| {
                            u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap())
                        };
                        let elapsed = |i: usize| -> Result<f64> {
                            let start = if i == 0 { 0 } else { ends[0] };
                            let begin = word(start);
                            let end = word(ends[i] - 1);
                            let ticks = end.wrapping_sub(begin) as i64;
                            let ms = ticks as f64 * period;
                            ensure!(
                                begin != 0 && end != 0 && ms > 0. && ms <= 10_000.,
                                "unresolved {scope} GPU timestamps on side {i} ({begin}..{end})"
                            );
                            Ok(ms)
                        };
                        let a = usize::from(reverse);
                        let b = 1 - a;
                        Ok(Sample {
                            base_ms: elapsed(a)?,
                            candidate_ms: elapsed(b)?,
                            base_visible: (length == 272).then(|| word(32 + a) != 0),
                            candidate_visible: (length == 272).then(|| word(32 + b) != 0),
                        })
                    })();
                    mapped.unmap();
                    let _ = reply.send(sample);
                });
            }));
        });
    }
}
