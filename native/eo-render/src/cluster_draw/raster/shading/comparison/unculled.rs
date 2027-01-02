//! A second use of the clip-only hardware target. The city cull's
//! registration rows, not its visible command list, define the roster.
use super::{Buffer, CameraProof, ClusterDraw, CommandEncoder, Device, Frame, Raster, Usage};
use wgpu::ComputePipeline;

pub(super) const WORDS: usize = 40;
pub(super) const BYTES: u64 = WORDS as u64 * 4;

fn sources(first: u64, output: u32, words: u32, packed: bool) -> [String; 3] {
    let code = crate::wgsl!("unculled.wgsl");
    let (owners, code) = code.split_once("// SELECT").unwrap();
    let (select, measure) = code.split_once("// MEASURE").unwrap();
    let city = crate::city_cull_source(true, true);
    // Preserve registered ranges, group ownership and model LOD. The
    // underground roof is spatial culling, even though it lives in lod_select.
    let roof = "if (params.guard.w != 0.0 && o.min.y > params.guard.w)";
    assert_eq!(city.matches(roof).count(), 1);
    let city = city.replace(roof, "if (false)");
    [
        format!(
            "{city}\nconst OUTPUT_BASE:u32={output}u; const OUTPUT_WORDS:u32={words}u;\n{owners}"
        ),
        crate::cluster_draw::selection_variant(true, packed, false, true, Some(select)),
        format!(
            "const DRAW_START:u32={}u;\n{}\n{measure}",
            first / 4,
            crate::wgsl!("../../../../cluster_geometry/nanite_pages/visibility.wgsl")
        ),
    ]
}

fn pipeline(d: &Device, module: &wgpu::ShaderModule, entry: &str) -> ComputePipeline {
    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn module(d: &Device, src: String) -> wgpu::ShaderModule {
    d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Nanite unculled clip reference"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    })
}

fn dispatch(
    d: &Device,
    enc: &mut CommandEncoder,
    pipe: &ComputePipeline,
    buffers: &[(u32, &Buffer)],
    depth: Option<&wgpu::TextureView>,
    slots: Option<(u32, usize)>,
    groups: [u32; 2],
) {
    let mut entries: Vec<_> = buffers
        .iter()
        .map(|&(binding, b)| wgpu::BindGroupEntry {
            binding,
            // A streamed bank can shrink. Capacity beyond this frame's
            // published prefix may still contain valid-looking old owners.
            resource: if let Some((_, len)) = slots.filter(|&(id, _)| id == binding) {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: b,
                    offset: 0,
                    size: wgpu::BufferSize::new(len as u64 * 16),
                })
            } else {
                b.as_entire_binding()
            },
        })
        .collect();
    if let Some(view) = depth {
        entries.push(wgpu::BindGroupEntry {
            binding: 7,
            resource: wgpu::BindingResource::TextureView(view),
        });
    }
    let label = Some("Nanite unculled clip reference");
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label,
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label,
        timestamp_writes: crate::pass_stamps::stamp("Nanite unculled clip reference").compute(),
    });
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(groups[0], groups[1], 1);
}

pub(super) struct Replay {
    choose: ComputePipeline,
    select: ComputePipeline,
    measure: ComputePipeline,
    reduce: ComputePipeline,
    routes: Buffer,
    commands: Buffer,
    counters: Buffer,
    checks: Buffer,
    feedback: Buffer,
    output: Buffer,
    draws: Buffer,
    flags: Buffer,
    pub(super) result: Buffer,
}

impl Replay {
    pub(super) fn new(c: &ClusterDraw, renderer: &crate::Renderer, r: &Raster) -> Option<Self> {
        let d = &renderer.look.device;
        let arena = c.arena.as_ref()?;
        let (_, words) = arena.shading()?;
        let n = c.object_count;
        if !arena.shared()
            || n != u64::from(renderer.object_count)
            || n == 0
            || words == 0
            || d.limits().max_storage_buffers_per_shader_stage < 12
            || n.div_ceil(64) > u64::from(d.limits().max_compute_workgroups_per_dimension)
            || crate::model_lods::on() != renderer.model_lods.is_some()
        {
            return None;
        }
        let [owners, select, measure] =
            sources(r.first, arena.output(), words, c.streaming.is_some());
        let measure = module(d, measure);
        let buffer = |size, extra| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Nanite private clip reference"),
                size,
                usage: Usage::COPY_DST | Usage::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            choose: pipeline(d, &module(d, owners), "reference_owners"),
            select: pipeline(d, &module(d, select), "assemble_shared"),
            measure: pipeline(d, &measure, "reference_pixels"),
            reduce: pipeline(d, &measure, "reference_sets"),
            routes: buffer(n * 8, Usage::empty()),
            commands: buffer(n * 20, Usage::empty()),
            counters: buffer(renderer.counter_buf.size(), Usage::empty()),
            checks: buffer(19 * 4, Usage::empty()),
            feedback: buffer(c.feedback.size(), Usage::empty()),
            output: buffer(u64::from(words) * 4, Usage::INDEX),
            draws: buffer(r.commands.size(), Usage::INDIRECT),
            flags: buffer(n * 4, Usage::empty()),
            result: buffer(BYTES, Usage::COPY_SRC),
        })
    }

    pub(super) fn encode(&self, enc: &mut CommandEncoder, p: &CameraProof<'_>, full: &Frame) {
        let renderer = p.renderer;
        let r = p.r;
        let c = p.c;
        let d = &renderer.look.device;
        let objects = [renderer.object_count.div_ceil(64), 1];
        // Only registration and first-slot mappings are copied. No commands,
        // feedback bitmap, demand, material stamps or indices come from a
        // visibility decision. Every scratch allocation has its own usage.
        enc.copy_buffer_to_buffer(&c.routes, 0, &self.routes, 0, self.routes.size());
        enc.copy_buffer_to_buffer(&r.commands, 0, &self.draws, 0, r.first);
        enc.clear_buffer(&self.draws, r.first, None);
        for buf in [
            &self.commands,
            &self.counters,
            &self.checks,
            &self.feedback,
            &self.flags,
            &self.result,
        ] {
            enc.clear_buffer(buf, 0, None);
        }
        let mut inputs = vec![
            (0, &renderer.cull_params_buf),
            (1, &renderer.object_buf),
            (2, &self.commands),
            (3, &self.counters),
            (4, &renderer.group_buf),
            (7, &renderer.hlod_state_buf),
            (12, &self.routes),
            (13, &self.result),
        ];
        if let Some(lods) = &renderer.model_lods {
            inputs.push((crate::model_lods::CULL_BINDING, &lods.buf));
        }
        dispatch(d, enc, &self.choose, &inputs, None, None, objects);
        dispatch(
            d,
            enc,
            &self.select,
            &[
                (0, &renderer.cull_params_buf),
                (1, &c.projection),
                (2, &c.metadata),
                (3, &renderer.object_buf),
                (4, &self.routes),
                (5, &c.slots),
                (6, &self.commands),
                (7, &self.feedback),
                (8, &self.checks),
                (9, &c.indices),
                (10, &self.output),
                (11, &renderer.index_buf),
                (12, &r.records),
                (17, &self.draws),
            ],
            None,
            Some((12, p.live.view.slots.len())),
            [c.cluster_count, 1],
        );
        p.hardware(enc, full, &self.output, &self.draws);
        dispatch(
            d,
            enc,
            &self.measure,
            &[
                (0, &p.live.view.pixels),
                (1, &full.view.pixels),
                (2, &r.records),
                (3, &r.commands),
                (4, &self.draws),
                (5, &self.flags),
                (6, &self.result),
                (8, &self.checks),
            ],
            Some(p.depth),
            Some((2, p.live.view.slots.len())),
            [
                p.live.view.width.div_ceil(8),
                p.live.view.height.div_ceil(8),
            ],
        );
        dispatch(
            d,
            enc,
            &self.reduce,
            &[(5, &self.flags), (6, &self.result)],
            None,
            None,
            objects,
        );
    }
}

#[cfg(test)]
mod tests;
