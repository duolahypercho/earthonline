// SPDX-License-Identifier: Apache-2.0
//! Capture-only replay against the completed camera depth. No transform,
//! animation, cull or renderer state is advanced for this receipt.
use super::AgentsGpu;
use crate::{GpuContext, Renderer, camera::Camera, look::LookGpu, people_hero::HeroCameraDrawCalls};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};

// The shipping opaque pipelines write depth with strict Greater. On a
// single-sample Depth32Float target, the preceding float converts that test
// into >= against the captured surface, without changing either pipeline.
const DEPTH_COPY: &str = r#"
@group(0) @binding(0) var source_depth: texture_depth_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
    let z = textureLoad(source_depth, vec2i(pos.xy), 0);
    return bitcast<f32>(max(bitcast<u32>(z), 1u) - 1u);
}
"#;

fn copy_depth(
    device: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    source: &wgpu::TextureView,
    scratch: &wgpu::TextureView,
    timer: crate::lighting::Ts<'_>,
) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("walker-depth-copy"),
        source: wgpu::ShaderSource::Wgsl(DEPTH_COPY.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("walker-depth-copy"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("walker-depth-copy"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(source),
        }],
    });
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("walker-depth-copy"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: scratch,
            stencil_ops: None,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Store,
            }),
        }),
        timestamp_writes: crate::lighting::render_writes(timer, 0),
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bg, &[]);
    pass.draw(0..3, 0..1);
}

struct Draw {
    key: u64,
    mesh: u32,
    indices: std::ops::Range<u32>,
    base_vertex: i32,
    instance: u32,
}

// The original command ranges were checked against the uploaded models by
// the caller. Preserve mesh order and the scatter index, not the agent ID.
fn ordinary_draws(walkers: &BTreeMap<usize, u64>, opaque: &[[u32; 5]], scatter: &[u32]) -> Result<Vec<Draw>> {
    let mut out = Vec::new();
    for (mesh, &[count, instances, first, base, offset]) in opaque.iter().enumerate() {
        if count == 0 || instances == 0 {
            continue;
        }
        let end = offset.checked_add(instances).context("walker camera range overflow")?;
        let entries = scatter
            .get(offset as usize..end as usize)
            .context("walker camera range out of bounds")?;
        let last = first.checked_add(count).context("walker index range overflow")?;
        for (i, entry) in entries.iter().enumerate() {
            if let Some(&key) = walkers.get(&((entry & 0x0fff_ffff) as usize)) {
                out.push(Draw {
                    key,
                    mesh: mesh as u32,
                    indices: first..last,
                    base_vertex: base as i32,
                    instance: offset + i as u32,
                });
            }
        }
    }
    Ok(out)
}

impl AgentsGpu {
    fn replay_ordinary_people(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        look: &LookGpu,
        draws: &[Draw],
        queried: &mut Vec<(u64, bool)>,
    ) -> Result<()> {
        if draws.is_empty() {
            return Ok(());
        }
        let (mixed, _, people) = self.draw_set();
        let pipe = if let Some((first, pipe, _)) = people {
            ensure!(
                draws.iter().all(|d| d.mesh >= *first),
                "walker mesh outside person range"
            );
            pipe
        } else {
            mixed
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
        look.bind_main_resolved(pass);
        let wear = self.wear.group(0);
        pass.set_bind_group(2, wear.as_ref().unwrap_or(&self.data_bg), &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        for draw in draws {
            pass.begin_occlusion_query(queried.len() as u32);
            pass.draw_indexed(draw.indices.clone(), draw.base_vertex, draw.instance..draw.instance + 1);
            pass.end_occlusion_query();
            queried.push((draw.key, false));
        }
        Ok(())
    }
}

fn summarize(queried: &[(u64, bool)], bytes: &[u8], size: (u32, u32)) -> Result<serde_json::Value> {
    ensure!(bytes.len() == queried.len() * 8, "incomplete walker queries");
    let mut tested = BTreeSet::new();
    let mut ordinary = BTreeSet::new();
    let mut hero = BTreeSet::new();
    for (&(key, live), value) in queried.iter().zip(bytes.chunks_exact(8)) {
        tested.insert(key);
        if u64::from_ne_bytes(value.try_into().unwrap()) != 0 {
            if live {
                hero.insert(key);
            } else {
                ordinary.insert(key);
            }
        }
    }
    let visible = ordinary.union(&hero).copied().collect::<Vec<_>>();
    Ok(serde_json::json!({
        "scope": "Opaque camera depth before post. Ordinary opaque meshes and hero skin, cloth, opaque eyes, cards and strand cores. Excludes translucent and post-only draws.",
        "method": "post-submit opaque replay against one-ULP-lowered final Depth32Float",
        "viewport": [size.0, size.1],
        "tested_walker_keys": tested,
        "tested_opaque_walkers": tested.len(),
        "ordinary_visible_keys": ordinary,
        "hero_visible_keys": hero,
        "visible_walker_keys": visible,
        "visible_opaque_walkers": visible.len(),
        "queries": queried.len(),
    }))
}

fn gpu_times(bytes: &[u8], period_ns: f32) -> Result<serde_json::Value> {
    ensure!(bytes.len() == 32, "incomplete walker GPU timestamps");
    let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(bytes);
    let ms = |i: usize| ticks[i + 1].checked_sub(ticks[i]).map(|dt| dt as f64 * f64::from(period_ns) / 1e6);
    Ok(serde_json::json!({"copy_depth": ms(0), "replay": ms(2)}))
}

impl Renderer {
    /// Called once after the final measured submit, before the next camera
    /// update. Unsupported attachment layouts have no visibility receipt.
    pub fn opaque_walker_coverage(
        &self,
        ctx: &GpuContext,
        camera: &Camera,
        depth: &wgpu::TextureView,
        walkers: &[(u64, usize)],
        opaque: &[[u32; 5]],
        scatter: &[u32],
        calls: HeroCameraDrawCalls,
    ) -> Result<serde_json::Value> {
        let origin = depth.texture();
        let size = (origin.width(), origin.height());
        if self.sample_count != 1
            || self.debug_ids
            || self.planet.is_some()
            || ctx.ray_query
            || !ctx.first_instance
            || self.look.drs_active()
            || self.look.scaled_depth_view().is_some()
            || self.look.render_size() != size
            || self.look.out_size() != size
            || origin.sample_count() != 1
            || origin.format() != crate::DEPTH_FORMAT
            || !origin.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return Ok(serde_json::Value::Null);
        }
        let (vp, eye, _, _) = self
            .look
            .current_camera()
            .context("missing camera for walker coverage")?;
        ensure!(
            vp == camera.view_proj() && eye == camera.eye,
            "camera changed before walker coverage"
        );
        let agents = self.agents.get().context("missing agents for walker coverage")?;
        ensure!(
            agents.enabled() && opaque.len() == agents.mesh_count as usize,
            "missing opaque agent commands"
        );
        let keys: BTreeMap<_, _> = walkers.iter().map(|&(key, slot)| (slot, key)).collect();
        ensure!(
            keys.values().collect::<BTreeSet<_>>().len() == walkers.len(),
            "duplicate walker coverage IDs"
        );
        ensure!(keys.len() == walkers.len(), "duplicate walker coverage slots");
        ensure!(
            keys.keys().all(|&slot| slot < agents.count() as usize),
            "walker outside camera upload"
        );
        let draws = ordinary_draws(&keys, opaque, scatter)?;
        let live = agents.hero().map_or(0, |h| h.active_count());
        let capacity = draws.len() as u32 + 3 * live + calls.strands.core;
        if capacity == 0 {
            return summarize(&[], &[], size);
        }
        let device = &ctx.device;
        let query = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("walker-opaque-coverage"),
            ty: wgpu::QueryType::Occlusion,
            count: capacity,
        });
        let target = |format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("walker-opaque-scratch"),
                    size: origin.size(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let scratch = target(crate::DEPTH_FORMAT);
        let hdr = target(crate::look::HDR_FORMAT);
        let mut enc = device.create_command_encoder(&Default::default());
        // Coverage runs after the camera frame. Give it a separate interval
        // so its two passes never affect the reported gameplay frame time.
        let clock = ctx.timestamps.then(|| device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("walker-coverage-times"), ty: wgpu::QueryType::Timestamp, count: 4,
        }));
        let timer = clock.as_ref().map(|q| (q, 0));
        copy_depth(device, &mut enc, depth, &scratch, timer);
        let mut queried = Vec::with_capacity(capacity as usize);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("walker-opaque-coverage"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &scratch,
                    stencil_ops: None,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                timestamp_writes: crate::lighting::render_writes(timer, 2),
                occlusion_query_set: Some(&query),
                multiview_mask: None,
            });
            agents.replay_ordinary_people(&mut pass, &self.look, &draws, &mut queried)?;
            if let Some(hero) = agents.hero() {
                hero.replay_opaque_people(&mut pass, &self.look, calls, &keys, &mut queried)?;
            }
        }
        if queried.is_empty() {
            return summarize(&[], &[], size);
        }
        let bytes = queried.len() as u64 * 8;
        let stamp_offset = bytes.next_multiple_of(wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT);
        let total = if clock.is_some() { stamp_offset + 32 } else { bytes };
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("walker-opaque-queries"),
                size: total,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolved = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let staging = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        ctx.queue.submit([enc.finish()]);
        // On Metal the counter samples become available in the next submit.
        let mut enc = device.create_command_encoder(&Default::default());
        enc.resolve_query_set(&query, 0..queried.len() as u32, &resolved, 0);
        if let Some(clock) = &clock {
            enc.resolve_query_set(clock, 0..4, &resolved, stamp_offset);
        }
        enc.copy_buffer_to_buffer(&resolved, 0, &staging, 0, total);
        ctx.queue.submit([enc.finish()]);
        let data = crate::read_mapped(ctx, &staging)?;
        let mut report = summarize(&queried, &data[..bytes as usize], size)?;
        if clock.is_some() {
            report["coverage_gpu_ms"] = gpu_times(&data[stamp_offset as usize..], ctx.queue.get_timestamp_period())?;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn depth_copy_wgsl_is_valid() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(DEPTH_COPY).unwrap();
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
        for z in [0.0f32, 0.0001, 0.5, 0.9999, 1.] {
            let next = f32::from_bits(z.to_bits().saturating_sub(1));
            if z == 0. {
                assert_eq!(next, 0.);
            } else {
                assert!(next < z);
                assert_eq!(next.to_bits() + 1, z.to_bits());
            }
        }
    }

    #[test]
    fn replay_preserves_first_instance_and_skips_nonwalkers() {
        let keys = BTreeMap::from([(12, 1_000_009), (0, 44)]);
        let opaque = [[0; 5], [111, 3, 82, (-3_i32) as u32, 2]];
        let draws = ordinary_draws(&keys, &opaque, &[12, 52, 0x2000_000c, 9, 0]).unwrap();
        assert_eq!(draws.len(), 2);
        let a = &draws[0];
        assert_eq!((a.key, a.instance, a.mesh, a.base_vertex), (1_000_009, 2, 1, -3));
        assert_eq!(a.indices, 82..193);
        assert_eq!((draws[1].key, draws[1].instance), (44, 4));
        assert!(ordinary_draws(&keys, &opaque, &[0; 4]).is_err());
        assert!(ordinary_draws(&keys, &[[1, 2, 4, 0, u32::MAX]], &[]).is_err());
        assert!(ordinary_draws(&keys, &[[2, 1, u32::MAX, 0, 0]], &[0]).is_err());
    }

    #[test]
    fn coverage_timing_keeps_both_intervals_separate_and_refuses_incomplete_data() {
        let ticks = [100_u64, 500_100, 800_000, 925_000].map(u64::to_ne_bytes).concat();
        let times = gpu_times(&ticks, 2.0).unwrap();
        assert_eq!(times, json!({"copy_depth": 1.0, "replay": 0.25}));
        assert!(gpu_times(&ticks[..24], 2.0).is_err());
    }

    #[test]
    fn a_passed_draw_is_evidence_once_even_across_paths() {
        let queried = [(202, true), (101, false), (303, false), (202, true), (202, false)];
        let bytes = [0u64, 0, 1, u64::MAX, 3].map(u64::to_ne_bytes).concat();
        let report = summarize(&queried, &bytes, (1920, 1080)).unwrap();
        assert_eq!(report["queries"], 5);
        assert_eq!(report["tested_walker_keys"], json!([101, 202, 303]));
        assert_eq!(report["ordinary_visible_keys"], json!([202, 303]));
        assert_eq!(report["hero_visible_keys"], json!([202]));
        assert_eq!(report["visible_walker_keys"], json!([202, 303]));
        assert_eq!(report["visible_opaque_walkers"], 2);
        assert!(summarize(&queried, &bytes[..32], (1920, 1080)).is_err());
    }
}
