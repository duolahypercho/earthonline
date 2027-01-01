//! Batch cold projections of exact Nanite source ranges. The compact
//! directory supplies physical page addresses. Keep all shading in the
//! ordinary card pass, including its current lighting and radiosity.
use super::{Instance, MESHES, Owner, PAGES, RES, SLOTS};
use crate::rt_scene::RtKey;
use glam::Vec3;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::ops::Range;
use wgpu::TextureFormat as F;

const COLS: u32 = 20;
const ROWS: u32 = PAGES.div_ceil(COLS);
const _: () = assert!(PAGES <= 512 && crate::rt_scene::TABLE_ENTRIES <= 1 << 23);
type View = [u32; 12];
pub(crate) const BYTES: u64 = (COLS * ROWS * RES * RES * 20 + PAGES * 48) as u64;

pub(crate) struct Source {
    pub(crate) complete: bool,
    pub(crate) ranges: Vec<(u32, u32)>,
    // A camera parent is an offered page source, not proof of a resident
    // page. Geometry missing from the export must still occlude the raster.
    parts: Vec<Option<(u32, bool)>>,
    publication: u64,
}

impl Source {
    pub(crate) fn initial(count: usize, ranges: Vec<(u32, u32)>) -> Self {
        Self { complete: ranges.len() == count, ranges, parts: Vec::new(), publication: 0 }
    }

    pub(crate) fn streamed(
        geoms: &[crate::rt_scene::RtGeom],
        parts: Vec<Option<(u32, bool)>>,
    ) -> Option<Self> {
        if geoms.len() != parts.len() || parts.iter().all(Option::is_none) {
            return None;
        }
        let ranges = geoms.iter().zip(&parts).enumerate()
            .filter_map(|(i, (geom, part))| part.map(|_| (i as u32, geom.index_count))).collect();
        let mut source = Self::initial(geoms.len(), ranges);
        source.parts = parts;
        Some(source)
    }
}

// Tag the TLAS directory in observed pipelines only. Preserve zero for
// uncached slots and the existing one-based addressing for every lookup.
pub(super) fn instrument(cards: &mut String) {
    *cards = cards.replace("lc.mesh_for_instance[hit.card.x - 1u]", "(lc.mesh_for_instance[hit.card.x - 1u] & 0x7fffffffu)")
        .replace("lc.mesh_for_instance[h.card.x - 1u]", "(lc.mesh_for_instance[h.card.x - 1u] & 0x7fffffffu)");
    crate::rt_waves::swap(cards, "// lc:model-proof", r#"
        if (column == 1u && h.hit && h.card.x > 0u && h.card.x <= 8192u &&
            (h.card.y & RT_DYN_BIT) == 0u && h.card.z < 256u &&
            (lc.mesh_for_instance[h.card.x - 1u] & 0x80000000u) != 0u) {
            atomicAdd(&lc.counts[156u], 1u);
            atomicMax(&lc.counts[157u], (h.card.x << 8u) | h.card.z);
        }"#);
}

pub(super) struct Pass {
    sources: BTreeMap<RtKey, Source>,
    publications: u64,
    render: wgpu::RenderPipeline,
    input: wgpu::BindGroup,
    ids: wgpu::TextureView,
    depth: wgpu::TextureView,
    rows: wgpu::Buffer,
    pub(super) capture: wgpu::ComputePipeline,
    pub(super) output: wgpu::BindGroup,
    views: Vec<View>,
    draws: Vec<(u32, Range<u32>)>,
    submitted: u32,
    pages: u32,
    total_pages: u64,
    total_draws: u64,
}

impl Pass {
    pub(super) fn new(
        d: &wgpu::Device,
        scene: &wgpu::BindGroupLayout,
        buffers: [&wgpu::Buffer; 3],
        sources: BTreeMap<RtKey, Source>,
    ) -> Self {
        let rows = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite card views"),
            size: PAGES as u64 * std::mem::size_of::<View>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let attachment = |format| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("Nanite card visibility"),
                size: wgpu::Extent3d {
                    width: COLS * RES,
                    height: ROWS * RES,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let ids = attachment(F::Rgba32Uint);
        let depth = attachment(F::Depth32Float);
        let constants =
            format!("const LC_COLS = {COLS}u; const LC_ROWS = {ROWS}u; const LC_RES = {RES}u;\n");
        let (raster, resolve) = crate::wgsl!("scene_multiview.wgsl")
            .split_once("// lc:resolve")
            .unwrap();
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Nanite card raster"),
            source: wgpu::ShaderSource::Wgsl((constants.clone() + raster).into()),
        });
        let render = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Nanite card raster"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("project"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("identify"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: F::Rgba32Uint,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: F::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let input = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &render.get_bind_group_layout(0),
            entries: &[&rows, buffers[0], buffers[1], buffers[2]]
                .into_iter()
                .enumerate()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let visibility = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::TextureSampleType::Uint,
                wgpu::TextureSampleType::Depth,
            ]
            .into_iter()
            .enumerate()
            .map(|(binding, sample_type)| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            })
            .collect::<Vec<_>>(),
        });
        let output = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &visibility,
            entries: &[&ids, &depth]
                .into_iter()
                .enumerate()
                .map(|(binding, t)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: wgpu::BindingResource::TextureView(t),
                })
                .collect::<Vec<_>>(),
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(scene), Some(&visibility)],
            immediate_size: 0,
        });
        let mut shader = super::capture_source();
        crate::rt_waves::swap(
            &mut shader,
            "hit = rt_hit_trace(o, d, 0., limit); // lc:primary",
            "hit = lc_multiview(id, m, o, d, limit);",
        );
        crate::rt_waves::swap(&mut shader, "lc_observe(73u); // lc:primary", "");
        let mut resolve = resolve.to_owned();
        if crate::rt_scene::lumen_evidence::enabled() {
            // RtHitRecord uses bits 0..16. Keep the first-hit provenance with
            // the physical page even if its cold draw wasn't itself sampled.
            shader.push_str("\nvar<private> lc_raster_origin: u32;\n");
            crate::rt_waves::swap(&mut resolve, "lc_observe(77u);", "lc_observe(77u); lc_raster_origin = 1u;");
            crate::rt_waves::swap(&mut resolve, "lc_observe(78u);", "lc_observe(78u); lc_raster_origin = 2u;");
            crate::rt_waves::swap(&mut shader, "lc.intersections[dst] = rt_hit_store(hit);",
                "lc.intersections[dst] = rt_hit_store(hit); lc.intersections[dst].hit.x |= lc_raster_origin << 17u;");
        }
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Nanite card resolve"),
            source: wgpu::ShaderSource::Wgsl((shader + &constants + &resolve).into()),
        });
        let capture = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Nanite card resolve"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("lc_capture"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            sources,
            publications: 0,
            render,
            input,
            ids,
            depth,
            rows,
            capture,
            output,
            views: Vec::new(),
            draws: Vec::new(),
            submitted: 0,
            pages: 0,
            total_pages: 0,
            total_draws: 0,
        }
    }

    pub(super) fn publish(&mut self, key: RtKey, mut source: Source) {
        if !matches!(key, RtKey::Model(_)) || source.parts.is_empty() { return; }
        self.publications += 1;
        source.publication = self.publications;
        self.sources.insert(key, source);
    }

    pub(super) fn tag_models(&self, candidates: &[Instance], words: &mut [u32]) {
        for item in candidates {
            if let Owner::Static(key @ RtKey::Model(_)) = item.owner {
                if self.sources.get(&key).is_some_and(|s| s.publication != 0) {
                    words[4 + item.slot as usize] |= 1 << 31;
                }
            }
        }
    }

    pub(super) fn witness(&self, candidates: &[Instance], packed: u32) -> Option<Value> {
        let item = candidates.iter().find(|i| i.slot + 1 == packed >> 8)?;
        let Owner::Static(key @ RtKey::Model(base)) = item.owner else { return None; };
        let source = self.sources.get(&key)?;
        let geometry = (packed & 255) as usize;
        let part = *source.parts.get(geometry)?;
        Some(json!({
            "base":base, "publication":source.publication, "custom":item.custom,
            "object":part.map(|p| p.0), "camera_parent_offered":part.is_some_and(|p| p.1),
            "geometry":geometry, "tlas_slot":item.slot
        }))
    }

    pub(super) fn retire(&mut self, key: RtKey) {
        self.sources.remove(&key);
    }

    pub(super) fn reset(&mut self) {
        self.views.clear();
        self.draws.clear();
        self.pages = 0;
        self.submitted = 0;
    }

    pub(super) fn prepare(
        &mut self,
        candidates: &[Instance],
        selected: u32,
        pages: u32,
        words: &[u32],
    ) {
        self.reset();
        let first = (4 + SLOTS + MESHES * 12 + PAGES) as usize;
        for (slot, mesh) in candidates[..selected as usize].iter().enumerate() {
            let Owner::Static(key) = mesh.owner else {
                continue;
            };
            let Some(source) = self.sources.get(&key) else {
                continue;
            };
            // Limit instanced draws to the same bounded queue as the pages.
            // A partial source never acquires uncontested depth.
            let count = source.ranges.len().min(PAGES as usize - self.draws.len());
            if count == 0 {
                break;
            }
            let start = self.views.len() as u32;
            for (page, record) in words[first..first + 8 * pages as usize]
                .chunks_exact(8)
                .enumerate()
            {
                // Never replace a masked visibility test with raster depth.
                // A remote mask affecting only secondary rays is harmless here.
                if !super::residency::raster_eligible(record[3], slot as u32) {
                    continue;
                }
                let xyz = |i: usize| {
                    Vec3::from_array(std::array::from_fn(|j| f32::from_bits(record[i + j])))
                };
                let center = xyz(0);
                let extent = xyz(4) + Vec3::splat(0.01);
                let isolated = source.complete
                    && count == source.ranges.len()
                    && !candidates.iter().any(|other| {
                        matches!(other.owner, Owner::Static(_))
                            && other.slot != mesh.slot
                            && other.min.cmple(center + extent).all()
                            && other.max.cmpge(center - extent).all()
                    });
                self.views.push([
                    record[0],
                    record[1],
                    record[2],
                    page as u32,
                    record[4],
                    record[5],
                    record[6],
                    record[3] >> 16,
                    mesh.custom,
                    u32::from(isolated) << 31,
                    0,
                    0,
                ]);
            }
            let end = self.views.len() as u32;
            if start == end {
                continue;
            }
            for &(geometry, indices) in &source.ranges[..count] {
                let base = geometry << 9;
                self.draws.push((indices, (base + start)..(base + end)));
            }
        }
    }

    pub(super) fn render(&mut self, enc: &mut wgpu::CommandEncoder, q: &wgpu::Queue) -> bool {
        self.pages = self.views.len() as u32;
        self.submitted = self.draws.len() as u32;
        if self.draws.is_empty() {
            return false;
        }
        q.write_buffer(&self.rows, 0, bytemuck::cast_slice(&self.views));
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Nanite multiview card visibility"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.ids,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.render);
            pass.set_bind_group(0, &self.input, &[]);
            for (n, instances) in self.draws.drain(..) {
                pass.draw(0..n, instances);
            }
        }
        self.views.clear();
        self.total_draws += u64::from(self.submitted);
        self.total_pages += u64::from(self.pages);
        true
    }

    pub(super) fn stats(&self) -> Value {
        let streamed = self.sources.values().filter(|s| s.publication != 0);
        let paged = streamed.clone().flat_map(|s| s.parts.iter().flatten()).filter(|p| p.1).count();
        json!({"active":self.pages != 0, "registered_sources":self.sources.len(),
            "streamed_models":streamed.count(), "streamed_camera_parents":paged,
            "model_publications":self.publications,
            "pages":self.pages, "draws":self.submitted, "total_pages":self.total_pages, "total_draws":self.total_draws,
            "bytes":BYTES,"fallback":(self.pages==0).then_some("no cold eligible Nanite pages")})
    }
}
