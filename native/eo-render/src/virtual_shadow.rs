//! Directional virtual shadows inside the normal frame. The near cascade
//! still defines the conservative caster volume and the fallback. Screen
//! depth votes asynchronously; an old vote can waste work, never supply depth.
mod residency;

use crate::{Renderer, bounds, lighting, look};
use residency::{CELLS, Cache, Frame, SLOTS};
use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};

const REQUEST_BYTES: u64 = CELLS as u64 * 4;
pub(crate) const VIEW_COUNT: u64 = SLOTS as u64;
pub(crate) const TABLE_ROWS: usize = residency::ROWS;
const TABLE_OFFSET: u64 = (look::LOOK_LX_OFFSET + 16 * look::LX_VSM) as u64;

pub(crate) fn supported(options: &look::LookOptions) -> bool {
    options.virtual_shadow_maps && options.shadows && options.shadow_map >= 2048
}

fn source() -> String {
    let common = crate::wgsl!("look_common.wgsl");
    let (layout, _) = common.split_once("struct InteriorVolume").unwrap();
    format!("{layout}\n{}", crate::wgsl!("virtual_shadow.wgsl"))
}

#[derive(Clone, Copy)]
struct Ticket {
    frame: u64,
    origin: [[i32; 2]; 2],
    // Only a completed submission can confirm a cached depth write.
    written: [u64; SLOTS],
}

struct State {
    frame: u64,
    current: Option<Frame>,
    previous: Option<Frame>,
    cache: Cache,
    feedback: bounds::Feedback<Ticket>,
    last: Option<(Ticket, [u32; CELLS])>,
    cutoff: u64,
    generation: [u64; SLOTS],
    confirmed: [u64; SLOTS],
    pending: Option<Ticket>,
    stats: serde_json::Value,
}

impl State {
    fn invalidate(&mut self) {
        self.cutoff = self.frame;
        self.cache = Cache::default();
        self.last = None;
        self.pending = None;
        self.confirmed.fill(0);
    }
}

pub(crate) struct Maps {
    state: Mutex<State>,
    epoch: AtomicU64,
    tile: u32,
    clear: wgpu::RenderPipeline,
    gather: wgpu::ComputePipeline,
    counts: wgpu::Buffer,
}

impl Maps {
    pub fn new(d: &wgpu::Device, side: u32) -> Self {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("virtual_shadow.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let gather = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sun receiver requests"),
            layout: None,
            module: &module,
            entry_point: Some("request_pages"),
            compilation_options: Default::default(),
            cache: None,
        });
        let clear = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("clear sun page"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("clear_page"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: look::SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let counts = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun page votes"),
            size: REQUEST_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let state = State {
            frame: 0,
            current: None,
            previous: None,
            cache: Cache::default(),
            feedback: bounds::Feedback::new(d, REQUEST_BYTES),
            last: None,
            cutoff: 0,
            generation: [0; SLOTS],
            confirmed: [0; SLOTS],
            pending: None,
            stats: serde_json::Value::Null,
        };
        Self {
            state: Mutex::new(state),
            epoch: AtomicU64::new(0),
            tile: side / 4,
            clear,
            gather,
            counts,
        }
    }

    pub fn buffer_bytes(&self) -> u64 {
        REQUEST_BYTES + (REQUEST_BYTES + 16) * bounds::FEEDBACK_SLOTS as u64 + 16
    }

    pub fn source_changed(&self) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
    }

    pub fn cut(&self) {
        let mut state = self.state.lock().unwrap();
        state.invalidate();
        state.current = None;
    }

    pub fn update(
        &self,
        vp: [[f32; 4]; 4],
        sun: [f64; 3],
        eye: [f32; 3],
        forward: [f32; 3],
        copy_step: f32,
        sloped: bool,
    ) {
        let [x, y, _] = eo_look::shadow::light_basis(sun);
        self.state.lock().unwrap().current = Some(Frame {
            vp,
            axes: [x, y].map(|a| a.map(|v| v as f32)),
            eye,
            forward,
            copy_step,
            sloped,
        });
    }
}

impl Renderer {
    pub fn virtual_shadow_stats(&self) -> serde_json::Value {
        let Some(maps) = &self.look.virtual_maps else {
            return serde_json::json!({"allocated":false,"active":false});
        };
        let mut stats = maps.state.lock().unwrap().stats.clone();
        stats["allocated"] = true.into();
        stats["atlas_bytes"] = (2 * u64::from(self.look.options.shadow_map).pow(2)).into();
        stats["tile_px"] = maps.tile.into();
        stats["capacity"] = SLOTS.into();
        stats
    }

    pub(crate) fn invalidate_shadow_sources(&self) {
        if let Some(maps) = &self.look.virtual_maps {
            maps.source_changed();
        }
    }

    pub(crate) fn encode_virtual_depth(
        &self,
        enc: &mut wgpu::CommandEncoder,
        rest: u32,
        ts: lighting::Ts<'_>,
    ) {
        let idle = |enc: &mut wgpu::CommandEncoder| {
            lighting::empty_span(enc, ts, lighting::Q_VSM_DEPTH, "sun pages idle")
        };
        let Some(maps) = &self.look.virtual_maps else {
            return idle(enc);
        };
        let start = std::time::Instant::now();
        let mut st = maps.state.lock().unwrap();
        st.frame += 1;
        let serial = st.frame;
        let brick = self
            .props
            .get()
            .is_some_and(|p| p.projected_shadow_points());
        // Brick points are already rasterized in C0 coordinates. A cropped
        // matrix cannot transform them. Never replay their commands here.
        let Some(frame) = st.current.filter(|_| {
            self.look.encoded_shadow_mask() & 1 != 0
                && !brick
                && self.planet_scene().is_none()
                && rest & 7 == 0
        }) else {
            st.invalidate();
            st.stats = serde_json::json!({"active":false,"projected_points":brick});
            return idle(enc);
        };
        if st.previous.is_some_and(|last| frame.cut(last)) {
            st.invalidate();
        }
        st.previous = Some(frame);
        let State {
            feedback,
            last,
            confirmed,
            cutoff,
            ..
        } = &mut *st;
        feedback.collect(
            |t| t.frame,
            |t, words| {
                if t.frame <= *cutoff || last.as_ref().is_some_and(|(old, _)| t.frame <= old.frame)
                {
                    return;
                }
                for (dst, src) in confirmed.iter_mut().zip(t.written) {
                    *dst = (*dst).max(src);
                }
                *last = Some((t, words[..CELLS].try_into().unwrap()));
            },
        );
        // Votes are hints only. Stop requesting from a stalled readback.
        let hints = st
            .last
            .filter(|(t, _)| serial - t.frame <= bounds::FEEDBACK_SLOTS as u64);
        let (origin, counts) = hints
            .map(|(t, c)| (t.origin, c))
            .unwrap_or((frame.origin(), [0; CELLS]));
        let mut plan = st.cache.plan(
            frame,
            maps.epoch.load(Ordering::Relaxed),
            maps.tile,
            origin,
            &counts,
        );
        let mut ticket = Ticket {
            frame: serial,
            origin: frame.origin(),
            written: [0; SLOTS],
        };
        let mut views = [[0f32; 64]; SLOTS];
        for page in &mut plan.pages {
            let i = page.slot;
            if page.redraw {
                st.generation[i] = serial;
            }
            page.redraw = st.confirmed[i] != st.generation[i];
            if page.redraw {
                ticket.written[i] = st.generation[i];
            }
            views[i][..16].copy_from_slice(&page.view(&frame, maps.tile).as_flattened()[..]);
            views[i][16] = frame.copy_step;
        }
        st.pending = Some(ticket);
        self.queue.write_buffer(
            self.look.look_buffer(),
            TABLE_OFFSET,
            bytemuck::cast_slice(&plan.table),
        );
        let redraws = plan.pages.iter().filter(|p| p.redraw).count();
        st.stats = serde_json::json!({"active":!plan.pages.is_empty(),"requested":plan.requests,"mapped":plan.pages.len(),
            "static_redraws":redraws,"posed_redraws":plan.pages.len(),"evicted":plan.evictions,
            "receivers":plan.receivers,"covered":plan.covered,"feedback_age":hints.map(|(t,_)|serial-t.frame),
            "prepare_us":start.elapsed().as_micros() as u64});
        drop(st);
        if plan.pages.is_empty() {
            return idle(enc);
        }
        self.queue.write_buffer(
            self.look.shadow_view_buffer(),
            3 * 256,
            bytemuck::cast_slice(&views),
        );
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("virtual sun pages"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.look.shadow_layer_views()[3],
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: lighting::render_writes(ts, lighting::Q_VSM_DEPTH),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for posed in [false, true] {
            for page in plan.pages.iter().filter(|p| posed || p.redraw) {
                let view = 3 + page.slot;
                let (x, y) = page.rect(maps.tile, posed);
                pass.set_viewport(
                    x as f32,
                    y as f32,
                    maps.tile as f32,
                    maps.tile as f32,
                    0.,
                    1.,
                );
                pass.set_scissor_rect(x, y, maps.tile, maps.tile);
                pass.set_pipeline(&maps.clear);
                pass.draw(0..3, 0..1);
                if posed {
                    self.groundcover
                        .draw_shadow_view(&mut pass, 0, view, &self.look);
                    if let Some(a) = self.agents.get() {
                        a.draw_shadow_view(&mut pass, 0, view, &self.look);
                    }
                    if let Some(p) = self.props.get() {
                        p.draw_shadow_view(&mut pass, 0, view, &self.look);
                    }
                } else {
                    self.look
                        .draw_near_page(&mut pass, view, &self.vertex_buf, &self.index_buf);
                }
            }
        }
    }

    pub(crate) fn request_virtual_pages(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        size: (u32, u32),
        ts: lighting::Ts<'_>,
    ) {
        let idle = |enc: &mut wgpu::CommandEncoder| {
            lighting::empty_span(enc, ts, lighting::Q_VSM_REQUESTS, "sun votes idle")
        };
        let Some(maps) = &self.look.virtual_maps else {
            return idle(enc);
        };
        let mut st = maps.state.lock().unwrap();
        let Some(t) = st.pending.take() else {
            return idle(enc);
        };
        let tex = depth.texture();
        if tex.sample_count() != 1 || !tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) {
            st.invalidate();
            return idle(enc);
        }
        for (i, n) in [size.0, size.1].into_iter().enumerate() {
            self.queue.write_buffer(
                self.look.look_buffer(),
                TABLE_OFFSET + 28 + 16 * i as u64,
                bytemuck::bytes_of(&(n as f32)),
            );
        }
        let bg = self
            .gpu_device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sun feedback"),
                layout: &maps.gather.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.look.look_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: maps.counts.as_entire_binding(),
                    },
                ],
            });
        enc.clear_buffer(&maps.counts, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sun receiver requests"),
                timestamp_writes: lighting::compute_writes(ts, lighting::Q_VSM_REQUESTS),
            });
            pass.set_pipeline(&maps.gather);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(size.0.div_ceil(64), size.1.div_ceil(64), 1);
        }
        st.feedback.stamp(&self.queue, t.frame);
        st.feedback
            .record(enc, t.frame, &[(&maps.counts, REQUEST_BYTES, 0)], t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn receiver_depth_and_scissored_clear_validate() {
        let src = source();
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }

    #[test]
    fn unsupported_maps_and_disabled_shadows_do_not_allocate() {
        let mut options = look::LookOptions::default();
        assert!(!supported(&options));
        options.virtual_shadow_maps = true;
        assert!(supported(&options));
        options.shadows = false;
        assert!(!supported(&options));
        options.shadows = true;
        options.shadow_map = 1024;
        assert!(!supported(&options));
    }
}
