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

const COMMANDS: u32 = 512;
const BIN_BYTES: u64 = 48;
// Receiver histogram indexed by fine, coarse, static depth, posed depth,
// and overflow bits. The same 8x8 sample can qualify at both levels.
const SAMPLE_BINS: usize = 32;
const REQUEST_WORDS: usize = CELLS + SAMPLE_BINS;
const REQUEST_BYTES: u64 = REQUEST_WORDS as u64 * 4;
pub(crate) const VIEW_COUNT: u64 = SLOTS as u64;
pub(crate) const TABLE_ROWS: usize = residency::ROWS;
const TABLE_OFFSET: u64 = (look::LOOK_LX_OFFSET + 16 * look::LX_VSM) as u64;

pub(crate) fn supported(options: &look::LookOptions) -> bool {
    options.virtual_shadow_maps && options.shadows && options.shadow_map >= 2048
}

fn cull_source() -> String {
    format!(
        "{}\n{}",
        crate::wgsl!("look_shadow_draw.wgsl"),
        crate::wgsl!("virtual_shadow_cull.wgsl")
    )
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

#[derive(Clone, Copy)]
struct Receipt {
    ticket: Ticket,
    votes: [u32; CELLS],
    samples: [u32; SAMPLE_BINS],
}

impl Receipt {
    fn depth_samples(&self) -> serde_json::Value {
        let count = |mask: usize| -> u32 {
            self.samples
                .iter()
                .enumerate()
                .filter(|(i, _)| i & mask != 0)
                .map(|(_, n)| *n)
                .sum()
        };
        serde_json::json!({
            "frame": self.ticket.frame,
            "stride": 8,
            "candidates": self.samples.iter().sum::<u32>(),
            "mapped": count(3),
            "fine": count(1),
            "coarse": count(2),
            "static_depth": count(4),
            "posed_depth": count(8),
            "overflow": count(16),
        })
    }
}

#[derive(Default)]
struct State {
    frame: u64,
    current: Option<Frame>,
    previous: Option<Frame>,
    cache: Cache,
    last: Option<Receipt>,
    cutoff: u64,
    generation: [u64; SLOTS],
    confirmed: [u64; SLOTS],
    overflow: u32,
    pending: Option<Ticket>,
    stats: serde_json::Value,
}

impl State {
    fn invalidate(&mut self) {
        self.cutoff = self.frame;
        self.cache = Cache::default();
        self.previous = None;
        self.last = None;
        self.stats = serde_json::json!({"active":false});
        self.pending = None;
        self.generation.fill(0);
        self.confirmed.fill(0);
        self.overflow = 0;
    }

    fn begin_frame(&mut self, current: Option<Frame>) -> u64 {
        if let Some(frame) = current {
            if self.previous.is_some_and(|last| frame.cut(last)) {
                self.invalidate();
            }
            self.previous = Some(frame);
        }
        self.frame += 1;
        if current.is_none() {
            self.invalidate();
        }
        self.frame
    }

    fn receive(&mut self, ticket: Ticket, words: &[u32]) {
        if ticket.frame <= self.cutoff
            || self.last.as_ref().is_some_and(|old| ticket.frame <= old.ticket.frame)
        {
            return;
        }
        self.overflow = words[REQUEST_WORDS + SLOTS] & 0xff;
        for (slot, (dst, src)) in self.confirmed.iter_mut().zip(ticket.written).enumerate() {
            if self.overflow & (1 << slot) == 0 {
                *dst = (*dst).max(src);
            }
        }
        self.last = Some(Receipt {
            ticket,
            votes: words[..CELLS].try_into().unwrap(),
            samples: words[CELLS..REQUEST_WORDS].try_into().unwrap(),
        });
    }

    fn hints(&self) -> Option<Receipt> {
        self.last
            .filter(|r| self.frame - r.ticket.frame <= bounds::FEEDBACK_SLOTS as u64)
    }
}

struct MapsState {
    pages: State,
    feedback: bounds::Feedback<Ticket>,
}

pub(crate) struct Maps {
    state: Mutex<MapsState>,
    epoch: AtomicU64,
    tile: u32,
    clear: wgpu::RenderPipeline,
    gather: wgpu::ComputePipeline,
    counts: wgpu::Buffer,
    cull: wgpu::ComputePipeline,
    bins: wgpu::Buffer,
    draws: wgpu::Buffer,
    indirect_count: bool,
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
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("virtual_shadow_cull.wgsl"),
            source: wgpu::ShaderSource::Wgsl(cull_source().into()),
        });
        let cull = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sun page cull"),
            layout: None,
            module: &shader,
            entry_point: Some("bin_pages"),
            compilation_options: Default::default(),
            cache: None,
        });
        let indirect = |label, size| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let bins = indirect("sun page counts", BIN_BYTES);
        let draws = indirect(
            "sun page commands",
            SLOTS as u64 * u64::from(COMMANDS) * crate::DRAW_ARGS_BYTES,
        );
        let state = MapsState {
            pages: State::default(),
            feedback: bounds::Feedback::new(d, REQUEST_BYTES + BIN_BYTES),
        };
        Self {
            state: Mutex::new(state),
            epoch: AtomicU64::new(0),
            tile: side / 4,
            clear,
            gather,
            counts,
            cull,
            bins,
            draws,
            indirect_count: d
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
        }
    }

    pub fn buffer_bytes(&self) -> u64 {
        self.draws.size()
            + REQUEST_BYTES
            + BIN_BYTES
            + (REQUEST_BYTES + BIN_BYTES + 16) * bounds::FEEDBACK_SLOTS as u64
            + 16
    }

    pub fn source_changed(&self) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
    }

    pub fn cut(&self) {
        let mut state = self.state.lock().unwrap();
        state.pages.invalidate();
        state.pages.current = None;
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
        self.state.lock().unwrap().pages.current = Some(Frame {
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
        let mut stats = maps.state.lock().unwrap().pages.stats.clone();
        stats["allocated"] = true.into();
        stats["atlas_bytes"] = (2 * u64::from(self.look.options.shadow_map).pow(2)).into();
        stats["tile_px"] = maps.tile.into();
        stats["capacity"] = SLOTS.into();
        stats["caster_capacity_per_page"] = COMMANDS.into();
        stats["buffers_bytes"] = (maps.buffer_bytes() + 256 * VIEW_COUNT).into();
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
        receivers: bool,
        ts: lighting::Ts<'_>,
    ) {
        let idle = |enc: &mut wgpu::CommandEncoder| {
            lighting::empty_span(enc, ts, lighting::Q_VSM_CULL, "sun page cull idle");
            lighting::empty_span(enc, ts, lighting::Q_VSM_DEPTH, "sun pages idle")
        };
        let Some(maps) = &self.look.virtual_maps else {
            return idle(enc);
        };
        let start = std::time::Instant::now();
        let mut state = maps.state.lock().unwrap();
        let MapsState { pages: st, feedback } = &mut *state;
        let compact = self.look.options.vsm_compact_receivers
            && self.look.compiled_features().vsm_compact_receivers;
        let rect = self.props.get().and_then(|p| p.projected_shadow_rect(compact));
        let disabled = if self.planet_scene().is_some() {
            Some("regional_view")
        } else if self.look.encoded_shadow_mask() & 1 == 0 {
            Some("no_current_c0")
        } else if rect.is_some() && !compact {
            Some("projected_c0")
        } else if !receivers {
            Some("no_receiver_pass")
        } else if st.current.is_none() {
            Some("no_projection")
        } else {
            None
        };
        let frame = st.current.filter(|_| disabled.is_none());
        let serial = st.begin_frame(frame);
        let Some(frame) = frame else {
            // Also cover encodes with no intervening Look upload.
            self.queue
                .write_buffer(self.look.look_buffer(), TABLE_OFFSET, &[0; 16]);
            st.stats = serde_json::json!({"active":false, "projected_points":rect.is_some(),
                "projected_c0_rect":rect, "fallback_reason":disabled});
            return idle(enc);
        };
        feedback.collect(|t| t.frame, |t, words| st.receive(t, words));
        // Votes expire when readback stalls.
        let hints = st.hints();
        let (origin, mut counts) = hints
            .map(|r| (r.ticket.origin, r.votes))
            .unwrap_or((frame.origin(), [0; CELLS]));
        // Filter only this submission. Keep voting through a fully blocked
        // frame so leaving the swept crop does not require another warmup.
        let excluded = rect.map(|area| {
            frame.reserve_c0(self.look.options.shadow_map, area, origin, &mut counts)
        }).unwrap_or_default();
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
            views[i][17] = u32::from(page.redraw) as f32;
        }
        views[0][18] = u32::from(self.compact) as f32;
        st.pending = Some(ticket);
        self.queue.write_buffer(
            self.look.look_buffer(),
            TABLE_OFFSET,
            bytemuck::cast_slice(&plan.table),
        );
        let redraws = plan.pages.iter().filter(|p| p.redraw).count();
        let reason = if excluded.invalid {
            Some("invalid_c0_projection")
        } else if excluded.cells > 0 {
            Some("projected_c0_overlap")
        } else if hints.is_none() {
            Some("awaiting_feedback")
        } else if plan.pages.is_empty() {
            Some("no_current_requests")
        } else {
            None
        };
        st.stats = serde_json::json!({"active":!plan.pages.is_empty(),
            "requested":plan.requests + excluded.cells,"mapped":plan.pages.len(),
            "projected_points":rect.is_some(),"projected_c0_rect":rect,
            "projected_c0_cells":excluded.cells,"projected_c0_votes":excluded.votes,
            "fallback_reason":reason,
            "static_redraws":redraws,"posed_redraws":plan.pages.len(),"evicted":plan.evictions,
            "receivers":plan.receivers + excluded.votes,"covered":plan.covered,"feedback_age":hints.map(|r|serial-r.ticket.frame),
            "depth_samples":hints.as_ref().map(Receipt::depth_samples),
            "last_overflow_pages":st.overflow.count_ones(),"prepare_us":start.elapsed().as_micros() as u64});
        drop(state);
        enc.clear_buffer(&maps.bins, 0, None);
        if plan.pages.is_empty() {
            return idle(enc);
        }
        self.queue.write_buffer(
            self.look.shadow_view_buffer(),
            3 * 256,
            bytemuck::cast_slice(&views),
        );
        if redraws > 0 {
            if !maps.indirect_count {
                enc.clear_buffer(&maps.draws, 0, None);
            }
            let resources = [
                &self.object_buf,
                self.look.sun_commands(),
                self.look.shadow_counter_buffer(),
                self.look.shadow_view_buffer(),
                &maps.draws,
                &maps.bins,
            ];
            let entries = std::array::from_fn::<_, 6, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: resources[i].as_entire_binding(),
            });
            let bg = self
                .gpu_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sun page cull"),
                    layout: &maps.cull.get_bind_group_layout(0),
                    entries: &entries,
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sun page cull"),
                    timestamp_writes: lighting::compute_writes(ts, lighting::Q_VSM_CULL),
                });
                pass.set_pipeline(&maps.cull);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(self.object_count.div_ceil(64), 1, 1);
            }
            // Same-submit rejection: a partial page cannot reach a receiver
            // while the CPU is waiting for the counters to come back.
            enc.copy_buffer_to_buffer(&maps.bins, 32, self.look.look_buffer(), TABLE_OFFSET + 4, 4);
        } else {
            lighting::empty_span(enc, ts, lighting::Q_VSM_CULL, "sun pages cached");
        }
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
                        .bind_casters(&mut pass, view, &self.vertex_buf, &self.index_buf);
                    let offset = page.slot as u64 * u64::from(COMMANDS) * crate::DRAW_ARGS_BYTES;
                    if maps.indirect_count {
                        pass.multi_draw_indexed_indirect_count(
                            &maps.draws,
                            offset,
                            &maps.bins,
                            page.slot as u64 * 4,
                            COMMANDS,
                        );
                    } else {
                        pass.multi_draw_indexed_indirect(&maps.draws, offset, COMMANDS);
                    }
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
        let mut state = maps.state.lock().unwrap();
        let MapsState { pages: st, feedback } = &mut *state;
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
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.look.shadow_layer_views()[3]),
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
        feedback.stamp(&self.queue, t.frame);
        feedback.record(
            enc,
            t.frame,
            &[
                (&maps.counts, REQUEST_BYTES, 0),
                (&maps.bins, BIN_BYTES, REQUEST_BYTES),
            ],
            t,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    fn view() -> Frame {
        Frame {
            vp: [
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 0.25, 0.],
                [0., 0., 0.5, 1.],
            ],
            axes: [[1., 0., 0.], [0., 1., 0.]],
            eye: [0.; 3],
            forward: [0., 0., -1.],
            copy_step: 0.,
            sloped: false,
        }
    }

    fn ticket(frame: u64, view: Frame) -> Ticket {
        Ticket {
            frame,
            origin: view.origin(),
            written: [0; SLOTS],
        }
    }

    fn votes(count: u32, overflow: u32) -> [u32; REQUEST_WORDS + BIN_BYTES as usize / 4] {
        let mut words = [0; REQUEST_WORDS + BIN_BYTES as usize / 4];
        words[36] = count;
        words[REQUEST_WORDS + SLOTS] = overflow;
        words
    }

    #[test]
    fn vsm_feedback_camera_cut_accepts_the_first_new_vote() {
        let mut state = State::default();
        let old_view = view();
        let new_view = Frame { forward: [1., 0., 0.], ..old_view };
        let mut old = ticket(state.begin_frame(Some(old_view)), old_view);
        old.written[0] = old.frame;
        state.generation[0] = old.frame;
        let mut last = ticket(state.begin_frame(Some(old_view)), old_view);
        last.written[1] = last.frame;
        state.receive(old, &votes(22, 0));
        assert_eq!(state.confirmed[0], old.frame);
        assert_eq!(state.hints().unwrap().votes[36], 22);
        state.pending = Some(last);

        let fresh = ticket(state.begin_frame(Some(new_view)), new_view);
        assert_eq!(fresh.origin, old.origin);
        assert!(state.pending.is_none());
        assert_eq!(state.confirmed, [0; SLOTS]);
        assert_eq!(state.generation, [0; SLOTS]);
        assert!(state.hints().is_none());
        state.begin_frame(Some(new_view));
        // The serial adjacent to the new view must also be retired.
        state.receive(last, &votes(33, 1));
        assert!(state.hints().is_none());
        assert_eq!(state.confirmed, [0; SLOTS]);
        assert_eq!(state.overflow, 0);
        state.receive(old, &votes(99, 1));
        assert!(state.hints().is_none());
        assert_eq!(state.overflow, 0);

        state.receive(fresh, &votes(7, 0));
        let receipt = state.hints().unwrap();
        assert_eq!(receipt.ticket.frame, fresh.frame);
        assert_eq!(receipt.votes[36], 7);
        let plan = state.cache.plan(new_view, 0, 512, receipt.ticket.origin, &receipt.votes);
        assert_eq!((plan.receivers, plan.covered, plan.pages.len()), (7, 7, 1));
        assert!(plan.pages[0].redraw);
        state.receive(old, &votes(99, 1));
        assert_eq!(state.hints().unwrap().votes[36], 7);
        assert_eq!(state.confirmed, [0; SLOTS]);
        assert_eq!(state.overflow, 0);
    }

    #[test]
    fn vsm_feedback_invalidation_retires_same_pose_votes_and_static_depth() {
        for inactive in [false, true] {
            let mut state = State::default();
            let pose = view();
            let mut old = ticket(state.begin_frame(Some(pose)), pose);
            let mut counts = [0; CELLS];
            counts[36] = 9;
            let plan = state.cache.plan(pose, 0, 512, pose.origin(), &counts);
            assert!(plan.pages[0].redraw);
            let slot = plan.pages[0].slot;
            old.written[slot] = old.frame;
            state.generation[slot] = old.frame;
            state.begin_frame(Some(pose));
            state.receive(old, &votes(9, 0));
            assert_eq!(state.confirmed[slot], old.frame);
            assert!(!state.cache.plan(pose, 0, 512, pose.origin(), &counts).pages[0].redraw);

            if inactive {
                state.begin_frame(None);
            } else {
                state.invalidate();
            }
            assert!(state.previous.is_none());
            let cutoff = state.frame;
            let fresh = ticket(state.begin_frame(Some(pose)), pose);
            assert_eq!(fresh.frame, cutoff + 1);
            assert_eq!(state.cutoff, cutoff);
            state.begin_frame(Some(pose));
            state.receive(old, &votes(99, 0));
            assert!(state.hints().is_none());
            assert_eq!(state.confirmed, [0; SLOTS]);
            state.receive(fresh, &votes(9, 0));
            let receipt = state.hints().unwrap();
            let plan = state.cache.plan(pose, 0, 512, receipt.ticket.origin, &receipt.votes);
            assert!(plan.pages[0].redraw);
            assert_eq!(state.frame - receipt.ticket.frame, 1);

            // Honor the readback deadline even when no later ticket arrives.
            for _ in 1..bounds::FEEDBACK_SLOTS {
                state.begin_frame(Some(pose));
            }
            assert!(state.hints().is_some());
            state.begin_frame(Some(pose));
            assert!(state.hints().is_none());
        }
    }

    #[test]
    fn vsm_feedback_reentry_after_explicit_cut_uses_the_next_serial() {
        let mut state = State::default();
        let pose = view();
        state.begin_frame(Some(pose));
        state.invalidate();
        let cutoff = state.frame;
        let moved = Frame { eye: [100., 0., 0.], ..pose };
        let fresh = ticket(state.begin_frame(Some(moved)), moved);
        assert_eq!(state.cutoff, cutoff);
        assert_eq!(fresh.frame, cutoff + 1);
        state.begin_frame(Some(moved));
        state.receive(fresh, &votes(9, 0));
        assert_eq!(state.hints().unwrap().ticket.frame, fresh.frame);
    }

    #[test]
    fn receiver_depth_and_scissored_clear_validate() {
        for src in [source(), cull_source()] {
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }

    #[test]
    fn virtual_shadow_maps_compact_receivers_validate_with_local_shadows() {
        for enabled in [false, true] {
            let mut options = look::LookOptions {
                virtual_shadow_maps: enabled,
                vsm_compact_receivers: true,
                soft_shadows: true,
                ..Default::default()
            };
            options.lighting.light_shadows = 1;
            options.lighting.headlight_shadows = 8;
            let features = look::ShaderFeatures::of(&options, false, false, false);
            assert_eq!(features.vsm_compact_receivers, enabled);
            look::with_shader_features(features, || {
                for src in [
                    crate::agents::physical_materials_test_source(),
                    crate::props::prop_draw_source(),
                    look::city_shader_source(),
                ] {
                    let module = naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                }
            });
        }
    }

    #[test]
    fn virtual_shadow_maps_count_unique_samples_in_the_blend_band() {
        let mut samples = [0; SAMPLE_BINS];
        samples[0] = 3; // no mapping
        samples[3 | 4 | 8] = 6; // both levels and both depth halves
        samples[1 | 16] = 2; // fine mapped, coarse rejected
        samples[16] = 4; // overflow only
        let receipt = Receipt {
            ticket: Ticket {
                frame: 3,
                origin: [[0; 2]; 2],
                written: [0; SLOTS],
            },
            votes: [0; CELLS],
            samples,
        };
        let stats = receipt.depth_samples();
        assert_eq!(stats["candidates"], 15);
        assert_eq!(stats["mapped"], 8);
        assert_eq!(stats["fine"], 8);
        assert_eq!(stats["coarse"], 6);
        assert_eq!(stats["overflow"], 6);
        assert_eq!(stats["static_depth"], 6);
        assert_eq!(stats["posed_depth"], 6);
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
