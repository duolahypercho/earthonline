//! The split integrate pass of `--lumen-fallback-list`: the usual dispatch
//! lists refused receivers, an indirect one integrates them.
use super::adaptive::{self, Adaptive};
use super::probe_share;
use super::speed::{self, Experiment};
use super::waves::{FallbackTargets, FallbackWaves, Shared};
use crate::rt_scene::RtScene;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use wgpu::util::DeviceExt;

const GROUP: u32 = 64;
const LIST: u32 = 22;
const GROUPS: u32 = 23;

pub(crate) struct FallbackList {
    pub experiment: Experiment,
    layouts: [wgpu::BindGroupLayout; 2],
    pipelines: [wgpu::ComputePipeline; 2],
    /// (`--ray-waves`) the listed receivers as waves, and their device.
    waves: Option<(FallbackWaves, wgpu::Device)>,
    /// (`--lumen-adaptive-probes`) between the listing pass and the fallback.
    pub adaptive: Option<Adaptive>,
    /// (`--lumen-probe-share`) in place of the one-kernel listing pass.
    share: Option<(Experiment, wgpu::ComputePipeline)>,
    /// The last count read back, plus one. Zero until the first arrives.
    seen: Arc<AtomicU64>,
    reads: AtomicU64,
}

pub(crate) struct Targets {
    /// (`--ray-waves`) made on the first frame that runs the waves, from the
    /// outputs kept here.
    waves: OnceLock<Option<FallbackTargets>>,
    outputs: [Vec<(u32, wgpu::TextureView)>; 2],
    receivers: (u32, u32),
    list: wgpu::Buffer,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    bind: [[wgpu::BindGroup; 2]; 2],
    readback: wgpu::Buffer,
    pending: Arc<AtomicBool>,
    /// (`--lumen-adaptive-probes`) made on the first frame that runs them, with
    /// its bind groups for the one-kernel fallback and, then, for the waves'.
    pub(crate) adaptive: OnceLock<adaptive::Targets>,
    forms: [OnceLock<adaptive::Form>; 2],
    full: (u32, u32),
}

impl FallbackList {
    pub fn new(
        d: &wgpu::Device,
        experiment: Experiment,
        scene: &RtScene,
        frame: &wgpu::BindGroupLayout,
        outputs: &[wgpu::BindGroupLayoutEntry],
        cache: Option<&wgpu::BindGroupLayout>,
        cells: Option<&Arc<super::hit_cache::Cells>>,
        source: &str,
    ) -> Self {
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // The indirect dispatch may not also bind its own arguments.
        let layouts = [&[LIST, GROUPS][..], &[LIST]].map(|buffers| {
            let mut entries = outputs.to_vec();
            entries.extend(buffers.iter().copied().map(storage));
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Lumen fallback list"),
                entries: &entries,
            })
        });
        let sources = [
            ("rt_trace", speed::deferring_integrate(source.to_owned())),
            ("rt_fallback", speed::fallback_integrate(source.to_owned())),
        ];
        let shared = Shared { scene, frame, cache, cells };
        let pipelines = std::array::from_fn(|i| {
            let (entry, source) = &sources[i];
            shared.pipeline(d, &layouts[i], ["lumen-list-split", "lumen-list-one-kernel"][i], entry, source)
        });
        let waves = crate::rt_waves::build().then(|| (FallbackWaves::new(d, &shared, outputs, source), d.clone()));
        let sharing = Experiment::probe_share();
        let share = sharing.build().then(|| {
            let layout = shared.pipeline_layout(d, &layouts[0], "lumen-list-share");
            (sharing, probe_share::pipeline(d, &layout, &probe_share::source(&sources[0].1)))
        });
        Self { experiment, layouts, pipelines, waves, adaptive: None, share, seen: Default::default(), reads: Default::default() }
    }

    /// Room for every one of `receivers`, or None where the worst case needs
    /// more groups than one indirect dispatch can start (the single dispatch
    /// then stays). `outputs` are the usual pass's entries per parity.
    pub fn targets(
        &self,
        d: &wgpu::Device,
        receivers: (u32, u32),
        outputs: &[Vec<wgpu::BindGroupEntry<'_>>; 2],
        views: [Vec<(u32, wgpu::TextureView)>; 2],
        full: (u32, u32),
    ) -> Option<Targets> {
        let count = u64::from(receivers.0) * u64::from(receivers.1);
        let limit = u64::from(d.limits().max_compute_workgroups_per_dimension);
        if count.div_ceil(u64::from(GROUP)) > limit || receivers.0 > 0x10000 || receivers.1 > 0x10000 {
            return None;
        }
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let list = buffer("Lumen refused receivers", 4 + 4 * count, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let groups = buffer("Lumen refused groups", 12, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let readback = buffer("Lumen refused count", 4, U::COPY_DST | U::MAP_READ);
        let reset = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Lumen refused groups reset"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1]),
            usage: U::COPY_SRC,
        });
        let bind = [0, 1].map(|parity| {
            [0, 1].map(|stage| {
                let mut entries = outputs[parity].clone();
                entries.push(wgpu::BindGroupEntry { binding: LIST, resource: list.as_entire_binding() });
                if stage == 0 {
                    entries.push(wgpu::BindGroupEntry { binding: GROUPS, resource: groups.as_entire_binding() });
                }
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Lumen fallback list"),
                    layout: &self.layouts[stage],
                    entries: &entries,
                })
            })
        });
        Some(Targets {
            waves: Default::default(), outputs: views, receivers,
            list, groups, reset, bind, readback, pending: Default::default(),
            adaptive: Default::default(), forms: Default::default(), full,
        })
    }

    /// The one-kernel listing pass of this frame.
    fn listing(&self) -> &wgpu::ComputePipeline {
        match &self.share {
            Some((e, pipeline)) if e.active() => pipeline,
            _ => &self.pipelines[0],
        }
    }

    /// The waves' buffers when this frame runs them, made at the first such
    /// frame. None with the toggle off, or where the device cannot hold them.
    fn waves<'t>(&self, t: &'t Targets) -> Option<(&FallbackWaves, &'t FallbackTargets)> {
        let (waves, d) = self.waves.as_ref().filter(|_| crate::rt_waves::active())?;
        let targets = t.waves.get_or_init(|| waves.targets(d, &t.list, t.receivers, &t.outputs));
        Some((waves, targets.as_ref()?))
    }

    /// The adaptive probes and their binding to this frame's form of the
    /// fallback, when this frame runs them.
    fn adaptive<'t>(&self, t: &'t Targets) -> Option<(&Adaptive, &'t adaptive::Targets, &'t adaptive::Form)> {
        let a = self.adaptive.as_ref().filter(|a| a.experiment.active())?;
        let targets = t.adaptive.get_or_init(|| a.targets(t.full, t.receivers));
        let waves = self.waves(t);
        let form = t.forms[usize::from(waves.is_some())].get_or_init(|| match waves {
            Some((w, wt)) => a.form(targets, w.list_layout(), &t.outputs, &t.list, wt.groups()),
            None => a.form(targets, &self.layouts[0], &t.outputs, &t.list, &t.groups),
        });
        Some((a, targets, form))
    }

    /// (`--lumen-adaptive-probes`) a recent frame's refused receivers before
    /// them, and their count. Encode after the pass of `dispatch`.
    pub fn observe_adaptive(
        &self,
        enc: &mut wgpu::CommandEncoder,
        t: &Targets,
        window: adaptive::PlacementWindow,
    ) -> Option<[u32; 2]> {
        self.adaptive(t).and_then(|(a, targets, _)| a.observe(enc, targets, window))
    }

    /// Empty the list. Encode before the pass of `dispatch`.
    pub fn reset(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) {
        if let Some((waves, targets)) = self.waves(t) {
            waves.reset(enc, targets);
        }
        enc.copy_buffer_to_buffer(&t.reset, 0, &t.groups, 0, 12);
        enc.clear_buffer(&t.list, 0, Some(4));
        if let Some((a, targets, _)) = self.adaptive(t) { a.reset(enc, targets); }
    }

    /// Both dispatches, with the shared groups 0, 1 and 3 already set.
    pub fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, groups: (u32, u32)) {
        if let Some((a, targets, form)) = self.adaptive(t) {
            let grid = (t.full.0.div_ceil(16), t.full.1.div_ceil(16));
            if let Some((waves, fallback)) = self.waves(t) {
                waves.list(pass, &form.bind[parity][0], fallback.wide(), groups);
                a.dispatch(pass, targets, form, parity, true, fallback.wide(), grid);
                waves.run(pass, fallback, parity);
            } else {
                pass.set_pipeline(self.listing());
                pass.set_bind_group(2, &form.bind[parity][0], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
                a.dispatch(pass, targets, form, parity, false, false, grid);
                pass.set_pipeline(&self.pipelines[1]);
                pass.set_bind_group(2, &t.bind[parity][1], &[]);
                pass.dispatch_workgroups_indirect(&t.groups, 0);
            }
            return;
        }
        if let Some((waves, targets)) = self.waves(t) {
            waves.dispatch(pass, targets, parity, groups);
            return;
        }
        pass.set_pipeline(self.listing());
        pass.set_bind_group(2, &t.bind[parity][0], &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
        pass.set_pipeline(&self.pipelines[1]);
        pass.set_bind_group(2, &t.bind[parity][1], &[]);
        pass.dispatch_workgroups_indirect(&t.groups, 0);
    }

    /// (`--lumen-hit-cache`) the listed receivers' rays that were lit in full
    /// in a recent frame: hits and misses. Encode after the pass of `dispatch`.
    pub fn observe_hits(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) -> Option<[u32; 2]> {
        self.waves(t).and_then(|(waves, targets)| waves.observe(enc, targets))
    }

    /// Read the list's length back without waiting, and log it now and then.
    /// Returns the last length that arrived.
    pub fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &Targets, receivers: (u32, u32)) -> Option<u32> {
        if !t.pending.swap(true, Ordering::AcqRel) {
            enc.copy_buffer_to_buffer(&t.list, 0, &t.readback, 0, 4);
            let (buffer, pending, seen) = (t.readback.clone(), t.pending.clone(), self.seen.clone());
            enc.map_buffer_on_submit(&t.readback, wgpu::MapMode::Read, .., move |result| {
                if result.is_ok() {
                    if let Ok(bytes) = buffer.slice(..).get_mapped_range() {
                        let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                        seen.store(u64::from(count) + 1, Ordering::Release);
                    }
                    buffer.unmap();
                }
                pending.store(false, Ordering::Release);
            });
            let last = self.seen.load(Ordering::Acquire);
            if self.reads.fetch_add(1, Ordering::Relaxed) % 128 == 1 && last > 0 {
                eprintln!("lumen fallback list: {} of {} half-resolution texels deferred",
                    last - 1, u64::from(receivers.0) * u64::from(receivers.1));
            }
        }
        self.seen.load(Ordering::Acquire).checked_sub(1).map(|n| n as u32)
    }
}

#[cfg(test)]
impl Targets {
    /// The indirect group count the first dispatch produced.
    pub(crate) fn group_count(&self, ctx: &crate::GpuContext) -> u32 {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 12, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.groups, 0, &buffer, 0, 12);
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(ctx, &buffer).unwrap();
        u32::from_le_bytes(bytes[..4].try_into().unwrap())
    }
}
