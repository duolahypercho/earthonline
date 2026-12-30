//! Optional last-frame evidence for a fitted actor. The normal depth-tested
//! skin mask discards cloth, hair and transparent texels. Occlusion queries
//! return visibility only, never a platform-independent fragment count.

use super::{ActiveHeroDraw, GpuContext, PeopleHeroGpu};
use std::sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}};

#[derive(Clone)]
pub struct PortraitSkinSample {
    query: wgpu::QuerySet,
    issued: Arc<AtomicBool>,
    model: u32,
    slot: u32,
    agent: u32,
    dst: u32,
}

impl PeopleHeroGpu {
    /// Arm exactly one candidate draw, even when the mask pass is culled.
    /// No device allocation or query is needed during ordinary play.
    pub fn sample_portrait_skin<T>(
        &self, model: u32, base_vertex: u32, draw: impl FnOnce() -> T,
    ) -> (T, Option<PortraitSkinSample>) {
        let Some((slot, instance)) = self.uploaded_portrait(model, base_vertex) else {
            return (draw(), None);
        };
        let sample = PortraitSkinSample {
            query: self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("hero-skin-visible"),
                ty: wgpu::QueryType::Occlusion,
                count: 1,
            }),
            issued: Arc::new(AtomicBool::new(false)),
            slot,
            model,
            dst: instance.mesh_slice[2],
            agent: instance.mesh_slice[3],
        };
        struct Armed<'a>(&'a Mutex<Option<PortraitSkinSample>>);
        impl Drop for Armed<'_> {
            fn drop(&mut self) {
                *self.0.lock().unwrap() = None;
            }
        }
        let pending = self.skin_sample.get_or_init(Default::default);
        *pending.lock().unwrap() = Some(sample.clone());
        let _armed = Armed(pending);
        (draw(), Some(sample))
    }
}

impl PortraitSkinSample {
    pub(super) fn matches(&self, draws: &[ActiveHeroDraw], passes: u32) -> bool {
        let required = PeopleHeroGpu::PREPARED | PeopleHeroGpu::MORPH | PeopleHeroGpu::OPAQUE;
        passes & required == required && draws.get(self.slot as usize).is_some_and(|d| {
            d.complete_pose && d.split.portrait && d.split.model == self.model && d.dst_base >= 0
                && d.dst_base as u32 == self.dst && d.split.skin_count > 0
        })
    }

    pub(super) fn query(&self) -> &wgpu::QuerySet { &self.query }

    pub(super) fn begin(&self, slot: usize, pass: &mut wgpu::RenderPass<'_>) -> bool {
        if slot != self.slot as usize {
            return false;
        }
        pass.begin_occlusion_query(0);
        self.issued.store(true, Ordering::Relaxed);
        true
    }

    /// Resolve only after the caller has submitted the winning frame.
    pub fn read(self, ctx: &GpuContext) -> anyhow::Result<serde_json::Value> {
        let visible = if self.issued.load(Ordering::Relaxed) {
            use wgpu::BufferUsages as U;
            let buffer = |usage| ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hero-skin-visible"),
                size: 8,
                usage,
                mapped_at_creation: false,
            });
            let resolved = buffer(U::QUERY_RESOLVE | U::COPY_SRC);
            let staging = buffer(U::COPY_DST | U::MAP_READ);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.resolve_query_set(&self.query, 0..1, &resolved, 0);
            enc.copy_buffer_to_buffer(&resolved, 0, &staging, 0, 8);
            ctx.queue.submit([enc.finish()]);
            Some(u64::from_ne_bytes(crate::read_mapped(ctx, &staging)?.try_into().unwrap()) != 0)
        } else {
            None
        };
        Ok(serde_json::json!({
            "model": self.model, "slot": self.slot, "agent_index": self.agent,
            "skin_visible": visible,
            "scope": "Depth-tested opaque skin in the subsurface pass, before post-processing. Null means no eligible draw."
        }))
    }
}
