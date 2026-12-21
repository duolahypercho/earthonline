//! Opt-in play startup: use the same material pumps without advancing play.
use crate::{World, models::ModelRuntime};
use anyhow::{Result, anyhow};
use eo_render::{GpuContext, Renderer, wgpu};
use std::{
    sync::{Arc, atomic::{AtomicBool, Ordering}},
    time::{Duration, Instant},
};

// The managed supervisor waits 600 s for the first live status. Count the
// native startup clock too (including world/renderer/private-car preparation),
// leaving 60 s for pre-clock launch work and the first actual play frame.
// This is a local budget, not the supervisor's own deadline.
const NATIVE_STARTUP_BUDGET: Duration = Duration::from_secs(540);
const PREFETCH_CEILING: Duration = Duration::from_secs(420);
const PREFETCH_STALL: Duration = Duration::from_secs(180);
const BUSY_PERIOD: Duration = Duration::from_millis(1);
const IDLE_PERIOD: Duration = Duration::from_millis(4);
const BATCH_TIME: Duration = Duration::from_millis(5);
const BATCH_PUMPS: u8 = 4;
const EPOCH_PUMPS: u8 = 16;

struct Fence {
    done: Arc<AtomicBool>,
    final_batch: bool,
}

pub(super) struct State {
    original_title: &'static str,
    native_started: Instant,
    started: Instant,
    last_progress: Instant,
    next_pump: Instant,
    cc0_ready: bool,
    vt_requested: bool,
    pumps: u64,
    epoch_pumps: u8,
    fence: Option<Fence>,
}

impl State {
    pub(super) fn new(
        renderer: &Renderer, world: &World, title: &'static str, native_started: Instant,
    ) -> Result<Self> {
        let cc0_requested = renderer.cc0.options() != 0;
        let vt_requested = eo_render::pbr_pipeline::virtual_texturing();
        let state = Self::from_start(native_started, Instant::now(), cc0_requested, vt_requested, title);
        state.check_timeout(Instant::now())?;
        anyhow::ensure!(
            !eo_render::pbr_pipeline::texture_stream(),
            "material prefetch is incompatible with --texture-stream's regional placement priority"
        );
        anyhow::ensure!(
            !cc0_requested || renderer.cc0.attached(),
            "material prefetch: requested CC0 is unavailable"
        );
        anyhow::ensure!(!vt_requested || cc0_requested, "material prefetch: VT requires CC0");
        if eo_render::look::shader_features().clump_sward {
            anyhow::ensure!(cc0_requested, "material prefetch: requested clump sward requires CC0");
            check_clump_sward(world)?;
        }
        state.check_timeout(Instant::now())?;
        eprintln!("startup: material prefetch (kit maps and CC0 sources)");
        Ok(state)
    }

    fn from_start(
        native_started: Instant, now: Instant, cc0_requested: bool, vt_requested: bool, title: &'static str,
    ) -> Self {
        Self {
            original_title: title,
            native_started,
            started: now,
            last_progress: now,
            next_pump: now,
            cc0_ready: !cc0_requested,
            vt_requested,
            pumps: 0,
            epoch_pumps: 0,
            fence: None,
        }
    }

    pub(super) fn title(&self) -> &'static str {
        self.original_title
    }

    pub(super) fn next_pump(&self) -> Instant {
        self.next_pump
    }

    fn timeout(&self, now: Instant) -> Option<&'static str> {
        let (deadline, reason) = [
            (self.native_started + NATIVE_STARTUP_BUDGET, "540 s native startup budget"),
            (self.started + PREFETCH_CEILING, "420 s material prefetch ceiling"),
            (self.last_progress + PREFETCH_STALL, "180 s without material progress"),
        ].into_iter().min_by_key(|(deadline, _)| *deadline).unwrap();
        (now >= deadline).then_some(reason)
    }

    fn check_timeout(&self, now: Instant) -> Result<()> {
        if let Some(reason) = self.timeout(now) {
            return Err(anyhow!(
                "material prefetch timed out ({reason}): native startup {:.1} s, material prefetch {:.1} s, no material progress {:.1} s",
                now.saturating_duration_since(self.native_started).as_secs_f64(),
                now.saturating_duration_since(self.started).as_secs_f64(),
                now.saturating_duration_since(self.last_progress).as_secs_f64(),
            ));
        }
        Ok(())
    }

    fn check_upload_timeout(&self, now: Instant, models: &ModelRuntime) -> Result<()> {
        self.check_timeout(now).map_err(|error| anyhow!(
            "{error}; kit maps ready {}, CC0 {}",
            models.kit_maps_ready(),
            models.cc0.as_ref().map(|r| r.report()).unwrap_or(serde_json::Value::Null)
        ))
    }

    /// No draw, simulation, camera feedback, GPU wait, or worker sleep.
    /// At most four ordinary upload pumps in this event-loop turn. The
    /// periodic callback bounds queued transfers across turns as well.
    pub(super) fn step(&mut self, ctx: &GpuContext, renderer: &Renderer, models: &mut ModelRuntime, world: &World) -> Result<bool> {
        let now = Instant::now();
        self.check_upload_timeout(now, models)?;
        if now < self.next_pump {
            return Ok(false);
        }
        self.next_pump = now + IDLE_PERIOD;
        ctx.device.poll(wgpu::PollType::Poll)
            .map_err(|e| anyhow!("material prefetch: GPU poll: {e}"))?;
        // Admit a callback only while both startup clocks and the stall
        // budget still permit it, even if polling itself took substantial time.
        let observed = Instant::now();
        self.check_upload_timeout(observed, models)?;
        if let Some(fence) = &self.fence {
            if !fence.done.load(Ordering::Acquire) {
                return Ok(false);
            }
            let final_batch = fence.final_batch;
            let completed = Instant::now();
            self.check_upload_timeout(completed, models)?;
            self.fence = None;
            self.last_progress = completed;
            if final_batch {
                crate::startup::phase("material prefetch", self.started);
                eprintln!(
                    "startup: material prefetch completed {} pumps (requested kit maps ready; existing kit bake fallbacks may apply)",
                    self.pumps
                );
                return Ok(true);
            }
        }

        let mut occupied = false;
        let mut ready = false;
        for _ in 0..BATCH_PUMPS {
            let pending_before = models.uploads.pending();
            let kit_before = models.kit_maps_ready();
            let source_bytes_before = source_bytes(models);
            let stats = models.prefetch_materials_pump(ctx, renderer, world)?;
            self.pumps += 1;

            let mut published = false;
            if !self.cc0_ready && let Some(runtime) = &models.cc0 && runtime.settled() {
                let vt = renderer.cc0.virtual_report();
                verify_cc0(
                    &runtime.report(), renderer.cc0.is_on(), self.vt_requested,
                    renderer.cc0.virtual_ready(), vt["active"] == true,
                )?;
                if models.surveyed_turf && eo_render::look::shader_features().clump_sward {
                    anyhow::ensure!(
                        runtime.surveyed_sward_sources_verified() && renderer.surveyed_sward_published(),
                        "material prefetch: surveyed turf did not publish the verified lush and worn 4K sources"
                    );
                }
                for layer in 0..eo_render::cc0::material_layers() {
                    let status = renderer.cc0.material_layer_status(layer as u32);
                    anyhow::ensure!(
                        layer_ready(status, eo_assets::cc0::material_res(), self.vt_requested),
                        "material prefetch: registered material layer {layer} lacks real backing: {status:?}"
                    );
                }
                self.cc0_ready = true;
                published = true;
            }
            ready = models.kit_maps_ready() && self.cc0_ready && models.uploads.pending() == 0;
            // A new source receipt or direct table write is meaningful progress
            // even if the ring has not staged any of its payload this pump.
            let progress = stats.bytes != 0 || stats.submitted_bytes != 0 || stats.jobs_done != 0
                || pending_before != models.uploads.pending() || kit_before != models.kit_maps_ready()
                || source_bytes_before != source_bytes(models) || published;
            let completed = Instant::now();
            // A late synchronous pump cannot revive an elapsed stall or
            // preparation deadline by updating the last-progress clock.
            self.check_upload_timeout(completed, models)?;
            if progress {
                occupied = true;
                self.last_progress = completed;
                self.epoch_pumps += 1;
            }
            if ready || !progress || self.epoch_pumps >= EPOCH_PUMPS || now.elapsed() >= BATCH_TIME {
                break;
            }
        }
        if occupied || ready {
            self.check_upload_timeout(Instant::now(), models)?;
            // Flush queued writes. Earlier staged copy submissions are in the
            // same queue. Do not start a new epoch until its callback retires.
            ctx.queue.submit([]);
            if ready || self.epoch_pumps >= EPOCH_PUMPS {
                let done = Arc::new(AtomicBool::new(false));
                let callback = done.clone();
                ctx.queue.on_submitted_work_done(move || callback.store(true, Ordering::Release));
                self.fence = Some(Fence { done, final_batch: ready });
                self.epoch_pumps = 0;
            }
            self.next_pump = Instant::now() + BUSY_PERIOD;
        }
        Ok(false)
    }
}

fn source_bytes(models: &ModelRuntime) -> u64 {
    models.cc0.as_ref().map_or(0, |runtime| runtime.stats.gpu_block_bytes)
}

fn check_clump_sward(world: &World) -> Result<()> {
    let specs = crate::cc0_runtime::clump_sward_uv4k_specs(&world.paths.repo_root);
    for key in ["clump-sward/lush", "clump-sward/worn", "clump-sward/mulch"] {
        let spec = specs.iter().find(|spec| spec.material_key == key)
            .ok_or_else(|| anyhow!("material prefetch: missing requested {key} manifest source"))?;
        anyhow::ensure!(eo_render::cc0::uv4k_layer_of(key).is_some(), "material prefetch: unregistered {key}");
        for (map, asset) in [
            ("albedo", Some(&spec.albedo)),
            ("normal", spec.normal.as_ref()),
            ("ORM", spec.orm.as_ref()),
        ] {
            let asset = asset.ok_or_else(|| anyhow!("material prefetch: missing {key} {map} descriptor"))?;
            let path = asset.path(&spec.root);
            let metadata = path.metadata()
                .map_err(|e| anyhow!("material prefetch: {key} {map} {}: {e}", path.display()))?;
            anyhow::ensure!(
                metadata.is_file() && asset.bytes != 0 && metadata.len() == asset.bytes,
                "material prefetch: {key} {map} file absent or wrong size: {}", path.display()
            );
        }
    }
    Ok(())
}

fn verify_cc0(report: &serde_json::Value, on: bool, vt_requested: bool, vt_ready: bool, vt_active: bool) -> Result<()> {
    anyhow::ensure!(
        on && report["on"] == true && report["all_sources_loaded"] == true,
        "material prefetch: CC0 did not verify every requested source: {report}"
    );
    anyhow::ensure!(
        !vt_requested || (vt_ready && vt_active),
        "material prefetch: requested virtual texture atlas is not active with its pinned pages"
    );
    Ok(())
}

fn layer_ready(layer: eo_render::cc0::LayerStatus, resolution: u32, vt: bool) -> bool {
    use eo_render::cc0::LayerSource;
    match layer.source {
        LayerSource::Full => layer.resolution == Some(resolution),
        LayerSource::Virtual => vt && layer.resolution == Some(eo_assets::virtual_texture::TILE as u32),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn play_material_prefetch_pinned_content_cannot_substitute_for_pageable_backing() {
        use eo_assets::{cc0, virtual_texture as vt};
        use eo_render::cc0::{LayerSource, LayerStatus};

        let def = cc0::MATERIAL_SETS.iter().find(|s| s.id == "WoodSiding009").unwrap();
        let mut pack = vt::unavailable_scan(def);
        assert!(pack.fallback && !pack.pageable());
        assert_eq!(pack.tail.len(), vt::PINNED);
        assert!(pack.tail.iter().all(|page| page.len() == vt::PAGE_BYTES));
        let neutral = LayerStatus::virtual_pack(&pack);
        assert_eq!(neutral.source, LayerSource::Neutral);
        assert!(!layer_ready(neutral, vt::SIDE as u32, true));

        // Isolate the classification of a non-fallback tail without a pager.
        // The bytes here remain synthetic. No such pack is ever installed.
        pack.fallback = false;
        assert!(pack.read(0).is_err());
        let tail = LayerStatus::virtual_pack(&pack);
        assert_eq!(tail.source, LayerSource::VirtualPinnedOnly);
        assert_eq!(tail.resolution, Some(vt::TILE as u32));
        assert!(!layer_ready(tail, vt::SIDE as u32, true));
        assert!(!layer_ready(tail, vt::SIDE as u32, false));

        // A completed 2048 rollback satisfies its own request only. A missing
        // atlas is reported ready by virtual_ready(), but is not active.
        let small = LayerStatus::full(cc0::MATERIAL_RES_2K);
        assert!(layer_ready(small, cc0::MATERIAL_RES_2K, false));
        assert!(!layer_ready(small, cc0::MATERIAL_RES_4K, false));
        assert!(!layer_ready(small, cc0::MATERIAL_RES_4K, true));
        let report = serde_json::json!({
            "on": true, "all_sources_loaded": true, "material_res": cc0::MATERIAL_RES_2K,
        });
        assert!(verify_cc0(&report, true, false, true, false).is_ok());
        assert!(verify_cc0(&report, true, true, true, false).is_err());
    }

    #[test]
    #[ignore = "isolated process, prepared shared VT cache with rough mips"]
    fn play_material_prefetch_cache_only_real_scan() -> Result<()> {
        use eo_assets::{cc0, virtual_texture as vt};
        use eo_render::cc0::{LayerSource, LayerStatus};
        use std::path::PathBuf;

        let cache = PathBuf::from(std::env::var_os("EO_PLANET_TEST_SHARED_VT")
            .ok_or_else(|| anyhow!("missing prepared shared VT cache"))?);
        // Point the ordinary CC0 lookup at the pack-only directory. A failed
        // open cannot silently use an .eocc or cook from external originals.
        let dir = cache.join("cc0/vt").canonicalize()?;
        let ordinary = cc0::cache_root(Some(&cache)).unwrap();
        anyhow::ensure!(ordinary.canonicalize()? == dir, "set EO_CC0_CACHE to the prepared cc0/vt directory");
        for entry in std::fs::read_dir(&dir)? {
            let name = entry?.file_name();
            anyhow::ensure!(!name.to_string_lossy().to_ascii_lowercase().ends_with(".eocc"),
                "ordinary CC0 cache mixed into VT fixture");
        }
        let no_sources = std::env::current_exe()?;
        assert!(no_sources.is_file());
        let def = cc0::MATERIAL_SETS.iter().find(|s| s.id == "WoodSiding009").unwrap();
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                cc0::set_rough_mips(self.0);
            }
        }
        let _restore = Restore(cc0::rough_mips());
        cc0::set_rough_mips(true);
        assert_eq!(cc0::material_res(), vt::SIDE as u32);
        assert!(vt::load_scan(&no_sources, def, Some(&cache), false).is_err());
        let pack = vt::load_city_scan(&no_sources, def, Some(&cache), false)?;
        assert!(pack.cached && pack.pageable() && !pack.fallback);
        let source = LayerStatus::virtual_pack(&pack);
        assert_eq!(source.source, LayerSource::Virtual);
        assert_eq!(source.resolution, Some(vt::TILE as u32));
        assert!(layer_ready(source, cc0::material_res(), true));
        assert!(!layer_ready(source, cc0::material_res(), false));

        assert_eq!(pack.tail.len(), vt::PINNED);
        for (i, page) in pack.tail.iter().enumerate() {
            assert_eq!(page.len(), vt::PAGE_BYTES);
            anyhow::ensure!(pack.read(vt::FINE + i)?.as_slice() == page.as_slice(),
                "pinned page {i} differs from the opened pack");
        }
        // Exercise digest-checked fine reads at both corners of each finer
        // level. Startup alone certifies neither those reads nor GPU demand.
        for mip in 0..vt::TAIL {
            let last = (vt::SIDE >> mip) / vt::TILE - 1;
            for xy in [0, last] {
                let id = vt::page_id(mip, xy, xy).unwrap();
                assert!(id < vt::FINE);
                assert_eq!(pack.read(id)?.len(), vt::PAGE_BYTES);
            }
        }
        assert!(pack.read(vt::PAGES).is_err());
        Ok(())
    }

    #[test]
    fn play_material_prefetch_accepts_only_real_ready_sources() {
        use eo_render::cc0::{LayerSource, LayerStatus};
        let complete = serde_json::json!({"on": true, "all_sources_loaded": true});
        let fallback = serde_json::json!({"on": true, "all_sources_loaded": false});
        assert!(verify_cc0(&complete, true, false, false, false).is_ok());
        assert!(verify_cc0(&complete, true, true, true, true).is_ok());
        assert!(verify_cc0(&fallback, true, true, true, true).is_err());
        assert!(verify_cc0(&serde_json::json!({"on": true}), true, false, true, false).is_err());
        assert!(verify_cc0(&complete, false, false, true, false).is_err());
        assert!(verify_cc0(&complete, true, true, false, true).is_err());
        assert!(verify_cc0(&complete, true, true, true, false).is_err());
        assert!(layer_ready(LayerStatus::full(4096), 4096, false));
        assert!(!layer_ready(LayerStatus::full(2048), 4096, false));
        let page = LayerStatus { source: LayerSource::Virtual, resolution: Some(128) };
        assert!(layer_ready(page, 4096, true));
        assert!(!layer_ready(page, 4096, false));
        assert!(!layer_ready(LayerStatus { source: LayerSource::VirtualPinnedOnly, ..page }, 4096, true));
        assert!(!layer_ready(LayerStatus::default(), 4096, false));
        assert!(!layer_ready(LayerStatus { source: LayerSource::Neutral, resolution: None }, 4096, false));
        assert!(!layer_ready(LayerStatus::stream_tail(4096), 4096, false));
    }

    #[test]
    fn play_material_prefetch_stall_and_ceiling_are_independent() {
        let begin = Instant::now();
        let mut state = State::from_start(begin, begin, true, true, "test");
        assert!(state.timeout(begin + PREFETCH_STALL - Duration::from_secs(1)).is_none());
        assert_eq!(state.timeout(begin + PREFETCH_STALL), Some("180 s without material progress"));
        state.last_progress = begin + PREFETCH_CEILING - Duration::from_secs(10);
        assert!(state.timeout(begin + PREFETCH_CEILING - Duration::from_secs(1)).is_none());
        assert_eq!(state.timeout(begin + PREFETCH_CEILING), Some("420 s material prefetch ceiling"));
    }

    #[test]
    fn play_material_prefetch_spends_remaining_native_startup_budget() {
        let native = Instant::now();
        // Renderer/world plus private-car preparation already spent 390 s.
        let material = native + Duration::from_secs(390);
        let mut state = State::from_start(native, material, true, true, "test");
        let deadline = native + NATIVE_STARTUP_BUDGET;
        assert!(state.check_timeout(material).is_ok());
        // Healthy material progress cannot extend the process-wide bound.
        state.last_progress = deadline - Duration::from_secs(10);
        assert!(state.check_timeout(deadline - Duration::from_secs(1)).is_ok());
        assert_eq!(state.timeout(deadline), Some("540 s native startup budget"));
        assert!(state.check_timeout(deadline).is_err());

        // Even a newly created state may already be too late to start.
        let expired = State::from_start(native, deadline, true, true, "test");
        assert_eq!(expired.timeout(deadline), Some("540 s native startup budget"));

        // A final callback observed after the cap is ineligible, regardless
        // of subsequent progress or how little time the material stage used.
        assert!(state.check_timeout(deadline + Duration::from_secs(1)).is_err());
    }
}
