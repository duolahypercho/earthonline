//! One bounded, asynchronous read of the played draw. This never submits
//! commands, waits on the device or launches another view.
use super::*;
use std::sync::mpsc;

pub struct Readback {
    buffer: wgpu::Buffer,
    done: mpsc::Receiver<bool>,
    scene: usize,
    pages: u32,
    before: Stamp,
    after: Stamp,
    sample: Value,
}

impl Candidate<'_> {
    /// Must run directly after the sampled draw, on its own encoder.
    pub fn record_live(
        self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
    ) -> Result<Readback> {
        ensure!(
            enabled(),
            "Launch with --devlogs and EO_LUMEN_EVIDENCE=1 for GPU samples"
        );
        ensure!(
            self.before_draw.same_view(self.after_draw)
                && self.after_draw == submissions::Snapshot::capture(self.renderer)
                && self.after == stamp(self.renderer),
            "Render view changed"
        );
        let reason = status(self.before, self.after);
        ensure!(reason == "recorded", "{}", reason.replace('_', " "));
        let scene = self.renderer.view_rt_scene().unwrap();
        let cache = scene.surface_cache.as_ref().unwrap();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Lumen inspector counters"),
            size: COUNTER_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        ensure!(
            scene.lumen_surface_cache_counters(enc, &buffer, 0),
            "Card capture unavailable"
        );
        let (tx, done) = mpsc::sync_channel(1);
        enc.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
        let sample = json!({
            "frame":self.frame, "regional":self.renderer.planet_scene().is_some(),
            "submissions":self.before_draw.report(self.after_draw, self.frame),
            "cards":cache.stats()
        });
        Ok(Readback {
            buffer,
            done,
            sample,
            scene: std::ptr::from_ref(scene) as usize,
            pages: cache.page_count(),
            before: self.before.unwrap(),
            after: self.after.unwrap(),
        })
    }
}

impl Readback {
    pub fn try_read(&self, renderer: &Renderer) -> Result<Option<Value>> {
        match self.done.try_recv() {
            Ok(true) => (),
            Err(mpsc::TryRecvError::Empty) => return Ok(None),
            _ => anyhow::bail!("Card counter readback failed"),
        }
        let scene = renderer
            .view_rt_scene()
            .filter(|s| std::ptr::from_ref(*s) as usize == self.scene)
            .ok_or_else(|| anyhow::anyhow!("Trace scene changed before readback"))?;
        let cache = scene
            .surface_cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Card cache detached"))?;
        let bytes = self.buffer.slice(..).get_mapped_range()?;
        let words = validate_copy(&bytes, self.pages, self.before, self.after)?;
        // Only the counters come from the delayed read. Keep the captured
        // frame's metadata even if the camera has advanced to a new tile.
        let report = cache.shot_report(&bytes);
        let mut sample = self.sample.clone();
        sample["counters"] = report["counters"].clone();
        sample["final_gather"] = report["final_gather"].clone();
        sample["radiosity"] = report["radiosity"]["counts"].clone();
        sample["radiance"] = report["radiance_cache"].clone();
        sample["gi_card_matches"] = (words[8] - words[34]).into();
        drop(bytes);
        self.buffer.unmap();
        Ok(Some(sample))
    }
}
