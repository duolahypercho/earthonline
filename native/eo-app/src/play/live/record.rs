//! One bounded readback pool and one encoder per running game. Waiting
//! sessions pin immutable versions, never another camera or simulation.
mod encode;
#[cfg(test)]
mod tests;

use super::*;
use encode::{Encoder, Packet};
use eo_render::reload::{Output, Version};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

const FPS: u32 = 60;
const LIMIT: usize = 48;
const TURN_LIMIT: Duration = Duration::from_secs(60);

#[derive(Debug, Deserialize, Copy, Clone, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Operation {
    Start,
    Status,
    Stop,
    Cancel,
}

#[derive(Debug, Deserialize, Copy, Clone, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub(super) enum Source {
    #[default]
    Preview,
    Window,
}

#[derive(Debug, Deserialize, Copy, Clone, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    #[default]
    Live,
    Step,
}

struct Ticket {
    actor: String,
    path: PathBuf,
    private: Option<(Arc<Version>, u64, String)>,
    mode: Mode,
    limit: u32,
}

impl Ticket {
    fn info(&self, state: &str) -> Value {
        json!({"state":state,"id":self.path.file_stem().and_then(|s|s.to_str()),
            "source":if self.private.is_some() {"preview"} else {"window"},
            "generation":self.private.as_ref().map(|v|v.1),
            "source_sha256":self.private.as_ref().map(|v| &v.2),
            "mode":if self.mode==Mode::Step {"step"} else {"live"},
            "fps":FPS,"requested_frames":self.limit})
    }
}

struct Capture {
    ticket: Ticket,
    encoder: Option<Encoder>,
    target: Option<wgpu::Texture>,
    scratch: Arc<eo_render::reload::Scratch>,
    size: Option<(u32, u32, wgpu::TextureFormat)>,
    free: Vec<wgpu::Buffer>,
    in_flight: usize,
    capacity: usize,
    admitted: Instant,
    started: Option<Instant>,
    stall: Option<Instant>,
    end: Option<Instant>,
    slot: Option<u32>,
    frames: u32,
    copied: u32,
    skipped: u32,
    error: Option<String>,
}

fn due(mode: Mode, frames: u32, elapsed: Duration, limit: u32) -> Option<u32> {
    if frames >= limit {
        return None;
    }
    if mode == Mode::Step {
        return Some(frames);
    }
    let slot = ((elapsed.as_nanos() * u128::from(FPS) + 500_000_000) / 1_000_000_000)
        .min(u128::from(limit)) as u32;
    (frames <= slot).then_some(slot)
}

impl Capture {
    fn new(ticket: Ticket) -> Self {
        Self {
            ticket,
            encoder: None,
            target: None,
            scratch: Arc::default(),
            size: None,
            free: vec![],
            in_flight: 0,
            capacity: 1,
            admitted: Instant::now(),
            started: None,
            stall: None,
            end: None,
            slot: None,
            frames: 0,
            copied: 0,
            skipped: 0,
            error: None,
        }
    }

    fn info(&self, state: &str) -> Value {
        let mut data = self.ticket.info(state);
        data["frames"] = json!(self.frames);
        data["captured_frames"] = json!(self.copied);
        data["repeated_frames"] = json!(self.frames.saturating_sub(self.copied));
        data["backpressure_skips"] = json!(self.skipped);
        data["duration_seconds"] = json!(self.frames as f64 / FPS as f64);
        data["capture_ms"] = json!(self.started.map(|s| {
            self.end
                .unwrap_or_else(Instant::now)
                .duration_since(s)
                .as_millis()
        }));
        data["size"] = json!(
            self.size
                .map(|(w, h, _)| [w.next_multiple_of(2), h.next_multiple_of(2)])
        );
        if let Some(e) = &self.error {
            data["error"] = json!(e);
        }
        if state == "ready" {
            data["path"] = json!(self.ticket.path);
        }
        data
    }

    fn fail(&mut self, e: impl std::fmt::Display) {
        self.slot = None;
        self.error = Some(e.to_string());
        self.end = Some(Instant::now());
        if let Some(encoder) = &self.encoder {
            encoder.process.cancel();
        }
    }

    fn finish(&mut self, frames: u32) {
        self.slot = None;
        if self.end.is_some() {
            return;
        }
        if let Some(encoder) = &self.encoder {
            self.frames = frames;
            let _ = encoder.input.send(Packet::Finish(frames));
            self.end = Some(Instant::now());
        } else {
            self.fail("recording stopped before the first frame");
        }
    }

    fn done(&mut self) -> bool {
        if self.error.is_some() {
            return true;
        }
        match self.encoder.as_ref().map(|enc| enc.result.try_recv()) {
            Some(Ok(Ok(()))) => return true,
            Some(Ok(Err(e))) => {
                self.fail(format!("{e:#}"));
                return true;
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.fail("encoder disconnected");
                return true;
            }
            Some(Err(mpsc::TryRecvError::Empty)) | None => {}
        }
        if self.admitted.elapsed() >= TURN_LIMIT {
            self.fail("recording exceeded its 60-second live turn");
            return true;
        }
        false
    }

    fn check_unconsumed_slot(&mut self) -> bool {
        if self.slot.take().is_some() && self.end.is_none() && self.ticket.mode == Mode::Step {
            self.fail("step recording missed a frame before capture");
            return true;
        }
        false
    }

    fn prepare(&mut self, d: &wgpu::Device, dt: f64, frozen: bool) -> Option<f64> {
        if self.check_unconsumed_slot() {
            return Some(dt);
        }
        if self.end.is_some() {
            return Some(dt);
        }
        if frozen && (self.ticket.private.is_some() || self.ticket.mode == Mode::Step) {
            self.fail("recording interrupted by pause or photo mode");
            return Some(dt);
        }
        let elapsed = self.started.map(|t| t.elapsed()).unwrap_or_default();
        let Some(n) = due(self.ticket.mode, self.frames, elapsed, self.ticket.limit) else {
            return Some(dt);
        };
        if n == self.ticket.limit {
            self.finish(n);
            return Some(dt);
        }
        if let Some(enc) = &self.encoder {
            if self.in_flight == self.capacity {
                let _ = d.poll(wgpu::PollType::Poll);
            }
            for buf in enc.recycled.try_iter() {
                self.free.push(buf);
                self.in_flight -= 1;
            }
        }
        if self.in_flight == self.capacity {
            if self.ticket.mode == Mode::Live {
                self.skipped += 1;
                return Some(dt);
            }
            // Let the event loop service input and GPU callbacks. Don't advance
            // the clock if there isn't a destination for the next exact frame.
            if self.stall.get_or_insert_with(Instant::now).elapsed() > Duration::from_secs(5) {
                self.fail("encoder stalled");
                return Some(dt);
            }
            return None;
        }
        self.stall = None;
        self.slot = Some(n);
        self.started.get_or_insert_with(Instant::now);
        Some(if self.ticket.mode == Mode::Step {
            1. / FPS as f64
        } else {
            dt
        })
    }

    fn output(&mut self, d: &wgpu::Device, view: &wgpu::TextureView) -> Option<Output> {
        self.slot?;
        let surface = view.texture();
        let shape = (surface.width(), surface.height(), surface.format());
        if self.size.is_some_and(|size| size != shape) {
            self.fail("viewport changed during recording, retry at a stable size");
            return None;
        }
        self.size = Some(shape);
        let (version, _, _) = self.ticket.private.as_ref()?;
        let tex = self
            .target
            .get_or_insert_with(|| hot::private_target(d, surface));
        Some(Output {
            measurement: None,
            version: version.clone(),
            view: tex.create_view(&Default::default()),
            scratch: self.scratch.clone(),
        })
    }

    fn copy(
        &mut self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        surface: &wgpu::Texture,
    ) -> Result<()> {
        let Some(n) = self.slot.take() else {
            return Ok(());
        };
        let tex = if self.ticket.private.is_some() {
            self.target
                .as_ref()
                .context("missing private recording target")?
        } else {
            surface
        };
        let frame = frame::Readback::copy(d, enc, tex, self.free.pop())?;
        if self.encoder.is_none() {
            let bytes = ((tex.width() * 4).next_multiple_of(256) as usize) * tex.height() as usize;
            self.capacity = (192 * 1024 * 1024 / bytes).clamp(3, 8);
            self.encoder = Some(Encoder::start(
                self.ticket.path.clone(),
                tex.width(),
                tex.height(),
                tex.format().remove_srgb_suffix() == wgpu::TextureFormat::Bgra8Unorm,
            )?);
        }
        self.encoder
            .as_ref()
            .unwrap()
            .input
            .send(Packet::Frame(n, frame))
            .map_err(|_| anyhow::anyhow!("recording encoder stopped"))?;
        self.in_flight += 1;
        self.copied += 1;
        self.frames = n + 1;
        if self.frames == self.ticket.limit {
            self.finish(self.frames);
        }
        Ok(())
    }
}

pub(super) struct Recorder {
    root: PathBuf,
    pub(super) allow_step: bool,
    queue: VecDeque<Ticket>,
    active: Option<Capture>,
    // Cancelling drops the frame channel immediately, but the worker may
    // still be writing to FFmpeg. Wait for cleanup before the next job.
    draining: Option<mpsc::Receiver<Result<()>>>,
    next_admission: Instant,
    results: VecDeque<(String, Value)>,
    serial: u64,
}

impl Recorder {
    pub(super) fn busy(&self) -> bool {
        self.active.is_some()
    }

    pub(super) fn has_pending(&self) -> bool {
        self.busy() || !self.queue.is_empty() || self.draining.is_some()
    }

    pub(super) fn new(home: PathBuf, allow_step: bool) -> Self {
        Self {
            root: home.join("recordings"),
            allow_step,
            queue: VecDeque::new(),
            active: None,
            draining: None,
            next_admission: Instant::now(),
            results: VecDeque::new(),
            serial: 0,
        }
    }

    fn store(&mut self, actor: String, result: Value) {
        self.results.retain(|(a, _)| a != &actor);
        self.results.push_back((actor, result));
        if self.results.len() > 128 {
            self.results.pop_front();
        }
    }

    fn retire(&mut self, state: &str) {
        let Some(c) = self.active.take() else { return };
        let data = c.info(state);
        if state != "ready" {
            self.draining = c.encoder.map(|encoder| {
                encoder.process.cancel();
                encoder.result
            });
        }
        self.store(c.ticket.actor, data);
    }

    fn advance_queue(&mut self) {
        if let Some(rx) = &self.draining {
            if matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)) {
                return;
            }
            self.draining = None;
        }
        if self.active.is_none() && Instant::now() >= self.next_admission {
            self.active = self.queue.pop_front().map(Capture::new);
        }
    }

    pub(super) fn command(
        &mut self,
        actor: &str,
        op: Operation,
        source: Option<Source>,
        mode: Option<Mode>,
        seconds: Option<u32>,
        generation: Option<u64>,
        previews: Option<&hot::Previews>,
    ) -> Result<Value> {
        let queued = self.queue.iter().position(|t| t.actor == actor);
        let active = self.active.as_mut().filter(|c| c.ticket.actor == actor);
        if op == Operation::Start {
            ensure!(
                active.is_none() && queued.is_none(),
                "session already has a recording"
            );
            ensure!(
                self.queue.len() + usize::from(self.active.is_some()) < LIMIT,
                "recording queue full"
            );
            let seconds = seconds.unwrap_or(5);
            ensure!((1..=30).contains(&seconds), "record 1 to 30 seconds");
            let mode = mode.unwrap_or_default();
            ensure!(
                mode != Mode::Step || self.allow_step,
                "step mode requires a host launched with --allow-record-step before --play"
            );
            let private = match source.unwrap_or_default() {
                Source::Preview => Some(
                    previews
                        .context("private previews disabled")?
                        .pin(actor, generation)?,
                ),
                Source::Window => {
                    ensure!(
                        generation.is_none(),
                        "window recording has no private generation"
                    );
                    None
                }
            };
            self.serial += 1;
            let stamp = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)?
                .as_nanos();
            let path = self.root.join(format!("{stamp:x}-{:x}.mp4", self.serial));
            self.queue.push_back(Ticket {
                actor: actor.into(),
                path,
                private,
                mode,
                limit: seconds * FPS,
            });
            return self.status(actor);
        }
        if op == Operation::Stop || op == Operation::Cancel {
            if let Some(i) = queued {
                let ticket = self.queue.remove(i).unwrap();
                self.store(ticket.actor.clone(), ticket.info("cancelled"));
            } else if let Some(c) = active {
                if op == Operation::Cancel && c.end.is_none() {
                    self.retire("cancelled");
                } else {
                    c.finish(c.frames);
                }
            }
        }
        self.status(actor)
    }

    fn status(&self, actor: &str) -> Result<Value> {
        if let Some(c) = self.active.as_ref().filter(|c| c.ticket.actor == actor) {
            return Ok(c.info(if c.error.is_some() {
                "error"
            } else if c.end.is_some() {
                "encoding"
            } else {
                "recording"
            }));
        }
        if let Some((i, t)) = self
            .queue
            .iter()
            .enumerate()
            .find(|(_, t)| t.actor == actor)
        {
            let mut data = t.info("queued");
            data["ahead"] = json!(i + usize::from(self.active.is_some()));
            return Ok(data);
        }
        self.results
            .iter()
            .find(|(a, _)| a == actor)
            .map(|(_, v)| v.clone())
            .context("call earth_record_start in this session first")
    }

    pub(super) fn prepare(&mut self, d: &wgpu::Device, dt: f64, frozen: bool) -> Option<f64> {
        if self.active.as_mut().is_some_and(Capture::done) {
            let failed = self.active.as_ref().is_some_and(|c| c.error.is_some());
            self.retire(if failed { "error" } else { "ready" });
            // Let the frame loop admit a waiting A/B job during this gap.
            self.next_admission = Instant::now() + Duration::from_secs(1);
            return Some(dt);
        }
        self.advance_queue();
        match &mut self.active {
            Some(c) => c.prepare(d, dt, frozen),
            None => Some(dt),
        }
    }

    pub(super) fn interrupted(&mut self) {
        let Some(c) = &mut self.active else { return };
        if c.end.is_some() {
            return;
        }
        if c.ticket.mode == Mode::Step {
            c.fail("surface unavailable during frame-step recording");
        } else if c.copied == 0 {
            // Live time starts on the first successful surface acquisition.
            c.started = None;
        }
    }

    pub(super) fn output(&mut self, d: &wgpu::Device, view: &wgpu::TextureView) -> Option<Output> {
        self.active.as_mut()?.output(d, view)
    }

    pub(super) fn copy(
        &mut self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        surface: &wgpu::Texture,
    ) {
        if let Some(c) = &mut self.active
            && let Err(e) = c.copy(d, enc, surface)
        {
            c.fail(e);
        }
    }
}
