//! (`--split-finish`, opt-in) A frame's command buffers finished in parallel.
//!
//! wgpu 30 records a pass cheaply and does the real work of a command buffer
//! (validation, state tracking and the backend's encoding) in
//! `CommandEncoder::finish`: on the hyper play look about 2 ms of the frame's
//! CPU, all on the render thread. With a pool attached and a frame armed
//! (`Renderer::arm_split_finish`), the renderer cuts its frame encoder at a few
//! pass boundaries (`Renderer::cut_frame`): each part goes to a worker that
//! finishes it while the render thread records the next, and
//! `Renderer::finish_frame` hands back every part in its order with the last
//! one finished in place. The same commands are submitted in the same order
//! (wgpu checks resource states, memory initialisation and acceleration
//! structure builds at submit, command buffer by command buffer), so the
//! pictures are the same. It frees about 1.1 ms of render-thread CPU on the
//! hyper play look, but the workers' parallel CPU work slows the GPU (wall
//! +0.07 to +0.49 ms measured on street_walk, kit_street and city_overview),
//! so it stays off unless `--split-finish` is given.
//!
//! With `--settled-uniforms` the backend picks a pipeline by the values the uniform
//! buffers hold when it encodes. The render thread still writes some after the first
//! cut, so the parts wait and go to the workers together in `take`, after every write.
//!
//! `EO_FINISH_STAMPS=<file>` writes one line a part a frame: frame, part (in order; `last`
//! and `take` are the render thread's), the cut's bit, thread, and in µs since the first
//! line when the part was handed over, begun and finished.
//!
//! Without a pool, or with the frame not armed, nothing is cut and the frame is
//! one command buffer as before (every encode call site that does not arm).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};

struct Job {
    part: wgpu::CommandEncoder,
    back: mpsc::SyncSender<wgpu::CommandBuffer>,
    /// With `EO_FINISH_STAMPS`: (its place in the frame, the cut's bit, when handed over).
    stamp: Option<(usize, u32, u64)>,
}

/// The file of `EO_FINISH_STAMPS`, and the lines of the frame in progress.
struct Stamps {
    file: Mutex<std::fs::File>,
    lines: Mutex<String>,
    frame: AtomicUsize,
    from: std::time::Instant,
}

fn stamps() -> Option<&'static Stamps> {
    static STAMPS: std::sync::OnceLock<Option<Stamps>> = std::sync::OnceLock::new();
    STAMPS
        .get_or_init(|| {
            let path = std::env::var_os("EO_FINISH_STAMPS")?;
            match std::fs::File::create(&path) {
                Ok(file) => Some(Stamps { file: Mutex::new(file), lines: Mutex::default(), frame: AtomicUsize::new(0), from: std::time::Instant::now() }),
                Err(e) => {
                    eprintln!("EO_FINISH_STAMPS: {e}");
                    None
                }
            }
        })
        .as_ref()
}

impl Stamps {
    fn now(&self) -> u64 {
        self.from.elapsed().as_micros() as u64
    }

    /// A part that ran on this thread from `begun` until now.
    fn line(&self, part: &str, place: u32, handed: u64, begun: u64) {
        use std::fmt::Write as _;
        let end = self.now();
        let thread = std::thread::current();
        let _ = writeln!(self.lines.lock().unwrap(), "{}\t{part}\t{place}\t{}\t{handed}\t{begun}\t{end}", self.frame.load(Ordering::Relaxed), thread.name().unwrap_or("?"));
    }

    /// The frame is over: its lines go to the file.
    fn flush(&self) {
        use std::io::Write as _;
        let lines = std::mem::take(&mut *self.lines.lock().unwrap());
        let _ = self.file.lock().unwrap().write_all(lines.as_bytes());
        self.frame.fetch_add(1, Ordering::Relaxed);
    }
}

fn finish(job: Job) {
    let begun = job.stamp.and_then(|_| stamps()).map(Stamps::now);
    let buffer = job.part.finish();
    if let (Some((index, place, handed)), Some(begun), Some(s)) = (job.stamp, begun, stamps()) {
        // (before the buffer goes back, so that the frame's flush has the line)
        s.line(&index.to_string(), place, handed, begun);
    }
    let _ = job.back.send(buffer);
}

/// Workers that finish the parts of a frame's command buffer.
pub struct FinishPool {
    device: wgpu::Device,
    workers: Vec<mpsc::Sender<Job>>,
    next: AtomicUsize,
    armed: AtomicBool,
    /// Where the armed frame is cut (`at`).
    cuts: AtomicU32,
    /// The cut parts of the armed frame, in their order.
    pending: Mutex<Vec<mpsc::Receiver<wgpu::CommandBuffer>>>,
    /// Parts that wait for `take`, in their order (`hold`).
    held: Mutex<Vec<Job>>,
    hold: AtomicBool,
    /// The bit of the cut in hand (`cuts_at`), for the stamps.
    place: AtomicU32,
}

/// The places a frame can be cut at (`Renderer::cut_frame`), as bits.
pub mod at {
    /// after the culls, shadows, probes and lights
    pub const LIGHTS: u32 = 1;
    /// after the opaque city, the traced light and the rest of the city
    pub const CITY: u32 = 1 << 1;
    /// after the water and the wires
    pub const WATER: u32 = 1 << 2;
    /// before the second cull, with the city's early pass done
    pub const EARLY: u32 = 1 << 3;
    /// before the traced light, with the opaque city done
    pub const OPAQUE: u32 = 1 << 4;
    /// after the traced light and its composite
    pub const TRACED: u32 = 1 << 5;
    /// before the virtual sun pages, with the culls and the sun's cascades done
    pub const CASCADES: u32 = 1 << 6;
    /// after the virtual sun pages
    pub const PAGES: u32 = 1 << 7;
    pub const ALL: u32 = (1 << 8) - 1;
}

/// The cuts of `--split-finish`; the lab toggle `split_cuts` chooses others.
pub const CUTS: u32 = at::LIGHTS | at::CITY | at::WATER;

/// Worker threads a pool starts: one per place a frame can be cut at, so every
/// part of a frame finishes at once.
pub const WORKERS: usize = at::ALL.count_ones() as usize;

impl FinishPool {
    /// A pool of `workers` threads (at least one) that finish encoders made on `device`.
    pub fn new(device: &wgpu::Device, workers: usize) -> Self {
        let workers = (0..workers.max(1))
            .map(|i| {
                let (tx, rx) = mpsc::channel::<Job>();
                std::thread::Builder::new()
                    .name(format!("eo-finish-{i}"))
                    .spawn(move || {
                        // the frame waits for these parts as it would for its own finish.
                        crate::hitch::raise_render_thread();
                        while let Ok(job) = rx.recv() {
                            finish(job);
                        }
                    })
                    .expect("spawn a command buffer finish worker");
                tx
            })
            .collect();
        Self { device: device.clone(), workers, next: AtomicUsize::new(0), armed: AtomicBool::new(false), cuts: AtomicU32::new(CUTS), pending: Mutex::new(Vec::new()), held: Mutex::new(Vec::new()), hold: AtomicBool::new(false), place: AtomicU32::new(0) }
    }

    /// Cut the next frame's encoder (until `take`). Parts a frame left behind
    /// (armed, then never taken) are dropped, never submitted with a later frame.
    pub fn arm(&self) {
        drop(std::mem::take(&mut *self.pending.lock().unwrap()));
        drop(std::mem::take(&mut *self.held.lock().unwrap()));
        self.armed.store(true, Ordering::Relaxed);
    }

    pub fn armed(&self) -> bool {
        self.armed.load(Ordering::Relaxed)
    }

    /// Where to cut the armed frame. None: it stays one command buffer.
    pub fn set_cuts(&self, cuts: u32) {
        self.cuts.store(cuts, Ordering::Relaxed);
    }

    pub fn cuts_at(&self, place: u32) -> bool {
        let cuts = self.armed() && self.cuts.load(Ordering::Relaxed) & place != 0;
        if cuts {
            self.place.store(place, Ordering::Relaxed);
        }
        cuts
    }

    /// Keep the armed frame's parts until `take`: no worker encodes while the frame still writes.
    pub fn set_hold(&self, hold: bool) {
        self.hold.store(hold, Ordering::Relaxed);
    }

    /// Send what `enc` recorded so far to a worker and leave a fresh encoder in its place.
    pub fn cut(&self, enc: &mut wgpu::CommandEncoder) {
        let part = std::mem::replace(enc, self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame-part") }));
        let (back, rx) = mpsc::sync_channel(1);
        let mut pending = self.pending.lock().unwrap();
        let stamp = stamps().map(|s| (pending.len(), self.place.load(Ordering::Relaxed), s.now()));
        pending.push(rx);
        drop(pending);
        let job = Job { part, back, stamp };
        if self.hold.load(Ordering::Relaxed) {
            self.held.lock().unwrap().push(job);
        } else {
            self.send(job);
        }
    }

    fn send(&self, job: Job) {
        let k = self.next.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        // (a worker that is gone: finish the part here; its place in `pending` is kept)
        if let Err(mpsc::SendError(job)) = self.workers[k].send(job) {
            finish(job);
        }
    }

    /// Append already-finished command buffers in submission order when armed
    /// (used by passes such as MetalFX that must finish/split the encoder mid-frame).
    pub fn push_ready(&self, cbs: impl IntoIterator<Item = wgpu::CommandBuffer>) {
        let mut pending = self.pending.lock().unwrap();
        for cb in cbs {
            let (back, rx) = mpsc::sync_channel(1);
            let _ = back.send(cb);
            pending.push(rx);
        }
    }

    /// Disarm, finish `last` here while the workers finish theirs, and return
    /// every part in its order, `last` at the end.
    pub fn take(&self, last: wgpu::CommandEncoder) -> Vec<wgpu::CommandBuffer> {
        self.armed.store(false, Ordering::Relaxed);
        let taken = stamps().map(Stamps::now);
        let held = std::mem::take(&mut *self.held.lock().unwrap());
        held.into_iter().for_each(|mut job| {
            // a held part is handed over now, not where it was cut
            if let (Some(stamp), Some(s)) = (&mut job.stamp, stamps()) {
                stamp.2 = s.now();
            }
            self.send(job)
        });
        let begun = stamps().map(Stamps::now);
        let last = last.finish();
        if let (Some(s), Some(begun)) = (stamps(), begun) {
            s.line("last", 0, begun, begun);
        }
        let parts = std::mem::take(&mut *self.pending.lock().unwrap());
        let mut out: Vec<wgpu::CommandBuffer> = parts.into_iter().map(|rx| rx.recv().expect("a finish worker stopped")).collect();
        out.push(last);
        if let (Some(s), Some(taken)) = (stamps(), taken) {
            s.line("take", 0, taken, taken);
            s.flush();
        }
        out
    }
}
