//! Streaming: the long clips (beds of ambience, rain and wind) are read from
//! disk ahead of the mixer by one worker thread into wait-free rings of
//! fixed-size chunks, one ring per stream slot. The mixer asks for a clip
//! range through the slot's request ring and reads chunks tagged with the
//! request's generation (a chunk of an earlier request is dropped).

use crate::bank::{Bank, ClipId};
use std::fs::File;
use std::io::BufReader;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

/// Samples per chunk (mono).
pub const CHUNK: usize = 512;
/// Chunks read ahead per slot: 48 x 512 = 24,576 frames, 0.56 s at 44.1 kHz.
pub const RING_CHUNKS: usize = 48;
/// Streams playing at once (beds use two each for a stereo image, plus crossfades).
pub const MAX_STREAMS: usize = 20;
/// A request that frees the slot.
pub const STOP_CLIP: ClipId = ClipId::MAX;

/// Physical dynamic NPC voice slots inside the mixer (3 concurrent active speakers
/// plus 3 fade-out tail slots so 40 ms barge-in cuts never click or starve a slot).
pub const NPC_VOICE_SLOTS: usize = 6;
/// Lock-free command ring capacity for dynamic NPC voice playback messages.
pub const VOICE_MSG_RING: usize = 64;
/// Lock-free retire ring so the audio thread never deallocates finished PCM buffers.
pub const VOICE_RETIRE_RING: usize = 64;

/// Lock-free message from `Engine` / `NpcVoiceRuntime` to `Mixer` for dynamic
/// synthesized NPC voice playback (zero mutexes, zero audio-thread allocations).
#[derive(Clone, Debug)]
pub enum VoiceSlotMsg {
    Play {
        slot: usize,
        utterance_id: u64,
        citizen_id: u32,
        pcm: Arc<[f32]>,
        sample_rate: u32,
        pos: [f32; 3],
        vel: [f32; 3],
        forward: [f32; 3],
        gain: f32,
        pitch: f32,
        street_density: f32,
        fade_in_s: f32,
    },
    Update {
        slot: usize,
        utterance_id: u64,
        pos: [f32; 3],
        vel: [f32; 3],
        forward: [f32; 3],
        gain: f32,
        street_density: f32,
    },
    Stop {
        slot: usize,
        utterance_id: u64,
        fade_out_s: f32,
    },
    StopAll {
        fade_out_s: f32,
    },
}

/// Atomic playback cursor updated by the audio mixer thread and read lock-free by
/// `NpcVoiceRuntime::active_viseme_frame` for sample-accurate 60 Hz lip-sync.
#[derive(Debug, Default)]
pub struct VoiceCursorAtomic {
    pub utterance_id: std::sync::atomic::AtomicU64,
    /// Current source sample cursor (in source PCM frames).
    pub sample_cursor: std::sync::atomic::AtomicU32,
    /// Non-zero while this slot is actively playing (not yet finished/freed).
    pub active: AtomicBool,
}

impl VoiceCursorAtomic {
    pub fn set(&self, utterance_id: u64, sample_cursor: u32, active: bool) {
        self.sample_cursor.store(sample_cursor, Ordering::Relaxed);
        self.utterance_id.store(utterance_id, Ordering::Relaxed);
        self.active.store(active, Ordering::Release);
    }

    pub fn load(&self) -> (u64, u32, bool) {
        let active = self.active.load(Ordering::Acquire);
        let id = self.utterance_id.load(Ordering::Relaxed);
        let cursor = self.sample_cursor.load(Ordering::Relaxed);
        (id, cursor, active)
    }
}

/// Engine-side endpoints for lock-free dynamic NPC voice playback.
pub struct VoiceEngineEnds {
    pub tx: rtrb::Producer<VoiceSlotMsg>,
    pub retire_rx: rtrb::Consumer<Arc<[f32]>>,
    pub cursors: Arc<[VoiceCursorAtomic; NPC_VOICE_SLOTS]>,
}

/// Mixer-side endpoints for lock-free dynamic NPC voice playback.
pub struct VoiceMixerEnds {
    pub rx: rtrb::Consumer<VoiceSlotMsg>,
    pub retire_tx: rtrb::Producer<Arc<[f32]>>,
    pub cursors: Arc<[VoiceCursorAtomic; NPC_VOICE_SLOTS]>,
}

pub fn voice_channels() -> (VoiceEngineEnds, VoiceMixerEnds) {
    let (tx, rx) = rtrb::RingBuffer::new(VOICE_MSG_RING);
    let (retire_tx, retire_rx) = rtrb::RingBuffer::new(VOICE_RETIRE_RING);
    let cursors = Arc::new(std::array::from_fn(|_| VoiceCursorAtomic::default()));
    (
        VoiceEngineEnds { tx, retire_rx, cursors: cursors.clone() },
        VoiceMixerEnds { rx, retire_tx, cursors },
    )
}

#[derive(Clone, Copy)]
pub struct Chunk {
    pub generation: u32,
    pub len: u16,
    pub last: bool,
    pub data: [f32; CHUNK],
}

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub generation: u32,
    pub clip: ClipId,
    pub start: u32,
    pub end: u32,
}

/// The mixer's ends of one slot.
pub struct SlotEnds {
    pub req: rtrb::Producer<Request>,
    pub chunks: rtrb::Consumer<Chunk>,
}

struct Reader {
    generation: u32,
    wav: hound::WavReader<BufReader<File>>,
    channels: usize,
    bits: u16,
    float: bool,
    pos: u32,
    end: u32,
}

struct WorkerSlot {
    req: rtrb::Consumer<Request>,
    chunks: rtrb::Producer<Chunk>,
    reader: Option<Reader>,
}

/// The worker's side: owns the open files.
pub struct StreamWorker {
    slots: Vec<WorkerSlot>,
    bank: Arc<OnceLock<Arc<Bank>>>,
    pub errors: u32,
}

pub fn slots(bank: Arc<OnceLock<Arc<Bank>>>) -> (Vec<SlotEnds>, StreamWorker) {
    let mut ends = Vec::with_capacity(MAX_STREAMS);
    let mut ws = Vec::with_capacity(MAX_STREAMS);
    for _ in 0..MAX_STREAMS {
        let (rp, rc) = rtrb::RingBuffer::new(8);
        let (cp, cc) = rtrb::RingBuffer::new(RING_CHUNKS);
        ends.push(SlotEnds { req: rp, chunks: cc });
        ws.push(WorkerSlot { req: rc, chunks: cp, reader: None });
    }
    (ends, StreamWorker { slots: ws, bank, errors: 0 })
}

/// Bytes the stream rings hold (for the memory report).
pub fn ring_bytes() -> usize {
    MAX_STREAMS * (RING_CHUNKS * std::mem::size_of::<Chunk>() + 8 * std::mem::size_of::<Request>())
}

impl StreamWorker {
    /// Take new requests and fill every ring as far as it goes. Returns chunks written.
    pub fn pump(&mut self) -> usize {
        let Some(bank) = self.bank.get().cloned() else { return 0 };
        let mut written = 0;
        for s in &mut self.slots {
            let mut newest = None;
            while let Ok(r) = s.req.pop() {
                newest = Some(r);
            }
            if let Some(r) = newest {
                s.reader = None;
                if r.clip != STOP_CLIP {
                    match open(&bank, r) {
                        Some(rd) => s.reader = Some(rd),
                        None => {
                            self.errors += 1;
                            // An empty last chunk tells the mixer the voice has ended.
                            let _ = s.chunks.push(Chunk { generation: r.generation, len: 0, last: true, data: [0.0; CHUNK] });
                        }
                    }
                }
            }
            while let Some(rd) = s.reader.as_mut() {
                if s.chunks.slots() == 0 {
                    break;
                }
                let mut c = Chunk { generation: rd.generation, len: 0, last: false, data: [0.0; CHUNK] };
                let want = ((rd.end - rd.pos) as usize).min(CHUNK);
                let n = read_mono(rd, &mut c.data[..want]);
                rd.pos += n as u32;
                c.len = n as u16;
                c.last = n < want || rd.pos >= rd.end;
                let done = c.last;
                let _ = s.chunks.push(c);
                written += 1;
                if done {
                    s.reader = None;
                }
            }
        }
        written
    }

    /// The worker thread: pump every 4 ms until `stop`.
    pub fn spawn(mut self, stop: Arc<AtomicBool>) -> std::thread::JoinHandle<()> {
        std::thread::Builder::new()
            .name("eo-audio-stream".into())
            .spawn(move || {
                crate::worker_started();
                while !stop.load(Ordering::Relaxed) {
                    self.pump();
                    std::thread::sleep(std::time::Duration::from_millis(4));
                }
            })
            .expect("spawn audio stream thread")
    }
}

fn open(bank: &Bank, r: Request) -> Option<Reader> {
    let clip = bank.clip(r.clip)?;
    let f = File::open(&clip.path).ok()?;
    let mut wav = hound::WavReader::new(BufReader::with_capacity(64 * 1024, f)).ok()?;
    let spec = wav.spec();
    if spec.sample_rate != clip.rate || wav.duration() != clip.frames {
        return None; // the file changed since it was verified
    }
    let end = r.end.min(clip.frames);
    let start = r.start.min(end);
    wav.seek(start).ok()?;
    Some(Reader { generation: r.generation, wav, channels: spec.channels.max(1) as usize, bits: spec.bits_per_sample, float: spec.sample_format == hound::SampleFormat::Float, pos: start, end })
}

fn read_mono(rd: &mut Reader, out: &mut [f32]) -> usize {
    let ch = rd.channels;
    let inv = 1.0 / ch as f32;
    let mut n = 0;
    macro_rules! pull {
        ($t:ty, $scale:expr) => {{
            let mut it = rd.wav.samples::<$t>();
            'frames: for o in out.iter_mut() {
                let mut acc = 0.0f32;
                for _ in 0..ch {
                    match it.next() {
                        Some(Ok(v)) => acc += v as f32 * $scale,
                        _ => break 'frames,
                    }
                }
                *o = acc * inv;
                n += 1;
            }
        }};
    }
    if rd.float {
        pull!(f32, 1.0);
    } else if rd.bits == 16 {
        pull!(i16, 1.0 / 32768.0);
    } else {
        let s = 1.0 / (1u64 << (rd.bits - 1)) as f32;
        pull!(i32, s);
    }
    n
}
