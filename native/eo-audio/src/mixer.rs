//! The real-time mixer. It runs on the audio thread (the device callback, the
//! null output's thread, or the offline renderer) and never allocates, locks
//! or blocks there: commands arrive through a wait-free ring, stream chunks
//! through one ring per stream slot, and its counters leave through atomics.
//!
//! Model: up to `MAX_EMITTERS` playing sources ("emitters"); every 256 frames
//! the `MAX_VOICES` most audible (level estimate x 4^priority, with hysteresis)
//! are mixed, the rest run virtual (their playheads advance, so a loop comes
//! back in phase and a one-shot ends on time). Each mixed voice: 4-point
//! Hermite resampling (pitch x Doppler x source rate / output rate), a
//! one-pole high cut (air, rear, and the caller's muffle), equal-power pan,
//! gains ramped every 64 frames. Buses scale their voices; the master runs a
//! peak limiter at -0.9 dBFS.

use crate::bank::{Bank, ClipId};
use crate::car;
use crate::crash::{self, Blow};
use crate::spatial::{self, Falloff, Listener};
use crate::stream::{self, Chunk, NPC_VOICE_SLOTS, Request, SlotEnds, VoiceMixerEnds, VoiceSlotMsg};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub const MAX_EMITTERS: usize = 384;
pub const MAX_VOICES: usize = 64;
/// Frames between parameter steps (gains, rate and filter ramp across them).
pub const STEP: usize = 64;
/// Steps between voice selections.
const SELECT_EVERY: u32 = 4;
const MAP: usize = 1024;
const NO_SLOT: u16 = u16::MAX;
/// Stream read window per slot (frames kept around the playhead).
const WIN: usize = 4096;
/// Ground-reflection comb delay ring size per emitter slot (power of two).
const COMB_LEN: usize = 64;
/// Fixed ITD binaural delay ring per NPC voice slot (power of two, ~1.33 ms at 48 kHz).
const VOICE_ITD_LEN: usize = 64;
/// Fixed outdoor street-canyon early-reflection ring per NPC voice slot (~42.6 ms at 48 kHz).
const VOICE_REFL_LEN: usize = 2048;
/// Nominal dry tire-on-asphalt contact frequency at `rate = 1.0`, Hz.
const TIRE_CONTACT_HZ: f32 = 920.0;
/// `lowpass_hz` above which wet-road spray (> 2.5 kHz) blends in, Hz.
const TIRE_WET_START_HZ: f32 = 2_600.0;
const TIRE_WET_SPAN_HZ: f32 = 3_800.0;
/// Output scalar calibrating `Source::Noise` at `gain = 1.0`, `rate = 1.0`, dry
/// (`lp = 2.3 kHz`) to the bank's -24 LUFS loop loudness target.
const TIRE_REF_SCALE: f32 = 0.150;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Bus {
    Ambience = 0,
    Traffic = 1,
    Footsteps = 2,
    Effects = 3,
    Ui = 4,
    Radio = 5,
}
pub const BUSES: usize = 6;
pub const BUS_NAMES: [&str; BUSES] = ["ambience", "traffic", "footsteps", "effects", "ui", "radio"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    /// A clip range: frames `[start, start + len)` (`len` 0: to the end). With
    /// `looping`, the clip's own loop region (else the whole range with a 60 ms
    /// crossfade) repeats until stopped.
    Clip { clip: ClipId, start: u32, len: u32, looping: bool },
    /// Physical rubber-tire-on-asphalt noise (calibrated to the bank's -24 LUFS loop target):
    /// Doppler-shifted toroidal air-cavity resonance, multi-pitch tread-block rolling whir,
    /// dry aggregate contact grain, front/rear axle seam micro-thumps, ground-reflection comb
    /// sweep, and bubbly wet-road spray when `lowpass_hz` opens past dry asphalt (> 2.6 kHz).
    Noise { seed: u32 },
    /// (`--crash-sound`) A car's crash, once, from its blow (crash.rs).
    Crash(Blow),
    /// (`--crash-sound`) A body scraping along until stopped; `pitch` follows its speed.
    Scrape { seed: u32 },
    /// (`--car-sound`) One emitter of the player's car (car.rs), until stopped. There is one car.
    Car(car::Part),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spatial {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub falloff: Falloff,
    /// Doppler scale (1 physical, 0 none).
    pub doppler: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Play {
    pub source: Source,
    pub bus: Bus,
    /// 0 (first to go virtual) ..= 7 (never, while it is audible).
    pub priority: u8,
    pub gain: f32,
    pub pitch: f32,
    /// 2D sources: -1 left .. 1 right.
    pub pan: f32,
    pub spatial: Option<Spatial>,
    pub fade_in_s: f32,
    /// High cut, Hz (20 kHz: open).
    pub lowpass_hz: f32,
}

impl Play {
    pub fn clip(clip: ClipId, bus: Bus) -> Self {
        Play { source: Source::Clip { clip, start: 0, len: 0, looping: false }, bus, priority: 3, gain: 1.0, pitch: 1.0, pan: 0.0, spatial: None, fade_in_s: 0.0, lowpass_hz: 20_000.0 }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Cmd {
    Play { id: u32, p: Play },
    /// A 3D source moved (and its level, pitch and cut).
    Update { id: u32, pos: [f32; 3], vel: [f32; 3], gain: f32, pitch: f32, lowpass_hz: f32 },
    /// A 2D source's level, pitch and pan.
    Set { id: u32, gain: f32, pitch: f32, pan: f32 },
    Stop { id: u32, fade_s: f32 },
    Listener(Listener),
    Bus { bus: Bus, gain: f32 },
    /// A bus's high cut, Hz, over its sources' own (infinite: none).
    BusCut { bus: Bus, hz: f32 },
    Master(f32),
    StopAll { fade_s: f32 },
    StopAllExcept { bus: Bus, fade_s: f32 },
    /// What the crashes and scrapes played after it are made from.
    Tone(crash::Tone),
    /// (`--car-sound`) Everything but the crashes at `to` of its level for `hold_s`, then back over `back_s`.
    Duck { to: f32, hold_s: f32, back_s: f32 },
    /// (`--car-sound`) What the player's car is doing, what kind it is, and what just happened.
    Car(car::CarState),
    CarSet(car::SoundSet),
    CarShot(car::Shot),
}

/// What the audio thread reports (read from any thread).
#[derive(Default, Debug)]
pub struct Stats {
    pub mixed: AtomicU32,
    pub active: AtomicU32,
    pub virtual_: AtomicU32,
    pub max_mixed: AtomicU32,
    pub max_active: AtomicU32,
    pub frames: AtomicU64,
    /// Audio-thread time spent mixing, ns, summed.
    pub render_ns: AtomicU64,
    pub underruns: AtomicU32,
    /// Frames the limiter held more than 1 dB down.
    pub limited_frames: AtomicU64,
    /// Peak output (x 1e6) since the last read of `take_peak`.
    pub peak_micro: AtomicU32,
    pub dropped_cmds: AtomicU32,
    pub refused_plays: AtomicU32,
    pub streams: AtomicU32,
    pub rate: AtomicU32,
    /// Latest radio play handle in the high 32 bits, next source frame in the low
    /// 32 bits. A frame of `u32::MAX` means the handle has ended or was refused.
    /// Zero means the mixer has yet to process a radio play command.
    pub radio_transport: AtomicU64,
}

impl Stats {
    pub fn take_peak(&self) -> f32 {
        self.peak_micro.swap(0, Ordering::Relaxed) as f32 * 1e-6
    }
    /// Mixing cost as a share of real time (0.01 = 1 % of one core).
    pub fn load(&self) -> f64 {
        let f = self.frames.load(Ordering::Relaxed) as f64;
        let r = self.rate.load(Ordering::Relaxed).max(1) as f64;
        if f == 0.0 { 0.0 } else { self.render_ns.load(Ordering::Relaxed) as f64 * 1e-9 / (f / r) }
    }
}

struct Window {
    buf: Vec<f32>,
    /// Source frame of `buf[0]`.
    start: u64,
    generation: u32,
    ended: bool,
}

#[derive(Clone, Copy, Default)]
struct TireState {
    // Hollow toroidal tire air-cavity SVF (~215 Hz * rate, Doppler-shifted).
    ic1_cav: f32,
    ic2_cav: f32,
    // Staggered multi-pitch tread-block impact SVFs (~410 Hz & ~585 Hz * rate).
    ic1_tr1: f32,
    ic2_tr1: f32,
    ic1_tr2: f32,
    ic2_tr2: f32,
    // Dry rubber-asphalt contact SVF (~920 Hz * rate; HP output feeds wet spray).
    ic1_ct: f32,
    ic2_ct: f32,
    // Wet-road spray high-pass (> 2.5 kHz) and macrotexture bump state.
    z_whp: f32,
    z_bump: f32,
    // Variable-pitch tread block phase accumulators (smeared across 3 ratios).
    tread_ph1: f32,
    tread_ph2: f32,
    tread_ph3: f32,
    // Irregular pavement seam micro-thump (front axle followed by rear axle after wheelbase).
    seam_timer: f32,
    rear_axle_samp: u32,
    seam_pulse: f32,
    // Ring cursor into `Mixer::comb_bufs[slot]`.
    comb_idx: u8,
}

impl TireState {
    fn seeded(seed: u32) -> Self {
        Self {
            tread_ph1: ((seed >> 8) & 0xff) as f32 * (1.0 / 256.0),
            tread_ph2: ((seed >> 16) & 0xff) as f32 * (1.0 / 256.0),
            tread_ph3: ((seed >> 24) & 0xff) as f32 * (1.0 / 256.0),
            seam_timer: 0.4 + (((seed >> 4) & 0xff) as f32 * (1.4 / 255.0)),
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy)]
struct Em {
    id: u32,
    p: Play,
    // targets
    pos: [f32; 3],
    vel: [f32; 3],
    gain_t: f32,
    pitch_t: f32,
    pan_t: f32,
    lp_t: f32,
    // playback
    head: f64,
    lo: u32,
    hi: u32,
    looping: Option<[u32; 3]>,
    clip_rate: f32,
    stream: u16,
    // envelopes
    fade: f32,
    fade_step: f32,
    stopping: bool,
    vgain: f32,
    chosen: bool,
    mixed: bool,
    // smoothed
    gl: f32,
    gr: f32,
    rate: f32,
    lp_a: f32,
    z1: f32,
    tire: TireState,
    rng: u32,
    est: f32,
    started: bool,
    /// Not yet chosen once: a new voice starts at full voice gain (its own fade-in shapes it).
    fresh: bool,
    // this step's terms (left, right, rate, cut, distance_m)
    t: [f32; 5],
}

struct NpcVoiceSlot {
    utterance_id: u64,
    citizen_id: u32,
    pcm: Option<Arc<[f32]>>,
    sample_rate: f32,
    head: f64,
    pos: [f32; 3],
    vel: [f32; 3],
    forward: [f32; 3],
    gain_t: f32,
    pitch_t: f32,
    street_density: f32,
    fade: f32,
    fade_step: f32,
    stopping: bool,
    pcm_done: bool,
    tail_rem: u32,
    gl: f32,
    gr: f32,
    rate: f32,
    lp_a: f32,
    z1: f32,
    pan_s: f32,
    refl_z1: f32,
    itd_buf: [f32; VOICE_ITD_LEN],
    itd_idx: usize,
    refl_buf: Vec<f32>,
    refl_idx: usize,
}

impl NpcVoiceSlot {
    fn new() -> Self {
        Self {
            utterance_id: 0,
            citizen_id: 0,
            pcm: None,
            sample_rate: crate::NULL_RATE as f32,
            head: 0.0,
            pos: [0.0; 3],
            vel: [0.0; 3],
            forward: [0.0, 0.0, 1.0],
            gain_t: 0.0,
            pitch_t: 1.0,
            street_density: 0.6,
            fade: 0.0,
            fade_step: 0.0,
            stopping: false,
            pcm_done: false,
            tail_rem: 0,
            gl: 0.0,
            gr: 0.0,
            rate: 1.0,
            lp_a: 1.0,
            z1: 0.0,
            pan_s: 0.0,
            refl_z1: 0.0,
            itd_buf: [0.0; VOICE_ITD_LEN],
            itd_idx: 0,
            refl_buf: vec![0.0; VOICE_REFL_LEN],
            refl_idx: 0,
        }
    }
}

pub struct Mixer {
    rate: f32,
    cmds: rtrb::Consumer<Cmd>,
    bank_cell: Arc<OnceLock<Arc<Bank>>>,
    bank: Option<Arc<Bank>>,
    pub stats: Arc<Stats>,
    ems: Vec<Em>,
    comb_bufs: Vec<[f32; COMB_LEN]>,
    /// The crash and scrape voices (an emitter of one holds its index in `lo`).
    crashes: Vec<crash::Voice>,
    tone: crash::Tone,
    /// What a crash leaves of the other sounds, how many frames it stays so, its way back a frame.
    duck_g: f32,
    duck_hold: u32,
    duck_back: f32,
    car: Box<car::Synth>,
    map: Vec<u16>,
    listener: Listener,
    bus_t: [f32; BUSES],
    bus_g: [f32; BUSES],
    bus_cut: [f32; BUSES],
    master_t: f32,
    master_g: f32,
    lim_g: f32,
    lim_rel: f32,
    acc: Vec<f32>,
    step_count: u32,
    streams: Vec<SlotEnds>,
    stream_owner: Vec<u32>,
    stream_gen: Vec<u32>,
    windows: Vec<Window>,
    peak: f32,
    radio_id: u32,
    radio_slot: u16,
    /// Select at the next step (a new source, or a stream's first data).
    reselect: bool,
    voice_io: Option<VoiceMixerEnds>,
    voice_slots: Vec<NpcVoiceSlot>,
    voice_active_mask: u8,
}

#[inline]
pub(crate) fn xorshift_f32(s: &mut u32) -> f32 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    (x as f32 * (1.0 / 2147483648.0)) - 1.0
}

#[inline]
pub(crate) fn svf_coeffs(fc: f32, q: f32, rate: f32) -> (f32, f32, f32, f32) {
    let f = fc.clamp(30.0, rate * 0.4);
    let g = (std::f32::consts::PI * f / rate).tan();
    let k = 1.0 / q;
    let a1 = 1.0 / (1.0 + g * (g + k));
    let a2 = g * a1;
    (a1, a2, g * a2, k)
}

/// Fast C1-smooth sine approximation on phase `p` in `[0, 1)` (peak +-1, no trig call).
#[inline]
fn fast_sin_unit(p: f32) -> f32 {
    let x = 2.0 * p - 1.0;
    4.0 * x * (1.0 - x.abs())
}

#[inline]
fn hermite(xm1: f32, x0: f32, x1: f32, x2: f32, t: f32) -> f32 {
    let c1 = 0.5 * (x1 - xm1);
    let c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
    let c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
    ((c3 * t + c2) * t + c1) * t + x0
}

#[inline]
fn at(d: &[i16], i: i64, lo: i64, hi: i64) -> f32 {
    if i < lo || i >= hi { 0.0 } else { d[i as usize] as f32 * (1.0 / 32768.0) }
}

#[inline]
fn sample_mem(d: &[i16], p: f64, lo: i64, hi: i64) -> f32 {
    let i = p.floor() as i64;
    let t = (p - i as f64) as f32;
    hermite(at(d, i - 1, lo, hi), at(d, i, lo, hi), at(d, i + 1, lo, hi), at(d, i + 2, lo, hi), t)
}

#[inline]
fn at_f32(d: &[f32], i: i64) -> f32 {
    if i < 0 || i >= d.len() as i64 { 0.0 } else { d[i as usize] }
}

#[inline]
fn sample_f32(d: &[f32], p: f64) -> f32 {
    let i = p.floor() as i64;
    let t = (p - i as f64) as f32;
    hermite(at_f32(d, i - 1), at_f32(d, i), at_f32(d, i + 1), at_f32(d, i + 2), t)
}

impl Mixer {
    pub fn new(rate: u32, cmds: rtrb::Consumer<Cmd>, bank: Arc<OnceLock<Arc<Bank>>>, streams: Vec<SlotEnds>, stats: Arc<Stats>) -> Self {
        stats.rate.store(rate, Ordering::Relaxed);
        let empty = Em {
            id: 0,
            p: Play::clip(0, Bus::Effects),
            pos: [0.0; 3],
            vel: [0.0; 3],
            gain_t: 0.0,
            pitch_t: 1.0,
            pan_t: 0.0,
            lp_t: 20_000.0,
            head: 0.0,
            lo: 0,
            hi: 0,
            looping: None,
            clip_rate: 1.0,
            stream: NO_SLOT,
            fade: 0.0,
            fade_step: 0.0,
            stopping: false,
            vgain: 0.0,
            chosen: false,
            mixed: false,
            gl: 0.0,
            gr: 0.0,
            rate: 1.0,
            lp_a: 1.0,
            z1: 0.0,
            tire: TireState::default(),
            rng: 1,
            est: 0.0,
            started: false,
            fresh: true,
            t: [0.0, 0.0, 1.0, 20_000.0, 0.0],
        };
        let n = streams.len();
        Mixer {
            rate: rate as f32,
            cmds,
            bank_cell: bank,
            bank: None,
            stats,
            ems: vec![empty; MAX_EMITTERS],
            comb_bufs: vec![[0.0; COMB_LEN]; MAX_EMITTERS],
            crashes: vec![Default::default(); crash::VOICES],
            tone: crash::Tone::default(),
            duck_g: 1.0,
            duck_hold: 0,
            duck_back: 0.0,
            car: Box::default(),
            map: vec![NO_SLOT; MAP],
            listener: Listener::default(),
            bus_t: [1.0; BUSES],
            bus_g: [1.0; BUSES],
            bus_cut: [f32::INFINITY; BUSES],
            master_t: 1.0,
            master_g: 1.0,
            lim_g: 1.0,
            lim_rel: 1.0 - (-1.0 / (0.08 * rate as f32)).exp(),
            acc: vec![0.0; STEP * 2],
            step_count: 0,
            streams,
            stream_owner: vec![0; n],
            stream_gen: vec![0; n],
            windows: (0..n).map(|_| Window { buf: Vec::with_capacity(WIN + stream::CHUNK), start: 0, generation: 0, ended: false }).collect(),
            peak: 0.0,
            radio_id: 0,
            radio_slot: NO_SLOT,
            reselect: true,
            voice_io: None,
            voice_slots: Vec::new(),
            voice_active_mask: 0,
        }
    }

    /// Attach lock-free dynamic NPC voice channels before entering the audio thread.
    pub(crate) fn attach_voice_slots(&mut self, io: VoiceMixerEnds) {
        self.voice_io = Some(io);
        self.voice_slots = (0..NPC_VOICE_SLOTS).map(|_| NpcVoiceSlot::new()).collect();
        self.voice_active_mask = 0;
    }

    fn drain_voice_msgs(&mut self) {
        let Some(io) = self.voice_io.as_mut() else { return };
        let rate = self.rate;
        let mut count = 0;
        while count < 128 {
            let Ok(msg) = io.rx.pop() else { break };
            count += 1;
            match msg {
                VoiceSlotMsg::Play {
                    slot,
                    utterance_id,
                    citizen_id,
                    pcm,
                    sample_rate,
                    pos,
                    vel,
                    forward,
                    gain,
                    pitch,
                    street_density,
                    fade_in_s,
                } => {
                    if slot >= self.voice_slots.len() || pcm.is_empty() {
                        let _ = io.retire_tx.push(pcm);
                        continue;
                    }
                    let v = &mut self.voice_slots[slot];
                    if let Some(old) = v.pcm.take() {
                        let _ = io.retire_tx.push(old);
                    }
                    v.utterance_id = utterance_id;
                    v.citizen_id = citizen_id;
                    v.pcm = Some(pcm);
                    v.sample_rate = sample_rate.max(8_000) as f32;
                    v.head = 0.0;
                    v.pos = pos;
                    v.vel = vel;
                    v.forward = forward;
                    v.gain_t = gain.max(0.0);
                    v.pitch_t = pitch.clamp(0.5, 2.0);
                    v.street_density = street_density.clamp(0.0, 1.0);
                    v.fade = if fade_in_s > 0.0 { 0.0 } else { 1.0 };
                    v.fade_step = if fade_in_s > 0.0 { 1.0 / (fade_in_s * rate) } else { 0.0 };
                    v.stopping = false;
                    v.pcm_done = false;
                    v.tail_rem = (0.050 * rate) as u32;
                    v.gl = 0.0;
                    v.gr = 0.0;
                    v.rate = (v.sample_rate / rate) * v.pitch_t;
                    v.lp_a = 1.0;
                    v.z1 = 0.0;
                    v.pan_s = 0.0;
                    v.refl_z1 = 0.0;
                    v.itd_buf.fill(0.0);
                    v.itd_idx = 0;
                    v.refl_buf.fill(0.0);
                    v.refl_idx = 0;
                    self.voice_active_mask |= 1u8 << slot;
                    io.cursors[slot].set(utterance_id, 0, true);
                }
                VoiceSlotMsg::Update { slot, utterance_id, pos, vel, forward, gain, street_density } => {
                    if let Some(v) = self.voice_slots.get_mut(slot) {
                        if v.pcm.is_some() && v.utterance_id == utterance_id {
                            v.pos = pos;
                            v.vel = vel;
                            v.forward = forward;
                            v.gain_t = gain.max(0.0);
                            v.street_density = street_density.clamp(0.0, 1.0);
                        }
                    }
                }
                VoiceSlotMsg::Stop { slot, utterance_id, fade_out_s } => {
                    if let Some(v) = self.voice_slots.get_mut(slot) {
                        if v.pcm.is_some() && (utterance_id == 0 || v.utterance_id == utterance_id) {
                            if fade_out_s <= 0.0 {
                                if let Some(old) = v.pcm.take() {
                                    let _ = io.retire_tx.push(old);
                                }
                                v.utterance_id = 0;
                                v.stopping = false;
                                self.voice_active_mask &= !(1u8 << slot);
                                io.cursors[slot].set(0, 0, false);
                            } else {
                                v.stopping = true;
                                v.fade_step = -1.0 / (fade_out_s * rate);
                            }
                        }
                    }
                }
                VoiceSlotMsg::StopAll { fade_out_s } => {
                    for (slot, v) in self.voice_slots.iter_mut().enumerate() {
                        if v.pcm.is_some() {
                            if fade_out_s <= 0.0 {
                                if let Some(old) = v.pcm.take() {
                                    let _ = io.retire_tx.push(old);
                                }
                                v.utterance_id = 0;
                                v.stopping = false;
                                self.voice_active_mask &= !(1u8 << slot);
                                io.cursors[slot].set(0, 0, false);
                            } else {
                                v.stopping = true;
                                v.fade_step = -1.0 / (fade_out_s * rate);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Mix all active spatialized NPC voice slots (3D pan + binaural ITD + head-orientation
    /// directional cone low-pass + air absorption + 14 ms/27 ms stereo outdoor early reflections).
    fn mix_npc_voices(&mut self, acc: &mut [f32], n: usize) -> u32 {
        if self.voice_active_mask == 0 {
            return 0;
        }
        let Some(io) = self.voice_io.as_mut() else {
            return 0;
        };
        let bus = self.bus_g[Bus::Effects as usize];
        let falloff = spatial::voice_falloff();
        let inv_n = 1.0 / n as f32;
        let max_itd_samples = (0.00062 * self.rate).min((VOICE_ITD_LEN - 3) as f32);
        let mut mixed_voices = 0u32;

        for slot in 0..self.voice_slots.len() {
            if (self.voice_active_mask & (1u8 << slot)) == 0 {
                continue;
            }
            let v = &mut self.voice_slots[slot];
            let Some(pcm) = v.pcm.as_deref() else {
                self.voice_active_mask &= !(1u8 << slot);
                io.cursors[slot].set(0, 0, false);
                continue;
            };

            let (d, pan_x, frontal) = spatial::locate(&self.listener, v.pos, falloff.ref_m);
            let (atten, air_lp) = spatial::voice_distance_response(d, frontal);
            let (cone_g, cone_lp) = spatial::head_cone_response(v.pos, v.forward, self.listener.pos);
            let cut_hz = cone_lp.min(air_lp);
            let lp_a_t = if cut_hz >= 18_000.0 { 1.0 } else { spatial::one_pole_coeff(cut_hz, self.rate) };
            let (pl, pr) = spatial::pan_gains(pan_x);
            let dop = spatial::doppler(&self.listener, v.pos, v.vel, 1.0);
            let trate = (v.sample_rate / self.rate) * v.pitch_t * dop;
            let (refl_dl_s, refl_dr_s, refl_g, refl_lp_hz) = spatial::street_canyon_reflection(d, v.street_density);
            let refl_a = spatial::one_pole_coeff(refl_lp_hz, self.rate);
            let refl_dl = (refl_dl_s * self.rate).clamp(4.0, (VOICE_REFL_LEN - 4) as f32) as usize;
            let refl_dr = (refl_dr_s * self.rate).clamp(4.0, (VOICE_REFL_LEN - 4) as f32) as usize;

            let f0 = v.fade;
            let f1 = (f0 + v.fade_step * n as f32).clamp(0.0, 1.0);
            v.fade = f1;

            let direct_g = atten * cone_g * v.gain_t * bus;
            let tgl = direct_g * pl * f1;
            let tgr = direct_g * pr * f1;
            // Reflections scatter off facades, so speaker rear shadow attenuates them less than direct path.
            let refl_send_g = atten * (0.72 + 0.28 * cone_g) * v.gain_t * bus * f1 * refl_g;

            let (dgl, dgr) = ((tgl - v.gl) * inv_n, (tgr - v.gr) * inv_n);
            let dr = (trate - v.rate) * inv_n;
            let da = (lp_a_t - v.lp_a) * inv_n;
            let dpan = (pan_x - v.pan_s) * inv_n;

            let (mut gl, mut gr, mut rate, mut a, mut pan) = (v.gl, v.gr, v.rate, v.lp_a, v.pan_s);
            let mut z1 = v.z1;
            let mut refl_z1 = v.refl_z1;
            let mut p = v.head;
            let len_f = pcm.len() as f64;
            let mut itd_i = v.itd_idx;
            let mut refl_i = v.refl_idx;

            mixed_voices += 1;
            for j in 0..n {
                let raw = if !v.pcm_done && p < len_f {
                    let s = sample_f32(pcm, p);
                    p += rate as f64;
                    if p >= len_f {
                        v.pcm_done = true;
                    }
                    s
                } else {
                    v.tail_rem = v.tail_rem.saturating_sub(1);
                    0.0
                };
                rate += dr;

                // Direct voice path with head-cone + air-absorption low-pass filter.
                z1 += a * (raw - z1);
                a += da;

                // Subtle binaural ITD (delays far ear up to 0.62 ms for realistic stereo cue).
                v.itd_buf[itd_i] = z1;
                let itd_samp = (pan.abs() * max_itd_samples).clamp(0.0, (VOICE_ITD_LEN - 3) as f32);
                let itd_int = itd_samp.floor() as usize;
                let itd_frac = itd_samp - itd_int as f32;
                let r0 = itd_i.wrapping_sub(itd_int) & (VOICE_ITD_LEN - 1);
                let r1 = r0.wrapping_sub(1) & (VOICE_ITD_LEN - 1);
                let delayed_ear = v.itd_buf[r0] * (1.0 - itd_frac) + v.itd_buf[r1] * itd_frac;
                itd_i = (itd_i + 1) & (VOICE_ITD_LEN - 1);

                let (sig_l, sig_r) = if pan >= 0.0 {
                    (delayed_ear, z1)
                } else {
                    (z1, delayed_ear)
                };
                pan += dpan;

                // Outdoor pavement (~14 ms, left-biased) & opposite facade (~27 ms, right-biased)
                // stereo early-reflection pair, gently damped at ~3.5 kHz. Opposite polarity on
                // the farther bounce prevents metallic mono comb coloration while grounding close
                // 2 m sidewalk voices naturally outdoors.
                refl_z1 += refl_a * (raw * refl_send_g - refl_z1);
                v.refl_buf[refl_i] = refl_z1;
                let tap_near = v.refl_buf[refl_i.wrapping_sub(refl_dl) & (VOICE_REFL_LEN - 1)];
                let tap_far = v.refl_buf[refl_i.wrapping_sub(refl_dr) & (VOICE_REFL_LEN - 1)];
                refl_i = (refl_i + 1) & (VOICE_REFL_LEN - 1);

                let rl = tap_near * 0.62 - tap_far * 0.21;
                let rr = tap_near * 0.24 - tap_far * 0.56;

                acc[2 * j] += sig_l * gl + rl;
                acc[2 * j + 1] += sig_r * gr + rr;
                gl += dgl;
                gr += dgr;
            }

            v.head = p;
            v.gl = tgl;
            v.gr = tgr;
            v.rate = trate;
            v.lp_a = lp_a_t;
            v.z1 = z1;
            v.pan_s = pan_x;
            v.refl_z1 = refl_z1;
            v.itd_idx = itd_i;
            v.refl_idx = refl_i;

            let finished = (v.stopping && v.fade <= 0.0) || (v.pcm_done && v.tail_rem == 0);
            if finished {
                if let Some(old) = v.pcm.take() {
                    let _ = io.retire_tx.push(old);
                }
                v.utterance_id = 0;
                v.stopping = false;
                self.voice_active_mask &= !(1u8 << slot);
                io.cursors[slot].set(0, 0, false);
            } else {
                let cursor_samples = (v.head as u32).min(pcm.len() as u32);
                io.cursors[slot].set(v.utterance_id, cursor_samples, !v.pcm_done && !v.stopping);
            }
        }
        mixed_voices
    }

    pub fn rate(&self) -> u32 {
        self.rate as u32
    }

    fn find(&self, id: u32) -> Option<usize> {
        if id == 0 {
            return None;
        }
        let s = self.map[id as usize % MAP];
        if s != NO_SLOT && self.ems[s as usize].id == id {
            return Some(s as usize);
        }
        self.ems.iter().position(|e| e.id == id)
    }

    fn free(&mut self, k: usize) {
        let id = self.ems[k].id;
        if self.radio_slot == k as u16 {
            self.radio_slot = NO_SLOT;
        }
        if self.map[id as usize % MAP] == k as u16 {
            self.map[id as usize % MAP] = NO_SLOT;
        }
        let s = self.ems[k].stream;
        if s != NO_SLOT {
            let s = s as usize;
            self.stream_owner[s] = 0;
            self.stream_gen[s] = self.stream_gen[s].wrapping_add(1);
            let _ = self.streams[s].req.push(Request { generation: self.stream_gen[s], clip: stream::STOP_CLIP, start: 0, end: 0 });
        }
        if let Source::Crash(_) | Source::Scrape { .. } = self.ems[k].p.source {
            self.crashes[self.ems[k].lo as usize].owner = 0;
        }
        self.ems[k].id = 0;
        self.ems[k].stream = NO_SLOT;
        self.ems[k].mixed = false;
    }

    fn start(&mut self, id: u32, p: Play) {
        let Some(bank) = self.bank.clone() else {
            self.stats.refused_plays.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(k) = self.ems.iter().position(|e| e.id == 0) else {
            self.stats.refused_plays.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let mut e = self.ems[k];
        e.id = id;
        e.p = p;
        e.gain_t = p.gain;
        e.pitch_t = p.pitch;
        e.pan_t = p.pan;
        e.lp_t = p.lowpass_hz;
        if let Some(s) = p.spatial {
            e.pos = s.pos;
            e.vel = s.vel;
        }
        e.fade = if p.fade_in_s > 0.0 { 0.0 } else { 1.0 };
        e.fade_step = if p.fade_in_s > 0.0 { 1.0 / (p.fade_in_s * self.rate) } else { 0.0 };
        e.stopping = false;
        e.vgain = 0.0;
        e.chosen = false;
        e.mixed = false;
        e.gl = 0.0;
        e.gr = 0.0;
        e.lp_a = if p.lowpass_hz >= 18_000.0 { 1.0 } else { spatial::one_pole_coeff(p.lowpass_hz, self.rate) };
        e.z1 = 0.0;
        e.tire = TireState::default();
        e.stream = NO_SLOT;
        e.looping = None;
        e.started = false;
        e.fresh = true;
        e.est = 0.0;
        match p.source {
            Source::Clip { clip, start, len, looping } => {
                let Some(c) = bank.clip(clip) else {
                    self.stats.refused_plays.fetch_add(1, Ordering::Relaxed);
                    return;
                };
                let lo = start.min(c.frames);
                let hi = if len == 0 { c.frames } else { start.saturating_add(len).min(c.frames) };
                if hi.saturating_sub(lo) <= 4 {
                    self.stats.refused_plays.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                e.lo = lo;
                e.hi = hi;
                e.head = lo as f64;
                e.clip_rate = c.rate as f32 / self.rate;
                e.rate = e.clip_rate * p.pitch;
                if looping {
                    let xf = (0.06 * c.rate as f32) as u32;
                    e.looping = Some(c.loop_region.unwrap_or([lo + xf.min((hi - lo) / 4), hi, xf.min((hi - lo) / 4)]));
                    if let Some([ls, le, lxf]) = c.loop_region {
                        // Start inside the clip's steady loop window (skipping pre-loop intros
                        // such as engine cranks) with a deterministic phase offset so nearby cars
                        // sharing a clip do not comb-filter in lockstep.
                        let ls = ls.min(hi.saturating_sub(1));
                        let le = le.min(hi);
                        if start == 0 && le > ls {
                            let span = (le - ls).saturating_sub(lxf).max(1) as u64;
                            let phase = ((id as u64).wrapping_mul(0x9E37_79B1) >> 16) % span;
                            e.head = (ls as u64 + phase) as f64;
                        }
                    }
                }
                if c.streamed() {
                    let Some(s) = self.stream_owner.iter().position(|&o| o == 0) else {
                        self.stats.refused_plays.fetch_add(1, Ordering::Relaxed);
                        return;
                    };
                    self.stream_owner[s] = id;
                    self.stream_gen[s] = self.stream_gen[s].wrapping_add(1);
                    let g = self.stream_gen[s];
                    if self.streams[s].req.push(Request { generation: g, clip, start: lo, end: hi }).is_err() {
                        self.stream_owner[s] = 0;
                        self.stats.refused_plays.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    let w = &mut self.windows[s];
                    w.buf.clear();
                    w.start = lo as u64;
                    w.generation = g;
                    w.ended = false;
                    e.stream = s as u16;
                    e.looping = None; // a streamed bed is played through; the director crossfades the next
                }
            }
            Source::Noise { seed } => {
                e.lo = 0;
                e.hi = u32::MAX;
                e.head = 0.0;
                e.clip_rate = 1.0;
                e.rate = p.pitch.clamp(0.1, 4.0);
                let s = seed | 1;
                e.rng = s;
                e.tire = TireState::seeded(s);
                self.comb_bufs[k] = [0.0; COMB_LEN];
            }
            Source::Crash(_) | Source::Scrape { .. } => {
                let Some(v) = self.crashes.iter().position(|v| v.owner == 0) else {
                    self.stats.refused_plays.fetch_add(1, Ordering::Relaxed);
                    return;
                };
                self.crashes[v] = match p.source {
                    Source::Crash(blow) => crash::Voice::crash(id, blow, &self.tone, self.rate),
                    Source::Scrape { seed } => crash::Voice::scrape(id, seed, &self.tone, self.rate),
                    _ => unreachable!(),
                };
                e.lo = v as u32;
                e.clip_rate = 1.0;
                e.rate = p.pitch;
            }
            Source::Car(_) => {
                e.clip_rate = 1.0;
                e.rate = p.pitch;
            }
        }
        self.ems[k] = e;
        self.map[id as usize % MAP] = k as u16;
        if p.bus == Bus::Radio {
            self.radio_slot = k as u16;
        }
        self.reselect = true;
    }

    fn apply(&mut self, c: Cmd) {
        match c {
            Cmd::Play { id, p } => {
                if p.bus == Bus::Radio {
                    self.radio_id = id;
                    self.radio_slot = NO_SLOT;
                }
                self.start(id, p);
            }
            Cmd::Update { id, pos, vel, gain, pitch, lowpass_hz } => {
                if let Some(k) = self.find(id) {
                    let e = &mut self.ems[k];
                    e.pos = pos;
                    e.vel = vel;
                    e.gain_t = gain;
                    e.pitch_t = pitch;
                    e.lp_t = lowpass_hz;
                }
            }
            Cmd::Set { id, gain, pitch, pan } => {
                if let Some(k) = self.find(id) {
                    let e = &mut self.ems[k];
                    e.gain_t = gain;
                    e.pitch_t = pitch;
                    e.pan_t = pan;
                }
            }
            Cmd::Stop { id, fade_s } => {
                if let Some(k) = self.find(id) {
                    self.stop_slot(k, fade_s);
                }
            }
            Cmd::Listener(l) => self.listener = l,
            Cmd::Bus { bus, gain } => self.bus_t[bus as usize] = gain.max(0.0),
            Cmd::BusCut { bus, hz } => self.bus_cut[bus as usize] = hz.max(10.0),
            Cmd::Master(g) => self.master_t = g.max(0.0),
            Cmd::StopAll { fade_s } => self.stop_voices(fade_s, None),
            Cmd::StopAllExcept { bus, fade_s } => self.stop_voices(fade_s, Some(bus)),
            Cmd::Tone(t) => self.tone = t,
            Cmd::Duck { to, hold_s, back_s } => {
                // (a fainter second blow does not let up on the first)
                self.duck_g = self.duck_g.min(to.clamp(0.0, 1.0));
                self.duck_hold = self.duck_hold.max((hold_s.max(0.0) * self.rate) as u32);
                self.duck_back = 1.0 / (back_s.max(0.01) * self.rate);
            }
            Cmd::Car(s) => self.car.state(s),
            Cmd::CarSet(s) => self.car.set(s),
            Cmd::CarShot(s) => self.car.shot(s, self.rate),
        }
    }

    fn stop_voices(&mut self, fade_s: f32, except: Option<Bus>) {
        for k in 0..self.ems.len() {
            if self.ems[k].id != 0 && Some(self.ems[k].p.bus) != except {
                self.stop_slot(k, fade_s);
            }
        }
    }

    fn stop_slot(&mut self, k: usize, fade_s: f32) {
        let r = self.rate;
        let e = &mut self.ems[k];
        if fade_s <= 0.0 || !e.mixed {
            self.free(k);
        } else {
            e.stopping = true;
            e.fade_step = -1.0 / (fade_s * r);
        }
    }

    /// Spatial terms of one emitter for this step: (left, right) gain before
    /// the voice fade, the playback rate, the high-cut Hz, and distance m (0 for 2D).
    fn terms(&self, e: &Em, bank_gain: f32) -> (f32, f32, f32, f32, f32) {
        let bus = self.bus_g[e.p.bus as usize];
        let rate_scale = e.clip_rate * e.pitch_t.clamp(0.1, 4.0);
        match e.p.spatial {
            Some(s) => {
                let (d, x, z) = spatial::locate(&self.listener, e.pos, s.falloff.ref_m.max(0.5));
                let g = spatial::attenuation(d, &s.falloff) * e.gain_t * bus * bank_gain;
                let (l, r) = spatial::pan_gains(x);
                let dop = if s.doppler > 0.0 { spatial::doppler(&self.listener, e.pos, e.vel, s.doppler) } else { 1.0 };
                let cut = spatial::air_cutoff_hz(d, z).min(e.lp_t).min(self.bus_cut[e.p.bus as usize]);
                (g * l, g * r, rate_scale * dop, cut, d)
            }
            None => {
                let g = e.gain_t * bus * bank_gain;
                let (l, r) = spatial::pan_gains(e.pan_t);
                (g * l, g * r, rate_scale, e.lp_t.min(self.bus_cut[e.p.bus as usize]), 0.0)
            }
        }
    }

    fn select(&mut self) {
        // Score = level estimate x 4^priority; current voices keep a 1.5x hold.
        let mut scores: [(f32, u16); MAX_EMITTERS] = [(0.0, 0); MAX_EMITTERS];
        let mut n = 0;
        for (k, e) in self.ems.iter().enumerate() {
            if e.id == 0 {
                continue;
            }
            let mut s = e.est * 4f32.powi(e.p.priority.min(7) as i32);
            if e.chosen {
                s *= 1.5;
            }
            if e.est > 1e-5 && (e.stream == NO_SLOT || self.windows[e.stream as usize].buf.len() > 0 || e.started) {
                scores[n] = (s, k as u16);
                n += 1;
            }
        }
        let list = &mut scores[..n];
        if n > MAX_VOICES {
            list.select_nth_unstable_by(MAX_VOICES - 1, |a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        }
        for e in self.ems.iter_mut() {
            e.chosen = false;
        }
        for &(_, k) in list.iter().take(MAX_VOICES) {
            self.ems[k as usize].chosen = true;
        }
    }

    /// Fill `out` (interleaved, `channels` per frame; the first two get the
    /// stereo mix, any others silence).
    pub fn render(&mut self, out: &mut [f32], channels: usize) {
        let t0 = std::time::Instant::now();
        let channels = channels.max(1);
        if self.bank.is_none() {
            if let Some(b) = self.bank_cell.get() {
                self.bank = Some(b.clone());
            }
        }
        let mut applied = 0;
        while let Ok(c) = self.cmds.pop() {
            self.apply(c);
            applied += 1;
            if applied > 8192 {
                break;
            }
        }
        if self.voice_io.is_some() {
            self.drain_voice_msgs();
        }
        let frames = out.len() / channels;
        let mut done = 0;
        let mut acc = std::mem::take(&mut self.acc);
        while done < frames {
            let n = (frames - done).min(STEP);
            self.step(&mut acc[..n * 2], n);
            for i in 0..n {
                let o = &mut out[(done + i) * channels..(done + i + 1) * channels];
                if channels == 1 {
                    o[0] = 0.5 * (acc[2 * i] + acc[2 * i + 1]);
                } else {
                    o[0] = acc[2 * i];
                    o[1] = acc[2 * i + 1];
                    for x in o[2..].iter_mut() {
                        *x = 0.0;
                    }
                }
            }
            done += n;
        }
        self.acc = acc;
        let st = &self.stats;
        st.frames.fetch_add(frames as u64, Ordering::Relaxed);
        st.render_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let pk = (self.peak * 1e6) as u32;
        st.peak_micro.fetch_max(pk, Ordering::Relaxed);
        if self.radio_id != 0 {
            let source_frame = if self.radio_slot == NO_SLOT {
                u32::MAX
            } else {
                (self.ems[self.radio_slot as usize].head as u32).min(u32::MAX - 1)
            };
            let transport = (u64::from(self.radio_id) << 32) | u64::from(source_frame);
            st.radio_transport.store(transport, Ordering::Relaxed);
        }
        self.peak = 0.0;
    }

    fn step(&mut self, acc: &mut [f32], n: usize) {
        for x in acc.iter_mut() {
            *x = 0.0;
        }
        // Buses and master move toward their targets once a step (~1.3 ms; 20 ms time constant).
        let k = 1.0 - (-(n as f32) / (0.02 * self.rate)).exp();
        for b in 0..BUSES {
            self.bus_g[b] += (self.bus_t[b] - self.bus_g[b]) * k;
        }
        self.master_g += (self.master_t - self.master_g) * k;
        match self.duck_hold {
            0 => self.duck_g = (self.duck_g + self.duck_back * n as f32).min(1.0),
            hold => self.duck_hold = hold.saturating_sub(n as u32),
        }
        let bank = self.bank.clone();
        if bank.is_none() && self.voice_active_mask == 0 {
            return;
        }
        let (mut mixed, mut active) = (0u32, 0u32);
        if let Some(bank) = bank {
        // Estimates for the selection, then the selection.
        for i in 0..self.ems.len() {
            if self.ems[i].id == 0 {
                continue;
            }
            let e = self.ems[i];
            let bank_gain = match e.p.source {
                Source::Clip { clip, .. } => bank.clip(clip).map(|c| c.gain).unwrap_or(1.0),
                Source::Noise { .. } | Source::Crash(_) | Source::Scrape { .. } | Source::Car(_) => 1.0,
            };
            let (l, r, rate, cut, dist) = self.terms(&self.ems[i], bank_gain);
            self.ems[i].est = (l * l + r * r).sqrt() * e.fade.max(0.05);
            self.ems[i].t = [l, r, rate, cut, dist];
        }
        if self.step_count % SELECT_EVERY == 0 || self.reselect {
            self.reselect = false;
            self.select();
        }
        self.step_count = self.step_count.wrapping_add(1);
        let vstep = n as f32 / (0.012 * self.rate);
        for i in 0..self.ems.len() {
            if self.ems[i].id == 0 {
                continue;
            }
            active += 1;
            let mut e = self.ems[i];
            let data: Option<&[i16]> = match e.p.source {
                Source::Clip { clip, .. } => match bank.clip(clip) {
                    Some(c) => c.data.as_deref(),
                    None => {
                        self.free(i);
                        continue;
                    }
                },
                Source::Noise { .. } | Source::Crash(_) | Source::Scrape { .. } | Source::Car(_) => None,
            };
            let [mut tl, mut tr, trate, cut, dist] = e.t;
            if self.duck_g < 1.0 && !matches!(e.p.source, Source::Crash(_) | Source::Scrape { .. }) && !matches!(e.p.bus, Bus::Radio | Bus::Ui) {
                (tl, tr) = (tl * self.duck_g, tr * self.duck_g);
            }
            // Voice fade toward chosen / not chosen.
            let vt = if e.chosen { 1.0 } else { 0.0 };
            let v0 = if e.fresh && e.chosen { 1.0 } else { e.vgain };
            let v1 = if vt > v0 { (v0 + vstep).min(1.0) } else if vt < v0 { (v0 - vstep).max(0.0) } else { v0 };
            e.vgain = v1;
            if e.chosen {
                e.fresh = false;
            }
            // Fade envelope across the step.
            let f0 = e.fade;
            let f1 = (f0 + e.fade_step * n as f32).clamp(0.0, 1.0);
            e.fade = f1;
            let tgl = tl * v1 * f1;
            let tgr = tr * v1 * f1;
            let lp_a = if cut >= 18_000.0 { 1.0 } else { spatial::one_pole_coeff(cut, self.rate) };
            let mix = v0 > 0.0 || v1 > 0.0;
            let mut ended = false;
            if mix {
                mixed += 1;
                e.mixed = true;
                let inv = 1.0 / n as f32;
                let (dgl, dgr) = ((tgl - e.gl) * inv, (tgr - e.gr) * inv);
                let dr = (trate - e.rate) * inv;
                let da = (lp_a - e.lp_a) * inv;
                let (mut gl, mut gr, mut rate, mut a) = (e.gl, e.gr, e.rate, e.lp_a);
                let mut z1 = e.z1;
                let mut next_rate = trate;
                match (e.p.source, data) {
                    (Source::Noise { .. }, _) => {
                        // Physical rubber-tire-on-asphalt pass-by model calibrated to -24 LUFS:
                        // - Hollow toroidal tire air-cavity resonance (~215 Hz * rate, Q 4.8)
                        // - Two staggered tread-block impact resonators (~410 & ~585 Hz * rate)
                        // - Dry aggregate rubber contact (~920 Hz * rate) + irregular axle seam
                        //   micro-thumps (front + rear wheel across a 2.7 m wheelbase)
                        // - Lloyd's mirror ground-reflection comb sweep for 3D passing cars
                        // - Bubbly high-passed (> 2.5 kHz) water spray only when `lp_t > 2.6 kHz`
                        let rk = if e.started { 1.0 - (-(n as f32) / (0.015 * self.rate)).exp() } else { 1.0 };
                        e.started = true;
                        next_rate = e.rate + (trate - e.rate) * rk;

                        let sr = next_rate.clamp(0.15, 3.0);
                        let (c_a1, c_a2, c_a3, c_k) = svf_coeffs(215.0 * sr, 4.8, self.rate);
                        let (t1_a1, t1_a2, t1_a3, t1_k) = svf_coeffs(410.0 * sr, 3.0, self.rate);
                        let (t2_a1, t2_a2, t2_a3, t2_k) = svf_coeffs(585.0 * sr, 3.0, self.rate);
                        let (ct_a1, ct_a2, ct_a3, ct_k) = svf_coeffs(TIRE_CONTACT_HZ * sr, 1.7, self.rate);

                        let wet_mix = ((e.lp_t - TIRE_WET_START_HZ) / TIRE_WET_SPAN_HZ).clamp(0.0, 1.0) * 0.16;
                        let whp_a = spatial::one_pole_coeff(2_500.0, self.rate);
                        let bump_a = spatial::one_pole_coeff((26.0 * sr).clamp(8.0, 60.0), self.rate);

                        // Lloyd's mirror ground-reflection path delay (~0.8 m / d): coherent on
                        // close pass-bys (< 24 m), decorrelated farther away; off for 2D.
                        let comb_mix = if dist > 0.0 { 0.35 * (1.0 - ((dist - 4.0) / 20.0).clamp(0.0, 1.0)) } else { 0.0 };
                        let delay_samp = ((0.8 / dist.max(1.8)) * (self.rate / spatial::SPEED_OF_SOUND)).clamp(3.0, (COMB_LEN - 3) as f32);
                        let d_int = delay_samp.floor() as usize;
                        let d_frac = delay_samp - d_int as f32;

                        let inv_rate = 1.0 / self.rate;
                        let f_tread = 350.0 * sr;
                        let dt1 = f_tread * inv_rate;
                        let dt2 = (f_tread * 1.18) * inv_rate;
                        let dt3 = (f_tread * 1.37) * inv_rate;
                        let seam_decay = (-1.0 / (0.0028 * self.rate)).exp();
                        let axle_samples = ((0.21 / sr.max(0.25)) * self.rate).clamp(1200.0, self.rate) as u32;
                        let norm = TIRE_REF_SCALE * (self.rate / (TIRE_CONTACT_HZ * sr)).sqrt();

                        let mut s = e.rng;
                        let mut t = e.tire;
                        let comb = &mut self.comb_bufs[i];
                        let mut ci = t.comb_idx as usize & (COMB_LEN - 1);
                        for j in 0..n {
                            // High-kurtosis asphalt aggregate micro-impacts (grainy rubber, not flat static).
                            let u1 = xorshift_f32(&mut s);
                            let u2 = xorshift_f32(&mut s);
                            let w = 0.5 * (u1 + u2);
                            let au1 = u1.abs();
                            let grain = if au1 > 0.86 { u1.signum() * (au1 - 0.86) * 10.0 } else { 0.0 };
                            let exc = w * 0.35 + (w * w * w * 2.2 + grain) * 0.65;

                            // Smeared 3-ratio variable-pitch tread cadence (organic rubber whir).
                            let u_bump = xorshift_f32(&mut s);
                            t.z_bump += bump_a * (u_bump - t.z_bump);
                            t.tread_ph1 += dt1 * (1.0 + 0.06 * t.z_bump);
                            if t.tread_ph1 >= 1.0 {
                                t.tread_ph1 -= 1.0;
                            }
                            t.tread_ph2 += dt2 * (1.0 - 0.05 * t.z_bump);
                            if t.tread_ph2 >= 1.0 {
                                t.tread_ph2 -= 1.0;
                            }
                            t.tread_ph3 += dt3;
                            if t.tread_ph3 >= 1.0 {
                                t.tread_ph3 -= 1.0;
                            }
                            let tread_mod = 1.0
                                + (0.28 / 2.3)
                                    * (fast_sin_unit(t.tread_ph1) + 0.75 * fast_sin_unit(t.tread_ph2) + 0.55 * fast_sin_unit(t.tread_ph3));

                            // Subtle irregular pavement seam thump (front + rear axle pair).
                            t.seam_timer -= inv_rate;
                            if t.seam_timer <= 0.0 {
                                let r01 = (xorshift_f32(&mut s) + 1.0) * 0.5;
                                t.seam_timer = (0.75 + r01 * 1.6) / sr.max(0.35);
                                t.seam_pulse += 0.8 + 0.4 * r01;
                                t.rear_axle_samp = axle_samples;
                            }
                            if t.rear_axle_samp > 0 {
                                t.rear_axle_samp -= 1;
                                if t.rear_axle_samp == 0 {
                                    t.seam_pulse += 0.75;
                                }
                            }
                            t.seam_pulse *= seam_decay;
                            let seam_imp = t.seam_pulse * u2;
                            let road_exc = exc * tread_mod + seam_imp * 0.55;

                            // 1) Hollow toroidal tire air cavity (~215 Hz * rate).
                            let v3 = road_exc - t.ic2_cav;
                            let v1 = c_a1 * t.ic1_cav + c_a2 * v3;
                            let v2 = t.ic2_cav + c_a2 * t.ic1_cav + c_a3 * v3;
                            t.ic1_cav = 2.0 * v1 - t.ic1_cav;
                            t.ic2_cav = 2.0 * v2 - t.ic2_cav;
                            let bp_cav = c_k * v1;

                            // 2) Primary staggered tread impact band (~410 Hz * rate).
                            let v3 = road_exc - t.ic2_tr1;
                            let v1 = t1_a1 * t.ic1_tr1 + t1_a2 * v3;
                            let v2 = t.ic2_tr1 + t1_a2 * t.ic1_tr1 + t1_a3 * v3;
                            t.ic1_tr1 = 2.0 * v1 - t.ic1_tr1;
                            t.ic2_tr1 = 2.0 * v2 - t.ic2_tr1;
                            let bp_tr1 = t1_k * v1;

                            // 3) Secondary staggered tread impact band (~585 Hz * rate).
                            let v3 = road_exc - t.ic2_tr2;
                            let v1 = t2_a1 * t.ic1_tr2 + t2_a2 * v3;
                            let v2 = t.ic2_tr2 + t2_a2 * t.ic1_tr2 + t2_a3 * v3;
                            t.ic1_tr2 = 2.0 * v1 - t.ic1_tr2;
                            t.ic2_tr2 = 2.0 * v2 - t.ic2_tr2;
                            let bp_tr2 = t2_k * v1;

                            // 4) Dry rubber contact grain (~920 Hz * rate) + orthogonal HP for wet spray.
                            let ct_exc = exc * (0.85 + 0.15 * tread_mod);
                            let v3 = ct_exc - t.ic2_ct;
                            let v1 = ct_a1 * t.ic1_ct + ct_a2 * v3;
                            let v2 = t.ic2_ct + ct_a2 * t.ic1_ct + ct_a3 * v3;
                            t.ic1_ct = 2.0 * v1 - t.ic1_ct;
                            t.ic2_ct = 2.0 * v2 - t.ic2_ct;
                            let bp_ct = ct_k * v1;
                            let hp_ct = ct_exc - bp_ct - v2;

                            // Bubbly high-frequency water spray (> 2.5 kHz) when wet.
                            t.z_whp += whp_a * (hp_ct - t.z_whp);
                            let wet_sig = (hp_ct - t.z_whp) * wet_mix * (0.75 + 0.5 * w.abs());

                            let mut sig = bp_cav * 0.72 + bp_tr1 * 0.54 + bp_tr2 * 0.38 + bp_ct * 0.34 + wet_sig;

                            if comb_mix > 0.0 {
                                comb[ci] = sig;
                                let r0 = ci.wrapping_sub(d_int) & (COMB_LEN - 1);
                                let r1 = r0.wrapping_sub(1) & (COMB_LEN - 1);
                                let delayed = comb[r0] * (1.0 - d_frac) + comb[r1] * d_frac;
                                ci = (ci + 1) & (COMB_LEN - 1);
                                sig -= comb_mix * delayed;
                            }

                            z1 += a * (sig - z1);
                            let y = z1 * norm;
                            acc[2 * j] += y * gl;
                            acc[2 * j + 1] += y * gr;
                            gl += dgl;
                            gr += dgr;
                            a += da;
                        }
                        t.comb_idx = ci as u8;
                        e.rng = s;
                        e.tire = t;
                    }
                    (Source::Crash(_) | Source::Scrape { .. }, _) => {
                        let mut buf = [0.0f32; STEP];
                        ended = !self.crashes[e.lo as usize].render(&mut buf[..n], self.rate, trate);
                        for (j, &x) in buf[..n].iter().enumerate() {
                            z1 += a * (x - z1);
                            acc[2 * j] += z1 * gl;
                            acc[2 * j + 1] += z1 * gr;
                            gl += dgl;
                            gr += dgr;
                            a += da;
                        }
                    }
                    (Source::Car(part), _) => {
                        let mut buf = [0.0f32; STEP];
                        self.car.render(part, &mut buf[..n], self.rate);
                        for (j, &x) in buf[..n].iter().enumerate() {
                            z1 += a * (x - z1);
                            acc[2 * j] += z1 * gl;
                            acc[2 * j + 1] += z1 * gr;
                            gl += dgl;
                            gr += dgr;
                            a += da;
                        }
                    }
                    (Source::Clip { .. }, Some(d)) => {
                        let (lo, hi) = (e.lo as i64, e.hi as i64);
                        let mut p = e.head;
                        let lp = e.looping;
                        for j in 0..n {
                            let mut x = sample_mem(d, p, lo, hi);
                            if let Some([ls, le, xf]) = lp {
                                let (ls, le, xf) = (ls as f64, le as f64, xf as f64);
                                if xf > 0.0 && p >= le - xf {
                                    let t = ((p - (le - xf)) / xf).clamp(0.0, 1.0) as f32;
                                    let y = sample_mem(d, p - (le - ls), lo, hi);
                                    x = x * (1.0 - t).sqrt() + y * t.sqrt();
                                }
                            }
                            z1 += a * (x - z1);
                            acc[2 * j] += z1 * gl;
                            acc[2 * j + 1] += z1 * gr;
                            gl += dgl;
                            gr += dgr;
                            a += da;
                            p += rate as f64;
                            rate += dr;
                            if let Some([ls, le, _]) = lp {
                                if p >= le as f64 {
                                    p -= (le - ls) as f64;
                                }
                            } else if p >= (hi - 1) as f64 {
                                ended = true;
                                break;
                            }
                        }
                        e.head = p;
                    }
                    (Source::Clip { .. }, None) => {
                        // Streamed: pull chunks into the window as the head needs them.
                        let s = e.stream as usize;
                        if s == NO_SLOT as usize {
                            ended = true;
                        } else {
                            let need = e.head + (trate.max(e.rate) as f64) * n as f64 + 4.0;
                            let have = self.fill(s, need as u64);
                            let w = &self.windows[s];
                            let base = w.start as f64;
                            let len = w.buf.len() as i64;
                            if !have && !w.ended {
                                // Not read yet: hold the head (silence) rather than skip.
                                if e.started {
                                    self.stats.underruns.fetch_add(1, Ordering::Relaxed);
                                }
                            } else {
                                e.started = true;
                                let mut p = e.head;
                                for j in 0..n {
                                    let q = p - base;
                                    let qi = q.floor() as i64;
                                    if qi + 2 >= len {
                                        if w.ended {
                                            ended = true;
                                        }
                                        break;
                                    }
                                    let t = (q - qi as f64) as f32;
                                    let g = |i: i64| if i < 0 || i >= len { 0.0 } else { w.buf[i as usize] };
                                    let x = hermite(g(qi - 1), g(qi), g(qi + 1), g(qi + 2), t);
                                    z1 += a * (x - z1);
                                    acc[2 * j] += z1 * gl;
                                    acc[2 * j + 1] += z1 * gr;
                                    gl += dgl;
                                    gr += dgr;
                                    a += da;
                                    p += rate as f64;
                                    rate += dr;
                                }
                                e.head = p;
                                self.trim(s, p as u64);
                            }
                        }
                    }
                }
                e.gl = tgl;
                e.gr = tgr;
                e.rate = next_rate;
                e.lp_a = lp_a;
                e.z1 = z1;
                if v1 == 0.0 {
                    e.mixed = false;
                }
            } else {
                // Virtual: the head moves as if heard.
                e.gl = 0.0;
                e.gr = 0.0;
                e.rate = trate;
                e.lp_a = lp_a;
                e.mixed = false;
                match e.p.source {
                    Source::Noise { .. } => {
                        e.z1 = 0.0;
                        e.tire = TireState::seeded(e.rng);
                        self.comb_bufs[i] = [0.0; COMB_LEN];
                        e.started = false;
                    }
                    Source::Crash(_) | Source::Scrape { .. } => ended = !self.crashes[e.lo as usize].skip(n as u32),
                    Source::Car(_) => {}
                    Source::Clip { .. } => {
                        if e.stream != NO_SLOT {
                            // Keep the stream in step (its data is dropped).
                            let s = e.stream as usize;
                            // Wait for the first data. Radio keeps time even when muted.
                            if !e.started {
                                let have = self.fill(s, e.head as u64 + 8);
                                let window = &self.windows[s];
                                if have || !window.buf.is_empty() {
                                    self.reselect = true;
                                    e.started = e.p.bus == Bus::Radio;
                                } else if window.ended {
                                    ended = true;
                                }
                            } else {
                                e.head += (trate as f64) * n as f64;
                                let have = self.fill(s, e.head as u64 + 4);
                                self.trim(s, e.head as u64);
                                if !have && self.windows[s].ended {
                                    ended = true;
                                }
                            }
                        } else {
                            e.head += (trate as f64) * n as f64;
                            if let Some([ls, le, _]) = e.looping {
                                while e.head >= le as f64 {
                                    e.head -= (le - ls) as f64;
                                }
                            } else if e.head >= (e.hi - 1) as f64 {
                                ended = true;
                            }
                        }
                    }
                }
            }
            let faded_out = e.stopping && e.fade <= 0.0;
            self.ems[i] = e;
            if ended || faded_out {
                self.free(i);
            }
        }
        }
        if self.voice_active_mask != 0 {
            let v_mixed = self.mix_npc_voices(acc, n);
            mixed += v_mixed;
            active += v_mixed;
        }
        // Master and limiter.
        let thr = 0.9f32;
        let mut limited = 0u64;
        for j in 0..n {
            let l = acc[2 * j] * self.master_g;
            let r = acc[2 * j + 1] * self.master_g;
            let pk = l.abs().max(r.abs());
            // Release first, then hold the peak to the threshold (instant attack).
            self.lim_g += (1.0 - self.lim_g) * self.lim_rel;
            if pk * self.lim_g > thr {
                self.lim_g = thr / pk;
            }
            if self.lim_g < 0.891 {
                limited += 1;
            }
            acc[2 * j] = l * self.lim_g;
            acc[2 * j + 1] = r * self.lim_g;
            self.peak = self.peak.max(acc[2 * j].abs()).max(acc[2 * j + 1].abs());
        }
        let st = &self.stats;
        st.mixed.store(mixed, Ordering::Relaxed);
        st.active.store(active, Ordering::Relaxed);
        st.virtual_.store(active - mixed.min(active), Ordering::Relaxed);
        st.max_mixed.fetch_max(mixed, Ordering::Relaxed);
        st.max_active.fetch_max(active, Ordering::Relaxed);
        st.limited_frames.fetch_add(limited, Ordering::Relaxed);
        st.streams.store(self.stream_owner.iter().filter(|&&o| o != 0).count() as u32, Ordering::Relaxed);
    }

    /// Pull chunks of slot `s` until its window reaches source frame `upto`
    /// (or the ring is empty). True when it does.
    fn fill(&mut self, s: usize, upto: u64) -> bool {
        let w = &mut self.windows[s];
        loop {
            if w.start + w.buf.len() as u64 >= upto {
                return true;
            }
            if w.ended {
                return false;
            }
            if w.buf.len() + stream::CHUNK > w.buf.capacity() {
                return false; // the window is full: the head is far behind (never while mixing)
            }
            let c: Chunk = match self.streams[s].chunks.pop() {
                Ok(c) => c,
                Err(_) => return false,
            };
            if c.generation != w.generation {
                continue;
            }
            w.buf.extend_from_slice(&c.data[..c.len as usize]);
            if c.last {
                w.ended = true;
            }
        }
    }

    /// Drop window frames well behind the head (keeps 8 for the interpolator).
    fn trim(&mut self, s: usize, head: u64) {
        let w = &mut self.windows[s];
        if head > w.start + 8 + (WIN as u64 / 2) {
            let k = ((head - 8 - w.start) as usize).min(w.buf.len());
            w.buf.drain(..k);
            w.start += k as u64;
        }
    }
}

/// Memory the mixer holds outside the bank, bytes.
pub fn mixer_bytes(cmd_ring: usize) -> usize {
    MAX_EMITTERS * (std::mem::size_of::<Em>() + std::mem::size_of::<[f32; COMB_LEN]>())
        + stream::MAX_STREAMS * (WIN + stream::CHUNK) * 4
        + crash::VOICES * std::mem::size_of::<crash::Voice>()
        + std::mem::size_of::<car::Synth>()
        + cmd_ring * std::mem::size_of::<Cmd>()
        + MAP * 2
}
