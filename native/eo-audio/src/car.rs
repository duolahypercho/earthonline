//! (`--car-sound`) The player's own car, synthesised from what it is doing: no recording.
//!
//! The engine rings at the firing orders of its own revs (`rpm / 60 * cylinders / 2` and the
//! multiples), with the load, the gearbox's shifts, idle and the overrun shaping it. What kind
//! of engine it is comes from the vehicle profile's `sound_set`, looked up in
//! `data/car-sounds.json`. The tyres roll by the surface under the car and squeal or scrub by
//! their own slip, the wind rises with speed, the springs thump, and the horn, the indicator
//! and the doors are made the same way. Inside a closed cabin all of it, and the street, is
//! muffled; an open door or window lets it in.
//!
//! [`CarAudio`] is the game's side: it sends the state once a frame and works out the things
//! that happen (a shift, a bump, a door latching) from how the state changes. [`Synth`] is the
//! mixer's side: fixed memory, nothing allocated on the audio thread. The controller's
//! [`Rumble`] comes from the same inputs.

use crate::city::{Surface, smooth};
use crate::crash;
use crate::house::Street;
use crate::mixer::{Bus, Cmd, Play, Source, Spatial, svf_coeffs, xorshift_f32};
use crate::spatial::{Falloff, one_pole_coeff};
use crate::{Engine, Handle};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// `--car-sound` / `--no-car-sound`. Off: the player's car sounds as before.
pub fn set_car_sound(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn car_sound() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The octaves of the engine's noise, 125 Hz to 8 kHz.
pub const MECH: usize = 7;
/// Half orders of the crank drawn beside the firing orders.
const ORDERS: usize = 24;

/// The sets' table.
pub const DATA: &str = include_str!("../data/car-sounds.json");
/// The set of a car whose profile names none or an unknown one.
pub const DEFAULT_SET: &str = "i4";

/// One `sound_set`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoundSet {
    pub cylinders: u8,
    pub level: f32,
    pub rasp: f32,
    pub burble: f32,
    pub noise: f32,
    pub diesel: f32,
    pub turbo: f32,
    pub pops: f32,
    pub exhaust_hz: f32,
    /// See the table: octaves from 125 Hz to 8 kHz.
    pub mech_db: [f32; MECH],
    pub horn_hz: [f32; 2],
}

pub fn sound_sets() -> &'static BTreeMap<String, SoundSet> {
    #[derive(Deserialize)]
    struct File {
        sets: BTreeMap<String, SoundSet>,
    }
    static SETS: OnceLock<BTreeMap<String, SoundSet>> = OnceLock::new();
    SETS.get_or_init(|| serde_json::from_str::<File>(DATA).expect("data/car-sounds.json").sets)
}

/// The named set, else [`DEFAULT_SET`].
pub fn sound_set(name: Option<&str>) -> SoundSet {
    let sets = sound_sets();
    *name.and_then(|n| sets.get(n)).unwrap_or(&sets[DEFAULT_SET])
}

/// The firing frequency at `rpm`, Hz: each cylinder of a four stroke fires every other turn.
pub fn firing_hz(rpm: f32, cylinders: u8) -> f32 {
    rpm / 60.0 * f32::from(cylinders) / 2.0
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wheel {
    pub on_ground: bool,
    pub slip_angle_rad: f32,
    pub slip_mps: f32,
    /// How far the spring is pressed.
    pub spring_m: f32,
}

/// What the car is doing this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CarState {
    pub rpm: f32,
    pub idle_rpm: f32,
    pub redline_rpm: f32,
    pub throttle: f32,
    pub brake: f32,
    pub handbrake: bool,
    /// From 0.
    pub gear: u8,
    pub reverse: bool,
    pub shifting: bool,
    pub speed_mps: f32,
    pub lateral_mps: f32,
    pub wheels: [Wheel; 4],
    pub surface: Surface,
    pub wetness: f32,
    pub rain_mm_h: f32,
    pub wind_mps: f32,
    /// 1: the listener is in the cabin.
    pub inside: f32,
    /// 1: a door or window stands open.
    pub open: f32,
    pub horn: bool,
}

impl CarState {
    /// Each wheel's squeal, the loudest, 0..1; without a tyre slip model the body's own slide.
    pub fn squeal(&self) -> f32 {
        let v = self.speed_mps.abs();
        let wheels = self.wheels.iter().filter(|w| w.on_ground).map(|w| crash::squeal(w.slip_angle_rad, w.slip_mps, v)).fold(0.0, f32::max);
        if self.wheels.iter().any(|w| w.slip_mps != 0.0) {
            return wheels;
        }
        let slide = smooth(2.5, 6.0, self.lateral_mps.abs()) * smooth(3.0, 8.0, v);
        let hand = if self.handbrake && v > 5.0 { 0.8 } else { 0.0 };
        let lock = if self.brake > 0.9 && v > 12.0 { 0.5 } else { 0.0 };
        wheels.max(slide).max(hand).max(lock)
    }

    /// A wheel on the ground turning much slower than the road: the brake holds it.
    pub fn locked(&self) -> bool {
        let v = self.speed_mps.abs();
        v > 3.0 && self.wheels.iter().any(|w| w.on_ground && w.slip_mps * self.speed_mps.signum() < -0.6 * v)
    }

    fn loose(&self) -> bool {
        matches!(self.surface, Surface::Gravel | Surface::Grass)
    }
}

/// What opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    Door,
    Slide,
    Trunk,
    Bonnet,
}

/// One thing that happens once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shot {
    /// A door's handle pulled.
    Handle,
    /// Its latch letting go.
    Latch,
    /// The catch catching, 0..1 by the closing speed.
    Slam(Leaf, f32),
    /// A trunk's or bonnet's gas strut.
    Strut,
    /// A sliding door's rollers along the rail.
    Rail,
    /// The central locking's actuators.
    Lock,
    /// A wheel over something, 0..1.
    Bump { strength: f32, rear: bool },
    /// The gearbox taking the next gear; a door at its check strap.
    Clunk,
    Tick(bool),
}

impl Shot {
    fn lasts_s(self) -> f32 {
        match self {
            Shot::Handle => 0.1,
            Shot::Latch => 0.09,
            Shot::Slam(..) => 0.55,
            Shot::Strut | Shot::Rail => 0.9,
            Shot::Lock => 0.2,
            Shot::Bump { .. } => 0.35,
            Shot::Clunk => 0.12,
            Shot::Tick(_) => 0.03,
        }
    }
}

/// Which emitter of the car a voice is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// At the nose: engine, exhaust, turbo.
    Engine,
    /// At the middle: tyres, wind, rain on the roof, horn, shots.
    Chassis,
}

const SHOTS: usize = 12;

#[derive(Clone, Copy, Default)]
struct ShotVoice {
    shot: Option<Shot>,
    t: u32,
    end: u32,
    lp: f32,
    band: Svf,
}

#[derive(Clone, Copy, Default)]
struct Svf {
    a: f32,
    b: f32,
}

impl Svf {
    /// Band-pass output with unit gain at its centre.
    #[inline]
    fn band(&mut self, x: f32, (a1, a2, a3, k): (f32, f32, f32, f32)) -> f32 {
        let v3 = x - self.b;
        let v1 = a1 * self.a + a2 * v3;
        let v2 = self.b + a2 * self.a + a3 * v3;
        self.a = 2.0 * v1 - self.a;
        self.b = 2.0 * v2 - self.b;
        k * v1
    }
}

/// The mixer's side: the one car's oscillators and filters.
pub(crate) struct Synth {
    set: SoundSet,
    s: CarState,
    // engine
    rpm: f32,
    load: f32,
    dip: f32,
    phase: f32,
    fire: f32,
    spool: f32,
    blow: f32,
    clatter: f32,
    pop: f32,
    pop_lp: f32,
    exhaust: Svf,
    intake: Svf,
    knock: Svf,
    in_lp: [f32; 2],
    boom: f32,
    // chassis
    speed: f32,
    inside: f32,
    open: f32,
    squeal: f32,
    roll_lp: [f32; 2],
    grain: f32,
    wet_lp: f32,
    wind_lp: [f32; 2],
    gust: f32,
    tone: [Svf; 2],
    squeal_ph: f32,
    wobble: f32,
    rain_band: Svf,
    horn: f32,
    horn_ph: [f32; 2],
    horn_lp: f32,
    buffet_ph: f32,
    limit_ph: f32,
    turbo_ph: f32,
    /// Each half order's share, fixed for the set: how unlike the cylinders are.
    uneven: [(f32, f32); ORDERS],
    /// This firing's strength, and the one it moves toward.
    jitter: [f32; 2],
    since_fire: f32,
    mech: [Svf; MECH],
    roll_hp: f32,
    shots: [ShotVoice; SHOTS],
    rng: u32,
}

impl Default for Synth {
    fn default() -> Self {
        Self {
            set: sound_set(None),
            s: CarState::default(),
            rpm: 0.0,
            load: 0.0,
            dip: 1.0,
            phase: 0.0,
            fire: 0.0,
            spool: 0.0,
            blow: 0.0,
            clatter: 0.0,
            pop: 0.0,
            pop_lp: 0.0,
            exhaust: Svf::default(),
            intake: Svf::default(),
            knock: Svf::default(),
            in_lp: [0.0; 2],
            boom: 0.0,
            speed: 0.0,
            inside: 0.0,
            open: 0.0,
            squeal: 0.0,
            roll_lp: [0.0; 2],
            grain: 0.0,
            wet_lp: 0.0,
            wind_lp: [0.0; 2],
            gust: 0.0,
            tone: [Svf::default(); 2],
            squeal_ph: 0.0,
            wobble: 0.0,
            rain_band: Svf::default(),
            horn: 0.0,
            horn_ph: [0.0; 2],
            horn_lp: 0.0,
            buffet_ph: 0.0,
            limit_ph: 0.0,
            turbo_ph: 0.0,
            uneven: std::array::from_fn(|i| {
                let h = crate::city::hash32(i as u32 + 11);
                (0.3 + 0.7 * (h & 0xffff) as f32 / 65_535.0, (h >> 16) as f32 / 65_535.0)
            }),
            jitter: [1.0; 2],
            since_fire: 0.0,
            mech: [Svf::default(); MECH],
            roll_hp: 0.0,
            shots: [ShotVoice::default(); SHOTS],
            rng: 0x9e37_79b9,
        }
    }
}

/// The share of the way one sample moves toward its target with time constant `tau` s.
#[inline]
fn ease(tau: f32, rate: f32) -> f32 {
    1.0 - (-1.0 / (tau * rate)).exp()
}

#[inline]
fn sin1(x: f32) -> f32 {
    (TAU * x).sin()
}

impl Synth {
    pub(crate) fn set(&mut self, set: SoundSet) {
        self.set = set;
    }

    pub(crate) fn state(&mut self, s: CarState) {
        if self.rpm <= 0.0 {
            self.rpm = s.rpm;
        }
        self.s = s;
    }

    pub(crate) fn shot(&mut self, shot: Shot, rate: f32) {
        // a free voice, else the one nearest its end
        let v = self.shots.iter_mut().max_by_key(|v| if v.shot.is_none() { u32::MAX } else { u32::MAX - 1 - (v.end - v.t) }).expect("voices");
        *v = ShotVoice { shot: Some(shot), t: 0, end: (shot.lasts_s() * rate) as u32, ..ShotVoice::default() };
    }

    pub(crate) fn render(&mut self, part: Part, out: &mut [f32], rate: f32) {
        match part {
            Part::Engine => self.engine(out, rate),
            Part::Chassis => self.chassis(out, rate),
        }
    }

    fn engine(&mut self, out: &mut [f32], rate: f32) {
        let (set, s) = (self.set, self.s);
        let cyl = f32::from(set.cylinders.max(1));
        let redline = s.redline_rpm.max(1000.0);
        let (a_rpm, a_load, a_dip, a_spool) = (ease(0.05, rate), ease(0.035, rate), ease(0.025, rate), ease(0.35, rate));
        let target_load = s.throttle.abs().clamp(0.0, 1.0);
        let dip = if s.shifting { 0.45 } else { 1.0 };
        let frac = (self.rpm / redline).clamp(0.0, 1.2);
        let exhaust = svf_coeffs(set.exhaust_hz * (1.0 + 0.3 * frac), 2.0, rate);
        let intake = svf_coeffs(700.0 + 1500.0 * set.rasp + 900.0 * frac, 1.2, rate);
        let knock = svf_coeffs(2_300.0, 2.5, rate);
        let muffle = self.inside * (1.0 - self.open);
        let cut = 9_000.0 + (350.0 + 1_000.0 * self.load - 9_000.0) * muffle;
        let in_a = one_pole_coeff(cut, rate);
        let boom_a = one_pole_coeff(180.0, rate);
        let a_cabin = ease(0.12, rate);
        let a_jitter = ease(0.004, rate);
        // the firing tone at idle, which the noise's octaves are set under
        let idle_frac = (s.idle_rpm / redline).clamp(0.0, 1.0);
        let idle_tone = set.level * 0.34 * (0.55 + 0.45 * idle_frac) * 0.14;
        // each octave's band of noise, scaled so that bursts of it come to its level
        let bands: [((f32, f32, f32, f32), f32); MECH] = std::array::from_fn(|i| {
            let hz = 125.0 * (1 << i) as f32;
            let q = 1.4;
            // uniform noise through a band of width hz / q, its bursts' mean square 0.2
            let rms = (0.2 / 3.0 * std::f32::consts::PI * hz / q / rate).sqrt();
            (svf_coeffs(hz, q, rate), idle_tone * std::f32::consts::FRAC_1_SQRT_2 * 10f32.powf(set.mech_db[i] / 20.0) / rms)
        });
        for x in out.iter_mut() {
            self.rpm += (s.rpm - self.rpm) * a_rpm;
            self.load += (target_load - self.load) * a_load;
            self.dip += (dip - self.dip) * a_dip;
            self.inside += (s.inside - self.inside) * a_cabin;
            self.open += (s.open - self.open) * a_cabin;
            if self.rpm < 50.0 {
                *x = 0.0;
                continue;
            }
            let frac = (self.rpm / redline).clamp(0.0, 1.2);
            // one cycle of the engine is two turns
            self.phase += self.rpm / 120.0 / rate;
            self.phase -= self.phase.floor();
            let p = self.phase;
            let bright = 0.6 * self.load + 0.4 * frac;
            let mut tone = sin1(cyl * p)
                + (0.55 - 0.1 * bright) * sin1((2.0 * cyl * p).fract() + 0.17)
                + (0.08 + 0.24 * bright * set.rasp) * sin1((3.0 * cyl * p).fract() + 0.37)
                + 0.24 * bright * set.rasp * sin1((4.0 * cyl * p).fract() + 0.06);
            tone += set.burble * (0.34 * sin1((0.5 * cyl * p).fract()) + 0.2 * (sin1(((cyl - 1.0) * p).fract() + 0.3) + sin1(((cyl + 1.0) * p).fract() + 0.7)));
            // the other half orders: no two cylinders breathe alike
            let count = (4 * usize::from(set.cylinders.max(1))).min(ORDERS);
            for k in 1..count {
                if k % usize::from(set.cylinders.max(1)) != 0 {
                    let (weight, at) = self.uneven[k];
                    tone += (0.05 + 0.3 * set.burble) * weight * (cyl / (cyl + k as f32)) * sin1((k as f32 * p + at).fract());
                }
            }
            let noise = xorshift_f32(&mut self.rng);
            let pulse = 0.5 + 0.5 * (TAU * (cyl * p).fract()).cos();
            let roar = self.intake.band(noise, intake) * pulse * pulse * set.noise * (0.15 + 0.85 * self.load) * 0.9;
            // each firing knocks a diesel's injectors
            let fire = (cyl * p).fract();
            if fire < self.fire {
                self.clatter = 0.75 + 0.25 * noise.abs();
                // no two firings are equal, least of all at idle
                self.jitter[1] = 1.0 + (0.2 - 0.12 * self.load) * xorshift_f32(&mut self.rng);
                self.since_fire = 0.0;
            }
            self.jitter[0] += (self.jitter[1] - self.jitter[0]) * a_jitter;
            let burst = (1.0 - self.since_fire).max(0.0);
            self.since_fire += self.rpm / 120.0 * cyl / rate / 0.6;
            let white = xorshift_f32(&mut self.rng);
            let mut mech = 0.0;
            for (band, (co, amp)) in self.mech.iter_mut().zip(&bands) {
                mech += amp * band.band(white * burst, *co);
            }
            mech *= (1.0 + 0.8 * frac.min(1.0) + 0.3 * self.load) * self.dip;
            self.fire = fire;
            self.clatter *= 1.0 - ease(0.0016, rate);
            let clatter = self.knock.band(noise, knock) * self.clatter * set.diesel * (1.3 - 0.8 * frac.min(1.0));
            let pipe = self.exhaust.band(tone, exhaust);
            let mut gain = set.level * (0.34 + 0.66 * self.load) * (0.55 + 0.45 * frac.min(1.0)) * self.dip;
            // the limiter cuts the spark
            if self.load > 0.5 && self.rpm > redline {
                self.limit_ph = (self.limit_ph + 14.0 / rate).fract();
                gain *= 0.78 + 0.22 * sin1(self.limit_ph);
            }
            let mut y = gain * self.jitter[0] * (0.13 * (tone + 0.5 * pipe) + 0.10 * roar) + set.level * 0.05 * clatter + mech;
            // the turbo spools with load and revs, and blows off when the throttle shuts
            self.spool += (self.load * frac.min(1.0) - self.spool) * a_spool;
            if set.turbo > 0.0 {
                self.blow *= 1.0 - ease(0.12, rate);
                if target_load < 0.05 && self.load > 0.4 && self.spool > 0.35 {
                    self.blow = self.blow.max(self.spool);
                }
                self.turbo_ph = (self.turbo_ph + (1_500.0 + 4_300.0 * self.spool) / rate).fract();
                y += set.turbo * (self.spool * self.spool * 0.028 * sin1(self.turbo_ph) + self.blow * self.blow * 0.07 * noise);
            }
            // overrun: unburnt fuel cracks in the pipe
            if set.pops > 0.0 && self.load < 0.08 && self.rpm > 0.4 * redline && s.speed_mps.abs() > 3.0 && (xorshift_f32(&mut self.rng) * 0.5 + 0.5) < 7.0 * set.pops / rate {
                self.pop = 0.5 + 0.5 * noise.abs();
            }
            self.pop *= 1.0 - ease(0.009, rate);
            self.pop_lp += 0.2 * (noise * self.pop - self.pop_lp);
            y += 0.22 * self.pop_lp;
            // the cabin takes the top off and booms a little at the bottom
            let muffle = self.inside * (1.0 - self.open);
            self.in_lp[0] += in_a * (y - self.in_lp[0]);
            self.in_lp[1] += in_a * (self.in_lp[0] - self.in_lp[1]);
            self.boom += boom_a * (y - self.boom);
            let heard = y + (self.in_lp[1] - y) * muffle + 0.3 * muffle * self.boom;
            // the bulkhead and the glass take some 8 dB; the seat keeps more of it, as a driver
            // hears it who also feels it
            *x = heard * (1.0 - 0.35 * muffle) * ENGINE_LIFT;
        }
    }

    fn chassis(&mut self, out: &mut [f32], rate: f32) {
        let (set, s) = (self.set, self.s);
        let grounded = s.wheels.iter().filter(|w| w.on_ground).count() as f32 / 4.0;
        let (a_speed, a_up, a_down, a_horn, a_off, a_cabin) = (ease(0.08, rate), ease(0.02, rate), ease(0.09, rate), ease(0.008, rate), ease(0.035, rate), ease(0.12, rate));
        let squeal_to = s.squeal();
        let locked = s.locked();
        let loose = s.loose();
        let v = self.speed;
        let (cut, level) = match s.surface {
            Surface::Asphalt => (600.0 + 22.0 * v, 0.9),
            Surface::Concrete => (850.0 + 26.0 * v, 1.0),
            Surface::Gravel => (2_600.0, 1.3),
            Surface::Grass => (380.0 + 8.0 * v, 0.9),
            Surface::Metal => (1_600.0, 1.1),
            Surface::Wood => (500.0, 1.1),
            Surface::Tile => (1_200.0 + 20.0 * v, 1.0),
        };
        // through the floor the road is a drone between 100 and 400 Hz
        let shut = self.inside * (1.0 - self.open);
        let cut = cut + (230.0 + 5.0 * v - cut) * shut;
        let roll_a = one_pole_coeff(cut, rate);
        let wet_a = one_pole_coeff(3_500.0, rate);
        let muffle = self.inside * (1.0 - self.open);
        let wind_cut = (260.0 + 30.0 * v) * (1.0 - 0.7 * muffle);
        let hp_a = one_pole_coeff(110.0, rate);
        let wind_a = one_pole_coeff(wind_cut, rate);
        let grain_rate = if s.surface == Surface::Gravel { v * 45.0 } else { 0.0 };
        // recorded squeals sing near 1.1 and 2 kHz
        let pitch = if locked { 750.0 } else { 1_130.0 + 90.0 * self.wobble };
        let tone = [svf_coeffs(pitch, 24.0, rate), svf_coeffs(pitch * 1.8, 30.0, rate)];
        let rain_band = svf_coeffs(2_100.0, 2.0, rate);
        let horn_a = one_pole_coeff(2_800.0 - 1_900.0 * muffle, rate);
        for x in out.iter_mut() {
            self.speed += (s.speed_mps.abs() - self.speed) * a_speed;
            self.inside += (s.inside - self.inside) * a_cabin;
            self.open += (s.open - self.open) * a_cabin;
            let v = self.speed;
            let muffle = self.inside * (1.0 - self.open);
            let noise = xorshift_f32(&mut self.rng);
            let other = xorshift_f32(&mut self.rng);
            // rolling
            self.roll_lp[0] += roll_a * (noise - self.roll_lp[0]);
            self.roll_lp[1] += roll_a * (self.roll_lp[0] - self.roll_lp[1]);
            let roll = level * (v / 30.0).min(1.4).powf(1.2) * grounded;
            self.roll_hp += hp_a * (self.roll_lp[1] - self.roll_hp);
            let floor = self.roll_lp[1] - self.roll_hp * muffle;
            let mut y = 0.22 * roll * floor * (1.0 + 0.2 * muffle);
            // stones against the arches
            if (other * 0.5 + 0.5) < grain_rate / rate {
                self.grain = noise.abs();
            }
            self.grain *= 1.0 - ease(0.002, rate);
            y += 0.09 * self.grain * noise * grounded * (1.0 - 0.6 * muffle);
            // water thrown off the tread
            self.wet_lp += wet_a * (noise - self.wet_lp);
            y += 0.05 * s.wetness * (v / 30.0).min(1.3) * grounded * (noise - self.wet_lp) * (1.0 - 0.7 * muffle);
            // slip: a squeal on a hard surface, a spray of stones on a loose one
            let a = if squeal_to > self.squeal { a_up } else { a_down };
            self.squeal += (squeal_to - self.squeal) * a;
            self.wobble += 0.0009 * (other - self.wobble * 0.2);
            self.wobble = self.wobble.clamp(-1.0, 1.0);
            if loose {
                y += 0.16 * self.squeal * self.roll_lp[0] * (1.0 - 0.5 * muffle);
            } else if self.squeal > 1e-4 {
                self.squeal_ph = (self.squeal_ph + pitch * (1.0 + 0.012 * noise) / rate).fract();
                let q = self.tone[0].band(noise, tone[0]) * 4.0 + self.tone[1].band(noise, tone[1]) * 1.6;
                let sing = if locked { 0.25 } else { 0.55 } * sin1(self.squeal_ph);
                y += 0.2 * self.squeal * (q + sing) * (1.0 - 0.65 * s.wetness) * (1.0 - 0.5 * muffle);
                // the scrub of the rubber under it
                y += 0.06 * self.squeal * (noise - self.wet_lp) * if locked { 0.8 } else { 0.2 } * (1.0 - 0.6 * muffle);
            }
            // wind, gusting; an open window beats
            self.wind_lp[0] += wind_a * (other - self.wind_lp[0]);
            self.wind_lp[1] += wind_a * (self.wind_lp[0] - self.wind_lp[1]);
            self.gust += 0.00004 * (noise * 40.0 - self.gust);
            let mut wind = 0.55 * (v / 40.0).min(1.6).powf(2.2) + 0.04 * smooth(4.0, 15.0, s.wind_mps);
            wind *= (1.0 + 0.25 * self.gust.clamp(-1.0, 1.0)) * (1.0 - 0.65 * muffle);
            let buffet = self.inside * self.open * smooth(5.0, 20.0, v);
            if buffet > 0.001 {
                self.buffet_ph = (self.buffet_ph + 15.0 / rate).fract();
                wind *= 1.0 + 0.9 * buffet * sin1(self.buffet_ph);
            }
            y += wind * self.wind_lp[1];
            // rain drumming on the roof
            if self.inside > 0.01 && s.rain_mm_h > 0.05 {
                let drop = if (other * 0.5 + 0.5) < (70.0 * s.rain_mm_h).min(500.0) / rate { noise } else { 0.0 };
                y += 0.35 * self.inside * self.rain_band.band(drop * 6.0, rain_band);
            }
            // horn
            let want = if s.horn { 1.0 } else { 0.0 };
            self.horn += (want - self.horn) * if s.horn { a_horn } else { a_off };
            if self.horn > 1e-4 {
                let mut h = 0.0;
                for k in 0..2 {
                    self.horn_ph[k] = (self.horn_ph[k] + set.horn_hz[k] / rate).fract();
                    let p = self.horn_ph[k];
                    h += sin1(p) + 0.45 * sin1((3.0 * p).fract()) + 0.2 * sin1((5.0 * p).fract());
                }
                self.horn_lp += horn_a * (h - self.horn_lp);
                y += 0.11 * self.horn * self.horn_lp * (1.0 - 0.35 * muffle);
            }
            *x = y * ROAD_LIFT;
        }
        for i in 0..SHOTS {
            let Some(shot) = self.shots[i].shot else { continue };
            let mut v = self.shots[i];
            for x in out.iter_mut() {
                if v.t >= v.end {
                    break;
                }
                let t = v.t as f32 / rate;
                let n = xorshift_f32(&mut self.rng);
                // a soft start and a soft end: no step
                let shape = (t / 0.0012).min(1.0) * ((v.end - v.t) as f32 / (0.008 * rate)).min(1.0);
                *x += shape * shot_sample(shot, t, n, &mut v, self.inside * (1.0 - self.open), rate);
                v.t += 1;
            }
            if v.t >= v.end {
                v.shot = None;
            }
            self.shots[i] = v;
        }
    }
}

/// One shot at `t` s with noise `n`, heard through a shut cabin by `muffle`.
fn shot_sample(shot: Shot, t: f32, n: f32, v: &mut ShotVoice, muffle: f32, rate: f32) -> f32 {
    let hit = |at: f32, tau: f32| if t >= at { ((t - at) / 0.001).min(1.0) * (-(t - at) / tau).exp() } else { 0.0 };
    let tone = |hz: f32| (TAU * hz * t).sin();
    let lp = &mut v.lp;
    let mut low = |cut: f32| {
        *lp += one_pole_coeff(cut, rate) * (n - *lp);
        *lp
    };
    match shot {
        Shot::Handle => 0.15 * hit(0.0, 0.004) * (tone(1_400.0) + 0.5 * n) + 0.12 * hit(0.045, 0.006) * (tone(760.0) + 0.3 * n),
        Shot::Latch => 0.25 * hit(0.0, 0.005) * (0.6 * tone(1_850.0) + 0.5 * n) + 0.21 * hit(0.028, 0.009) * (tone(880.0) + 0.3 * n),
        Shot::Slam(leaf, k) => {
            // the leaf's own notes: a door, a slider, a trunk lid, a bonnet's thin sheet
            let (boom, low_note, high_note, ring_s) = match leaf {
                Leaf::Door => (105.0, 370.0, 640.0, 0.03),
                Leaf::Slide => (95.0, 520.0, 1_150.0, 0.035),
                Leaf::Trunk => (78.0, 430.0, 820.0, 0.04),
                Leaf::Bonnet => (90.0, 520.0, 1_100.0, 0.05),
            };
            // the leaf arrives over some milliseconds as the seal takes it
            let arrive = (t / 0.009).min(1.0);
            let body = hit(0.0, 0.065) * (tone(boom) + 0.4 * tone(boom * 0.6));
            let panel = hit(0.0, ring_s) * (tone(low_note) + 0.7 * tone(high_note)) + 1.6 * hit(0.0, ring_s) * v.band.band(n, svf_coeffs(high_note, 1.5, rate));
            let air = hit(0.0, 0.035) * low(650.0);
            let latch = hit(0.012, 0.006) * (0.5 * tone(1_250.0) + 0.5 * n);
            // inside the car the shell keeps only the thump
            let mids = 1.0 - 0.85 * muffle;
            // a shut door is well over an idling engine: some 10 dB at the peak
            1.8 * (arrive * k * ((0.16 - 0.09 * mids) * body + 0.16 * mids * panel + 0.3 * air) + (0.3 + 0.7 * k) * 0.08 * mids * latch)
        }
        Shot::Strut => {
            let env = (t / 0.06).min(1.0) * if t > 0.7 { (1.0 - (t - 0.7) / 0.2).max(0.0) } else { 1.0 };
            env * (0.035 * (n - low(2_400.0)) + 0.012 * tone(215.0 - 30.0 * t))
        }
        Shot::Rail => {
            let env = (t / 0.08).min(1.0) * ((0.9 - t) / 0.15).clamp(0.0, 1.0);
            let wheels = 0.6 + 0.4 * tone(23.0);
            env * wheels * (0.18 * low(420.0) + 0.02 * v.band.band(n, svf_coeffs(900.0, 2.0, rate)))
        }
        Shot::Lock => {
            let clack = |at: f32| hit(at, 0.012) * (0.5 * tone(520.0) + 0.3 * tone(1_700.0) + 0.6 * n);
            0.09 * (clack(0.0) + 0.7 * clack(0.045))
        }
        Shot::Bump { strength, rear } => {
            let body = hit(0.0, 0.06) * tone(if rear { 57.0 } else { 74.0 });
            let thud = hit(0.0, 0.03) * low(380.0);
            let rattle = hit(0.012, 0.02) * n;
            strength * (0.30 * body + 0.9 * thud + 0.03 * rattle)
        }
        // a dull knock through the floor, eased in: nothing sharp
        Shot::Clunk => (t / 0.004).min(1.0) * (0.06 * hit(0.0, 0.022) * tone(96.0) + 0.035 * hit(0.0, 0.012) * low(350.0)),
        // a relay: a small ringing strip near 650 Hz
        Shot::Tick(on) => 0.09 * hit(0.0, 0.0045) * (tone(if on { 680.0 } else { 560.0 }) + 0.2 * n),
    }
}

/// Set by [`lock`], heard by the player's car at its next frame.
static LOCKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A driver locked (or unlocked) the car by the player: its actuators clack once.
pub fn lock() {
    LOCKS.fetch_add(1, Ordering::Relaxed);
}

/// The controller's two motors, 0..1: the heavy one and the light one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rumble {
    pub low: f32,
    pub high: f32,
}

/// The car as the game hands it over.
#[derive(Clone, Copy, Debug)]
pub struct CarInput<'a> {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    /// Unit, toward the nose.
    pub forward: [f32; 3],
    pub state: CarState,
    /// The profile's `sound_set`.
    pub sound_set: Option<&'a str>,
}

/// What a door, trunk or bonnet of the car just did (eo-agents `occupants::openings`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DoorEvent {
    /// The catch let go.
    Unlatched,
    /// The end of the travel, at this speed (travel a second).
    Stopped(f32),
    /// The catch caught, at this speed.
    Latched(f32),
}

/// The city heard from the player's car: -9 dB and a 900 Hz cut with all shut.
/// Estimates for a closed passenger car.
pub fn cabin(inside: f32, open: f32) -> Street {
    let k = inside.clamp(0.0, 1.0) * (1.0 - open.clamp(0.0, 1.0));
    if k <= 0.001 {
        return Street::default();
    }
    Street { gain: 1.0 - 0.65 * k, cut_hz: (20_000f32.ln() + (900f32.ln() - 20_000f32.ln()) * k).exp() }
}

#[derive(Default)]
pub struct CarAudio {
    engine: Handle,
    chassis: Handle,
    set: Option<SoundSet>,
    prev: Option<CarState>,
    /// The widest any opening stands, 0..1.
    open: f32,
    /// Seconds since which a latch caught is still recent.
    slammed: f32,
    locks: Option<u32>,
    near: [f32; 3],
    at: [f32; 3],
    /// Seconds the chassis voice stays after the car was left or a door moved.
    linger: f32,
    cooldown: [f32; 2],
    horn: bool,
    indicator: bool,
    shook: f32,
    buzz: f32,
    rumble: Rumble,
    /// The last state sent, for a report and tests.
    pub last: CarState,
    pub shots: u64,
}

/// The player's own car in the city's mix, 9 dB up, and what runs on (the engine; the tyres, the wind
/// and the horn) up again over its doors and blows: at full throttle it lay under the city's own bed,
/// and it is what one drives by. The master's limiter holds a crash.
const OWN_CAR_GAIN: f32 = 2.8;
const ENGINE_LIFT: f32 = 2.3;
const ROAD_LIFT: f32 = 1.8;

impl CarAudio {
    /// Where the player stands when in no car: a lock tried there is heard there.
    pub fn set_near(&mut self, at: [f32; 3]) {
        self.near = at;
    }

    pub fn horn(&mut self, on: bool) {
        self.horn = on;
    }

    /// The indicators' lamps, lit or not, as they blink.
    pub fn indicator(&mut self, e: &mut Engine, lit: bool) {
        if lit != self.indicator {
            self.indicator = lit;
            self.shoot(e, Shot::Tick(lit));
        }
    }

    /// A door, trunk or bonnet of a car at `at` did `event`.
    pub fn door(&mut self, e: &mut Engine, leaf: Leaf, event: DoorEvent, at: [f32; 3]) {
        self.at = at;
        self.voice(e, at, [0.0; 3]);
        match event {
            DoorEvent::Unlatched => {
                self.shoot(e, Shot::Handle);
                self.shoot(e, Shot::Latch);
                match leaf {
                    Leaf::Trunk | Leaf::Bonnet => self.shoot(e, Shot::Strut),
                    Leaf::Slide => self.shoot(e, Shot::Rail),
                    Leaf::Door => {}
                }
            }
            // the check strap or the strut taking the end of the travel
            DoorEvent::Stopped(speed) => {
                if speed.abs() > 0.6 {
                    self.shoot(e, Shot::Clunk);
                }
            }
            // a door swung shut in half a second moves 2 a second
            DoorEvent::Latched(speed) => {
                self.slammed = 2.0;
                self.shoot(e, Shot::Slam(leaf, 0.25 + 0.75 * smooth(0.4, 3.5, speed.abs())));
            }
        }
    }

    /// How far the widest opening of the driven car stands open, for the mix.
    pub fn set_open(&mut self, fraction: f32) {
        self.open = smooth(0.0, 0.25, fraction);
    }

    pub fn open_fraction(&self) -> f32 {
        self.open
    }

    /// Where the car (or its last door heard) is.
    pub fn at(&self) -> [f32; 3] {
        self.at
    }

    /// The player got in or out with no latch heard (the driver's door of that animation
    /// reports none): one latches and shuts.
    pub fn door_unreported(&mut self, e: &mut Engine, at: [f32; 3]) {
        if self.slammed > 0.0 {
            return;
        }
        self.at = at;
        self.voice(e, at, [0.0; 3]);
        self.shoot(e, Shot::Latch);
        self.shoot(e, Shot::Slam(Leaf::Door, 0.55));
    }

    /// The car was struck with `impulse_ns` closing at `closing_mps`: the controller's share.
    pub fn impact(&mut self, impulse_ns: f32, closing_mps: f32) {
        let energy = 0.5 * impulse_ns.max(0.0) * closing_mps.max(0.0);
        self.shook = self.shook.max((energy / 60_000.0).sqrt().min(1.0));
    }

    pub fn rumble(&self) -> Rumble {
        self.rumble
    }

    fn shoot(&mut self, e: &mut Engine, shot: Shot) {
        self.shots += 1;
        self.linger = self.linger.max(shot.lasts_s() + 0.3);
        e.send(Cmd::CarShot(shot));
    }

    fn play(e: &mut Engine, part: Part, pos: [f32; 3], vel: [f32; 3]) -> Handle {
        e.play(Play {
            source: Source::Car(part),
            bus: Bus::Effects,
            priority: 7,
            gain: OWN_CAR_GAIN,
            pitch: 1.0,
            pan: 0.0,
            spatial: Some(Spatial { pos, vel, falloff: Falloff::new(4.0, 250.0, 1.0), doppler: 0.0 }),
            fade_in_s: if part == Part::Engine { 0.25 } else { 0.0 },
            lowpass_hz: 20_000.0,
        })
    }

    fn voice(&mut self, e: &mut Engine, at: [f32; 3], vel: [f32; 3]) {
        if !self.chassis.is_some() {
            self.chassis = Self::play(e, Part::Chassis, at, vel);
        }
    }

    /// Once a frame. `input` is None while the player drives no car.
    pub fn frame(&mut self, e: &mut Engine, input: Option<&CarInput>, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        self.shook *= (-dt / 0.16).exp();
        self.slammed = (self.slammed - dt).max(0.0);
        let locks = LOCKS.load(Ordering::Relaxed);
        if self.locks.replace(locks).is_some_and(|heard| heard != locks) {
            // a locked car is tried from outside: heard at the door the player stands at
            let at = input.map_or(self.near, |i| i.pos);
            self.at = at;
            self.voice(e, at, [0.0; 3]);
            e.update(self.chassis, at, [0.0; 3], 1.0, 1.0, 20_000.0);
            self.shoot(e, Shot::Lock);
        }
        self.cooldown.iter_mut().for_each(|c| *c = (*c - dt).max(0.0));
        let Some(inp) = input else {
            self.rumble = Rumble::default();
            if self.engine.is_some() {
                e.stop(self.engine, 0.35);
                self.engine = Handle(0);
                // the car's state goes quiet; a door may still be heard
                // the revs and the cabin stay while the voice fades: changed at once, it would swell or click
                let quiet = CarState { throttle: 0.0, brake: 0.0, handbrake: false, shifting: false, speed_mps: 0.0, lateral_mps: 0.0, wheels: Default::default(), horn: false, open: self.open, ..self.last };
                e.send(Cmd::Car(quiet));
                self.last = quiet;
            }
            self.prev = None;
            self.linger -= dt;
            if self.linger <= 0.0 && self.chassis.is_some() {
                e.stop(self.chassis, 0.2);
                self.chassis = Handle(0);
            }
            return;
        };
        let mut s = inp.state;
        s.open = s.open.max(self.open);
        s.horn |= self.horn;
        let set = sound_set(inp.sound_set);
        if self.set != Some(set) {
            self.set = Some(set);
            e.send(Cmd::CarSet(set));
        }
        self.at = inp.pos;
        self.linger = self.linger.max(1.0);
        e.send(Cmd::Car(s));
        self.last = s;
        let nose = std::array::from_fn(|i| inp.pos[i] + inp.forward[i] * 1.5);
        if !self.engine.is_some() {
            self.engine = Self::play(e, Part::Engine, nose, inp.vel);
        }
        self.voice(e, inp.pos, inp.vel);
        e.update(self.engine, nose, inp.vel, 1.0, 1.0, 20_000.0);
        e.update(self.chassis, inp.pos, inp.vel, 1.0, 1.0, 20_000.0);

        let mut bumped = 0.0f32;
        if let Some(p) = self.prev {
            if (s.gear != p.gear || s.reverse != p.reverse) && s.rpm > 0.0 {
                self.shoot(e, Shot::Clunk);
                self.shook = self.shook.max(0.08);
            }
            // a wheel pushed up fast, or landing
            for axle in 0..2 {
                let rate = (axle * 2..axle * 2 + 2)
                    .map(|i| {
                        let (a, b) = (p.wheels[i], s.wheels[i]);
                        match (a.on_ground, b.on_ground) {
                            (true, true) => (b.spring_m - a.spring_m).abs() / dt.max(1e-3),
                            (false, true) => (b.spring_m / dt.max(1e-3)).max(0.8),
                            _ => 0.0,
                        }
                    })
                    .fold(0.0, f32::max);
                let strength = smooth(0.22, 1.3, rate);
                if strength > 0.04 && self.cooldown[axle] <= 0.0 && s.speed_mps.abs() > 0.5 {
                    self.cooldown[axle] = 0.11;
                    self.shoot(e, Shot::Bump { strength, rear: axle == 1 });
                    bumped = bumped.max(strength);
                }
            }
        }
        self.prev = Some(s);

        self.shook = self.shook.max(0.7 * bumped);
        let v = s.speed_mps.abs();
        let slip = s.squeal();
        let rough = if s.surface == Surface::Gravel || s.surface == Surface::Grass { 0.3 * smooth(1.0, 15.0, v) } else { 0.0 };
        self.buzz = (0.55 * slip + if s.locked() { 0.3 } else { 0.0 } + rough).min(1.0);
        let engine = if s.redline_rpm > 0.0 { 0.12 * s.throttle * smooth(0.75, 1.0, s.rpm / s.redline_rpm) } else { 0.0 };
        self.rumble = Rumble { low: self.shook.max(0.5 * rough).min(1.0), high: self.buzz.max(engine).max(0.5 * self.shook).min(1.0) };
    }

    /// Stop both voices (the title screen).
    pub fn stop(&mut self, e: &mut Engine) {
        for h in [self.engine, self.chassis] {
            e.stop(h, 0.1);
        }
        (self.engine, self.chassis) = (Handle(0), Handle(0));
        self.prev = None;
    }
}
