//! (`--crash-sound`) A car's crash, made from the blow itself: no recording.
//!
//! A blow of energy `E = J v / 2` (its impulse and closing speed) rings two sets of modes, as
//! any struck body does: the shell's few low ones (the thump) and the panels' many high ones
//! (the sheet metal). Over the tenth of a second the front takes to fold, a run of small
//! buckles rings the panels again and again (the crunch). A fast one also breaks glass. Sound
//! carries off a share of the energy, so the pressure goes with its square root, and a faster
//! blow has a sharper edge, so it reaches higher modes. A body that slides on scrapes: noise
//! whose pitch is the slide speed over the surface's grain and whose power is the friction's.
//!
//! [`CrashSounds`] turns the game's strikes into mixer voices, placed, dulled by the air and
//! late by the way the sound has to come. [`Voice`] is the mixer's side: a fixed pool of them,
//! nothing allocated on the audio thread. The same blow gives the same samples.
//!
//! The numbers someone would tune are the live settings `crash/sound` (eo-data `scoped`), with
//! their sources; [`Settings`] is them as they are now. Numbers here without a source are
//! estimates and say so. Nobody has tuned any by ear.

use crate::city::{hash32, smooth};
use crate::mixer::{Bus, Cmd, Play, Source, Spatial, svf_coeffs, xorshift_f32};
use crate::spatial::{self, Falloff, Listener, one_pole_coeff};
use crate::{Engine, Handle};
use anyhow::{Result, anyhow};
use eo_data::material_live::LiveRecords;
use eo_data::material_record::Value;
use eo_data::scoped::Here;
use std::f32::consts::{PI, TAU};

/// Crash and scrape voices the mixer holds: those below and a few still fading out.
pub const VOICES: usize = 16;
/// Scrapes at once.
const SCRAPES: usize = 4;
/// Blows at once; past it a louder one takes the faintest one's place.
const BLOWS: usize = 8;
/// New blows a frame, the loudest first.
const BLOWS_A_FRAME: usize = 4;
/// Louder than the full blow (`Settings::full_energy_j`) one gains no more than this. Estimate:
/// the limiter's room.
const MOST: f32 = 1.3;
/// The car body's friction in the game (eo-player `vehicle.rs`).
const FRICTION: f32 = 0.4;
/// How long the first hard contact lasts, s. Estimate.
const KNOCK_S: f32 = 0.007;
/// Under this level (about -48 dB) a voice is not worth starting: the street's own bed covers
/// it. Estimate.
const FAINT: f32 = 0.004;

/// Blows heard at these levels start to push the other sounds back, and do so in full. Estimates:
/// about a 10 km/h bump and a 40 km/h crash of the player's own car.
const DUCK_FROM: f32 = 0.25;
const DUCK_FULL: f32 = 0.75;

/// `Settings::crash_near_m` without `--car-sound`. Estimate: about a car's length.
const PLAIN_NEAR_M: f32 = 5.0;

/// The settings' record.
pub const RECORD: &str = "crash/sound";

/// The numbers of the record [`RECORD`], which says what each is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub level: f32,
    pub scrape_level: f32,
    pub full_energy_j: f32,
    pub full_power_w: f32,
    /// Full level inside this of a blow.
    pub crash_near_m: f32,
    pub crash_reach_m: f32,
    pub scrape_reach_m: f32,
    pub grain_m: f32,
    /// (`--car-sound`) The share of every other sound a full blow at the ear takes away, how long
    /// it stays away and how long it takes to come back.
    pub duck: f32,
    pub duck_hold_s: f32,
    pub duck_back_s: f32,
    pub tone: Tone,
}

/// Those of them the mixer makes the sound from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tone {
    /// (`--car-sound`; 0 without) How dense a blow is: a longer crunch, a heavier thump, its body
    /// lifted toward its peak.
    pub punch: f32,
    pub glass_mps: f32,
    pub fold_s: f32,
    pub shell_loss: f32,
    pub panel_loss: f32,
    pub shell_hz: [f32; SHELL],
    pub panel_hz: [f32; PANELS],
    pub glass_hz: [f32; GLASS],
}

impl Settings {
    /// As `s` has them now, everywhere in the world.
    pub fn of(s: &LiveRecords) -> Result<Self> {
        fn list<const N: usize>(s: &LiveRecords, name: &str) -> Result<[f32; N]> {
            let v = s.resolve(&format!("{RECORD}.{name}"), &Here::default(), &Value::Own)?.value.components()?;
            v.iter().map(|&v| v as f32).collect::<Vec<_>>().try_into().map_err(|v: Vec<f32>| anyhow!("{RECORD}.{name}: {} numbers, not {N}", v.len()))
        }
        let one = |name| list::<1>(s, name).map(|[v]| v);
        Ok(Self {
            level: one("level")?,
            scrape_level: one("scrape_level")?,
            full_energy_j: one("full_energy_j")?,
            full_power_w: one("full_power_w")?,
            crash_near_m: one("crash_near_m")?,
            crash_reach_m: one("crash_reach_m")?,
            scrape_reach_m: one("scrape_reach_m")?,
            grain_m: one("grain_m")?,
            duck: one("duck")?,
            duck_hold_s: one("duck_hold_s")?,
            duck_back_s: one("duck_back_s")?,
            tone: Tone {
                punch: one("punch")?,
                glass_mps: one("glass_mps")?,
                fold_s: one("fold_s")?,
                shell_loss: one("shell_loss")?,
                panel_loss: one("panel_loss")?,
                shell_hz: list(s, "shell_hz")?,
                panel_hz: list(s, "panel_hz")?,
                glass_hz: list(s, "glass_hz")?,
            },
        })
    }

    fn crash_falloff(&self) -> Falloff {
        Falloff::new(self.crash_near_m, self.crash_reach_m, 1.0)
    }

    /// Full level inside 4 m of a scrape. Estimate: about a car's length.
    fn scrape_falloff(&self) -> Falloff {
        Falloff::new(4.0, self.scrape_reach_m, 1.0)
    }
}

/// The table's own.
impl Default for Settings {
    fn default() -> Self {
        let mut s = LiveRecords::default();
        // As with the cars' numbers, a broken table is an edit to fix.
        s.add_settings().and_then(|()| Self::of(&s)).unwrap_or_else(|e| panic!("{RECORD}: {e:#}"))
    }
}

/// What was struck, as far as it sounds different.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Struck {
    /// Metal on metal: both ring.
    Car,
    /// Masonry, a pole, anything hard and heavy.
    #[default]
    Hard,
    /// Someone: soft, so the panels are barely struck.
    Soft,
    /// A steel post: it rings on after the blow.
    Pole,
    /// Something loose and light: plastic, wood.
    Prop,
    /// A kerb under the sills: a thump of the wheel and the floor, hardly a panel.
    Kerb,
}

/// A strike as the game measured it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hit {
    /// Tells two equal blows apart.
    pub id: u32,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    /// N s.
    pub impulse_ns: f32,
    pub closing_mps: f32,
    pub struck: Struck,
}

/// A contact sliding now.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rub {
    /// The same for as long as it lasts.
    pub id: u32,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub force_n: f32,
    pub slide_mps: f32,
}

impl Hit {
    fn energy_j(&self) -> f32 {
        0.5 * self.impulse_ns.max(0.0) * self.closing_mps.max(0.0)
    }

    fn level(&self, s: &Settings) -> f32 {
        // loudness grows slower than the blow: a walking-pace knock already outdoes a slammed door
        (self.energy_j() / s.full_energy_j).powf(0.3).min(MOST) * s.level * smooth(0.1, 0.8, self.closing_mps)
    }
}

impl Rub {
    fn level(&self, s: &Settings) -> f32 {
        (FRICTION * self.force_n.max(0.0) * self.slide_mps.max(0.0) / s.full_power_w).sqrt().min(1.0) * s.level * s.scrape_level
    }
}

/// How sharp a blow is: the frequency its force reaches up to, Hz. Estimate: 1,200 at walking
/// speed (struck sheet steel rings mostly from 500 Hz to 2 kHz), 6,000 from 14 m/s.
fn edge_hz(closing_mps: f32) -> f32 {
    1_200.0 + 4_800.0 * (closing_mps / 14.0).clamp(0.0, 1.0).powf(1.3)
}

struct Ringing {
    handle: Handle,
    until: f64,
    heard: f32,
}

struct Rubbing {
    id: u32,
    handle: Handle,
    level: f32,
    rub: Rub,
    seen: bool,
}

/// The crashes and scrapes of the cars around the listener.
#[derive(Default)]
pub struct CrashSounds {
    /// None: the table's own, read at the first frame.
    settings: Option<Settings>,
    /// The revision `settings` was read at.
    tuned: Option<u64>,
    time: f64,
    /// Blows on their way: when each is heard.
    coming: Vec<(f64, Hit)>,
    ringing: Vec<Ringing>,
    rubs: Vec<Rub>,
    rubbing: Vec<Rubbing>,
    /// Blows sounded and scrapes started, for a report.
    pub blows: u64,
    pub scrapes: u64,
}

impl CrashSounds {
    /// Sound by the numbers `read` gives, asked for again only when `at`, the settings'
    /// revision, is another than the last time.
    pub fn tune(&mut self, at: u64, read: impl FnOnce() -> Result<Settings>) {
        if self.tuned == Some(at) {
            return;
        }
        self.tuned = Some(at);
        match read() {
            Ok(s) => self.settings = Some(s),
            Err(e) => eprintln!("{RECORD}: {e:#}"),
        }
    }

    pub fn hit(&mut self, hit: Hit) {
        self.coming.push((f64::NAN, hit));
    }

    /// A contact sliding in this frame. One not named again by the next `frame` fades out.
    pub fn rub(&mut self, rub: Rub) {
        self.rubs.push(rub);
    }

    /// Once a frame, `dt` s after the last.
    pub fn frame(&mut self, e: &mut Engine, listener: &Listener, dt: f32) {
        let mut s = *self.settings.get_or_insert_with(Settings::default);
        if !crate::car::car_sound() {
            (s.duck, s.tone.punch, s.crash_near_m) = (0.0, 0.0, PLAIN_NEAR_M);
        }
        self.time += f64::from(dt.max(0.0));
        let now = self.time;
        self.ringing.retain(|r| r.until > now);
        let away = |pos: [f32; 3]| spatial::len(spatial::sub(pos, listener.pos));
        let heard = |h: &Hit| h.level(&s) * spatial::attenuation(away(h.pos), &s.crash_falloff());
        for (due, hit) in &mut self.coming {
            if due.is_nan() {
                *due = now + f64::from(away(hit.pos) / spatial::SPEED_OF_SOUND);
            }
        }
        self.coming.retain(|(_, h)| heard(h) > FAINT);
        self.coming.sort_by(|a, b| heard(&b.1).total_cmp(&heard(&a.1)));
        let mut room = BLOWS_A_FRAME;
        self.coming.retain(|&(due, hit)| {
            if due > now {
                return true;
            }
            let heard = heard(&hit);
            if room > 0 && self.ringing.len() >= BLOWS {
                let (k, faintest) = self.ringing.iter().enumerate().min_by(|a, b| a.1.heard.total_cmp(&b.1.heard)).expect("some ring");
                if faintest.heard < heard {
                    e.stop(self.ringing.swap_remove(k).handle, 0.01);
                }
            }
            if room > 0 && self.ringing.len() < BLOWS {
                room -= 1;
                self.blows += 1;
                let blow = Blow { closing_mps: hit.closing_mps, struck: hit.struck, seed: hash32(hit.id ^ hit.impulse_ns.to_bits()) | 1 };
                e.send(Cmd::Tone(s.tone));
                let handle = e.play(Play {
                    source: Source::Crash(blow),
                    bus: Bus::Effects,
                    priority: 6,
                    gain: hit.level(&s),
                    pitch: 1.0,
                    pan: 0.0,
                    spatial: Some(Spatial { pos: hit.pos, vel: hit.vel, falloff: s.crash_falloff(), doppler: 0.0 }),
                    fade_in_s: 0.0,
                    lowpass_hz: 20_000.0,
                });
                // a hard one near by takes the ear: everything else steps back for a moment
                let to = 1.0 - s.duck * smooth(DUCK_FROM, DUCK_FULL, heard);
                if to < 1.0 {
                    e.send(Cmd::Duck { to, hold_s: s.duck_hold_s, back_s: s.duck_back_s });
                }
                self.ringing.push(Ringing { handle, until: now + f64::from(blow.lasts_s(&s.tone)), heard });
            }
            false
        });
        self.scrape(e, &s, away, dt);
    }

    fn scrape(&mut self, e: &mut Engine, s: &Settings, away: impl Fn([f32; 3]) -> f32, dt: f32) {
        self.rubs.retain(|r| r.level(s) * spatial::attenuation(away(r.pos), &s.scrape_falloff()) > FAINT);
        self.rubs.sort_by(|a, b| b.level(s).total_cmp(&a.level(s)));
        for v in &mut self.rubbing {
            v.seen = false;
        }
        for rub in self.rubs.drain(..) {
            if let Some(v) = self.rubbing.iter_mut().find(|v| v.id == rub.id) {
                v.rub = rub;
                v.seen = true;
            } else if self.rubbing.len() < SCRAPES {
                self.scrapes += 1;
                e.send(Cmd::Tone(s.tone));
                let handle = e.play(Play {
                    source: Source::Scrape { seed: hash32(rub.id) | 1 },
                    bus: Bus::Effects,
                    priority: 5,
                    gain: 0.0,
                    pitch: 1.0,
                    pan: 0.0,
                    spatial: Some(Spatial { pos: rub.pos, vel: rub.vel, falloff: s.scrape_falloff(), doppler: 1.0 }),
                    fade_in_s: 0.0,
                    lowpass_hz: 20_000.0,
                });
                self.rubbing.push(Rubbing { id: rub.id, handle, level: 0.0, rub, seen: true });
            }
        }
        // The press jumps from step to step: up in 30 ms, down in 120 (estimates).
        for v in &mut self.rubbing {
            let want = if v.seen { v.rub.level(s) } else { 0.0 };
            let tau = if want > v.level { 0.03 } else { 0.12 };
            v.level += (want - v.level) * (1.0 - (-dt / tau).exp());
            e.update(v.handle, v.rub.pos, v.rub.vel, v.level, v.rub.slide_mps * s.grain_m.recip() / SCRAPE_HZ, 20_000.0);
        }
        self.rubbing.retain(|v| {
            let on = v.seen || v.level > FAINT;
            if !on {
                e.stop(v.handle, 0.05);
            }
            on
        });
    }

    /// The scrapes sounding now.
    pub fn scraping(&self) -> usize {
        self.rubbing.len()
    }
}

/// The tyre squeal's level from one wheel's slip, 0..1: how far it is past the grip's peak,
/// sideways (`slip_angle_rad`) or along (`slip_mps`, against the road's `speed_mps`).
///
/// A tyre grips hardest near 8 degrees or 12 % slip and is heard from about there. Estimates.
pub fn squeal(slip_angle_rad: f32, slip_mps: f32, speed_mps: f32) -> f32 {
    let speed = speed_mps.abs();
    let past = (slip_angle_rad.abs() / 8f32.to_radians()).hypot(slip_mps.abs() / (0.12 * speed + 0.6));
    smooth(0.9, 2.2, past) * smooth(1.0, 4.0, speed.max(slip_mps.abs()))
}

/// What the mixer sounds a blow from. Its level is the voice's gain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blow {
    pub closing_mps: f32,
    pub struck: Struck,
    pub seed: u32,
}

impl Blow {
    fn breaks_glass(&self, tone: &Tone) -> bool {
        self.closing_mps > tone.glass_mps && !matches!(self.struck, Struck::Soft | Struck::Kerb)
    }

    fn lasts_s(&self, tone: &Tone) -> f32 {
        (if self.breaks_glass(tone) { 1.4 } else { 0.9 }) + if tone.punch > 0.0 { 0.3 } else { 0.0 }
    }
}

/// The scrape's pitch at rate 1, Hz.
const SCRAPE_HZ: f32 = 2_000.0;

const SHELL: usize = 4;
const PANELS: usize = 12;
const GLASS: usize = 6;

#[derive(Clone, Copy, Default)]
struct Mode {
    b1: f32,
    b2: f32,
    gain: f32,
    y1: f32,
    y2: f32,
}

impl Mode {
    /// Rings at `hz` for 1 / (pi hz loss) s and starts at `gain` for a unit tap.
    fn new(hz: f32, loss: f32, gain: f32, rate: f32) -> Self {
        let hz = hz.min(rate * 0.4);
        let r = (-PI * hz * loss / rate).exp();
        let w = TAU * hz / rate;
        Self { b1: 2.0 * r * w.cos(), b2: r * r, gain: gain * w.sin(), y1: 0.0, y2: 0.0 }
    }

    /// Scaled so that noise of level 1 keeps it at level 1, whatever its pitch and loss.
    fn driven(hz: f32, loss: f32, gain: f32, rate: f32) -> Self {
        Self::new(hz, loss, gain * (4.0 * PI * hz * loss / rate).sqrt(), rate)
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.gain * x + self.b1 * self.y1 - self.b2 * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// One crash or scrape voice's state, held by the mixer.
#[derive(Clone, Copy, Default)]
pub(crate) struct Voice {
    /// The emitter it sounds for (0: free).
    pub(crate) owner: u32,
    blow: Option<Blow>,
    fold_s: f32,
    punch: f32,
    /// How much of the glass goes; 0: it holds.
    shards: f32,
    shell: [Mode; SHELL],
    panels: [Mode; PANELS],
    glass: [Mode; GLASS],
    rng: u32,
    /// Samples played, and of how many.
    t: u32,
    end: u32,
    edge_a: f32,
    lp: [f32; 2],
    chatter: f32,
    grit: [f32; 4],
}

/// Set so that the full blow peaks just under the limiter (0.9) and the full scrape has a level
/// of about -24 dBFS, the bank's loop loudness (tests/crash.rs prints both).
const SHELL_OUT: f32 = 0.20;
const PANEL_OUT: f32 = 0.30;
const CRUNCH_OUT: f32 = 0.30;
const GLASS_OUT: f32 = 0.11;
const SCRAPE_OUT: f32 = 0.20;

impl Voice {
    pub(crate) fn crash(owner: u32, blow: Blow, tone: &Tone, rate: f32) -> Self {
        let mut rng = blow.seed | 1;
        let mut near = |hz: f32| hz * (1.0 + 0.08 * xorshift_f32(&mut rng)); // no two cars alike
        // a kerb is met by a tyre first: no sharp edge to it
        let edge = edge_hz(blow.closing_mps) * if blow.struck == Struck::Kerb { 0.25 } else { 1.0 };
        // a mode over the edge is struck less
        let reach = |hz: f32| 1.0 / (1.0 + (hz / edge).powi(2));
        let metal = match blow.struck {
            Struck::Car => 1.25,
            Struck::Hard => 1.0,
            Struck::Soft => 0.2,
            Struck::Pole => 1.1,
            Struck::Prop => 0.45,
            Struck::Kerb => 0.08,
        };
        let shell = tone.shell_hz.map(|hz| Mode::driven(near(hz), tone.shell_loss, 1.0, rate));
        // a post's own modes die far more slowly than a lined panel's
        let loss = if blow.struck == Struck::Pole { tone.panel_loss * 0.25 } else { tone.panel_loss };
        let panels = tone.panel_hz.map(|hz| Mode::driven(near(hz), loss, metal * reach(hz), rate));
        // thick and short: a shard rings for some milliseconds
        let glass = tone.glass_hz.map(|hz| Mode::new(near(hz), 0.01, 1.0, rate));
        // all of it from 11 m/s over the speed it breaks at (estimate)
        let shards = if blow.breaks_glass(tone) { smooth(tone.glass_mps, tone.glass_mps + 11.0, blow.closing_mps) * 0.7 + 0.3 } else { 0.0 };
        let end = (blow.lasts_s(tone) * rate) as u32;
        Self { owner, blow: Some(blow), fold_s: tone.fold_s, punch: tone.punch, shards, shell, panels, glass, rng, t: 0, end, edge_a: one_pole_coeff(edge, rate), ..Self::default() }
    }

    pub(crate) fn scrape(owner: u32, seed: u32, tone: &Tone, rate: f32) -> Self {
        let panels = tone.panel_hz.map(|hz| Mode::driven(hz, tone.panel_loss, 1.0, rate));
        Self { owner, panels, rng: seed | 1, end: u32::MAX, ..Self::default() }
    }

    /// Fill `out`; `pitch` is a scrape's. False once a crash has rung out.
    pub(crate) fn render(&mut self, out: &mut [f32], rate: f32, pitch: f32) -> bool {
        match self.blow {
            Some(blow) => self.render_crash(out, rate, blow),
            None => self.render_scrape(out, rate, pitch),
        }
        self.skip(out.len() as u32)
    }

    /// Let time pass unheard.
    pub(crate) fn skip(&mut self, n: u32) -> bool {
        self.t = self.t.saturating_add(if self.blow.is_some() { n } else { 0 });
        self.t < self.end
    }

    fn render_crash(&mut self, out: &mut [f32], rate: f32, blow: Blow) {
        let soft = blow.struck == Struck::Soft;
        let per = 1.0 / rate;
        for (i, x) in out.iter_mut().enumerate() {
            let t = (self.t + i as u32) as f32 * per;
            let knock = if t < KNOCK_S { (PI * t / KNOCK_S).sin() } else { 0.0 };
            let mut fold = (t / 0.002).min(1.0) * (-t / self.fold_s).exp();
            if self.punch > 0.0 {
                // the rest of the front goes on folding after the first blow
                fold += 0.30 * self.punch * (t / 0.03).min(1.0) * (-t / (4.0 * self.fold_s)).exp();
            }
            // the buckles: noise with sharp cracks in it
            let u = xorshift_f32(&mut self.rng);
            let crack = xorshift_f32(&mut self.rng);
            let crack = if crack.abs() > 0.985 { crack.signum() * 5.0 } else { 0.0 };
            let noise = (0.35 * u + crack) * fold;
            for lp in 0..2 {
                let input = if lp == 0 { noise } else { self.lp[0] };
                self.lp[lp] += self.edge_a * (input - self.lp[lp]);
            }
            let crunch = self.lp[1];
            let shell: f32 = self.shell.iter_mut().map(|m| m.tick(0.12 * knock + 0.3 * crunch)).sum();
            let panels: f32 = self.panels.iter_mut().map(|m| m.tick(crunch)).sum();
            let mut y = SHELL_OUT * (1.0 + 0.8 * self.punch) * shell + PANEL_OUT * panels + CRUNCH_OUT * crunch * if soft { 0.3 } else { 1.0 };
            if self.shards > 0.0 {
                // the panes go a moment later and fall for a while: taps that grow rare
                let late = t - 0.012;
                let rare = if late > 0.0 { (-late / 0.16).exp() } else { 0.0 };
                let mut shard = 0.0;
                for m in &mut self.glass {
                    let u = xorshift_f32(&mut self.rng);
                    // some 150 taps a second a mode at first
                    let tap = if u.abs() < 150.0 * per * rare { 0.4 + 0.6 * rare } else { 0.0 };
                    shard += m.tick(tap);
                }
                y += GLASS_OUT * self.shards * shard;
            }
            // (no louder than full scale, but fuller under it)
            let full = y * (1.0 + 1.6 * self.punch);
            *x = if self.punch > 0.0 { full / (1.0 + full * full).sqrt() } else { y };
        }
        // ring out to nothing by the end
        let left = self.end.saturating_sub(self.t) as f32 * per;
        if left < 0.1 {
            out.iter_mut().for_each(|x| *x *= left / 0.1);
        }
    }

    fn render_scrape(&mut self, out: &mut [f32], rate: f32, pitch: f32) {
        let hz = SCRAPE_HZ * pitch.clamp(0.05, 4.0);
        let (a1, a2, a3, k) = svf_coeffs(hz, 1.4, rate);
        let (b1, b2, b3, l) = svf_coeffs(hz * 2.3, 2.0, rate);
        // stick and slip, some tens of times a second, faster when faster
        let chatter_a = one_pole_coeff((22.0 * pitch).clamp(8.0, 60.0), rate);
        // noise through a band keeps the same power whatever its width
        let level = SCRAPE_OUT * (0.5 * rate / hz.min(0.4 * rate)).sqrt().min(6.0);
        for x in out.iter_mut() {
            let u = xorshift_f32(&mut self.rng);
            self.chatter += chatter_a * (xorshift_f32(&mut self.rng) - self.chatter);
            let rough = u * (0.55 + (6.0 * self.chatter).abs().min(1.0));
            let mut band = |s: usize, c1: f32, c2: f32, c3: f32, k: f32| {
                let v3 = rough - self.grit[s + 1];
                let v1 = c1 * self.grit[s] + c2 * v3;
                let v2 = self.grit[s + 1] + c2 * self.grit[s] + c3 * v3;
                self.grit[s] = 2.0 * v1 - self.grit[s];
                self.grit[s + 1] = 2.0 * v2 - self.grit[s + 1];
                k * v1
            };
            let grain = 0.8 * band(0, a1, a2, a3, k) + 0.35 * band(2, b1, b2, b3, l);
            // the panel under it hums along
            let panel: f32 = self.panels.iter_mut().map(|m| m.tick(0.15 * grain)).sum();
            *x = level * (grain + panel);
        }
    }
}
