//! (`--car-sound`) The player's car rendered offline through the mixer: no device, no bank clip.
//! `EO_SOUND_OUT=<folder>` keeps the WAVs; without it they are not written.

use eo_audio::bank::Bank;
use eo_audio::car::{self, CarAudio, CarInput, CarState, DoorEvent, Leaf, Wheel};
use eo_audio::city::Surface;
use eo_audio::{Cmd, Engine, Listener, Offline};
use std::sync::Arc;

const RATE: u32 = 48_000;
const FRAME: usize = 800; // one 60 Hz frame

struct Rig {
    e: Engine,
    off: Offline,
    car: CarAudio,
    out: Vec<f32>,
    set: &'static str,
}

impl Rig {
    fn new(set: &'static str) -> Rig {
        let (mut e, off) = Engine::offline(Arc::new(Bank::from_clips(vec![])), RATE);
        // the driver's eye at the origin, looking at the nose (+z)
        e.send(Cmd::Listener(Listener { pos: [0.4, 1.2, 0.0], forward: [0.0, 0.0, 1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] }));
        Rig { e, off, car: CarAudio::default(), out: vec![], set }
    }

    fn frame(&mut self, s: CarState) {
        let input = CarInput { pos: [0.0, 0.7, 0.0], vel: [0.0; 3], forward: [0.0, 0.0, 1.0], state: s, sound_set: Some(self.set) };
        self.car.frame(&mut self.e, Some(&input), 1.0 / 60.0);
        self.off.render(&mut self.out, FRAME);
    }

    /// `seconds` of `s`; the range of samples (mono) it made.
    fn hold(&mut self, s: CarState, seconds: f32) -> std::ops::Range<usize> {
        let a = self.out.len() / 2;
        for _ in 0..(seconds * 60.0).round() as usize {
            self.frame(s);
        }
        a..self.out.len() / 2
    }

    fn mono(&self) -> Vec<f32> {
        self.out.chunks(2).map(|c| 0.5 * (c[0] + c[1])).collect()
    }

    fn keep(&self, name: &str) {
        let Some(dir) = std::env::var_os("EO_SOUND_OUT") else { return };
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let spec = hound::WavSpec { channels: 2, sample_rate: RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(dir.join(format!("{name}.wav")), spec).unwrap();
        for &x in &self.out {
            w.write_sample((x.clamp(-1.0, 1.0) * 32767.0) as i16).unwrap();
        }
        w.finalize().unwrap();
    }
}

fn state() -> CarState {
    let wheel = Wheel { on_ground: true, spring_m: 0.08, ..Wheel::default() };
    CarState { rpm: 780.0, idle_rpm: 780.0, redline_rpm: 6000.0, wheels: [wheel; 4], surface: Surface::Asphalt, inside: 1.0, ..CarState::default() }
}

fn power_at(x: &[f32], rate: f32, hz: f32) -> f32 {
    // Goertzel under a Hann window
    let n = x.len();
    let c = 2.0 * (std::f32::consts::TAU * hz / rate).cos();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for (i, &v) in x.iter().enumerate() {
        let w = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos();
        let s0 = f64::from(v * w) + f64::from(c) * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    ((s1 * s1 + s2 * s2 - f64::from(c) * s1 * s2) / (n as f64 * n as f64)) as f32
}

/// The strongest frequency from 15 to 700 Hz.
fn dominant(x: &[f32]) -> f32 {
    let low: Vec<f32> = x.chunks_exact(12).map(|c| c.iter().sum::<f32>() / 12.0).collect();
    let rate = RATE as f32 / 12.0;
    let mut best = (0.0, 0.0);
    let mut hz = 15.0;
    while hz < 700.0 {
        let p = power_at(&low, rate, hz);
        if p > best.0 {
            best = (p, hz);
        }
        hz += 0.2;
    }
    best.1
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

/// The level of what is over `hz`, by a second difference.
fn highs(x: &[f32]) -> f32 {
    rms(&x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>())
}

fn step_of(x: &[f32]) -> f32 {
    x.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max)
}

/// Idle, rev steps, three shifts, overrun and idle again.
fn run(set: &'static str, redline: f32) {
    let cyl = car::sound_set(Some(set)).cylinders;
    let mut r = Rig::new(set);
    let base = CarState { redline_rpm: redline, ..state() };
    let at = |rpm: f32, gear: u8, mps: f32| CarState { rpm, gear, speed_mps: mps, throttle: 0.7, ..base };
    let mut checks = vec![];
    let mut shifts = vec![];
    let idle = r.hold(base, 2.0);
    checks.push((780.0, idle));
    let k = redline / 6000.0;
    for (gear, steps, mps) in [(0u8, &[1500.0, 2500.0, 3500.0, 4500.0, 5500.0][..], 6.0), (1, &[3600.0, 4600.0, 5500.0][..], 14.0), (2, &[3800.0, 5200.0][..], 22.0), (3, &[3700.0, 4400.0][..], 29.0)] {
        if gear > 0 {
            let a = r.hold(CarState { shifting: true, ..at(steps[0] * k, gear, mps) }, 0.35).start;
            shifts.push(a.saturating_sub(2_400)..a + 19_200);
        }
        for &rpm in steps {
            let range = r.hold(at(rpm * k, gear, mps), 1.6);
            checks.push((rpm * k, range));
        }
    }
    r.hold(CarState { rpm: 3000.0 * k, throttle: 0.0, gear: 3, speed_mps: 24.0, ..base }, 2.0);
    r.hold(base, 1.5);
    // getting out: the engine stops without a click
    let out_at = r.out.len() / 2;
    for _ in 0..45 {
        r.car.frame(&mut r.e, None, 1.0 / 60.0);
        r.off.render(&mut r.out, FRAME);
    }
    shifts.push(out_at.saturating_sub(2_400)..out_at + 33_000);
    r.keep(&format!("run-{set}"));
    let x = r.mono();
    let peak = r.out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut worst = 0.0f32;
    for (rpm, range) in &checks {
        let settled = &x[range.start + 24_000..range.end];
        let (want, got) = (car::firing_hz(*rpm, cyl), dominant(settled));
        let off = 100.0 * (got - want).abs() / want;
        worst = worst.max(off);
        println!("{set}: {rpm:5.0} rpm, firing {want:6.1} Hz, dominant {got:6.1} Hz, {off:.2} %, rms {:.3}", rms(settled));
        assert!(off < 2.0, "{set} at {rpm} rpm: {got} Hz for {want} Hz");
    }
    // a click is a step bigger than the steady sound beside it makes
    let steady = checks.iter().map(|(_, r)| step_of(&x[r.start + 24_000..r.end])).fold(0.0, f32::max);
    let at_shift = shifts.iter().map(|r| step_of(&x[r.clone()])).fold(0.0, f32::max);
    println!("{set}: peak {peak:.3}, worst pitch error {worst:.2} %, largest sample step steady {steady:.4}, at the shifts {at_shift:.4}");
    assert!(peak < 0.89, "{set}: peak {peak}");
    assert!(at_shift <= steady * 1.15, "{set}: a step of {at_shift} at a shift, {steady} elsewhere");
}

#[test]
fn an_inline_four_follows_its_firing_order_through_three_shifts() {
    run("i4", 6000.0);
}

#[test]
fn the_other_sets_follow_theirs() {
    run("v6", 6500.0);
    run("diesel-v6", 4200.0);
    run("v8", 5500.0);
}

#[test]
fn every_profiles_sound_set_is_in_the_table() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../eo-data/data/vehicle-profiles");
    let sets = car::sound_sets();
    for f in std::fs::read_dir(dir).unwrap() {
        let path = f.unwrap().path();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        if let Some(name) = v["driving"]["sound_set"].as_str() {
            assert!(sets.contains_key(name), "{}: no sound set {name}", path.display());
        }
    }
}

#[test]
fn tyres_wind_cabin_and_horn() {
    let mut r = Rig::new("i4");
    let quiet = CarState { rpm: 0.0, ..state() };
    let outside = CarState { inside: 0.0, ..quiet };
    let part = |r: &mut Rig, s: CarState| {
        r.hold(s, 0.6);
        let range = r.hold(s, 1.0);
        r.mono()[range].to_vec()
    };
    let roll = part(&mut r, CarState { speed_mps: 14.0, ..outside });
    let fast = part(&mut r, CarState { speed_mps: 36.0, ..outside });
    let shut = part(&mut r, CarState { speed_mps: 36.0, inside: 1.0, ..quiet });
    let open = part(&mut r, CarState { speed_mps: 36.0, inside: 1.0, open: 1.0, ..quiet });
    let gravel = part(&mut r, CarState { speed_mps: 14.0, surface: Surface::Gravel, ..outside });
    let mut slip = outside;
    slip.speed_mps = 14.0;
    slip.wheels.iter_mut().for_each(|w| w.slip_angle_rad = 0.35);
    let squeal = part(&mut r, slip);
    let mut lock = outside;
    lock.speed_mps = 14.0;
    lock.brake = 1.0;
    lock.wheels.iter_mut().for_each(|w| w.slip_mps = -13.0);
    assert!(lock.locked() && !slip.locked());
    let locked = part(&mut r, lock);
    let wet = part(&mut r, CarState { wetness: 1.0, ..slip });
    let horn = part(&mut r, CarState { horn: true, ..outside });
    r.keep("tyres-wind-horn");
    let tone = |x: &[f32], lo: f32, hi: f32| (0..200).map(|i| power_at(x, RATE as f32, lo + (hi - lo) * i as f32 / 200.0)).sum::<f32>();
    println!("rms: roll {:.4}, fast {:.4}, fast shut {:.4}, fast open {:.4}, gravel {:.4}, squeal {:.4}, locked {:.4}, wet squeal {:.4}, horn {:.4}", rms(&roll), rms(&fast), rms(&shut), rms(&open), rms(&gravel), rms(&squeal), rms(&locked), rms(&wet), rms(&horn));
    assert!(rms(&fast) > 2.0 * rms(&roll), "wind and road rise with speed");
    assert!(rms(&shut) < 0.75 * rms(&fast) && highs(&shut) < 0.7 * highs(&fast), "a shut cabin muffles");
    assert!(rms(&open) > 1.2 * rms(&shut), "an open window lets it in");
    assert!(highs(&gravel) > 1.5 * highs(&roll), "gravel is brighter than asphalt");
    assert!(tone(&squeal, 1_040.0, 1_220.0) > 8.0 * tone(&roll, 1_040.0, 1_220.0), "a sliding tyre squeals");
    assert!(tone(&locked, 690.0, 810.0) > tone(&locked, 1_050.0, 1_210.0), "a locked wheel is lower");
    assert!(rms(&wet) < 0.8 * rms(&squeal), "water quiets the squeal");
    let [a, b] = car::sound_set(Some("i4")).horn_hz;
    for hz in [a, b] {
        assert!(power_at(&horn, RATE as f32, hz) > 20.0 * power_at(&roll, RATE as f32, hz), "horn at {hz}");
    }
    assert!(r.out.iter().all(|v| v.is_finite() && v.abs() < 0.89));
}

#[test]
fn doors_bumps_shots_and_rumble() {
    let mut r = Rig::new("i4");
    // on foot beside the car: a door's catch lets go, then it shuts gently and hard
    let at = [-0.9, 1.0, 0.0];
    let play = |r: &mut Rig, leaf: Leaf, event: DoorEvent| {
        let a = r.out.len() / 2;
        r.car.door(&mut r.e, leaf, event, at);
        for _ in 0..60 {
            r.car.frame(&mut r.e, None, 1.0 / 60.0);
            r.off.render(&mut r.out, FRAME);
        }
        let x = r.mono();
        (rms(&x[a..a + 4_800]), x[a..].iter().fold(0.0f32, |m, v| m.max(v.abs())))
    };
    let (open_a, _) = play(&mut r, Leaf::Door, DoorEvent::Unlatched);
    let (_, soft) = play(&mut r, Leaf::Door, DoorEvent::Latched(0.5));
    let (_, hard) = play(&mut r, Leaf::Door, DoorEvent::Latched(3.5));
    println!("latch rms {open_a:.4}, slam peak gentle {soft:.4}, hard {hard:.4}");
    assert!(open_a > 0.001 && soft > 0.01);
    assert!(hard > 1.5 * soft, "a harder slam is louder");
    for _ in 0..90 {
        r.car.frame(&mut r.e, None, 1.0 / 60.0);
        r.off.render(&mut r.out, FRAME);
    }
    let shots = r.car.shots;
    r.car.door_unreported(&mut r.e, at);
    assert_eq!(r.car.shots, shots + 2, "long after the last latch, getting in still sounds");
    let (lid, _) = play(&mut r, Leaf::Trunk, DoorEvent::Unlatched);
    assert!(lid > 0.001);
    // a bump under the front wheels while driving
    let mut s = CarState { rpm: 0.0, speed_mps: 8.0, ..state() };
    r.hold(s, 0.5);
    let shots = r.car.shots;
    car::lock();
    r.frame(s);
    assert_eq!(r.car.shots, shots + 1, "the locks clack once");
    car::lock();
    r.car.set_near([1.0, 1.0, 0.0]);
    r.car.frame(&mut r.e, None, 1.0 / 60.0);
    assert_eq!(r.car.shots, shots + 2, "a locked door tried from outside clacks too");
    r.hold(s, 0.3);
    let shots = r.car.shots;
    r.frame(s);
    assert_eq!(r.car.shots, shots);
    let before = r.hold(s, 0.2);
    let shots = r.car.shots;
    s.wheels[0].spring_m = 0.12;
    s.wheels[1].spring_m = 0.12;
    r.frame(s);
    let felt = r.car.rumble().low;
    let after = r.hold(s, 0.2);
    assert_eq!(r.car.shots, shots + 1, "one thump an axle");
    let x = r.mono();
    println!("bump rms {:.4} over {:.4}, rumble {felt:.2}", rms(&x[after.clone()]), rms(&x[before.clone()]));
    assert!(rms(&x[after]) > 1.5 * rms(&x[before]) && felt > 0.2);
    // a crash shakes the pad by its energy
    r.car.impact(500.0, 1.0);
    r.frame(s);
    let small = r.car.rumble().low;
    r.hold(s, 1.0);
    r.car.impact(12_000.0, 9.0);
    r.frame(s);
    let big = r.car.rumble().low;
    println!("rumble small blow {small:.2}, big blow {big:.2}");
    assert!(big > 2.0 * small && big > 0.6);
    r.keep("doors-bumps");
    // (a hard slam reaches the master's limiter: its ceiling)
    assert!(r.out.iter().all(|v| v.is_finite() && v.abs() <= 0.901));
}

/// The conditions the reference recordings were made in, one WAV each, for the comparison table
/// (`refs/sound`); only with `EO_SOUND_OUT`.
#[test]
fn renders_for_the_reference_table() {
    if std::env::var_os("EO_SOUND_OUT").is_none() {
        return;
    }
    const EYE: [f32; 3] = [0.4, 1.2, 0.0];
    const BESIDE: [f32; 3] = [4.0, 1.5, 0.0];
    for (car, set, redline) in [("sedan", "i4", 6000.0), ("van", "diesel-v6", 4500.0)] {
        let take = |name: &str, inside: f32, seconds: f32, f: &dyn Fn(&mut Rig, f32)| {
            let mut r = Rig::new(set);
            let pos = if inside > 0.5 { EYE } else { BESIDE };
            r.e.send(Cmd::Listener(Listener { pos, forward: if inside > 0.5 { [0.0, 0.0, 1.0] } else { [-1.0, 0.0, 0.0] }, up: [0.0, 1.0, 0.0], vel: [0.0; 3] }));
            for i in 0..(seconds * 60.0) as usize {
                f(&mut r, i as f32 / 60.0);
            }
            r.keep(&format!("{car}-{name}"));
        };
        for (side, inside) in [("in", 1.0), ("out", 0.0)] {
            let base = CarState { redline_rpm: redline, inside, ..state() };
            take(&format!("idle_{side}"), inside, 8.0, &|r, _| r.frame(base));
            for (speed, mps, rpm) in [("30", 13.4, 1500.0), ("60", 26.8, 2000.0)] {
                take(&format!("c{speed}_{side}"), inside, 8.0, &|r, _| r.frame(CarState { rpm, speed_mps: mps, throttle: 0.2, gear: 4, ..base }));
            }
            take(&format!("pull_{side}"), inside, 9.0, &|r, t| {
                // three gears, each from two fifths to nearly the limit
                let (gear, u) = ((t / 3.0) as u8, (t % 3.0) / 3.0);
                let rpm = redline * (0.4 + 0.55 * u);
                r.frame(CarState { rpm, gear, throttle: 1.0, shifting: gear > 0 && u < 0.1, speed_mps: 5.0 + 3.0 * t, ..base });
            });
            take(&format!("slam_{side}"), inside, 6.0, &|r, t| {
                let at = [-0.9, 1.0, 0.0];
                let i = (t * 60.0).round() as usize;
                if i % 120 == 30 {
                    r.car.door(&mut r.e, Leaf::Door, DoorEvent::Latched(2.0), at);
                }
                r.car.frame(&mut r.e, None, 1.0 / 60.0);
                r.off.render(&mut r.out, FRAME);
            });
        }
        let base = CarState { redline_rpm: redline, rpm: 0.0, inside: 0.0, ..state() };
        take("trunk_out", 0.0, 6.0, &|r, t| {
            let at = [0.0, 1.0, -2.0];
            match (t * 60.0).round() as usize {
                30 => r.car.door(&mut r.e, Leaf::Trunk, DoorEvent::Unlatched, at),
                100 => r.car.door(&mut r.e, Leaf::Trunk, DoorEvent::Stopped(1.0), at),
                240 => r.car.door(&mut r.e, Leaf::Trunk, DoorEvent::Latched(2.0), at),
                _ => {}
            }
            r.car.frame(&mut r.e, None, 1.0 / 60.0);
            r.off.render(&mut r.out, FRAME);
        });
        take("indicator_in", 1.0, 6.0, &|r, t| {
            r.car.indicator(&mut r.e, (t / 0.35) as u32 % 2 == 0);
            r.frame(CarState { inside: 1.0, ..base });
        });
        take("squeal_out", 0.0, 4.0, &|r, _| {
            let mut s = CarState { speed_mps: 14.0, ..base };
            s.wheels.iter_mut().for_each(|w| w.slip_angle_rad = 0.35);
            r.frame(s);
        });
    }
}

/// The engine's own mix as the game runs it for the sedan (the city's director with the sound
/// bank, the traffic, the car's synth and the crashes), a WAV a moment. Needs `EO_SOUND_OUT`
/// and the sound bank; the car's state is scripted here, not from a running game.
#[test]
fn the_games_mix_moment_by_moment() {
    use eo_audio::city::{Car, CityInput, Director, Menu, Place, PlayerAudio};
    use eo_audio::crash::{CrashSounds, Hit, Rub};
    let (Some(_), Some(root)) = (std::env::var_os("EO_SOUND_OUT"), Bank::root_from_env()) else { return };
    let bank = Arc::new(Bank::load(&eo_audio::bank::Manifest::embedded().unwrap(), &root));
    const EYE: [f32; 3] = [0.4, 1.2, 0.0];
    const CHASE: [f32; 3] = [0.0, 2.2, -6.0];
    let base = CarState { redline_rpm: 6000.0, ..state() };
    let take = |name: &str, inside: bool, seconds: f32, f: &dyn Fn(f32) -> (Option<CarState>, Vec<Car>)| {
        let (mut e, off) = Engine::offline(bank.clone(), RATE);
        let (mut director, mut car, mut crashes) = (Director::new(7), CarAudio::default(), CrashSounds::default());
        let mut off = off;
        let mut out = vec![];
        let listener = Listener { pos: if inside { EYE } else { CHASE }, forward: [0.0, 0.0, 1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        // two seconds before, so the city's beds are up
        for i in -120..(seconds * 60.0) as i32 {
            let t = (i.max(0)) as f32 / 60.0;
            let (s, cars) = f(t);
            let s = s.map(|s| CarState { inside: if inside { 1.0 } else { 0.0 }, ..s });
            match s {
                Some(state) => car.frame(&mut e, Some(&CarInput { pos: [0.0, 0.7, 0.0], vel: [0.0; 3], forward: [0.0, 0.0, 1.0], state, sound_set: Some("i4") }), 1.0 / 60.0),
                None => car.frame(&mut e, None, 1.0 / 60.0),
            }
            if name.starts_with("door") {
                let at = [0.9, 1.0, 0.0];
                match i {
                    30 => car.door(&mut e, Leaf::Door, DoorEvent::Unlatched, at),
                    84 => car.door(&mut e, Leaf::Door, DoorEvent::Stopped(1.2), at),
                    170 => car.door(&mut e, Leaf::Door, DoorEvent::Latched(2.0), at),
                    _ => {}
                }
            }
            if name.starts_with("indicator") && i >= 0 {
                car.indicator(&mut e, (t / 0.35) as u32 % 2 == 0);
            }
            if name.starts_with("scrape") && (60..180).contains(&i) {
                crashes.rub(Rub { id: 1, pos: [0.95, 0.6, 0.0], vel: [0.0; 3], force_n: 4_000.0, slide_mps: 4.0 });
            }
            if name.starts_with("hit") && i == 60 {
                crashes.hit(Hit { id: 2, pos: [0.0, 0.6, 2.3], impulse_ns: 1600.0 * 4.0, closing_mps: 4.0, ..Default::default() });
            }
            director.cabin = if s.is_some() { car::cabin(if inside { 1.0 } else { 0.0 }, 0.0) } else { Default::default() };
            let input = CityInput { dt: 1.0 / 60.0, listener, player: PlayerAudio::None, cars: &cars, walkers_near: 3.0, weather: Default::default(), hour: 12.0, place: Place { density: 0.7, water: 0.0, green: 0.1 }, ui: 0, menu: Menu::None, volume: 1.0 };
            director.frame(&mut e, &input);
            crashes.frame(&mut e, &listener, 1.0 / 60.0);
            off.render(&mut out, FRAME);
        }
        let dir = std::path::PathBuf::from(std::env::var_os("EO_SOUND_OUT").unwrap()).join("mix");
        std::fs::create_dir_all(&dir).unwrap();
        let spec = hound::WavSpec { channels: 2, sample_rate: RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(dir.join(format!("{name}.wav")), spec).unwrap();
        out[2 * 120 * FRAME..].iter().for_each(|x| w.write_sample((x.clamp(-1.0, 1.0) * 32767.0) as i16).unwrap());
        w.finalize().unwrap();
        let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!("mix {name}: rms {:.1} dBFS, peak {:.1} dBFS", 20.0 * rms(&out[2 * 120 * FRAME..]).log10(), 20.0 * peak.log10());
        assert!(peak <= 0.901, "{name}: peak {peak}");
    };
    // the gear change at 30 km/h: 6.6 m/s of road a thousand revs in first, 11.4 in second
    let pull = |t: f32| {
        let mps = (t * 2.3).min(13.9);
        let (gear, rpm) = if mps < 8.5 { (0, 780.0f32.max(mps * 3.6 * 125.0)) } else { (1, mps * 3.6 * 72.0) };
        CarState { rpm, gear, speed_mps: mps, throttle: if mps < 13.9 { 0.7 } else { 0.2 }, shifting: (3.7..4.0).contains(&t), ..base }
    };
    let braking = |t: f32| {
        let mps = (13.9 - 4.0 * t).max(0.0);
        CarState { rpm: 780.0f32.max(mps * 3.6 * 72.0), gear: 1, speed_mps: mps, brake: 0.6, ..base }
    };
    for (side, inside) in [("in", true), ("out", false)] {
        take(&format!("idle_{side}"), inside, 8.0, &|_| (Some(base), vec![]));
        take(&format!("pull_{side}"), inside, 7.0, &|t| (Some(pull(t)), vec![]));
        take(&format!("brake_{side}"), inside, 4.0, &|t| (Some(braking(t)), vec![]));
        take(&format!("traffic_{side}"), inside, 8.0, &|t| {
            let car = |id: u32, z: f32, x: f32, v: f32| Car { id, pos: [x, 0.6, z], vel: [0.0, 0.0, v], speed: v.abs(), kind: 0, horn: false };
            (Some(base), vec![car(5, -50.0 + 13.0 * t, -3.5, 13.0), car(9, 60.0 - 11.0 * t, 4.0, -11.0)])
        });
        take(&format!("scrape_{side}"), inside, 5.0, &|_| (Some(CarState { speed_mps: 4.0, rpm: 1500.0, ..base }), vec![]));
        take(&format!("hit_{side}"), inside, 4.0, &|_| (Some(base), vec![]));
        take(&format!("indicator_{side}"), inside, 5.0, &|_| (Some(base), vec![]));
    }
    take("door_out", false, 5.0, &|_| (None, vec![]));
}
