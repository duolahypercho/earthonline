//! (`--crash-sound`) A car's crash and scrape rendered offline: nothing sounds. Levels and
//! brightness are measured, nobody has judged them by ear.

use eo_audio::bank::{Bank, Clip};
use eo_audio::crash::{CrashSounds, Hit, RECORD, Rub, Settings, Struck, Tone, squeal};
use eo_audio::mixer::Source;
use eo_audio::{Bus, Engine, Falloff, Listener, Offline, Play, Spatial};
use eo_data::material_live::LiveRecords;
use eo_data::scoped::Layer;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const RATE: u32 = 48_000;
/// A frame at 60 Hz.
const FRAME: usize = 800;

fn quiet() -> (Engine, Offline) {
    Engine::offline(Arc::new(Bank::empty()), RATE)
}

/// `frames` frames with what `each` says happens in them.
fn play(frames: usize, mut each: impl FnMut(usize, &mut CrashSounds)) -> (Vec<f32>, CrashSounds, Engine) {
    let (mut e, mut off) = quiet();
    let mut out = vec![];
    let mut sounds = CrashSounds::default();
    for k in 0..frames {
        each(k, &mut sounds);
        sounds.frame(&mut e, &Listener::default(), FRAME as f32 / RATE as f32);
        off.render(&mut out, FRAME);
    }
    (out, sounds, e)
}

/// A 1.6 t car into something hard, `away` m ahead of the listener.
fn blow(mps: f32, away: f32) -> Hit {
    Hit { id: 7, pos: [0.0, 0.0, -away], impulse_ns: 1600.0 * mps, closing_mps: mps, ..Default::default() }
}

fn one(hit: Hit) -> Vec<f32> {
    play(120, |k, s| if k == 0 { s.hit(hit) }).0
}

fn peak(v: &[f32]) -> f32 {
    v.iter().fold(0.0, |a, x| a.max(x.abs()))
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt()
}

fn db(ratio: f32) -> f32 {
    20.0 * ratio.log10()
}

/// The power-weighted mean frequency of the left channel, Hz: from the slope's power over the
/// signal's.
fn brightness(v: &[f32]) -> f32 {
    let l: Vec<f32> = v.iter().step_by(2).copied().collect();
    let slope: f32 = l.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    let power: f32 = l.iter().map(|x| x * x).sum();
    (slope / power).sqrt() * RATE as f32 / std::f32::consts::TAU
}

/// The share of the power over `hz` (two one-pole cuts).
fn above(v: &[f32], hz: f32) -> f32 {
    let a = 1.0 - (-std::f32::consts::TAU * hz / RATE as f32).exp();
    let (mut lo, mut hi, mut all) = (0.0, 0.0, 0.0);
    for x in v.iter().step_by(2) {
        lo += a * (x - lo);
        hi += (x - lo) * (x - lo);
        all += x * x;
    }
    hi / all
}

#[test]
fn a_harder_hit_is_louder_and_brighter() {
    let speeds = [1.0, 3.0, 6.0, 14.0, 25.0];
    let heard: Vec<(f32, f32, f32)> = speeds
        .iter()
        .map(|&mps| {
            let v = one(blow(mps, 5.0));
            let head = &v[..2 * RATE as usize / 2];
            println!("{mps:4.1} m/s: peak {:.3} ({:5.1} dBFS), rms over 0.5 s {:5.1} dBFS, brightness {:4.0} Hz", peak(&v), db(peak(&v)), db(rms(head)), brightness(head));
            (peak(&v), rms(head), brightness(head))
        })
        .collect();
    for w in heard.windows(2).take(3) {
        assert!(w[1].0 > 1.3 * w[0].0 && w[1].1 > 1.3 * w[0].1, "louder: {w:?}");
        assert!(w[1].2 > 1.05 * w[0].2, "brighter: {w:?}");
    }
    // The full blow uses the room there is without leaning on the limiter (0.9): from twice
    // as far, where the limiter is idle.
    let full = 2.0 * peak(&one(blow(14.0, 10.0)));
    println!("14 m/s before the limiter: peak {full:.3}");
    assert!((0.5..1.0).contains(&full));
    // Someone struck is a thud: the metal hardly rings.
    let soft = one(Hit { struck: Struck::Soft, ..blow(6.0, 5.0) });
    let hard = one(blow(6.0, 5.0));
    assert!(brightness(&soft) < 0.8 * brightness(&hard), "{} against {}", brightness(&soft), brightness(&hard));
}

#[test]
fn glass_only_breaks_in_a_fast_one() {
    // late in the sound the panels are gone and only falling glass is left
    let late = |mps: f32| {
        let v = one(blow(mps, 5.0));
        let part = v[2 * (0.35 * RATE as f32) as usize..2 * (0.6 * RATE as f32) as usize].to_vec();
        above(&part, 1_500.0)
    };
    let (slow, fast) = (late(8.5), late(14.0));
    println!("share of the power over 1.5 kHz, 0.35 to 0.6 s in: {slow:.3} at 8.5 m/s, {fast:.3} at 14 m/s");
    assert!(slow < 0.1 && fast > 0.5);
}

#[test]
fn the_same_blow_sounds_the_same_and_a_touch_is_silent() {
    let a = one(blow(9.5, 12.0));
    assert!(peak(&a) > 0.05);
    assert!(a.iter().zip(&one(blow(9.5, 12.0))).all(|(x, y)| x.to_bits() == y.to_bits()), "identical twice");
    let other = one(Hit { id: 8, ..blow(9.5, 12.0) });
    assert!(a != other, "another blow has its own cracks");
    // 40 N s at 0.05 m/s: a car leaning on a wall.
    let touch = Hit { impulse_ns: 40.0, closing_mps: 0.05, ..blow(1.0, 5.0) };
    let (v, sounds, e) = play(60, |_, s| s.hit(touch));
    assert!(v.iter().all(|x| *x == 0.0));
    assert_eq!((sounds.blows, e.stats.max_active.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn far_away_it_is_late_quiet_and_dull() {
    let near = one(blow(14.0, 5.0));
    let far = one(blow(14.0, 171.5));
    let first = |v: &[f32]| v.iter().position(|x| x.abs() > 1e-5).unwrap() as f32 / 2.0 / RATE as f32;
    let late = first(&far) - first(&near);
    println!("171.5 m off: {late:.3} s later, {:.1} dB, {:.0} Hz against {:.0}", db(peak(&far) / peak(&near)), brightness(&far), brightness(&near));
    // Half a second at 343 m/s, to a frame.
    assert!((late - 0.486).abs() < 0.03);
    assert!(db(peak(&far) / peak(&near)) < -28.0);
    assert!(brightness(&far) < 0.8 * brightness(&near));
    assert!(one(blow(14.0, 800.0)).iter().all(|x| *x == 0.0));
}

#[test]
fn a_scrape_follows_its_speed_and_stops() {
    let rub = |mps: f32, force: f32| Rub { id: 3, pos: [0.0, 0.0, -4.0], vel: [0.0; 3], force_n: force, slide_mps: mps };
    let run = |mps: f32, force: f32| play(120, move |k, s| if k < 60 { s.rub(rub(mps, force)) });
    let (slow, fast) = (run(4.0, 5_000.0), run(14.0, 5_000.0));
    let held = |v: &[f32]| v[2 * 20 * FRAME..2 * 60 * FRAME].to_vec();
    let (s, f) = (held(&slow.0), held(&fast.0));
    println!("4 m/s: {:.1} dBFS, {:.0} Hz; 14 m/s: {:.1} dBFS, {:.0} Hz", db(rms(&s)), brightness(&s), db(rms(&f)), brightness(&f));
    assert!(brightness(&f) > 1.5 * brightness(&s), "higher when faster");
    assert!(rms(&f) > 1.3 * rms(&s), "louder when faster");
    assert!(rms(&held(&run(14.0, 1_000.0).0)) < 0.7 * rms(&f), "quieter when pressed less");
    // One voice for as long as it lasts, then none.
    assert_eq!((fast.1.scrapes, fast.1.scraping()), (1, 0));
    assert!(fast.0[2 * 110 * FRAME..].iter().all(|x| x.abs() < 1e-4));
}

#[test]
fn a_pile_up_keeps_to_its_voices_and_the_loud_one_is_heard() {
    let (v, sounds, e) = play(120, |k, s| {
        for i in 0..6 {
            let at = [i as f32, 0.0, -20.0];
            s.hit(Hit { id: (k * 10 + i) as u32, pos: at, ..blow(2.0, 20.0) });
            s.rub(Rub { id: (k / 30 * 10 + i) as u32, pos: at, vel: [0.0; 3], force_n: 3_000.0, slide_mps: 9.0 });
        }
        if k == 60 {
            s.hit(blow(14.0, 5.0));
        }
        assert!(s.scraping() <= 4);
    });
    let frame = |k: usize| peak(&v[2 * k * FRAME..2 * (k + 6) * FRAME]);
    println!("{} blows and {} scrapes sounded, {} refused; peak {:.3} before the big one, {:.3} with it", sounds.blows, sounds.scrapes, e.stats.refused_plays.load(Ordering::Relaxed), frame(50), frame(60));
    assert_eq!(e.stats.refused_plays.load(Ordering::Relaxed), 0);
    assert!(sounds.blows < 60, "six a frame came");
    assert!(frame(60) > 2.0 * frame(50));
    assert!(peak(&v) <= 0.901);
}

#[test]
fn with_no_crash_the_mix_is_as_it_was() {
    let data: Vec<i16> = (0..RATE).map(|i| ((i as f32 * 0.031).sin() * 9_000.0) as i16).collect();
    let clip = Clip { id: "tone".into(), role: "tone".into(), rate: RATE, frames: RATE, gain: 1.0, data: Some(data.into()), path: Default::default(), channels: 1, slices: vec![], loop_region: None, lufs: -20.0 };
    let bank = Arc::new(Bank::from_clips(vec![clip]));
    let run = |mut sounds: Option<CrashSounds>| {
        let (mut e, mut off) = Engine::offline(bank.clone(), RATE);
        for (k, source) in [Source::Clip { clip: 0, start: 0, len: 0, looping: true }, Source::Noise { seed: 5 }].into_iter().enumerate() {
            let spatial = Some(Spatial { pos: [3.0, 0.0, -9.0], vel: [0.0; 3], falloff: Falloff::new(2.0, 100.0, 1.0), doppler: 1.0 });
            e.play(Play { source, bus: Bus::Traffic, priority: k as u8, gain: 0.5, pitch: 1.0, pan: 0.0, spatial, fade_in_s: 0.0, lowpass_hz: 4_000.0 });
        }
        let mut out = vec![];
        for _ in 0..60 {
            if let Some(s) = &mut sounds {
                s.frame(&mut e, &Listener::default(), 1.0 / 60.0);
            }
            off.render(&mut out, FRAME);
        }
        (out, e.stats.max_active.load(Ordering::Relaxed))
    };
    let (off, on) = (run(None), run(Some(CrashSounds::default())));
    assert!(rms(&off.0) > 0.01);
    assert_eq!(off.1, on.1);
    assert!(off.0.iter().zip(&on.0).all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// The table holds what the code had before there was one, so nothing sounds different.
/// `with_no_crash_the_mix_is_as_it_was` has the rest of the mix.
#[test]
fn the_table_sounds_as_it_did() {
    let was = Settings {
        level: 1.0,
        scrape_level: 1.0,
        full_energy_j: 0.5 * 1600.0 * 14.0 * 14.0,
        full_power_w: 5_000.0 * 14.0 * 0.4,
        crash_reach_m: 700.0,
        scrape_reach_m: 200.0,
        grain_m: 0.005,
        // heard with `--car-sound` only
        crash_near_m: 10.0,
        duck: 0.68,
        duck_hold_s: 0.28,
        duck_back_s: 0.9,
        tone: Tone {
            punch: 1.0,
            glass_mps: 9.0,
            fold_s: 0.045,
            shell_loss: 0.10,
            panel_loss: 0.012,
            shell_hz: [58.0, 87.0, 131.0, 196.0],
            panel_hz: [243.0, 317.0, 412.0, 541.0, 688.0, 903.0, 1187.0, 1561.0, 2069.0, 2740.0, 3590.0, 4730.0],
            glass_hz: [3_350.0, 4_210.0, 5_240.0, 6_480.0, 7_900.0, 9_600.0],
        },
    };
    assert_eq!(Settings::default(), was);
}

/// Every setting is heard when it is edited, and clearing the edit gives the same samples back.
#[test]
fn an_edit_is_heard_and_clearing_it_restores_the_sound() {
    let mut store = LiveRecords::default();
    store.add_settings().unwrap();
    let mut set = |at: serde_json::Value| {
        store.set_layer(Layer { at: serde_json::from_value(at).unwrap(), ..Default::default() }).unwrap();
        Settings::of(&store).unwrap()
    };
    // A fast blow near and one 150 m off, a scrape near and one 40 m off.
    let scene = |now: Settings| {
        play(150, |k, s| {
            s.tune(1, || Ok(now));
            match k {
                0 => s.hit(blow(14.0, 5.0)),
                60 => s.hit(Hit { id: 9, ..blow(12.0, 150.0) }),
                90.. => (0..2).for_each(|i| s.rub(Rub { id: i, pos: [0.0, 0.0, -4.0 - 36.0 * i as f32], vel: [0.0; 3], force_n: 3_000.0, slide_mps: 6.0 })),
                _ => (),
            }
        })
        .0
    };
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let own = scene(set(serde_json::json!({})));
    let edits = serde_json::json!({
        "level": 0.5, "scrape_level": 0.5, "full_energy_j": 40000, "full_power_w": 7000, "crash_reach_m": 100, "scrape_reach_m": 30,
        "glass_mps": 20, "fold_s": 0.1, "shell_loss": 0.3, "panel_loss": 0.05, "grain_m": 0.01,
        "shell_hz": [40, 61, 92, 140], "panel_hz": [180, 240, 310, 400, 520, 680, 890, 1170, 1550, 2050, 2700, 3500], "glass_hz": [5000, 6000, 7000, 8000, 9000, 10000],
    });
    for (name, value) in edits.as_object().unwrap() {
        let edited = scene(set(serde_json::json!({"world": {format!("{RECORD}.{name}"): value}})));
        let change = rms(&own.iter().zip(&edited).map(|(a, b)| a - b).collect::<Vec<_>>());
        println!("{name} {value}: the change is {:.1} dBFS, the sound {:.1}", db(change), db(rms(&own)));
        assert!(!same(&own, &edited), "{name} is not heard");
        assert!(same(&own, &scene(set(serde_json::json!({})))), "{name} stays after it is cleared");
    }
    // (a JSON map keeps its keys sorted, or as written once eo-kit's `preserve_order` is in the build)
    let mut all: Vec<String> = store.settings().filter_map(|(n, ..)| n.strip_prefix("crash/sound.").map(str::to_owned)).collect();
    let mut tried: Vec<String> = edits.as_object().unwrap().keys().cloned().collect();
    // (`--car-sound` alone reads these: tests/crash_over_engine.rs hears them)
    tried.extend(["crash_near_m", "duck", "duck_hold_s", "duck_back_s", "punch"].map(String::from));
    all.sort();
    tried.sort();
    assert_eq!(all, tried, "every setting of the record is tried");
}

/// A scrape already sounding takes an edit to its level, and the numbers are read once an edit.
#[test]
fn an_edit_reaches_a_scrape_that_sounds() {
    let own = Settings::default();
    let mut reads = 0;
    let (v, sounds, _) = play(120, |k, s| {
        let level = if (40..80).contains(&k) { 0.25 } else { 1.0 };
        s.tune([1, 2, 3][k / 40], || {
            reads += 1;
            Ok(Settings { level, ..own })
        });
        s.rub(Rub { id: 3, pos: [0.0, 0.0, -4.0], vel: [0.0; 3], force_n: 5_000.0, slide_mps: 9.0 });
    });
    let held = |k: usize| rms(&v[2 * k * FRAME..2 * (k + 15) * FRAME]);
    println!("a scrape at level 1 {:.1} dBFS, at 0.25 {:.1}, at 1 again {:.1}", db(held(25)), db(held(65)), db(held(105)));
    assert!((held(65) / held(25) - 0.25).abs() < 0.05 && (held(105) / held(25) - 1.0).abs() < 0.15);
    assert_eq!((reads, sounds.scrapes), (3, 1));
}

#[test]
fn tyres_squeal_past_their_grip_only() {
    // Rolling, a parked car, a brisk corner (4 degrees), a spinning wheel's last trace.
    for (angle, slip, speed) in [(0.0, 0.0, 14.0), (1.2, 0.0, 0.2), (4f32.to_radians(), 0.3, 14.0), (0.0, 0.05, 0.5)] {
        assert_eq!(squeal(angle, slip, speed), 0.0, "{angle} {slip} {speed}");
    }
    // Locked wheels, a slide and a burnout from rest.
    assert!(squeal(0.0, -14.0, 14.0) > 0.9);
    assert!(squeal(0.4, 0.0, 14.0) > 0.9);
    assert!(squeal(0.0, 8.0, 0.5) > 0.9);
    let rise: Vec<f32> = (0..30).map(|deg| squeal((deg as f32).to_radians(), 0.0, 14.0)).collect();
    assert!(rise.windows(2).all(|w| w[1] >= w[0]));
}

/// What a crash costs the audio thread, against the 1,333 us of sound a 64-frame block at
/// 48 kHz lasts. Prints; the limit only catches a runaway.
#[test]
fn what_it_costs() {
    let cost = |blows: usize| {
        let (mut e, mut off) = quiet();
        let mut sounds = CrashSounds::default();
        for i in 0..blows {
            sounds.hit(Hit { id: i as u32, ..blow(14.0 + i as f32 * 0.01, 5.0) });
        }
        let mut out = Vec::with_capacity(RATE as usize * 4);
        for _ in 0..3 {
            sounds.frame(&mut e, &Listener::default(), 1.0 / 60.0);
        }
        let t = std::time::Instant::now();
        off.render(&mut out, RATE as usize);
        t.elapsed().as_secs_f64() * 1e6 / 750.0
    };
    let (none, one, eight) = (cost(0), cost(1), cost(8));
    println!("a 1,333 us block takes {none:.1} us with no crash, {one:.1} with one, {eight:.1} with eight");
    assert!(eight < 1_333.0);
}

/// (`--car-sound`) What was struck changes the sound, not only the force.
#[test]
fn each_material_has_its_own_blow() {
    let of = |struck| one(Hit { struck, ..blow(6.0, 5.0) });
    let (wall, post, loose, kerb) = (of(Struck::Hard), of(Struck::Pole), of(Struck::Prop), of(Struck::Kerb));
    // what is still sounding a third of a second on, over the first tenth
    let tail = |v: &[f32]| rms(&v[2 * (RATE as usize * 3 / 10)..2 * (RATE as usize / 2)]) / rms(&v[..2 * (RATE as usize / 10)]);
    println!("tail: wall {:.3}, post {:.3}; brightness: wall {:.0}, loose {:.0}, kerb {:.0} Hz", tail(&wall), tail(&post), brightness(&wall), brightness(&loose), brightness(&kerb));
    assert!(tail(&post) > 1.5 * tail(&wall), "a post rings on");
    assert!(brightness(&kerb) < 0.7 * brightness(&wall), "a kerb is a thump");
    assert!(rms(&loose) < rms(&wall), "a loose thing gives way");
}
