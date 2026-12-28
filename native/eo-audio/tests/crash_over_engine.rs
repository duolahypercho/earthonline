//! (`--car-sound`) A hard blow stands clear of the engine beside it. A test binary of its own: the
//! switch is one for the whole process.

use eo_audio::bank::Bank;
use eo_audio::crash::{CrashSounds, Hit, Settings};
use eo_audio::mixer::Source;
use eo_audio::{Bus, Engine, Listener, Play};
use std::sync::Arc;

const RATE: u32 = 48_000;
/// A frame at 60 Hz.
const FRAME: usize = 800;

fn db(v: &[f32]) -> f32 {
    10.0 * (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).log10()
}

/// The levels with a steady bed as loud as the sedan at full throttle, recorded in the game (27 Dec:
/// -25 dBFS from outside, where a 50 km/h crash stood 6 dB over it): before the blow, over its first half second, and
/// three seconds on. The blow is `away_m` off: 2.5 from the seat, 9 from the view behind the car.
fn heard(mps: f32, away_m: f32) -> [f32; 3] {
    let out = play(mps, away_m, Settings::default());
    let at = |from: usize, frames: usize| db(&out[from * FRAME * 2..(from + frames) * FRAME * 2]);
    [at(30, 30), at(60, 30), at(240, 30)]
}

fn play(mps: f32, away_m: f32, settings: Settings) -> Vec<f32> {
    let (mut e, mut off) = Engine::offline(Arc::new(Bank::empty()), RATE);
    e.play(Play { source: Source::Noise { seed: 5 }, bus: Bus::Effects, priority: 9, gain: 1.26, pitch: 1.0, pan: 0.0, spatial: None, fade_in_s: 0.0, lowpass_hz: 2_000.0 });
    let (mut sounds, mut out) = (CrashSounds::default(), vec![]);
    sounds.tune(1, || Ok(settings));
    for k in 0..300 {
        if k == 60 {
            sounds.hit(Hit { id: 7, pos: [0.0, 0.0, -away_m], impulse_ns: 1600.0 * mps, closing_mps: mps, ..Default::default() });
        }
        sounds.frame(&mut e, &Listener::default(), 1.0 / 60.0);
        off.render(&mut out, FRAME);
    }
    out
}

#[test]
fn a_hard_blow_stands_clear_of_the_engine_and_a_tap_leaves_it() {
    // the switch is off until every plain one is heard
    let plain = [2.5, 9.0].map(|away| (away, heard(14.0, away), heard(11.0, away)));
    eo_audio::car::set_car_sound(true);
    for (away, full, city) in plain {
        let (hard, street, tap) = (heard(14.0, away), heard(11.0, away), heard(0.9, away));
        println!("{away} m; bed, blow, after (dBFS): plain {full:.1?}, with --car-sound {hard:.1?}; at 40 km/h {city:.1?}, {street:.1?}; a tap {tap:.1?}");
        assert!(hard[1] > full[1] + 3.0, "fuller than the plain blow");
        assert!((hard[0] + 25.0).abs() < 1.5, "the bed is the engine's: {}", hard[0]);
        assert!(hard[1] > hard[0] + 10.0 && street[1] > street[0] + 9.0, "about twice as loud as the engine at least, over half a second");
        assert!((hard[2] - hard[0]).abs() < 0.5, "the bed is back");
        assert!((tap[0] - full[0]).abs() < 0.1 && (tap[1] - tap[0]).abs() < 3.0, "a tap takes nothing away");
    }

    // each setting only the switch reads is heard when it is edited
    let own = Settings::default();
    let as_is = play(14.0, 9.0, own);
    let edits: [(&str, fn(&mut Settings)); 5] = [
        ("crash_near_m", |s| s.crash_near_m = 3.0),
        ("duck", |s| s.duck = 0.2),
        ("duck_hold_s", |s| s.duck_hold_s = 1.0),
        ("duck_back_s", |s| s.duck_back_s = 0.2),
        ("punch", |s| s.tone.punch = 0.3),
    ];
    for (name, edit) in edits {
        let mut now = own;
        edit(&mut now);
        assert!(play(14.0, 9.0, now) != as_is, "{name} is not heard");
    }
}
