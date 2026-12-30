use eo_audio::bank::{Bank, Clip};
use eo_audio::city::{CityInput, Director, Foot, Menu, Place, PlayerAudio, Surface, Weather};
use eo_audio::track::{TICK_FRAMES, Track};
use eo_audio::{Engine, Listener};
use std::sync::Arc;

/// A bank with one footstep: a 50 ms burst.
fn bank() -> Arc<Bank> {
    let data: Vec<i16> = (0..2400).map(|i| if (i / 24) % 2 == 0 { 12000 } else { -12000 }).collect();
    Arc::new(Bank::from_clips(vec![Clip {
        id: "step".into(),
        role: "foot_concrete".into(),
        rate: 48_000,
        frames: data.len() as u32,
        gain: 1.0,
        data: Some(data.into()),
        path: Default::default(),
        channels: 1,
        slices: vec![],
        loop_region: None,
        lufs: -24.0,
    }]))
}

/// Two seconds walked at 1.44 m/s; the ticks that sent a step, and the samples.
fn walk() -> (Vec<usize>, Vec<f32>) {
    let (mut engine, offline) = Engine::offline(bank(), 48_000);
    let (mut track, mut director) = (Track::new(offline), Director::new(1));
    let mut steps = vec![];
    for i in 0..120 {
        let before = director.stats.steps;
        let feet = [0.0, 0.0, -1.44 * i as f32 / 60.0];
        let input = CityInput {
            dt: 1.0 / 60.0,
            listener: Listener { pos: [feet[0], 1.7, feet[2]], forward: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] },
            player: PlayerAudio::OnFoot(Foot { feet, speed: 1.44, grounded: true, crouched: false, surface: Surface::Concrete, contacts: None }),
            cars: &[],
            walkers_near: 0.0,
            weather: Weather::default(),
            hour: 12.0,
            place: Place { density: 0.0, water: 0.0, green: 0.0 },
            ui: 0,
            menu: Menu::None,
            volume: 1.0,
        };
        director.frame(&mut engine, &input);
        if director.stats.steps > before {
            steps.push(i);
        }
        track.tick();
    }
    (steps, track.finish(120))
}

#[test]
fn a_two_second_track_is_the_same_every_time_the_right_length_and_unclipped() {
    let (steps, a) = walk();
    let (_, b) = walk();
    assert_eq!(a.len(), 2 * 2 * 48_000);
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    assert!(a.iter().all(|s| s.abs() < 1.0));
    assert!(steps.len() >= 3, "{steps:?}");
}

/// The step is heard within a tick of the tick the walk completes its stride.
#[test]
fn a_step_sounds_on_its_tick() {
    let (steps, a) = walk();
    for &tick in &steps {
        let from = tick * TICK_FRAMES;
        let onset = (from..a.len() / 2).find(|&n| a[2 * n].abs() > 0.01).expect("a step is heard");
        assert!(onset - from <= TICK_FRAMES, "tick {tick}: {} samples late", onset - from);
    }
    assert!(a[..2 * steps[0] * TICK_FRAMES].iter().all(|s| s.abs() <= 0.01), "silent before the first step");
}

/// With a drawn body, a step falls on the tick its foot comes down, and nowhere else.
#[test]
fn a_step_falls_as_the_drawn_foot_comes_down() {
    let walk = |cycle: Option<usize>| {
        let (mut engine, _offline) = Engine::offline(bank(), 48_000);
        let mut director = Director::new(1);
        let mut steps = vec![];
        for i in 0..128usize {
            let before = director.stats.steps;
            // a gait cycle of `cycle` ticks: left down in its first half, right in its second
            let left = cycle.map_or(true, |c| i % c < c / 2);
            let input = CityInput {
                dt: 1.0 / 60.0,
                listener: Listener { pos: [0.0, 1.7, 0.0], forward: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] },
                player: PlayerAudio::OnFoot(Foot { feet: [0.0; 3], speed: 1.44, grounded: true, crouched: false, surface: Surface::Concrete, contacts: Some([left, cycle.map_or(true, |_| !left)]) }),
                cars: &[],
                walkers_near: 0.0,
                weather: Weather::default(),
                hour: 12.0,
                place: Place { density: 0.0, water: 0.0, green: 0.0 },
                ui: 0,
                menu: Menu::None,
                volume: 1.0,
            };
            director.frame(&mut engine, &input);
            if director.stats.steps > before {
                steps.push(i);
            }
        }
        steps
    };
    assert_eq!(walk(Some(64)), [32, 64, 96]);
    // feet that never leave the ground make no step, whatever the distance
    assert_eq!(walk(None), Vec::<usize>::new());
}
