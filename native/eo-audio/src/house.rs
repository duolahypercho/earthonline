//! (`--house-plans`) What a walk-in house with a floor plan sounds like: the street
//! quieter and duller indoors by how open its doors are, moving parts, and the
//! sounds that belong to an item (fridge, clock, running water). Plain data in;
//! eo-app's `house_sound` reads it from the plan and the game. Which sound an item
//! makes is data (`house.json`). Without a house the director is left as it is.

use crate::bank::Bank;
use crate::city::{Director, Surface};
use crate::mixer::{Bus, Play, Source, Spatial};
use crate::spatial::Falloff;
use crate::{Engine, Handle};
use anyhow::{Result, anyhow};
use eo_data::material_live::LiveRecords;
use eo_data::material_record::Value;
use eo_data::scoped::Here;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};

/// The live settings' record (`eo-assets/data/settings.json`).
pub const RECORD: &str = "house/sound";
const RULES_JSON: &str = include_str!("house.json");
/// One thing sounds one of its clips once in this long (48 blind slats are one blind).
const REPEAT_S: f64 = 0.25;
/// How fast the muffling follows a step through a doorway, s.
const EASE_S: f32 = 0.15;
/// The high cut of open air, Hz.
const OPEN_AIR_HZ: f32 = 20_000.0;

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Role {
    pub gain: f32,
    pub ref_m: f32,
    pub max_m: f32,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Item {
    /// The motion its parts sound as, over the one their geometry says.
    #[serde(default)]
    pub motion: Option<String>,
    /// A clip role that runs while the item stands there.
    #[serde(default, rename = "loop")]
    pub steady: Option<String>,
    #[serde(default)]
    pub height_m: f64,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Effect {
    #[serde(default, rename = "loop")]
    pub steady: Option<String>,
    #[serde(default)]
    pub once: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Rules {
    pub roles: BTreeMap<String, Role>,
    pub motions: BTreeMap<String, BTreeMap<String, Vec<String>>>,
    pub items: BTreeMap<String, Item>,
    pub effects: BTreeMap<String, Effect>,
    /// A plan's outdoor area id to the ground it is to a shoe.
    pub areas: BTreeMap<String, String>,
}

impl Rules {
    pub fn embedded() -> Rules {
        serde_json::from_str(RULES_JSON).unwrap_or_else(|e| {
            eprintln!("house.json: {e}");
            Rules::default()
        })
    }

    /// The clips a part of `asset` (None: part of the building) plays as it leaves
    /// (`start`) or reaches a rest, opening or closing. `motion` is what its geometry says.
    pub fn part(&self, motion: &str, asset: Option<&str>, opening: bool, start: bool) -> &[String] {
        let motion = asset.and_then(|a| self.items.get(a)).and_then(|i| i.motion.as_deref()).unwrap_or(motion);
        let when = match (opening, start) {
            (true, true) => "open_start",
            (true, false) => "open_end",
            (false, true) => "close_start",
            (false, false) => "close_end",
        };
        self.motions.get(motion).and_then(|m| m.get(when)).map_or(&[][..], Vec::as_slice)
    }
}

/// A surface by its data name.
pub fn surface_named(name: &str) -> Option<Surface> {
    Some(match name {
        "concrete" => Surface::Concrete,
        "asphalt" => Surface::Asphalt,
        "wood" => Surface::Wood,
        "metal" => Surface::Metal,
        "gravel" => Surface::Gravel,
        "tile" => Surface::Tile,
        "grass" => Surface::Grass,
        _ => return None,
    })
}

/// The live numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// What the shell takes off outdoor sound with its ways out closed, and one open, dB.
    pub closed_db: f32,
    pub open_db: f32,
    /// What a house between the street and its back yard takes off, dB.
    pub yard_db: f32,
    pub closed_cut_hz: f32,
    pub open_cut_hz: f32,
    /// How far past the front leaf a listener is fully indoors, m.
    pub threshold_m: f32,
    /// Every sound of the house.
    pub level: f32,
}

impl Default for Settings {
    fn default() -> Self {
        // EPA 550/9-74-004 table B-4, warm climate: 24 dB windows closed, 12 dB open
        Self { closed_db: 24.0, open_db: 12.0, yard_db: 5.0, closed_cut_hz: 1_000.0, open_cut_hz: 6_000.0, threshold_m: 1.0, level: 1.0 }
    }
}

impl Settings {
    /// As `s` has them now. An error while the table has no record [`RECORD`].
    pub fn of(s: &LiveRecords) -> Result<Self> {
        let one = |name: &str| -> Result<f32> {
            let v = s.resolve(&format!("{RECORD}.{name}"), &Here::default(), &Value::Own)?.value.components()?;
            v.first().map(|&v| v as f32).ok_or_else(|| anyhow!("{RECORD}.{name}: no number"))
        };
        Ok(Self {
            closed_db: one("closed_db")?,
            open_db: one("open_db")?,
            yard_db: one("yard_db")?,
            closed_cut_hz: one("closed_cut_hz")?,
            open_cut_hz: one("open_cut_hz")?,
            threshold_m: one("threshold_m")?,
            level: one("level")?,
        })
    }

    /// The share of outdoor sound's amplitude that comes indoors with the ways out
    /// `open` (0 all shut, 1 one wide open): the energy goes linearly between the two.
    pub fn through(&self, open: f32) -> f32 {
        let o = open.clamp(0.0, 1.0);
        let power = |db: f32| 10f32.powf(-db / 10.0);
        ((1.0 - o) * power(self.closed_db) + o * power(self.open_db)).sqrt()
    }
}

/// What the director does to the street's buses (ambience and traffic).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Street {
    pub gain: f32,
    /// High cut, Hz (infinite: none).
    pub cut_hz: f32,
}

impl Default for Street {
    fn default() -> Self {
        Street { gain: 1.0, cut_hz: f32::INFINITY }
    }
}

/// The street as a listener hears it, `indoors` 0..1 with the ways out `open` 0..1, or
/// `yard` 0..1 behind a house.
pub fn street(s: &Settings, indoors: f32, open: f32, yard: f32) -> Street {
    let i = indoors.clamp(0.0, 1.0);
    let behind = 10f32.powf(-s.yard_db / 20.0);
    let gain = (1.0 + (s.through(open) - 1.0) * i) * (1.0 + (behind - 1.0) * yard.clamp(0.0, 1.0));
    let cut_hz = if i <= 0.0 {
        f32::INFINITY
    } else {
        let log = |a: f32, b: f32, t: f32| (a.ln() + (b.ln() - a.ln()) * t).exp();
        log(OPEN_AIR_HZ, log(s.closed_cut_hz, s.open_cut_hz, open.clamp(0.0, 1.0)), i)
    };
    Street { gain, cut_hz }
}

/// A sound that runs while its thing is there and on.
#[derive(Clone, Debug, PartialEq)]
pub struct Steady {
    pub key: u64,
    pub role: String,
    pub pos: [f32; 3],
}

/// A sound played once.
#[derive(Clone, Debug, PartialEq)]
pub struct Shot {
    pub key: u64,
    pub role: String,
    pub pos: [f32; 3],
}

/// The house round the listener this frame; the default is no house.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    /// 0 outside .. 1 well inside.
    pub indoors: f32,
    /// How open its widest way out stands, 0..1.
    pub open: f32,
    /// 1 in the open area behind it.
    pub yard: f32,
    pub steady: Vec<Steady>,
    pub shots: Vec<Shot>,
}

/// What is playing.
#[derive(Default)]
pub struct HouseAudio {
    loops: HashMap<u64, (Handle, f32)>,
    until: HashMap<(u64, String), f64>,
    time: f64,
    picks: u32,
    indoors: f32,
    open: f32,
    yard: f32,
}

impl HouseAudio {
    /// Once a frame, before the director's.
    pub fn frame(&mut self, e: &mut Engine, d: &mut Director, rules: &Rules, s: &Settings, dt: f32, scene: &Scene) {
        self.time += dt as f64;
        let k = (dt / EASE_S).clamp(0.0, 1.0);
        let ease = |v: &mut f32, to: f32| {
            *v += (to - *v) * k;
            if (*v - to).abs() < 2e-3 {
                *v = to;
            }
        };
        ease(&mut self.indoors, scene.indoors);
        ease(&mut self.open, scene.open);
        ease(&mut self.yard, scene.yard);
        d.street = street(s, self.indoors, self.open, self.yard);
        d.indoors = self.indoors > 0.5;
        let Some(bank) = e.bank().cloned() else { return };
        // the house's own sounds reach outdoors through the same shell
        let through = s.through(self.open);
        let shell = through + (1.0 - through) * self.indoors;
        let level = s.level * shell;
        self.loops.retain(|key, (handle, _)| {
            let keep = scene.steady.iter().any(|l| l.key == *key);
            if !keep {
                e.stop(*handle, 0.4);
            }
            keep
        });
        for l in &scene.steady {
            let Some(&role) = rules.roles.get(&l.role) else { continue };
            let gain = role.gain * level;
            if let Some((handle, sent)) = self.loops.get_mut(&l.key) {
                if (*sent - gain).abs() > 1e-3 {
                    *sent = gain;
                    e.update(*handle, l.pos, [0.0; 3], gain, 1.0, OPEN_AIR_HZ);
                }
            } else if let Some(handle) = self.play(e, &bank, &l.role, role, l.pos, gain, true) {
                self.loops.insert(l.key, (handle, gain));
            }
        }
        if self.until.len() > 256 {
            let now = self.time;
            self.until.retain(|_, &mut t| t > now);
        }
        for shot in &scene.shots {
            let Some(&role) = rules.roles.get(&shot.role) else { continue };
            let key = (shot.key, shot.role.clone());
            if self.until.get(&key).is_some_and(|&t| self.time < t) {
                continue;
            }
            if self.play(e, &bank, &shot.role, role, shot.pos, role.gain * level, false).is_some() {
                self.until.insert(key, self.time + REPEAT_S);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn play(&mut self, e: &mut Engine, bank: &Bank, name: &str, role: Role, pos: [f32; 3], gain: f32, looping: bool) -> Option<Handle> {
        let ids = bank.role(name);
        if ids.is_empty() {
            return None;
        }
        self.picks = self.picks.wrapping_add(1);
        let clip = ids[self.picks as usize % ids.len()];
        let h = e.play(Play {
            source: Source::Clip { clip, start: 0, len: 0, looping },
            bus: Bus::Effects,
            priority: if looping { 3 } else { 5 },
            gain,
            pitch: 1.0,
            pan: 0.0,
            spatial: Some(Spatial { pos, vel: [0.0; 3], falloff: Falloff::new(role.ref_m, role.max_m, 1.0), doppler: 0.0 }),
            fade_in_s: if looping { 0.4 } else { 0.0 },
            lowpass_hz: OPEN_AIR_HZ,
        });
        h.is_some().then_some(h)
    }

    /// Loops playing now.
    pub fn steady(&self) -> usize {
        self.loops.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bank::Clip;
    use crate::city::{CityInput, Menu, Place, PlayerAudio, Weather};
    use crate::spatial::Listener;

    fn bank() -> std::sync::Arc<Bank> {
        let tone = |id: &str, role: &str| {
            let data: Vec<i16> = (0..crate::NULL_RATE).map(|i| if (i / 40) % 2 == 0 { 3000 } else { -3000 }).collect();
            Clip { id: id.into(), role: role.into(), rate: crate::NULL_RATE, frames: crate::NULL_RATE, gain: 1.0, data: Some(data.into()), path: Default::default(), channels: 1, slices: vec![], loop_region: None, lufs: -20.0 }
        };
        std::sync::Arc::new(Bank::from_clips(vec![tone("city", "bed_city"), tone("fridge", "house_fridge"), tone("door", "house_door_close")]))
    }

    fn input() -> CityInput<'static> {
        CityInput {
            dt: 0.05,
            listener: Listener::default(),
            player: PlayerAudio::None,
            cars: &[],
            walkers_near: 0.0,
            weather: Weather::default(),
            hour: 13.0,
            place: Place { density: 1.0, water: 0.0, green: 0.0 },
            ui: 0,
            menu: Menu::None,
            volume: 1.0,
        }
    }

    /// Two seconds of the mix, with the house's frame run first when `scene` is some.
    fn run(scene: Option<&Scene>) -> (Vec<f32>, usize) {
        let (mut engine, mut offline) = Engine::offline(bank(), crate::NULL_RATE);
        let mut d = Director::new(42);
        let mut house = HouseAudio::default();
        let (rules, settings) = (Rules::embedded(), Settings::default());
        let mut pcm = vec![];
        for _ in 0..40 {
            if let Some(s) = scene {
                house.frame(&mut engine, &mut d, &rules, &settings, 0.05, s);
            }
            d.frame(&mut engine, &input());
            offline.render(&mut pcm, (crate::NULL_RATE / 20) as usize);
        }
        (pcm, house.steady())
    }

    fn energy(pcm: &[f32]) -> f32 {
        pcm[pcm.len() / 2..].iter().map(|x| x * x).sum::<f32>()
    }

    #[test]
    fn with_no_house_the_mix_is_sample_for_sample_as_before() {
        let (before, _) = run(None);
        let (after, _) = run(Some(&Scene::default()));
        assert!(before.iter().any(|x| x.abs() > 1e-4), "the city bed plays");
        assert_eq!(before, after);
    }

    #[test]
    fn a_shut_door_quietens_the_street_more_than_an_open_one() {
        let at = |open| energy(&run(Some(&Scene { indoors: 1.0, open, ..Scene::default() })).0);
        let outside = energy(&run(None).0);
        let (shut, open) = (at(0.0), at(1.0));
        assert!(shut < open && open < outside, "{shut} {open} {outside}");
        let s = Settings::default();
        assert!((20.0 * s.through(0.0).log10() + 24.0).abs() < 1e-3);
        assert!((20.0 * s.through(1.0).log10() + 12.0).abs() < 1e-3);
        assert_eq!(street(&s, 0.0, 0.0, 0.0), Street::default());
    }

    #[test]
    fn an_items_loop_starts_and_a_shot_sounds() {
        let fridge = Steady { key: 1, role: "house_fridge".into(), pos: [0.0, 0.0, -1.0] };
        let (pcm, loops) = run(Some(&Scene { indoors: 1.0, steady: vec![fridge], ..Scene::default() }));
        assert_eq!(loops, 1);
        assert!(energy(&pcm) > energy(&run(Some(&Scene { indoors: 1.0, ..Scene::default() })).0));
        let (mut engine, _off) = Engine::offline(bank(), crate::NULL_RATE);
        let mut d = Director::new(1);
        let mut house = HouseAudio::default();
        let shot = Shot { key: 7, role: "house_door_close".into(), pos: [0.0; 3] };
        let scene = Scene { shots: vec![shot.clone(), shot], ..Scene::default() };
        house.frame(&mut engine, &mut d, &Rules::embedded(), &Settings::default(), 0.016, &scene);
        assert_eq!(engine.pending(), 1, "one clip for one thing");
    }

    #[test]
    fn the_rules_name_only_known_roles_and_surfaces() {
        let r = Rules::embedded();
        assert!(!r.roles.is_empty());
        let named = r.motions.values().flat_map(|m| m.values().flatten()).chain(r.items.values().filter_map(|i| i.steady.as_ref())).chain(r.effects.values().flat_map(|e| e.steady.iter().chain(e.once.iter())));
        for role in named {
            assert!(r.roles.contains_key(role), "{role}");
        }
        for i in r.items.values().filter_map(|i| i.motion.as_ref()) {
            assert!(r.motions.contains_key(i), "{i}");
        }
        assert!(r.areas.values().all(|a| surface_named(a).is_some()));
        assert_eq!(r.part("door", None, false, false), ["house_door_close"]);
        assert_eq!(r.part("cupboard", Some("switch_plate"), true, true), ["house_switch"]);
        assert!(r.part("door", None, true, false).is_empty());
    }
}
