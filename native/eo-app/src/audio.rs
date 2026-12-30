//! the sound (eo-audio) in the app. The windowed game plays on the
//! default output device; every bench and test uses the null output (the
//! mixer runs at real time, nothing reaches a speaker); `--no-audio` turns
//! it off; `--audio-null` forces the null output in a window.
//!
//! Once a frame on the render thread: the listener (the camera), the player
//! (`--play`), the simulated cars and walkers near the listener (from the
//! simulation's newest frame), the weather and hour (the renderer's sky), the
//! kind of place (a 64 m grid built once on a thread from the buildings and
//! the land cover) and the interface's cues go to the director, which sends
//! commands to the mixer's thread. The surface under the player's feet is
//! looked up on a worker thread (`eo-audio-surface`).
//!
//! (`--audio-cues`, off by default) the director also plays the world's cues
//! (eo-audio `cues`, from the clips `synth` makes): the `AUDIO_EVENT_*` flags of
//! the simulation's resident NPCs and their cars (`--npc-life`), once per step,
//! and the walkable market's sliding doors and room tone (`--supermarket`).
//! Without the switch no clip is made, no cue is read and the mix is as before.
//!
//! (`--crash-sound`, off by default) what the cars strike and scrape (eo-player `impacts`,
//! handed over by [`AudioRuntime::note_impacts`]) is synthesised where it happens (eo-audio
//! `crash`), and the player's tyres squeal by their own slip where they have one.
//!
//! (`--car-sound`, off by default) the player's car is synthesised from its own revs, load,
//! gear, wheels and place (eo-audio `car`), its character by the vehicle profile's `sound_set`,
//! heard muffled from its cabin with the city; the bank's engine loops then rest.
//!
//!   eo-app --audio-render walk|drive|rain|all [--out DIR] [--seconds 30]
//!
//! renders 30 s mixes through the same mixer offline from scripted runs (no
//! GPU, no window, no device): walking a busy Market Street sidewalk at noon,
//! driving down Mission Street, and a rainy night on Valencia Street.

use crate::World;
use anyhow::{Result, anyhow};
use eo_audio::city::{self, CityInput, Director, Menu, Place, PlayerAudio, Surface, Weather};
use eo_audio::animals::{Animal, AnimalSounds, Kind};
use eo_agents::occupants::openings;
use eo_audio::car::{self, CarAudio, CarInput, CarState};
use eo_assets::material_live::{LiveRecords, scoped_revision};
use eo_audio::crash::{self, CrashSounds};
use eo_audio::{Engine, Listener, Output};
use eo_player::impacts::Contacts;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

pub const PLACE_CELL_M: f32 = 64.0;
/// Cars handed to the director (it voices the nearest `eo_audio::city::CAR_VOICES`).
const CAR_RADIUS_M: f32 = 140.0;
const WALKER_RADIUS_M: f32 = 25.0;

/// The kind of place around a point, gridded once.
pub struct PlaceGrid {
    x0: f32,
    z0: f32,
    w: usize,
    h: usize,
    density: Vec<f32>,
    water: Vec<f32>,
    green: Vec<f32>,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl PlaceGrid {
    /// Density: the cell's built volume over its area (an average building height,
    /// m; 2.5 m reads 0, 16 m reads 1). Water: within 400 m of a water cell
    /// (ESA WorldCover class 80). Green: the share of tree, shrub and grass.
    pub fn build(city: &eo_data::City, land: Option<&eo_data::LandCover>) -> PlaceGrid {
        let (mut x0, mut z0, mut x1, mut z1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for b in &city.buildings {
            for p in &b.ring {
                x0 = x0.min(p[0]);
                z0 = z0.min(p[1]);
                x1 = x1.max(p[0]);
                z1 = z1.max(p[1]);
            }
        }
        let pad = 1_500.0;
        let (x0, z0) = (x0 - pad, z0 - pad);
        let w = (((x1 + pad) - x0) / PLACE_CELL_M).ceil() as usize + 1;
        let h = (((z1 + pad) - z0) / PLACE_CELL_M).ceil() as usize + 1;
        let mut built = vec![0f32; w * h];
        for b in &city.buildings {
            let n = b.ring.len();
            if n < 3 {
                continue;
            }
            let (mut a, mut cx, mut cz) = (0f32, 0f32, 0f32);
            for i in 0..n {
                let (p, q) = (b.ring[i], b.ring[(i + 1) % n]);
                a += p[0] * q[1] - q[0] * p[1];
                cx += p[0];
                cz += p[1];
            }
            let (cx, cz) = (cx / n as f32, cz / n as f32);
            let (i, j) = (((cx - x0) / PLACE_CELL_M) as usize, ((cz - z0) / PLACE_CELL_M) as usize);
            if i < w && j < h {
                built[j * w + i] += (a * 0.5).abs() * b.height;
            }
        }
        let blur = |v: &[f32]| -> Vec<f32> {
            let mut o = vec![0f32; w * h];
            for j in 0..h {
                for i in 0..w {
                    let (mut s, mut k) = (0f32, 0f32);
                    for dj in -1i64..=1 {
                        for di in -1i64..=1 {
                            let (ii, jj) = (i as i64 + di, j as i64 + dj);
                            if ii >= 0 && jj >= 0 && (ii as usize) < w && (jj as usize) < h {
                                s += v[jj as usize * w + ii as usize];
                                k += 1.0;
                            }
                        }
                    }
                    o[j * w + i] = s / k;
                }
            }
            o
        };
        let area = PLACE_CELL_M * PLACE_CELL_M;
        let density: Vec<f32> = blur(&built).into_iter().map(|v| smooth(2.5, 16.0, v / area)).collect();
        let mut wet = vec![0f32; w * h];
        let mut green = vec![0f32; w * h];
        if let Some(l) = land {
            for j in 0..h {
                for i in 0..w {
                    let (mut nw, mut ng) = (0, 0);
                    for sj in 0..4 {
                        for si in 0..4 {
                            let x = x0 + (i as f32 + (si as f32 + 0.5) / 4.0) * PLACE_CELL_M;
                            let z = z0 + (j as f32 + (sj as f32 + 0.5) / 4.0) * PLACE_CELL_M;
                            match l.class_at(x as f64, z as f64) {
                                80 => nw += 1,
                                10 | 20 | 30 => ng += 1,
                                _ => {}
                            }
                        }
                    }
                    wet[j * w + i] = nw as f32 / 16.0;
                    green[j * w + i] = ng as f32 / 16.0;
                }
            }
        }
        // Distance (cells) to the nearest mostly-water cell: two chamfer passes.
        let inf = 1e9f32;
        let mut d: Vec<f32> = wet.iter().map(|&v| if v >= 0.5 { 0.0 } else { inf }).collect();
        let s2 = std::f32::consts::SQRT_2;
        for j in 0..h {
            for i in 0..w {
                let mut v = d[j * w + i];
                if i > 0 {
                    v = v.min(d[j * w + i - 1] + 1.0);
                }
                if j > 0 {
                    v = v.min(d[(j - 1) * w + i] + 1.0);
                    if i > 0 {
                        v = v.min(d[(j - 1) * w + i - 1] + s2);
                    }
                    if i + 1 < w {
                        v = v.min(d[(j - 1) * w + i + 1] + s2);
                    }
                }
                d[j * w + i] = v;
            }
        }
        for j in (0..h).rev() {
            for i in (0..w).rev() {
                let mut v = d[j * w + i];
                if i + 1 < w {
                    v = v.min(d[j * w + i + 1] + 1.0);
                }
                if j + 1 < h {
                    v = v.min(d[(j + 1) * w + i] + 1.0);
                    if i + 1 < w {
                        v = v.min(d[(j + 1) * w + i + 1] + s2);
                    }
                    if i > 0 {
                        v = v.min(d[(j + 1) * w + i - 1] + s2);
                    }
                }
                d[j * w + i] = v;
            }
        }
        let water = d.iter().map(|&c| 1.0 - smooth(0.0, 400.0, c * PLACE_CELL_M)).collect();
        PlaceGrid { x0, z0, w, h, density, water, green: blur(&green) }
    }

    pub fn at(&self, x: f32, z: f32) -> Place {
        let fx = ((x - self.x0) / PLACE_CELL_M - 0.5).clamp(0.0, (self.w - 1) as f32);
        let fz = ((z - self.z0) / PLACE_CELL_M - 0.5).clamp(0.0, (self.h - 1) as f32);
        let (i, j) = (fx.floor() as usize, fz.floor() as usize);
        let (i1, j1) = ((i + 1).min(self.w - 1), (j + 1).min(self.h - 1));
        let (u, v) = (fx - i as f32, fz - j as f32);
        let s = |g: &[f32]| {
            let a = g[j * self.w + i] * (1.0 - u) + g[j * self.w + i1] * u;
            let b = g[j1 * self.w + i] * (1.0 - u) + g[j1 * self.w + i1] * u;
            a * (1.0 - v) + b * v
        };
        Place { density: s(&self.density), water: s(&self.water), green: s(&self.green) }
    }
}

/// What the ground under (x, z) is to a shoe.
pub fn surface_of(street: Option<&eo_street::StreetWorld>, land: Option<&eo_data::LandCover>, x: f64, z: f64) -> Surface {
    use eo_street::Layer;
    match street.and_then(|s| s.paved_layer_at(x, z)) {
        Some(Layer::Carriageway) => Surface::Asphalt,
        Some(Layer::Verge) => Surface::Gravel,
        Some(_) => Surface::Concrete,
        None => match land.map(|l| l.class_at(x, z)) {
            Some(10 | 20 | 30 | 60 | 100) => Surface::Gravel,
            _ => Surface::Concrete,
        },
    }
}

/// The surface lookup off the render thread (a street tile's surface may need building).
struct SurfaceProbe {
    tx: Sender<[f64; 2]>,
    rx: Receiver<Surface>,
    last: Surface,
    asked: f64,
    /// A clip's lookup, made on the spot: its sound must not depend on a thread's timing.
    inline: Option<(Option<Arc<eo_street::StreetWorld>>, Option<eo_data::LandCover>)>,
}

fn spawn_probe(street: Option<Arc<eo_street::StreetWorld>>, paths: eo_data::DataPaths) -> SurfaceProbe {
    let (tx, req) = std::sync::mpsc::channel::<[f64; 2]>();
    let (out, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("eo-audio-surface".into())
        .spawn(move || {
            eo_render::hitch::worker_started();
            let land = eo_data::LandCover::load(&paths).ok();
            while let Ok(mut p) = req.recv() {
                while let Ok(q) = req.try_recv() {
                    p = q;
                }
                if out.send(surface_of(street.as_deref(), land.as_ref(), p[0], p[1])).is_err() {
                    break;
                }
            }
        })
        .expect("spawn audio surface probe");
    SurfaceProbe { tx, rx, last: Surface::Concrete, asked: -1.0, inline: None }
}

/// The weather and the hour as the director reads them.
pub fn weather_of(w: &eo_sky::WeatherState) -> Weather {
    Weather {
        rain_mm_h: if w.kind == eo_sky::Kind::Snow { 0.0 } else { w.rain_mm_h as f32 },
        wind_mps: w.wind[0].hypot(w.wind[1]) as f32,
        wetness: w.wetness as f32,
        flash: w.flash as f32,
        flash_m: w.flash_distance_m as f32,
        fog: if w.kind == eo_sky::Kind::Fog { 1.0 } else { 0.0 },
    }
}

/// The simulated cars within reach of `eye` and the walkers near it.
/// When `physical` carries a live contact-physics pose for a car's `(region, id)`
/// key, horns and engine sounds originate from that physical position and velocity.
pub fn cars_near<'a>(
    bufs: impl Iterator<Item = &'a eo_sim::output::AgentBuffer>,
    eye: [f32; 3],
    elevation: &eo_data::ElevationGrid,
    physical: Option<&eo_agents::feed::TrafficPoses>,
    out: &mut Vec<city::Car>,
) -> f32 {
    out.clear();
    let mut walkers = 0.0;
    let r2 = CAR_RADIUS_M * CAR_RADIUS_M;
    for (ri, b) in bufs.enumerate() {
        for v in &b.vehicles {
            if v.kind == eo_sim::output::KIND_BICYCLE { continue; } // pedal cycles have no engine
            let key = ((ri as u64) << 32) | u64::from(v.id);
            let (pos, vel, speed) = if let Some(&(p, rot, spd)) = physical.and_then(|m| m.get(&key)) {
                let (dx, dz) = (p[0] - eye[0], p[2] - eye[2]);
                if dx * dx + dz * dz > r2 {
                    continue;
                }
                let fwd = glam::Quat::from_array(rot) * glam::Vec3::Z;
                ([p[0], p[1] + 0.6, p[2]], [fwd.x * spd, fwd.y * spd, fwd.z * spd], spd.abs())
            } else {
                let (x, z) = ((b.origin[0] + v.pos[0] as f64) as f32, (b.origin[1] + v.pos[2] as f64) as f32);
                let (dx, dz) = (x - eye[0], z - eye[2]);
                if dx * dx + dz * dz > r2 {
                    continue;
                }
                let y = elevation.ground(x as f64, z as f64) as f32 + 0.6;
                let (s, c) = v.heading.sin_cos();
                ([x, y, z], [s * v.speed, 0.0, c * v.speed], v.speed)
            };
            out.push(city::Car { id: v.id, pos, vel, speed, kind: v.kind as u8, horn: v.flags & eo_sim::output::FLAG_HORN != 0 });
        }
        for p in &b.walkers {
            let (dx, dz) = ((b.origin[0] + p.pos[0] as f64) as f32 - eye[0], (b.origin[1] + p.pos[2] as f64) as f32 - eye[2]);
            if dx * dx + dz * dz < WALKER_RADIUS_M * WALKER_RADIUS_M {
                walkers += 1.0;
            }
        }
    }
    walkers
}

/// The player as the director reads it.
pub fn player_audio(p: &eo_player::Player, cw: &eo_player::world::CollisionWorld, surface: Surface) -> PlayerAudio {
    use eo_player::Mode;
    match p.mode {
        Mode::Boating(_) | Mode::Cycling(_) => PlayerAudio::None,
        Mode::OnFoot => {
            let f = p.character.feet();
            PlayerAudio::OnFoot(city::Foot { feet: [f.x as f32, f.y as f32, f.z as f32], speed: p.ground_speed as f32, grounded: p.character.grounded, crouched: p.character.crouched, surface, contacts: None })
        }
        Mode::Driving(i) => {
            let v = &p.vehicles[i];
            let st = v.state(cw);
            let yaw = v.yaw(cw);
            let right = [-yaw.cos() as f32, 0.0, yaw.sin() as f32];
            let vel = st.linvel;
            let d = v.datum(cw);
            PlayerAudio::Driving(city::Drive {
                pos: [d.x as f32, d.y as f32 + 0.5, d.z as f32],
                vel,
                speed: v.forward_speed(cw) as f32,
                throttle: v.controls.throttle as f32,
                brake: v.controls.brake as f32,
                handbrake: v.controls.handbrake,
                lateral: vel[0] * right[0] + vel[2] * right[2],
                squeal: if eo_player::impacts::crash_sound() { tyre_squeal(&v.telemetry(cw).wheels, glam::Vec3::from(vel).length()) } else { None },
            })
        }
    }
}

/// (`--crash-sound`) The loudest wheel's squeal at the car's speed. None for a car whose tyres
/// have no slip model: `slip_mps` is always 0 there, and the director judges by the body.
fn tyre_squeal(wheels: &[eo_player::vehicle::WheelTelemetry], speed_mps: f32) -> Option<f32> {
    wheels.iter().any(|w| w.slip_mps != 0.0).then(|| {
        wheels.iter().filter(|w| w.on_ground).map(|w| crash::squeal(w.slip_angle_rad as f32, w.slip_mps as f32, speed_mps)).fold(0.0, f32::max)
    })
}

/// (`--car-sound`) The body whose profile a car sounds by: `noted` (the body it is drawn
/// with), else the model's own, when its profile drives by the car's record; else any that does.
fn sound_set_of(noted: Option<&str>, model: &str, record: &str) -> Option<String> {
    let all = eo_data::vehicle_profile::all();
    let mine = |body: &str| all.get(body).filter(|p| p.driving.record == record);
    noted
        .and_then(|b| all.get(b))
        .or_else(|| mine(model))
        .or_else(|| all.values().find(|p| p.driving.record == record))
        .and_then(|p| p.driving.sound_set.clone())
}

/// (`--car-sound`) The player's car as its sound takes it, heard from `eye`; None on foot or in
/// a car with no mechanical record (the bank's loops serve it). The names are the car's state
/// and its `sound_set`.
pub fn car_state(p: &eo_player::Player, cw: &eo_player::world::CollisionWorld, noted: Option<&str>, eye: [f32; 3], surface: Surface, weather: &Weather) -> Option<(CarInput<'static>, Option<String>)> {
    let eo_player::Mode::Driving(i) = p.mode else { return None };
    let v = p.vehicles.get(i)?;
    let kind = v.spec.car();
    let engine = eo_player::vehicle::settings::of(kind);
    let t = v.telemetry(cw);
    let (pos, rot) = v.pose(cw);
    let vel = v.state(cw).linvel;
    let nose = rot * glam::DVec3::Z;
    let side = rot * glam::DVec3::X;
    let local = rot.inverse() * (glam::Vec3::from(eye).as_dvec3() - pos);
    let inside = local.x.abs() < v.spec.width * 0.5 && local.y.abs() < v.spec.height * 0.5 + 0.15 && local.z > -v.spec.length * 0.3 && local.z < v.spec.length * 0.2;
    let state = CarState {
        rpm: t.engine_rpm as f32,
        idle_rpm: engine.idle_rpm[0] as f32,
        redline_rpm: engine.rated_rpm as f32,
        throttle: v.controls.throttle.abs() as f32,
        brake: v.controls.brake as f32,
        handbrake: v.controls.handbrake,
        gear: t.gear,
        reverse: t.reverse,
        shifting: t.shifting,
        speed_mps: t.speed_mps as f32,
        lateral_mps: (vel[0] as f64 * side.x + vel[2] as f64 * side.z) as f32,
        wheels: t.wheels.map(|w| car::Wheel { on_ground: w.on_ground, slip_angle_rad: w.slip_angle_rad as f32, slip_mps: w.slip_mps as f32, spring_m: w.spring_m as f32 }),
        surface,
        wetness: weather.wetness,
        rain_mm_h: weather.rain_mm_h,
        wind_mps: weather.wind_mps,
        inside: if inside { 1.0 } else { 0.0 },
        open: 0.0,
        horn: false,
    };
    let set = sound_set_of(noted, v.spec.config.model.body(), kind.record());
    let input = CarInput { pos: [pos.x as f32, pos.y as f32, pos.z as f32], vel, forward: nose.as_vec3().to_array(), state, sound_set: None };
    Some((input, set))
}

/// A break's numbers count down from the top, clear of the contacts' that `Impacts` counts up.
fn break_of(b: &eo_player::breakaway::BreakEvent) -> crash::Hit {
    let (pos, impulse_ns, closing_mps) = (b.pos.as_vec3().to_array(), b.ground_ns as f32, b.closing_mps as f32);
    crash::Hit { id: u32::MAX - b.id, pos, vel: [0.0; 3], impulse_ns, closing_mps, struck: crash::Struck::Hard }
}

/// (`--crash-sound`) A strike as the sound takes it.
fn hit_of(i: &eo_player::impacts::Impact) -> crash::Hit {
    use eo_player::impacts::Struck;
    crash::Hit {
        id: i.id,
        pos: i.pos.as_vec3().to_array(),
        vel: i.vel.as_vec3().to_array(),
        impulse_ns: i.impulse_ns as f32,
        closing_mps: i.closing_mps as f32,
        struck: match i.struck {
            Struck::Car => crash::Struck::Car,
            Struck::Building => crash::Struck::Hard,
            Struck::Pole => crash::Struck::Pole,
            Struck::Prop => crash::Struck::Prop,
            Struck::Person => crash::Struck::Soft,
        },
    }
}

/// (`--crash-sound`) What `s` has set for the crash: how it sounds, and what counts as one.
fn crash_settings(s: &mut LiveRecords) -> Result<(crash::Settings, Contacts)> {
    s.set_drawn(crash::RECORD);
    s.set_drawn(eo_player::impacts::RECORD);
    Ok((crash::Settings::of(s)?, Contacts::of(s)?))
}

/// The same from the running game's settings, read again only after an edit to one.
fn tune_crash(c: &mut CrashSounds) {
    c.tune(scoped_revision(), || {
        let (sound, contacts) = crash_settings(&mut *crate::scoped_settings::store()?)?;
        eo_player::impacts::set_contacts(contacts);
        Ok(sound)
    });
}

fn rub_of(s: &eo_player::impacts::Scrape) -> crash::Rub {
    crash::Rub { id: s.id, pos: s.pos.as_vec3().to_array(), vel: s.vel.as_vec3().to_array(), force_n: s.force_n as f32, slide_mps: s.slide_mps as f32 }
}

/// One frame's inputs.
pub struct FrameIn<'a> {
    pub dt: f64,
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub player: Option<(&'a eo_player::Player, &'a eo_player::world::CollisionWorld)>,
    pub agents: Option<&'a mut crate::agents::AgentRuntime>,
    pub renderer: Option<&'a eo_render::Renderer>,
    pub elevation: &'a eo_data::ElevationGrid,
    pub ui: u32,
    pub menu: Menu,
    pub radio_audible: bool,
    /// The drawn body's feet on the ground (`PlayerVisual::foot_contacts`).
    pub contacts: Option<[bool; 2]>,
}

impl<'a> FrameIn<'a> {
    /// The free camera with the simulation (the fly-through and the bench).
    pub fn camera(cam: &eo_render::camera::Camera, dt: f64, agents: &'a mut crate::agents::AgentRuntime, renderer: &'a eo_render::Renderer, elevation: &'a eo_data::ElevationGrid) -> Self {
        FrameIn { dt, eye: cam.eye.to_array(), forward: cam.forward().to_array(), player: None, agents: Some(agents), renderer: Some(renderer), elevation, ui: 0, menu: Menu::None, radio_audible: false, contacts: None }
    }

    /// `--play`: the player's camera, the player, the simulation.
    #[allow(clippy::too_many_arguments)]
    pub fn player(view: &eo_player::CameraView, dt: f64, player: &'a eo_player::Player, cw: &'a eo_player::world::CollisionWorld, agents: &'a mut crate::agents::AgentRuntime, renderer: &'a eo_render::Renderer, elevation: &'a eo_data::ElevationGrid) -> Self {
        let f = view.forward.normalize_or(glam::DVec3::Z);
        FrameIn { dt, eye: [view.eye.x as f32, view.eye.y as f32, view.eye.z as f32], forward: [f.x as f32, f.y as f32, f.z as f32], player: Some((player, cw)), agents: Some(agents), renderer: Some(renderer), elevation, ui: 0, menu: Menu::None, radio_audible: false, contacts: None }
    }

    /// `--ui`: the interface over the fly camera (no simulation there).
    pub fn interface(cam: &eo_render::camera::Camera, dt: f64, renderer: &'a eo_render::Renderer, elevation: &'a eo_data::ElevationGrid, screen: eo_ui::Screen, ui: u32) -> Self {
        let menu = match screen {
            eo_ui::Screen::Hud => Menu::None,
            eo_ui::Screen::Pause => Menu::Paused,
            eo_ui::Screen::Title | eo_ui::Screen::Loading => Menu::Title,
        };
        FrameIn { dt, eye: cam.eye.to_array(), forward: cam.forward().to_array(), player: None, agents: None, renderer: Some(renderer), elevation, ui, menu, radio_audible: false, contacts: None }
    }
}

pub struct AudioRuntime {
    pub engine: Engine,
    pub director: Director,
    house: crate::house_sound::HouseSounds,
    place: Option<PlaceGrid>,
    place_rx: Option<Receiver<PlaceGrid>>,
    probe: Option<SurfaceProbe>,
    cars: Vec<city::Car>,
    volume: f32,
    music_volume: f32,
    radio: Option<eo_audio::radio::Radio>,
    time: f64,
    /// Render-thread time of each frame, ms (the bench reports it per path).
    pub cost_ms: Vec<f64>,
    /// The same, on-CPU only (the thread's cycles: a preemption is not the audio's cost).
    pub cpu_ms: Vec<f64>,
    pub commands: Vec<f64>,
    /// (`--audio-cues`) what feeds the director's world cues; None without it.
    cues: Option<CueFeed>,
    /// (`--npc-voice`) feeds `AgentBuffer::npc_dialogue` into `Director::npc_voice` and returns 60 Hz visemes.
    npc_voice_feed: Option<NpcVoiceFeed>,
    /// (`--npc-life` dogs, `--pigeons`; `--no-animal-sounds` off) the animals'
    /// sounds from their clips; None with no animal drawn.
    animals: Option<AnimalSounds>,
    /// The animals this frame (kept to reuse its memory).
    animal_list: Vec<Animal>,
    /// (`--crash-sound`) The cars' crashes and scrapes; None without it.
    crashes: Option<CrashSounds>,
    /// (`--car-sound`) The player's car; None without it.
    car: Option<CarAudio>,
    /// (`--car-sound`) The body the player's car is drawn with, when the game says.
    player_car: Option<String>,
    /// (`--car-sound`) Whether the player drove at the last frame.
    drove: bool,
    /// (a clip's sound) each bank clip's source and licence, by its id.
    licences: std::collections::HashMap<String, (String, String)>,
}

/// (`--npc-life` dogs, `--pigeons`) The shipped animal sounds' manifest
/// (written by `scripts/assets/animals/build-animal-sounds-v1.py`): the clips
/// under `public/assets/animals/sfx`, each checked against it as the bank's
/// are and added to the bank only while an animal is drawn.
const ANIMAL_SOUNDS_JSON: &str = include_str!("../../assets/animal-sounds.json");

/// (`--npc-life` dogs) The owner's own dog sounds' manifest (the paw steps,
/// landings, slide and claw scrapes): made with a sound generator whose terms
/// forbid handing the clips out as loose files, so the clips are never in the
/// public repository. They are read from eo-data `external::ANIMAL_SFX`
/// (`external/animal-sfx`, filled from the private asset store by
/// `build-animal-sounds-v1.py --fetch`) when that folder is here.
const ANIMAL_SOUNDS_OWNER_JSON: &str = include_str!("../../assets/animal-sounds-owner.json");

/// The animal sounds' folder under the repository.
fn animal_sounds_dir(repo: &std::path::Path) -> std::path::PathBuf {
    repo.join("public").join("assets").join("animals").join("sfx")
}

/// The animal sound sets to add to the bank: the shipped one, and the owner's
/// when its folder is here (without it, one line: the dogs' steps tap with
/// the shipped paws, their landings, slide and scrapes are silent).
fn animal_manifests(repo: &std::path::Path) -> Vec<(eo_audio::bank::Manifest, std::path::PathBuf)> {
    let read = |json: &str, what: &str| match serde_json::from_str::<eo_audio::bank::Manifest>(json) {
        Ok(m) => Some(m),
        Err(e) => {
            eprintln!("audio: {what} manifest unreadable ({e})");
            None
        }
    };
    let mut v = vec![];
    if let Some(m) = read(ANIMAL_SOUNDS_JSON, "animal sounds") {
        v.push((m, animal_sounds_dir(repo)));
    }
    match eo_data::external::ANIMAL_SFX.root() {
        Some(dir) if dir.is_dir() => {
            if let Some(m) = read(ANIMAL_SOUNDS_OWNER_JSON, "owner's dog sounds") {
                v.push((m, dir));
            }
        }
        dir => eprintln!(
            "audio: the owner's dog sounds are not at {} (set {} or run `scripts/assets/animals/build-animal-sounds-v1.py --fetch`); the dogs' steps tap with the shipped paws, their landings, slide and scrapes are silent",
            dir.map_or("no folder".into(), |d| d.display().to_string()),
            eo_data::external::ANIMAL_SFX.env
        ),
    }
    v
}

/// (`--npc-life` dogs) The dogs the feed drew, as the animals' sounds take them.
pub fn dog_animals(dogs: &[eo_agents::feed::DogSound], out: &mut Vec<Animal>) {
    out.extend(dogs.iter().map(|d| Animal { key: d.key, kind: Kind::Dog, pos: d.pos, vel: d.vel, clip: d.clip, t: d.t, len: d.len, weight: d.weight, group: 0 }));
}

/// (`--pigeons`, `--crows`) The flocks' birds: on the ground at the sim's ground height,
/// their clip, their species, their flock (a flock's takeoff sounds as one).
pub fn bird_animals(birds: &[eo_sim::fauna::BirdInstance], out: &mut Vec<Animal>) {
    for b in birds {
        let y = if b.on_ground() { b.ground_y } else { b.pos[1] };
        if !(b.pos[0].is_finite() && b.pos[2].is_finite() && y.is_finite()) {
            continue;
        }
        let kind = if b.is_crow() { Kind::Crow } else { Kind::Pigeon };
        out.push(Animal { key: (1 << 63) | b.id as u64, kind, pos: [b.pos[0], y, b.pos[2]], vel: [0.0; 3], clip: b.clip, t: 0.0, len: 0.0, weight: 1.0, group: b.flock });
    }
}

fn saved_settings() -> eo_ui::settings::Settings {
    eo_ui::settings::default_path()
        .map(|path| eo_ui::settings::Settings::load(&path))
        .unwrap_or_default()
}

/// Online play has no city audio engine. Open its radio output on first use.
pub struct RadioOutput {
    engine: Engine,
    radio: eo_audio::radio::Radio,
    volume: f32,
}

impl RadioOutput {
    pub fn start() -> Option<Self> {
        let output = Output::from_args(Output::Device);
        if output == Output::Off {
            return None;
        }
        let _ = eo_audio::WORKER_STARTED.set(eo_render::hitch::worker_started);
        let settings = saved_settings();
        let mut engine = Engine::start_with_radio(output, None, false, true);
        engine.send(eo_audio::Cmd::Master(settings.audio_volume as f32));
        Some(Self {
            engine,
            radio: eo_audio::radio::Radio::default(),
            volume: settings.audio_mix.music as f32,
        })
    }

    pub fn cycle(&mut self) {
        self.radio.cycle(&self.engine);
    }

    pub fn frame(&mut self, dt: f32, audible: bool) {
        self.radio.frame(&mut self.engine, dt, audible, self.volume);
    }

    pub fn label(&self) -> &str {
        self.radio.label(&self.engine)
    }
}

/// (`--audio-cues`) The source id of the market's sliding doors (a cue's cooldown is per source).
const MARKET_DOORS: u32 = 0x7937_7222;

/// (`--npc-voice`) Fold acute fear/terror into facial speech-viseme surprise `[0..1]`,
/// preserving exact off-parity when `fear_terror == 0.0`.
#[inline]
fn speech_surprise_with_terror(base_surprise: f32, fear_terror: f32) -> f32 {
    base_surprise.max(fear_terror * 0.85).clamp(0.0, 1.0)
}

/// (`--npc-voice`) Tracks submitted `DialogueEvent`s and reuses per-frame speaker pose scratch storage.
struct NpcVoiceFeed {
    last_utterance_id: u64,
    poses: Vec<eo_audio::npc_voice::SpeakerPose>,
    emotions: Vec<(u32, f32, f32, f32)>,
}

impl NpcVoiceFeed {
    fn new() -> Self {
        Self { last_utterance_id: 0, poses: Vec::new(), emotions: Vec::new() }
    }

    fn step(
        &mut self,
        fr: &eo_sim::world::Frame,
        elevation: &eo_data::ElevationGrid,
        listener: &Listener,
        street_density: f32,
        engine: &mut Engine,
        nv: &mut eo_audio::npc_voice::NpcVoiceRuntime,
    ) -> std::collections::HashMap<u32, eo_agents::morphs::SpeechVisemeInput> {
        use eo_audio::npc_voice::{SpeakerPose, VoiceRequest, VoiceSpec};
        use eo_sim::output::ID_NONE;
        nv.set_street_density(street_density);
        // Reset monotonic tracker if the simulation was rebuilt/restarted (utterance IDs restart at 1).
        let max_seen_in_frame = fr
            .regions
            .iter()
            .flat_map(|b| b.npc_dialogue.iter().map(|e| e.utterance_id))
            .max()
            .unwrap_or(0);
        if max_seen_in_frame > 0 && max_seen_in_frame < self.last_utterance_id {
            self.last_utterance_id = 0;
        }
        let mut max_submitted = self.last_utterance_id;
        for b in &fr.regions {
            for ev in &b.npc_dialogue {
                if ev.utterance_id <= self.last_utterance_id {
                    continue;
                }
                max_submitted = max_submitted.max(ev.utterance_id);
                let x = ev.world_pos[0];
                let z = ev.world_pos[2];
                let y = if ev.world_pos[1].is_finite() && ev.world_pos[1].abs() > 0.05 {
                    ev.world_pos[1]
                } else {
                    elevation.ground(x, z) + 1.58
                };
                let vp = &ev.voice_profile;
                let voice = VoiceSpec {
                    citizen_id: ev.speaker_id,
                    persona_desc: vp.timbre_descriptor.clone(),
                    gender: vp.gender.as_str().to_string(),
                    age_band: vp.age_band.as_str().to_string(),
                    pitch_scale: vp.base_pitch_scale,
                    speaking_rate: vp.speaking_rate,
                    expressiveness: vp.expressiveness,
                };
                let pri = ((ev.priority as u16 * 7 + 50) / 100).min(7) as u8;
                let req = VoiceRequest {
                    utterance_id: ev.utterance_id,
                    citizen_id: ev.speaker_id,
                    text: ev.text.clone(),
                    voice,
                    emotion_tag: ev.emotion_tag.to_string(),
                    arousal: ev.arousal,
                    anger: ev.anger,
                    valence: ev.valence,
                    exertion: ev.exertion,
                    world_pos: [x as f32, y as f32, z as f32],
                    world_vel: [0.0; 3],
                    speaker_yaw: ev.speaker_yaw,
                    priority: pri,
                    lookahead_prebuffer: ev.lookahead_prebuffer,
                    interrupt_speaker: ev.interrupt_speaker,
                    sim_time_s: ev.started_at_s,
                    slm_context_json: (!ev.pre_authored_by_llm && !ev.slm_context_json.is_empty())
                        .then(|| ev.slm_context_json.clone()),
                };
                let _ = nv.submit(req, listener.pos);
            }
        }
        self.last_utterance_id = max_submitted;

        self.poses.clear();
        self.emotions.clear();
        let eye = listener.pos;
        const POSE_RADIUS2: f32 = 40.0 * 40.0;
        for b in &fr.regions {
            for r in &b.npc_rich {
                if r.citizen_id == ID_NONE || r.walker_id == ID_NONE {
                    continue;
                }
                let Some(w) = b.walkers.iter().find(|w| w.id == r.walker_id) else {
                    continue;
                };
                let x = (b.origin[0] + w.pos[0] as f64) as f32;
                let z = (b.origin[1] + w.pos[2] as f64) as f32;
                let dx = x - eye[0];
                let dz = z - eye[2];
                if dx * dx + dz * dz > POSE_RADIUS2 {
                    continue;
                }
                let floor = if r.interior_y.is_finite() { r.interior_y } else { elevation.ground(x as f64, z as f64) as f32 };
                let (sn, cs) = w.heading.sin_cos();
                self.poses.push(SpeakerPose {
                    citizen_id: r.citizen_id,
                    pos: [x, floor + 1.58, z],
                    vel: [sn * w.speed, 0.0, cs * w.speed],
                    yaw: w.heading,
                });
                self.emotions.push((
                    r.citizen_id,
                    r.anger,
                    r.valence,
                    speech_surprise_with_terror(r.expression.surprise, r.behavior.fear_terror),
                ));
            }
        }
        nv.frame(engine, listener, &self.poses, fr.time);

        let mut visemes = std::collections::HashMap::new();
        if nv.active_speaker_count() > 0 {
            for &(cid, anger, valence, surprise) in &self.emotions {
                if let Some(vf) = nv.active_viseme_frame(cid, fr.time) {
                    visemes.insert(
                        cid,
                        eo_agents::morphs::SpeechVisemeInput {
                            visemes: vf.visemes,
                            jaw_open: vf.jaw_open,
                            lip_round: vf.lip_round,
                            vocal_energy: vf.vocal_energy,
                            stress_beat: vf.stress_beat,
                            is_speaking: vf.is_speaking,
                            emotion_anger: anger,
                            emotion_valence: valence,
                            emotion_surprise: surprise,
                        },
                    );
                }
            }
        }
        visemes
    }
}

/// (`--audio-cues`) The simulation's and the market's cues, to the director.
struct CueFeed {
    /// The simulation step last read: each step's flags go to the director once.
    last_step: u64,
    /// (`--supermarket`) the walkable market and its extent in its own metres (width, depth, storey).
    market: Option<(Arc<crate::supermarket::Supermarket>, [f64; 3])>,
    /// Walkers on the market's floor at the last step read.
    shoppers: u32,
}

impl CueFeed {
    fn new(market: Option<Arc<crate::supermarket::Supermarket>>) -> CueFeed {
        let market = market.map(|sm| {
            let l = &sm.layout;
            let (w, d) = l.footprint_xz.iter().fold((0.0f64, 0.0f64), |(w, d), p| {
                let q = l.world_to_local(glam::DVec3::new(p[0], l.floor_y, p[1]));
                (w.max(q.x), d.max(q.z))
            });
            let h = l.ceiling_y - l.floor_y;
            (sm, [w, d, h])
        });
        CueFeed { last_step: u64::MAX, market, shoppers: 0 }
    }

    /// A new simulation step's cues to `cues` (none for a step already read).
    fn step(&mut self, fr: &eo_sim::world::Frame, elevation: &eo_data::ElevationGrid, cues: &mut eo_audio::cues::WorldCues) {
        if fr.steps == self.last_step {
            return;
        }
        self.last_step = fr.steps;
        sim_cues(&fr.regions, elevation, |source, flags, pos, vel, intensity| cues.push_flags(source, flags, pos, vel, intensity));
        if let Some((sm, _)) = &self.market {
            let floor = sm.layout.floor_y + 0.2;
            self.shoppers = fr.regions.iter().map(|b| b.walkers.iter().filter(|w| sm.contains_feet(glam::DVec3::new(b.origin[0] + w.pos[0] as f64, floor, b.origin[1] + w.pos[2] as f64))).count() as u32).sum();
        }
    }

    /// The market's room tone for a listener at `eye`: full inside its walls, fading
    /// out over 1.5 m inside to 2 m outside them (2.5 m out of the doorway).
    fn market_at(&self, eye: [f32; 3]) -> Option<eo_audio::cues::Market> {
        let (sm, [w, d, h]) = self.market.as_ref()?;
        let p = sm.layout.world_to_local(glam::DVec3::new(eye[0] as f64, eye[1] as f64, eye[2] as f64));
        let s = |a: f32, b: f32, x: f64| smooth(a, b, x as f32);
        let inside = s(-2.0, 1.5, p.x) * s(-2.0, 1.5, w - p.x) * s(-2.5, 1.5, p.z) * s(-2.0, 1.5, d - p.z) * s(-1.0, 0.5, p.y) * s(-1.0, 0.5, h - p.y);
        Some(eo_audio::cues::Market { active: inside > 0.01, centre: sm.interior_camera_position().as_vec3().to_array(), inside, shoppers: self.shoppers })
    }
}

/// (`--audio-cues`) Each resident's and resident car's `AUDIO_EVENT_*` flags in one
/// step's records, with where they sound: a resident at its mouth (1.5 m over its
/// floor inside, else over the ground), one seated in its car at the car, a car
/// 0.9 m over the ground. A voice's intensity is its anger or arousal (0.45 at
/// least). The ambient crowd and traffic carry none: eo-sim's rich states are
/// empty without `--npc-life`.
pub fn sim_cues(regions: &[eo_sim::output::AgentBuffer], elevation: &eo_data::ElevationGrid, mut push: impl FnMut(u32, u32, [f32; 3], [f32; 3], f32)) {
    use eo_sim::output::ID_NONE;
    for b in regions {
        for r in b.npc_rich.iter().filter(|r| r.audio_events != 0) {
            let walker = (r.walker_id != ID_NONE).then(|| b.walkers.iter().find(|w| w.id == r.walker_id)).flatten();
            let Some(a) = walker.or_else(|| (r.vehicle_id != ID_NONE).then(|| b.vehicles.iter().find(|v| v.id == r.vehicle_id)).flatten()) else {
                continue;
            };
            let (x, z) = (b.origin[0] + a.pos[0] as f64, b.origin[1] + a.pos[2] as f64);
            let floor = if r.interior_y.is_finite() { r.interior_y as f64 } else { elevation.ground(x, z) };
            let source = if r.citizen_id != ID_NONE { r.citizen_id } else { r.walker_id };
            push(source, r.audio_events, [x as f32, (floor + 1.5) as f32, z as f32], [0.0; 3], r.anger.max(r.arousal).clamp(0.45, 1.0));
        }
        for vr in b.vehicle_rich.iter().filter(|v| v.audio_events != 0) {
            let Some(v) = b.vehicles.iter().find(|v| v.id == vr.vehicle_id) else { continue };
            let (x, z) = (b.origin[0] + v.pos[0] as f64, b.origin[1] + v.pos[2] as f64);
            let (sn, cs) = v.heading.sin_cos();
            push(vr.vehicle_id | 0x8000_0000, vr.audio_events, [x as f32, (elevation.ground(x, z) + 0.9) as f32, z as f32], [sn * v.speed, 0.0, cs * v.speed], 0.8);
        }
    }
}

impl AudioRuntime {
    /// `default`: `Output::Device` for the windowed game, `Output::Null` for benches
    /// (`--no-audio` and `--audio-null` on the command line override it; a bench is
    /// never given the device). `audio_cues`: `--audio-cues`.
    pub fn start(world: &World, default: Output, args: &crate::Args) -> AudioRuntime {
        Self::start_inner(world, default, args, false, None)
    }

    /// A clip's sound (bench/clip.rs, `"sound": true`): play's director and mixer, driven by
    /// the clip's ticks. Left out of a film: the owner's generated dog sounds (ElevenLabs:
    /// dog_step, dog_land, dog_slide, dog_scrape), the radio and the synthetic NPC voices.
    pub fn for_clip(world: &World, args: &crate::Args) -> Result<(AudioRuntime, eo_audio::track::Track)> {
        let mut offline = None;
        let runtime = Self::start_inner(world, Output::Null, args, false, Some(&mut offline));
        let offline = offline.ok_or_else(|| anyhow::anyhow!("clip sound: no world sound bank (no copy at {})", eo_data::external::AUDIO.looked_in()))?;
        Ok((runtime, eo_audio::track::Track::new(offline)))
    }

    /// Every bank file played so far, with its source and licence.
    pub fn heard(&self) -> Vec<serde_json::Value> {
        let (Some(bank), Some(heard)) = (self.engine.bank(), self.engine.heard()) else { return vec![] };
        heard.iter().filter_map(|&id| bank.clip(id)).map(|c| {
            let (source, licence) = self.licences.get(&c.id).cloned().unwrap_or_else(|| ("synthesised".into(), "own".into()));
            serde_json::json!({ "id": c.id, "role": c.role, "file": c.path, "source": source, "licence": licence })
        }).collect()
    }

    pub fn start_car_audio(world: &World, args: &crate::Args) -> AudioRuntime {
        Self::start_inner(world, Output::Device, args, true, None)
    }

    fn start_inner(world: &World, default: Output, args: &crate::Args, car_radio: bool, clip: Option<&mut Option<eo_audio::Offline>>) -> AudioRuntime {
        let audio_cues = args.audio_cues;
        let offline = clip.is_some();
        let output = if offline { Output::Null } else { Output::from_args(default) };
        // The audio's worker threads lower themselves as the streaming workers do (the device callback is left alone).
        let _ = eo_audio::WORKER_STARTED.set(eo_render::hitch::worker_started);
        let root = eo_audio::bank::Bank::root_from_env();
        if output != Output::Off && root.is_none() {
            eprintln!("audio: no world sound bank (no copy at {})", eo_data::external::AUDIO.looked_in());
        }
        if let (true, Some(r)) = (output != Output::Off, &root) {
            eprintln!("audio: sound bank from {}", r.display());
        }
        // (`--npc-life` dogs, `--pigeons`, `--crows`) their sounds, while they are drawn: the shipped clips join the bank.
        let animals_on = output != Output::Off && args.animal_sounds && (args.npc.dogs() || args.pigeons || args.crows);
        let mut extra = if animals_on { animal_manifests(&world.paths.repo_root) } else { vec![] };
        if output != Output::Off {
            extra.extend(crate::house_sound::sound_sets(&world.paths.repo_root));
        }
        let mut licences = std::collections::HashMap::new();
        let engine = match clip {
            Some(slot) => {
                // the owner's generated sounds stay out of a film
                extra.retain(|(m, _)| m.clips.iter().all(|c| !c.licence.contains("ElevenLabs")));
                let world_manifest = eo_audio::bank::Manifest::embedded().ok();
                for c in world_manifest.iter().chain(extra.iter().map(|(m, _)| m)).flat_map(|m| &m.clips) {
                    licences.insert(c.id.clone(), (c.source.clone(), c.licence.clone()));
                }
                match root {
                    Some(root) => {
                        let bank = eo_audio::bank::Bank::assemble(Some(root), audio_cues, &extra);
                        let (mut engine, render) = Engine::offline(Arc::new(bank), eo_audio::NULL_RATE);
                        engine.keep_heard();
                        *slot = Some(render);
                        engine
                    }
                    None => Engine::start(Output::Off, None),
                }
            }
            None => Engine::start_with_packs(output, root, audio_cues, extra, car_radio), // (`--audio-cues`) the procedural cues' clips
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let mut place = None;
        if offline {
            let land = eo_data::LandCover::load(&world.paths).ok();
            place = Some(PlaceGrid::build(&world.city, land.as_ref()));
        } else if output != Output::Off {
            let (city, paths) = (world.city.clone(), world.paths.clone());
            std::thread::Builder::new()
                .name("eo-audio-place".into())
                .spawn(move || {
                    eo_render::hitch::worker_started();
                    let land = eo_data::LandCover::load(&paths).ok();
                    let _ = tx.send(PlaceGrid::build(&city, land.as_ref()));
                })
                .expect("spawn audio place grid");
        }
        let street = world.street.as_ref().map(|s| s.world.clone());
        let probe = if offline {
            let (tx, rx) = (std::sync::mpsc::channel().0, std::sync::mpsc::channel().1);
            Some(SurfaceProbe { tx, rx, last: Surface::Concrete, asked: -1.0, inline: Some((street, eo_data::LandCover::load(&world.paths).ok())) })
        } else {
            (output != Output::Off).then(|| spawn_probe(street, world.paths.clone()))
        };
        // a clip is heard at the game's own levels, not this machine's saved ones
        let settings = if offline { eo_ui::settings::Settings::default() } else { saved_settings() };
        eprintln!("audio: output {}", output.name());
        let mut director = Director::new(0x5eed_a0d1);
        if animals_on && args.pigeons {
            director.pigeon_calls = 0.25; // (`--pigeons`) the flocks coo where they are; fewer unseen pigeons
        }
        if animals_on {
            eprintln!("audio: animal sounds on (dogs {}, pigeons {}, crows {}; --no-animal-sounds: off)", args.npc.dogs(), args.pigeons, args.crows);
        }
        director.set_sfx_gain(settings.audio_mix.sfx as f32);
        // (`--audio-cues`) the world's cues; none without the switch (or with no output).
        let cues = (audio_cues && output != Output::Off).then(|| {
            director.enable_cues();
            eprintln!("audio: procedural cues on (--audio-cues)");
            CueFeed::new(world.supermarket.clone())
        });
        // (`--npc-voice`) real-time spatialized neural NPC voice engine & 60 Hz viseme feedback.
        // On offscreen `--bench` (`Output::Null`), default to Tier C pure-Rust synthesis unless
        // `EO_NPC_TTS_BACKEND` explicitly requests another tier so neural MLX never contends with GPU bench timestamps.
        let npc_voice_feed = (args.npc.voice && output != Output::Off && !offline).then(|| {
            let mut cfg = eo_audio::npc_voice::NpcVoiceConfig {
                enabled: true,
                worker_script: {
                    let p = world.paths.repo_root.join("native/tools/npc_voice_worker.py");
                    p.is_file().then_some(p)
                },
                ..Default::default()
            };
            if default == Output::Null && eo_audio::npc_voice::VoiceBackendKind::from_env().is_none() {
                cfg.backend = eo_audio::npc_voice::VoiceBackendKind::PureRustFallback;
            }
            let backend_name = cfg.effective_backend().name();
            director.enable_npc_voice(cfg);
            eprintln!("audio: spatial NPC voice engine on (--npc-voice, backend={backend_name})");
            NpcVoiceFeed::new()
        });
        AudioRuntime {
            engine,
            director,
            house: Default::default(),
            place_rx: (!offline).then_some(rx),
            place,
            probe,
            cars: vec![],
            volume: settings.audio_volume as f32,
            music_volume: settings.audio_mix.music as f32,
            radio: (car_radio && output != Output::Off).then(eo_audio::radio::Radio::default),
            time: 0.0,
            cost_ms: vec![],
            cpu_ms: vec![],
            commands: vec![],
            cues,
            npc_voice_feed,
            animals: animals_on.then(|| AnimalSounds::new(0xa71_5ead)),
            animal_list: vec![],
            licences,
            crashes: (eo_player::impacts::crash_sound() && output != Output::Off).then(|| {
                let mut c = CrashSounds::default();
                tune_crash(&mut c);
                c
            }),
            car: car::car_sound().then(CarAudio::default), // (kept with the sound off: it drives the rumble)
            player_car: None,
            drove: false,
        }
    }

    /// (`--breakaway-props` with `--crash-sound`) Each prop a car broke loose: the blow the ground
    /// took while it broke. The blow between the car and the loose prop is a contact, and
    /// `note_impacts` has it.
    pub fn note_breaks(&mut self, breaks: &[eo_player::breakaway::BreakEvent]) {
        if let Some(c) = &mut self.crashes {
            breaks.iter().for_each(|b| c.hit(break_of(b)));
        }
    }

    /// (`--crash-sound`) What the frame's physics struck and scraped, once after each
    /// `Impacts::advance`; nothing without the switch.
    pub fn note_impacts(&mut self, impacts: &eo_player::impacts::Impacts) {
        if let Some(c) = &mut self.crashes {
            // (`--car-sound`) a blow under the player's sills on the fixed world is a kerb
            let under = self.car.as_ref().map(|car| glam::Vec3::from(car.at()));
            impacts.hits().iter().for_each(|i| {
                let mut hit = hit_of(i);
                if under.is_some_and(|at| hit.struck == crash::Struck::Hard && i.pos.as_vec3().distance(at) < 4.0 && i.pos.y as f32 <= at.y - 0.45) {
                    hit.struck = crash::Struck::Kerb;
                }
                c.hit(hit);
            });
            impacts.scrapes().iter().for_each(|s| c.rub(rub_of(s)));
        }
        // (`--car-sound`) a blow within a car's length of the player's shakes the controller
        if let Some(car) = &mut self.car {
            let at = glam::Vec3::from(car.at());
            for i in impacts.hits().iter().filter(|i| i.pos.as_vec3().distance(at) < 4.0) {
                car.impact(i.impulse_ns as f32, i.closing_mps as f32);
            }
        }
    }

    /// (`--car-sound`) The body the player's car is drawn with: its profile names the sound.
    pub fn note_player_car(&mut self, body: &str) {
        if self.car.is_some() && self.player_car.as_deref() != Some(body) {
            self.player_car = Some(body.to_owned());
        }
    }

    /// (`--car-sound`) The horn held or let go.
    pub fn note_horn(&mut self, on: bool) {
        if let Some(c) = &mut self.car {
            c.horn(on);
        }
    }

    /// (`--car-sound`) The controller's two motors now; still without the switch.
    pub fn rumble(&self) -> car::Rumble {
        self.car.as_ref().map(CarAudio::rumble).unwrap_or_default()
    }

    /// (`--audio-cues`) The market's sliding doors began to move (play.rs); nothing without the cues.
    pub fn market_doors(&mut self, at: glam::DVec3) {
        if let Some(c) = self.director.cues.as_deref_mut() {
            c.push(eo_audio::cues::Cue { source: MARKET_DOORS, kind: eo_audio::cues::CueKind::SlidingDoor, pos: at.as_vec3().to_array(), vel: [0.0; 3], intensity: 0.75 });
        }
    }

    /// Apply the master, sound effects and radio levels.
    pub fn set_volume(&mut self, s: &eo_ui::settings::Settings) {
        self.volume = s.audio_volume as f32;
        self.music_volume = s.audio_mix.music as f32;
        self.director.set_sfx_gain(s.audio_mix.sfx as f32);
    }

    pub fn cycle_radio(&mut self) {
        if let Some(radio) = &mut self.radio {
            radio.cycle(&self.engine);
        }
    }

    #[cfg(unix)]
    pub(crate) fn live_mix(&mut self, levels: Option<[f32; 2]>) -> [f32; 2] {
        if let Some([master, music]) = levels {
            self.volume = master;
            self.music_volume = music;
        }
        [self.volume, self.music_volume]
    }

    pub fn radio_label(&self) -> Option<&str> {
        self.radio.as_ref().map(|radio| radio.label(&self.engine))
    }

    /// (`--car-sound`) The doors, trunk and bonnet of the player's cars, and the indicator
    /// relay, taken from their owners once a frame.
    fn car_events(&mut self, p: &eo_player::Player, cw: &eo_player::world::CollisionWorld) {
        let Some(car) = &mut self.car else { return };
        let driven = match p.mode {
            eo_player::Mode::Driving(i) => Some(i),
            _ => None,
        };
        let (events, open) = {
            let mut store = openings::live();
            let open = driven.and_then(|i| store.cars.get(&i)).map_or(0.0, |c| c.parts.iter().fold(0.0, |m: f32, (_, s)| m.max(s.t)));
            (store.take_events(), open)
        };
        car.set_open(open);
        for (index, slot, event) in events {
            let Some(v) = p.vehicles.get(index) else { continue };
            let event = match event {
                openings::Event::Unlatched => car::DoorEvent::Unlatched,
                openings::Event::Stopped(speed) => car::DoorEvent::Stopped(speed),
                openings::Event::Latched(speed) => car::DoorEvent::Latched(speed),
            };
            let leaf = match openings::NODES.get(slot) {
                Some(&"Door_Slide") => car::Leaf::Slide,
                Some(&"Trunk") => car::Leaf::Trunk,
                Some(&"Hood") => car::Leaf::Bonnet,
                _ => car::Leaf::Door,
            };
            car.door(&mut self.engine, leaf, event, v.pose(cw).0.as_vec3().to_array());
        }
        for tick in eo_player::car_lights::take_ticks() {
            if driven == Some(tick.car) {
                car.indicator(&mut self.engine, tick.lamp_on);
            }
        }
    }

    /// Once a frame on the render thread.
    pub fn frame(&mut self, f: FrameIn) {
        // the switch is live (`car/drive.car_sound`)
        match (car::car_sound(), &mut self.car) {
            (true, None) => self.car = Some(CarAudio::default()),
            (false, Some(c)) => {
                c.stop(&mut self.engine);
                self.car = None;
                self.director.cabin = Default::default();
            }
            _ => {}
        }
        if !self.engine.on() && self.car.is_none() {
            return;
        }
        let t0 = Instant::now();
        let c0 = eo_render::hitch::thread_cycles();
        self.time += f.dt;
        if let Some(rx) = &self.place_rx {
            if let Ok(g) = rx.try_recv() {
                self.place = Some(g);
                self.place_rx = None;
            }
        }
        let want_animals = self.animals.is_some();
        self.animal_list.clear();
        let listener = Listener { pos: f.eye, forward: f.forward, up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        let place = self.place.as_ref().map(|g| g.at(f.eye[0], f.eye[2])).unwrap_or(Place { density: 0.6, water: 0.0, green: 0.0 });
        let mut car_commands = 0;
        let walkers = match f.agents {
            Some(a) => {
                if want_animals {
                    dog_animals(&a.dog_sounds, &mut self.animal_list); // (`--npc-life` dogs)
                }
                let mut voice_visemes = None;
                let w = match a.sim.as_mut() {
                    Some(sim) => {
                        let fr = sim.latest();
                        if want_animals {
                            bird_animals(&fr.fauna, &mut self.animal_list); // (`--pigeons`)
                        }
                        if let (Some(feed), Some(c)) = (&mut self.cues, self.director.cues.as_deref_mut()) {
                            feed.step(fr, f.elevation, c); // (`--audio-cues`)
                        }
                        if let (Some(vfeed), Some(nv)) = (&mut self.npc_voice_feed, self.director.npc_voice.as_deref_mut()) {
                            voice_visemes = Some(vfeed.step(fr, f.elevation, &listener, place.density, &mut self.engine, nv));
                        }
                        cars_near(fr.regions.iter(), f.eye, f.elevation, Some(&a.physical_traffic), &mut self.cars)
                    }
                    None => {
                        self.cars.clear();
                        0.0
                    }
                };
                if let Some(visemes) = voice_visemes {
                    a.set_audio_visemes(visemes);
                }
                w
            }
            None => {
                self.cars.clear();
                0.0
            }
        };
        if let (Some(feed), Some(c)) = (&self.cues, self.director.cues.as_deref_mut()) {
            if let Some(m) = feed.market_at(f.eye) {
                c.set_market(m); // (`--audio-cues`, `--supermarket`) the market's room tone
            }
        }
        let surface = match (&mut self.probe, f.player) {
            (Some(p), Some((pl, _))) => {
                while let Ok(s) = p.rx.try_recv() {
                    p.last = s;
                }
                if self.time - p.asked > 0.2 {
                    p.asked = self.time;
                    // (`--car-sound`) under the car while driving it
                    let ft = match (&self.car, pl.mode, f.player) {
                        (Some(_), eo_player::Mode::Driving(i), Some((_, cw))) => pl.vehicles[i].datum(cw),
                        _ => pl.character.feet(),
                    };
                    match &p.inline {
                        Some((street, land)) => p.last = surface_of(street.as_deref(), land.as_ref(), ft.x, ft.z),
                        None => {
                            let _ = p.tx.send([ft.x, ft.z]);
                        }
                    }
                }
                p.last
            }
            _ => Surface::Concrete,
        };
        let surface = match f.player {
            Some((p, _)) => crate::house_sound::surface(p.character.feet(), surface),
            None => surface,
        };
        let (weather, hour) = match f.renderer {
            Some(r) => (weather_of(&r.look.sky.weather()), r.look.time_of_day() as f32),
            None => (Weather::default(), 12.0),
        };
        let mut player = f.player.map(|(p, cw)| player_audio(p, cw, surface)).unwrap_or_default();
        if let PlayerAudio::OnFoot(foot) = &mut player {
            foot.contacts = f.contacts;

        }
        // (`--car-sound`) the car's own synth instead of the bank's loops, and its cabin
        if let Some(car) = &mut self.car {
            let driven = f.player.and_then(|(p, cw)| car_state(p, cw, self.player_car.as_deref(), f.eye, surface, &weather));
            let dt = f.dt as f32;
            let drives = driven.is_some();
            if drives != self.drove {
                self.drove = drives;
                let at = match (&driven, &player) {
                    (Some((c, _)), _) => c.pos,
                    (None, city::PlayerAudio::OnFoot(foot)) => foot.feet,
                    _ => f.eye,
                };
                car.door_unreported(&mut self.engine, at);
            }
            let before = self.engine.pending();
            if let Some((p, cw)) = f.player {
                self.car_events(p, cw);
            }
            let Some(car) = &mut self.car else { unreachable!() };
            match &driven {
                Some((input, set)) => {
                    let input = CarInput { sound_set: set.as_deref(), ..*input };
                    car.frame(&mut self.engine, Some(&input), dt);
                    self.director.cabin = car::cabin(input.state.inside, car.open_fraction());
                    player = city::PlayerAudio::None;
                }
                None => {
                    if let city::PlayerAudio::OnFoot(foot) = &player {
                        car.set_near([foot.feet[0], foot.feet[1] + 1.0, foot.feet[2]]);
                    }
                    car.frame(&mut self.engine, None, dt);
                    self.director.cabin = Default::default();
                }
            }
            if f.menu == Menu::Title {
                car.stop(&mut self.engine);
            }
            car_commands = self.engine.pending().saturating_sub(before);
        }
        let input = CityInput {
            dt: f.dt as f32,
            listener,
            player,
            cars: &self.cars,
            walkers_near: walkers,
            weather,
            hour,
            place,
            ui: f.ui,
            menu: f.menu,
            volume: self.volume,
        };
        self.house.frame(&mut self.engine, &mut self.director, f.eye, f.dt as f32);
        let mut n = self.director.frame(&mut self.engine, &input) + car_commands;
        if let (Some(an), Some(bank)) = (&mut self.animals, self.engine.bank().cloned()) {
            let before = self.engine.pending();
            an.frame(&mut self.engine, &bank, f.eye, f.dt as f32, &self.animal_list);
            n += self.engine.pending().saturating_sub(before);
        }
        if let Some(c) = &mut self.crashes {
            tune_crash(c);
            let before = self.engine.pending();
            c.frame(&mut self.engine, &input.listener, f.dt as f32);
            n += self.engine.pending().saturating_sub(before);
        }
        if let Some(radio) = &mut self.radio {
            radio.frame(&mut self.engine, f.dt as f32, f.radio_audible, self.music_volume);
        }
        self.cost_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        self.cpu_ms.push(eo_render::hitch::on_cpu_ms(c0, eo_render::hitch::thread_cycles()));
        self.commands.push(n as f64);
    }

    /// One bench path's numbers (frames after `warmup`), then start the next path's.
    pub fn segment_report(&mut self, name: &str, warmup: usize) {
        if !self.engine.on() {
            self.cost_ms.clear();
            return;
        }
        let v: Vec<f64> = self.cost_ms.iter().skip(warmup).copied().collect();
        let cpu = on_cpu_summary(self.cpu_ms.iter().skip(warmup).copied());
        let c: Vec<f64> = self.commands.iter().skip(warmup).copied().collect();
        let st = &self.engine.stats;
        println!(
            "    audio ({}): render-thread cost per frame median {:.4} / p95 {:.4} / max {:.4} ms wall, on-CPU {} (budget 0.1 ms); commands/frame median {:.0}; car voices {}, voices mixed now {} (max {}), sources {} (max {}), mixer load {:.2} % of a core, underruns {}, refused {}",
            self.engine.output.name(),
            pct(&v, 50.0),
            pct(&v, 95.0),
            pct(&v, 100.0),
            cpu,
            pct(&c, 50.0),
            self.director.stats.car_voices,
            st.mixed.load(Ordering::Relaxed),
            st.max_mixed.load(Ordering::Relaxed),
            st.active.load(Ordering::Relaxed),
            st.max_active.load(Ordering::Relaxed),
            st.load() * 100.0,
            st.underruns.load(Ordering::Relaxed),
            st.refused_plays.load(Ordering::Relaxed),
        );
        if let Some(a) = &self.animals {
            let s = a.stats;
            println!(
                "    audio animals: one-shots {} (steps {}, barks {}, flock takeoffs {}, landings {}, coos {}); dogs breathing {}, flocks flying {}",
                s.one_shots, s.steps, s.barks, s.takeoffs, s.landings, s.coos, s.breathing, s.flying
            );
        }
        let _ = name;
        self.cost_ms.clear();
        self.cpu_ms.clear();
        self.commands.clear();
    }

    pub fn final_report(&self) {
        if !self.engine.on() {
            println!("audio: off");
            return;
        }
        let (bank, fixed) = self.engine.memory_bytes();
        let b = self.engine.bank();
        eo_render::devlog_msg!(
            eo_render::devlog::Channel::Audio,
            eo_render::devlog::Level::Info,
            "audio output={} rate={}Hz clips={} streamed={} bank={:.1}MB load={:.0}ms refused={}",
            self.engine.output.name(),
            self.engine.rate.load(Ordering::Relaxed),
            b.map(|b| b.clips.len()).unwrap_or(0),
            b.map(|b| b.streamed).unwrap_or(0),
            bank as f64 / 1e6,
            b.map(|b| b.load_ms).unwrap_or(0.0),
            b.map(|b| b.errors.len()).unwrap_or(0),
        );
        println!(
            "audio: {} output at {} Hz; bank {} clips ({} streamed), decoded {:.1} MB + mixer/streams {:.1} MB; bank load {:.0} ms, {} refused clips",
            self.engine.output.name(),
            self.engine.rate.load(Ordering::Relaxed),
            b.map(|b| b.clips.len()).unwrap_or(0),
            b.map(|b| b.streamed).unwrap_or(0),
            bank as f64 / 1e6,
            fixed as f64 / 1e6,
            b.map(|b| b.load_ms).unwrap_or(0.0),
            b.map(|b| b.errors.len()).unwrap_or(0),
        );
        if let Some(c) = self.director.cues.as_deref() {
            let s = c.stats;
            println!("audio cues (--audio-cues): {} voices, {} car fobs and doors, {} market cues played; {} out of reach, {} waiting out a cooldown", s.voices, s.cars, s.market, s.out_of_reach, s.cooled);
        }
    }
}

// The per-thread clock is optional. Keep all wall times and the warmup
// boundary even if this platform cannot supply an on-CPU sample.
fn on_cpu_summary(samples: impl Iterator<Item = f64>) -> String {
    let values: Vec<_> = samples.filter(|v| v.is_finite()).collect();
    if values.is_empty() {
        return "unavailable".to_owned();
    }
    format!("{:.4} / {:.4} / {:.4} ms", pct(&values, 50.0), pct(&values, 95.0), pct(&values, 100.0))
}

#[cfg(test)]
mod animal_tests {
    use super::*;

    /// The feed, the sim and the audio number the animals' clips alike.
    #[test]
    fn the_animals_clips_are_numbered_alike() {
        assert_eq!(eo_agents::feed::DOG_SOUND_CLIPS, eo_audio::animals::DOG_CLIPS);
        for (i, name) in eo_audio::animals::BIRD_CLIPS.iter().enumerate() {
            assert_eq!(format!("{:?}", eo_sim::fauna::BirdClip::from_u8(i as u8).unwrap()), *name);
        }
        assert!(eo_sim::fauna::BirdClip::from_u8(eo_audio::animals::BIRD_CLIPS.len() as u8).is_none());
    }

    /// The shipped dog sounds and the owner's hold every clip the dogs' cue
    /// sheets name between them, each once; only CC0 clips are shipped, and
    /// the owner's are the paw steps, landings, slide and scrapes (the ones
    /// a clone without them can do without: steps fall back to the shipped paws).
    #[test]
    fn the_dog_sounds_are_split_shipped_and_owner_held() {
        let shipped: eo_audio::bank::Manifest = serde_json::from_str(ANIMAL_SOUNDS_JSON).unwrap();
        let owner: eo_audio::bank::Manifest = serde_json::from_str(ANIMAL_SOUNDS_OWNER_JSON).unwrap();
        for id in eo_audio::animals::dog_clip_ids() {
            let n = shipped.clips.iter().chain(&owner.clips).filter(|c| c.id == id).count();
            assert_eq!(n, 1, "{id}: in {n} of the two manifests");
        }
        for c in &shipped.clips {
            assert_eq!(c.licence, "CC0-1.0", "{} is shipped in the public repository", c.id);
        }
        for c in &owner.clips {
            assert!(["dog-step", "dog-land", "dog-slide", "dog-scrape"].iter().any(|p| c.id.starts_with(p)), "{} is owner-held", c.id);
            assert_ne!(c.licence, "CC0-1.0", "{}: a CC0 clip belongs in the shipped set", c.id);
        }
        // nothing of the owner's under the public folder.
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        for c in &owner.clips {
            assert!(!animal_sounds_dir(&repo).join(&c.path).exists(), "{} is under public/", c.path);
        }
    }

    /// The shipped dog sounds load (each file matches its size and digest);
    /// the owner's too, when their folder is here.
    #[test]
    fn the_dog_sounds_load() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let shipped: eo_audio::bank::Manifest = serde_json::from_str(ANIMAL_SOUNDS_JSON).unwrap();
        let mut b = eo_audio::Bank::empty();
        b.attach(&shipped, &animal_sounds_dir(&repo));
        assert!(b.errors.is_empty(), "{:?}", b.errors);
        assert_eq!(b.clips.len(), shipped.clips.len());
        assert!(b.clips.iter().all(|c| c.data.is_some()), "every dog sound is decoded to memory");
        match eo_data::external::ANIMAL_SFX.root().filter(|d| d.is_dir()) {
            Some(dir) => {
                let owner: eo_audio::bank::Manifest = serde_json::from_str(ANIMAL_SOUNDS_OWNER_JSON).unwrap();
                b.attach(&owner, &dir);
                assert!(b.errors.is_empty(), "{:?}", b.errors);
                assert_eq!(b.clips.len(), shipped.clips.len() + owner.clips.len());
            }
            None => eprintln!("(the owner's dog sounds are not here: only the shipped set checked)"),
        }
    }
}

#[cfg(test)]
mod crash_tests {
    use super::*;
    use eo_player::impacts::{Impacts, set_crash_sound};
    use eo_player::solids::{SolidBox, SolidSource, TileSolids};
    use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput, TileKey};

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    /// A wall across the way, its face 11.5 m on.
    struct Wall;
    impl SolidSource for Wall {
        fn tile(&self, key: TileKey, _: &[u32]) -> TileSolids {
            let wall = SolidBox { center: [0.0, 3.0, 12.0], half: [10.0, 3.0, 0.5], yaw: 0.0, support: false };
            TileSolids { boxes: if key == TileKey::of(0.0, 12.0) { vec![wall] } else { vec![] }, ..Default::default() }
        }
    }

    /// Two seconds of a car sent at the wall, from the physics to the samples: the
    /// loudest sample, and the blows sounded.
    fn drive(speed: f32, sound: crash::Settings) -> (f32, u64) {
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty().with_solids(vec![Arc::new(Wall)])), 1);
        world.load_blocking(glam::DVec3::ZERO, 100.0);
        let mut player = Player::new(glam::DVec3::ZERO, 0.0);
        let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
        player.enter_vehicle(car);
        for _ in 0..60 {
            player.fixed_step(&mut world, &StepInput::default());
        }
        world.physics.bodies[player.vehicles[car].body].set_linvel([0.0, 0.0, speed].into(), true);
        let (mut engine, mut off) = Engine::offline(Arc::new(eo_audio::bank::Bank::empty()), 48_000);
        let (mut impacts, mut sounds, mut out) = (Impacts::default(), CrashSounds::default(), vec![]);
        sounds.tune(1, || Ok(sound));
        for _ in 0..120 {
            impacts.advance(&mut player, &mut world, StepInput::default(), 1.0 / 60.0, |p, w, i, dt| {
                p.advance(w, &i, dt);
            });
            impacts.hits().iter().for_each(|i| sounds.hit(hit_of(i)));
            impacts.scrapes().iter().for_each(|s| sounds.rub(rub_of(s)));
            sounds.frame(&mut engine, &Listener { pos: [0.0, 1.6, 0.0], ..Default::default() }, 1.0 / 60.0);
            off.render(&mut out, 800);
        }
        (out.iter().fold(0.0, |a: f32, x| a.max(x.abs())), sounds.blows)
    }

    /// (`--car-sound`) The game's own cars driven by the physics, their state taken as the
    /// running game takes it and rendered offline: full throttle, off it, then the brake.
    /// `EO_SOUND_OUT=<folder>` keeps the WAVs.
    #[test]
    fn a_driven_car_is_heard_shifting_up() {
        use eo_player::vehicle::{VehicleConfig, VehicleModel};
        for (name, model) in [("sedan", VehicleModel::Sedan), ("van", VehicleModel::DeliveryVan)] {
            let want_set = eo_data::vehicle_profile::get(model.body()).and_then(|p| p.driving.sound_set.clone()).expect("a sound set");
            let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
            world.load_blocking(glam::DVec3::ZERO, 100.0);
            let mut player = Player::new(glam::DVec3::ZERO, 0.0);
            let car = player.spawn_vehicle_with_config(&mut world, VehicleConfig { model, ..Default::default() }, glam::DVec3::ZERO, 0.0);
            player.enter_vehicle(car);
            let (mut engine, mut off) = Engine::offline(Arc::new(eo_audio::bank::Bank::from_clips(vec![])), 48_000);
            let (mut sound, mut out) = (CarAudio::default(), Vec::<f32>::new());
            let (mut shifts, mut last_gear, mut top_rpm, mut first_rpm) = (0, 0, 0.0f32, 0.0f32);
            for frame in 0..21 * 60 {
                let t = frame as f32 / 60.0;
                let input = StepInput { throttle: if (2.0..15.0).contains(&t) { 1.0 } else { 0.0 }, brake: if t >= 17.0 { 0.6 } else { 0.0 }, ..Default::default() };
                player.advance(&mut world, &input, 1.0 / 60.0);
                let at = player.vehicles[car].pose(&world).0.as_vec3().to_array();
                let (mut heard, set) = car_state(&player, &world, None, at, Surface::Asphalt, &Weather::default()).expect("driving");
                assert_eq!(set.as_deref(), Some(want_set.as_str()), "{name}");
                heard.sound_set = set.as_deref();
                assert_eq!(heard.state.inside, 1.0, "{name}: an eye at the middle of the car is inside it");
                if frame == 0 {
                    first_rpm = heard.state.rpm;
                }
                if heard.state.gear > last_gear {
                    shifts += 1;
                    println!("{name}: {t:5.2} s gear {} at {:.0} km/h, {:.0} rpm", heard.state.gear + 1, heard.state.speed_mps * 3.6, heard.state.rpm);
                }
                last_gear = heard.state.gear;
                top_rpm = top_rpm.max(heard.state.rpm);
                engine.send(eo_audio::Cmd::Listener(Listener { pos: at, ..Default::default() }));
                sound.frame(&mut engine, Some(&heard), 1.0 / 60.0);
                off.render(&mut out, 800);
            }
            let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            println!("{name}: {want_set}, {shifts} upshifts, idle {first_rpm:.0} rpm, top {top_rpm:.0} rpm, peak {peak:.3}, {} shots", sound.shots);
            assert!(shifts >= 2, "{name}: {shifts} shifts");
            assert!(peak > 0.03 && peak < 0.89, "{name}: peak {peak}");
            if let Some(dir) = std::env::var_os("EO_SOUND_OUT") {
                let spec = hound::WavSpec { channels: 2, sample_rate: 48_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
                let mut w = hound::WavWriter::create(std::path::Path::new(&dir).join(format!("game-physics-{name}.wav")), spec).unwrap();
                out.iter().for_each(|x| w.write_sample((x.clamp(-1.0, 1.0) * 32767.0) as i16).unwrap());
                w.finalize().unwrap();
            }
        }
    }

    #[test]
    fn a_crash_is_heard_and_a_parked_car_is_not() {
        set_crash_sound(true);
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let mut at = |world: &str| {
            s.set_layer(eo_data::scoped::Layer { at: serde_json::from_str(world).unwrap(), ..Default::default() }).unwrap();
            let read = crash_settings(&mut s).unwrap();
            assert!(s.is_drawn("crash/sound") && s.is_drawn("crash/contacts"));
            read
        };
        let (own, contacts) = at("{}");
        assert_eq!((own, contacts), Default::default());
        let (parked, slow, fast) = (drive(0.0, own), drive(6.0, own), drive(14.0, own));
        // the live settings reach the sound and the contacts, and give the table's back
        let edited = at(r#"{"world": {"crash/sound.level": 0.5, "crash/contacts.hit_mps": 20}}"#);
        assert_eq!(edited.1, Contacts { hit_mps: 20.0, ..contacts });
        let half = drive(6.0, edited.0);
        assert_eq!((half.1, at("{}")), (1, (own, contacts)));
        assert!((half.0 / slow.0 - 0.5).abs() < 0.01, "{half:?} {slow:?}");
        set_crash_sound(false);
        println!("peak and blows: parked {parked:?}, 6 m/s {slow:?}, 14 m/s {fast:?}");
        assert_eq!(parked, (0.0, 0));
        assert_eq!((slow.1, fast.1), (1, 1));
        assert!(slow.0 > 0.02 && fast.0 > 2.0 * slow.0);
    }

    #[test]
    fn only_slipping_tyres_answer_for_the_squeal() {
        let mut wheels = [eo_player::vehicle::WheelTelemetry { on_ground: true, slip_angle_rad: 0.4, ..Default::default() }; 4];
        assert_eq!(tyre_squeal(&wheels, 14.0), None, "no slip model: the body's own slide decides");
        wheels[2].slip_mps = -14.0;
        assert!(tyre_squeal(&wheels, 14.0).is_some_and(|s| s > 0.9));
        wheels = [eo_player::vehicle::WheelTelemetry { slip_mps: -14.0, ..Default::default() }; 4];
        assert_eq!(tyre_squeal(&wheels, 14.0), Some(0.0), "in the air");
    }
}

#[cfg(test)]
mod timing_tests {
    use super::on_cpu_summary;

    #[test]
    fn optional_cpu_counter_keeps_missing_readings_out_of_percentiles() {
        assert_eq!(on_cpu_summary([f64::NAN; 2].into_iter()), "unavailable");
        assert_eq!(on_cpu_summary([0.0, f64::NAN, 0.5, 1.0].into_iter()), "0.5000 / 1.0000 / 1.0000 ms");
    }

    #[test]
    fn npc_living_speech_surprise_folds_fear_terror_and_preserves_off_parity() {
        assert_eq!(super::speech_surprise_with_terror(0.25, 0.0), 0.25);
        assert!((super::speech_surprise_with_terror(0.10, 1.0) - 0.85).abs() < 1e-6);
        assert!((super::speech_surprise_with_terror(0.92, 0.5) - 0.92).abs() < 1e-6);
    }

    #[test]
    fn npc_living_voice_feed_streams_live_place_density_to_runtime() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let (mut engine, _off) = eo_audio::Engine::offline(std::sync::Arc::new(eo_audio::Bank::empty()), eo_audio::NULL_RATE);
        let cfg = eo_audio::npc_voice::NpcVoiceConfig {
            enabled: false,
            street_density: 0.65,
            ..Default::default()
        };
        let mut nv = eo_audio::npc_voice::NpcVoiceRuntime::new(cfg);
        let mut feed = super::NpcVoiceFeed::new();
        let listener = eo_audio::Listener { pos: [0.0, 1.6, 0.0], forward: [0.0, 0.0, 1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        let frame = eo_sim::world::Frame::default();
        let _ = feed.step(&frame, &elevation, &listener, 0.12, &mut engine, &mut nv);
        assert!((nv.config().street_density - 0.12).abs() < 1e-6);
        let _ = feed.step(&frame, &elevation, &listener, 0.94, &mut engine, &mut nv);
        assert!((nv.config().street_density - 0.94).abs() < 1e-6);
    }

    #[test]
    fn cars_near_overrides_horn_and_engine_pose_from_physical_traffic() {
        use eo_sim::output::{AgentBuffer, AgentInstance, FLAG_HORN, KIND_SEDAN};
        let paths = eo_data::DataPaths::discover().unwrap();
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let buf = AgentBuffer {
            origin: [100.0, 200.0],
            vehicles: vec![
                AgentInstance { id: 7, kind: KIND_SEDAN, pos: [1.0, 0.0, 2.0], heading: 0.0, speed: 5.0, flags: FLAG_HORN, ..Default::default() },
                AgentInstance { id: 8, kind: KIND_SEDAN, pos: [5.0, 0.0, 6.0], heading: 0.0, speed: 4.0, flags: 0, ..Default::default() },
            ],
            ..Default::default()
        };
        let rot = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        let mut physical = eo_agents::feed::TrafficPoses::new();
        physical.insert(7u64, ([120.0, 14.0, 230.0], rot, 9.5));
        let mut cars = vec![];
        super::cars_near(std::iter::once(&buf), [110.0, 15.0, 210.0], &elevation, Some(&physical), &mut cars);
        assert_eq!(cars.len(), 2);
        let c7 = cars.iter().find(|c| c.id == 7).unwrap();
        assert_eq!(c7.pos, [120.0, 14.6, 230.0]);
        assert!((c7.vel[0] - 9.5).abs() < 1e-4 && c7.vel[2].abs() < 1e-4);
        assert!((c7.speed - 9.5).abs() < 1e-5);
        assert!(c7.horn);
        let c8 = cars.iter().find(|c| c.id == 8).unwrap();
        assert_eq!((c8.pos[0], c8.pos[2]), (105.0, 206.0));
        assert!((c8.speed - 4.0).abs() < 1e-5);
    }
}

#[cfg(test)]
mod cue_tests {
    use super::sim_cues;
    use eo_audio::cues::flag;
    use eo_sim::output::*;

    /// eo-audio mirrors eo-sim's flags bit for bit (it does not depend on eo-sim).
    #[test]
    fn the_cue_flags_are_eo_sims() {
        assert_eq!(
            [flag::GREET, flag::CHAT_MURMUR, flag::LAUGH, flag::SCOFF, flag::ARGUE_SHOUT, flag::CAR_LOCK_CHIRP, flag::CAR_DOOR_OPEN, flag::CAR_DOOR_CLOSE, flag::CHECKOUT_BEEP, flag::CART_ROLL, flag::SLIDING_DOOR, flag::HORN_ANGRY],
            [AUDIO_EVENT_GREET, AUDIO_EVENT_CHAT_MURMUR, AUDIO_EVENT_LAUGH, AUDIO_EVENT_SCOFF, AUDIO_EVENT_ARGUE_SHOUT, AUDIO_EVENT_CAR_LOCK_CHIRP, AUDIO_EVENT_CAR_DOOR_OPEN, AUDIO_EVENT_CAR_DOOR_CLOSE, AUDIO_EVENT_CHECKOUT_BEEP, AUDIO_EVENT_CART_ROLL, AUDIO_EVENT_SLIDING_DOOR, AUDIO_EVENT_HORN_ANGRY]
        );
    }

    /// The region `--audio-render` builds (main's traffic and crowd round Market Street at
    /// noon), with or without `--npc-life`'s social layer, run 600 steps (10 s) to settle,
    /// then 1,200 (20 s) read as the game reads them: each step's cues (`sim_cues`) to a
    /// director with the cues on (offline mixer, the procedural bank, a listener at head
    /// height among the walkers), one frame a step. Returns the flags read, the cues played
    /// and the most walkers and cars seen.
    fn twenty_seconds(npc_social: bool) -> (usize, eo_audio::cues::CueStats, usize, usize) {
        let paths = eo_data::DataPaths::discover().unwrap();
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let source = eo_sim::native::load(&paths).unwrap();
        // the Embarcadero at Market, surveyed, on the process's plan
        let focus = eo_data::groundscale::plan([2061.6, -1711.2]);
        let mut net = eo_sim::Network::new(source.timing.clone());
        net.add(source.build(&eo_sim::native::tiles_around(focus[0], focus[1], crate::agents::SIM_RADIUS_M)));
        let mut w = eo_sim::World::new(net);
        let mut cfg = eo_sim::region::RegionConfig::game_default(crate::agents::SEED_INT);
        cfg.hour = 12.0;
        cfg.npc_social = npc_social;
        w.regions.push(eo_sim::region::Region::new(&w.net, 0, cfg, eo_sim::region::Focus { x: focus[0], z: focus[1], yaw: 0.0 }));
        for _ in 0..600 {
            w.step();
        }
        let mut bank = eo_audio::Bank::empty();
        bank.attach_procedural_cues();
        let (mut engine, mut offline) = eo_audio::Engine::offline(std::sync::Arc::new(bank), eo_audio::NULL_RATE);
        let mut director = eo_audio::city::Director::new(1);
        director.enable_cues();
        // the listener among the walkers (their middle, at head height).
        let r = &w.regions[0].out;
        let n = r.walkers.len().max(1) as f64;
        let (x, z) = r.walkers.iter().fold((0.0, 0.0), |(x, z), a| (x + (r.origin[0] + a.pos[0] as f64) / n, z + (r.origin[1] + a.pos[2] as f64) / n));
        let listener = eo_audio::Listener { pos: [x as f32, elevation.ground(x, z) as f32 + 1.6, z as f32], forward: [0.0, 0.0, 1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        let (mut flags_read, mut walkers, mut cars, mut pcm) = (0, 0, 0, vec![]);
        for _ in 0..1200 {
            w.step();
            let regions: Vec<AgentBuffer> = w.regions.iter().map(|r| r.out.clone()).collect();
            walkers = walkers.max(regions.iter().map(|b| b.walkers.len()).sum());
            cars = cars.max(regions.iter().map(|b| b.vehicles.len()).sum());
            let cues = director.cues.as_deref_mut().unwrap();
            sim_cues(&regions, &elevation, |source, flags, pos, vel, intensity| {
                assert!(flags != 0 && pos.iter().all(|v| v.is_finite()) && (0.45..=1.0).contains(&intensity));
                flags_read += 1;
                cues.push_flags(source, flags, pos, vel, intensity);
            });
            let input = eo_audio::city::CityInput { dt: 1.0 / 60.0, listener, player: eo_audio::city::PlayerAudio::None, cars: &[], walkers_near: 0.0, weather: Default::default(), hour: 12.0, place: Default::default(), ui: 0, menu: eo_audio::city::Menu::None, volume: 1.0 };
            director.frame(&mut engine, &input);
            pcm.clear();
            offline.render(&mut pcm, (eo_audio::NULL_RATE / 60) as usize);
            assert!(pcm.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
        }
        (flags_read, director.cues.as_ref().unwrap().stats, walkers, cars)
    }

    /// (`--audio-cues` without `--npc-life`) main's own crowd and traffic send no cue.
    #[test]
    fn mains_crowd_and_traffic_send_no_cue() {
        let (flags, played, walkers, cars) = twenty_seconds(false);
        assert!(walkers > 0 && cars > 0, "{walkers} walkers, {cars} cars");
        assert_eq!((flags, played.voices + played.cars + played.market), (0, 0));
    }

    /// With `--npc-life`'s social layer the same crowd's greetings and chats are cues,
    /// each source's repeats held to one per cooldown.
    #[test]
    fn npc_lifes_encounters_send_cues() {
        let (flags, played, walkers, _) = twenty_seconds(true);
        eprintln!("with the social layer, 20 s round {walkers} walkers: {flags} flagged records, {played:?}");
        assert!(flags > 0 && played.voices > 0);
        assert!(played.voices < flags as u32 / 4, "the cooldowns hold a talker's every-step flag to one voice per clip");
    }
}

/// The p-th percentile of the finite values of `v` (NaN when there are none).
/// A non-finite sample (a NaN mix time, for one) is dropped rather than
/// compared, so a bench run with audio on cannot panic in the sort.
fn pct(v: &[f64], p: f64) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(f64::total_cmp);
    s[((p / 100.0) * (s.len() - 1) as f64).round() as usize]
}

// ---------------------------------------------------------------- offline mixes

/// main.rs's hook: None unless `--audio-render` is on the command line.
pub fn intercept(process_start: Instant) -> Option<Result<()>> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let k = raw.iter().position(|a| a == "--audio-render")?;
    Some(render_main(&raw, k, process_start))
}

struct Scene {
    name: &'static str,
    street: &'static str,
    /// Where on the street (lat, lon), and how far before it the run starts, m.
    at: (f64, f64),
    lead_m: f64,
    drive: bool,
    sidewalk: bool,
    hour: f32,
    weather: eo_sky::Kind,
    density: u32,
}

/// The three asked for, then two that exercise the San Francisco set: the Embarcadero in
/// morning fog (foghorns, gulls, the water's edge) and Powell Street (the cable in its slot).
const SCENES: [Scene; 5] = [
    Scene { name: "walk_noon_market_st", street: "Market Street", at: (37.7853, -122.4056), lead_m: 25.0, drive: false, sidewalk: true, hour: 12.0, weather: eo_sky::Kind::Clear, density: 3 },
    Scene { name: "drive_downtown_mission_st", street: "Mission Street", at: (37.7840, -122.4010), lead_m: 220.0, drive: true, sidewalk: false, hour: 13.0, weather: eo_sky::Kind::Clear, density: 3 },
    Scene { name: "rain_night_valencia_st", street: "Valencia Street", at: (37.7650, -122.4219), lead_m: 25.0, drive: false, sidewalk: true, hour: 22.5, weather: eo_sky::Kind::Rain, density: 1 },
    Scene { name: "fog_morning_embarcadero", street: "The Embarcadero", at: (37.7955, -122.3937), lead_m: 25.0, drive: false, sidewalk: true, hour: 8.0, weather: eo_sky::Kind::Fog, density: 1 },
    Scene { name: "cable_powell_st", street: "Powell Street", at: (37.7880, -122.4080), lead_m: 25.0, drive: false, sidewalk: true, hour: 15.0, weather: eo_sky::Kind::Clear, density: 2 },
];

fn project(lat: f64, lon: f64) -> [f64; 2] {
    let m_lon = 111_320.0 * 37.778f64.to_radians().cos();
    [(lon + 122.4194) * m_lon, -(lat - 37.778) * 110_574.0]
}

/// The run's path: `before` m behind the anchor to `after` m past it along the
/// street's centreline, moved onto the right-hand sidewalk when asked.
fn scene_path(city: &eo_data::City, street: &eo_street::StreetWorld, s: &Scene, after: f64) -> Result<Vec<[f64; 2]>> {
    let line = eo_player::routes::street_polyline(city, s.street, 4.0);
    if line.len() < 4 {
        anyhow::bail!("no centreline for {}", s.street);
    }
    let a = project(s.at.0, s.at.1);
    let k = (0..line.len()).min_by(|&i, &j| ((line[i][0] - a[0]).hypot(line[i][1] - a[1])).partial_cmp(&(line[j][0] - a[0]).hypot(line[j][1] - a[1])).unwrap()).unwrap();
    let step = |i: usize, j: usize| (line[i][0] - line[j][0]).hypot(line[i][1] - line[j][1]);
    let (mut i0, mut d) = (k, 0.0);
    while i0 > 0 && d < s.lead_m {
        d += step(i0, i0 - 1);
        i0 -= 1;
    }
    let (mut i1, mut d) = (k, 0.0);
    while i1 + 1 < line.len() && d < after {
        d += step(i1, i1 + 1);
        i1 += 1;
    }
    let mut path: Vec<[f64; 2]> = line[i0..=i1].to_vec();
    if s.sidewalk {
        use eo_street::Layer;
        let n = path.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let (p, q) = (path[i.saturating_sub(1)], path[(i + 1).min(n - 1)]);
            let (dx, dz) = (q[0] - p[0], q[1] - p[1]);
            let l = dx.hypot(dz).max(1e-6);
            let r = [-dz / l, dx / l];
            // The outermost stretch of sidewalk to the side (the one along the buildings,
            // not a boarding island in the roadway), and its middle.
            let (mut span, mut cur): (Option<(f64, f64)>, Option<(f64, f64)>) = (None, None);
            let mut o = 2.0;
            while o < 45.0 {
                let at = [path[i][0] + r[0] * o, path[i][1] + r[1] * o];
                let is = matches!(street.paved_layer_at(at[0], at[1]), Some(Layer::Sidewalk));
                cur = match (is, cur) {
                    (true, None) => Some((o, o)),
                    (true, Some((a, _))) => Some((a, o)),
                    (false, Some(c)) => {
                        if c.1 - c.0 >= 1.5 {
                            span = Some(c);
                        }
                        None
                    }
                    (false, None) => None,
                };
                if street.buildings.contains(at[0], at[1]) {
                    break;
                }
                o += 0.5;
            }
            if let Some(c) = cur.filter(|c| c.1 - c.0 >= 1.5) {
                span = Some(c);
            }
            // 2 m in from the building side: clear of the tree wells and poles along the kerb.
            let off = span.map(|(a, b)| (b - 2.0).max(0.5 * (a + b))).unwrap_or(12.0);
            out.push((off, r));
        }
        // Hold the offset steady (the median of its neighbours) so the walk does not zig-zag.
        let offs: Vec<f64> = (0..n)
            .map(|i| {
                let mut w: Vec<f64> = out[i.saturating_sub(3)..(i + 4).min(n)].iter().map(|o| o.0).collect();
                w.sort_by(f64::total_cmp);
                w[w.len() / 2]
            })
            .collect();
        path = (0..n).map(|i| [path[i][0] + out[i].1[0] * offs[i], path[i][1] + out[i].1[1] * offs[i]]).collect();
    }
    Ok(path)
}

fn render_main(raw: &[String], k: usize, process_start: Instant) -> Result<()> {
    let which = raw.get(k + 1).cloned().unwrap_or_else(|| "all".into());
    let mut out_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out/audio");
    let mut seconds = 30.0f64;
    let mut it = raw.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out_dir = it.next().ok_or_else(|| anyhow!("--out needs a value"))?.into(),
            "--seconds" => seconds = it.next().ok_or_else(|| anyhow!("--seconds needs a value"))?.parse()?,
            _ => {}
        }
    }
    std::fs::create_dir_all(&out_dir)?;
    let paths = eo_data::DataPaths::discover()?;
    let city = Arc::new(eo_data::City::load(&paths)?);
    let elevation = Arc::new(eo_data::ElevationGrid::load(&paths)?);
    let cache = crate::streets::WorldCache { dir: Some(eo_assets::default_cache_dir()), rebuild: raw.iter().any(|a| a == "--no-street-world-cache") };
    let street: Arc<eo_street::StreetWorld> = crate::streets::spawn(crate::streets::spawn_plan(false), &city, &elevation, cache).join().map_err(|_| anyhow!("street thread"))??;
    let land = eo_data::LandCover::load(&paths).ok();
    let grid = PlaceGrid::build(&city, land.as_ref());
    let root = eo_audio::bank::Bank::root_from_env().ok_or_else(|| anyhow!("no sound bank (no copy at {})", eo_data::external::AUDIO.looked_in()))?;
    let bank = Arc::new(eo_audio::bank::Bank::load(&eo_audio::bank::Manifest::embedded()?, &root));
    if !bank.errors.is_empty() {
        anyhow::bail!("{} clips refused: {:?}", bank.errors.len(), &bank.errors[..bank.errors.len().min(3)]);
    }
    eprintln!("audio-render: data at {:.0} ms; bank {} clips ({} streamed), {:.1} MB decoded, loaded in {:.0} ms", process_start.elapsed().as_secs_f64() * 1e3, bank.clips.len(), bank.streamed, bank.memory_bytes as f64 / 1e6, bank.load_ms);
    let lift = eo_assets::placement::PlacementConstants::load()?.construction_lift_m;
    let buildings = Arc::new(eo_player::world::BuildingSet::from_city(&city, lift));
    let mut source = eo_sim::native::load(&paths)?;
    if crate::agents::traffic_street_plan_on() {
        source = source.with_traffic_plan(street.traffic_plan())
            .with_passing(crate::agents::traffic_passing_on());
    }
    let source = Arc::new(source);
    for s in SCENES.iter().filter(|s| which == "all" || which.split(',').any(|w| s.name.starts_with(w))) {
        let rate = eo_audio::NULL_RATE;
        let (mut engine, mut off) = Engine::offline(bank.clone(), rate);
        let mut director = Director::new(0x5eed_0000 + s.name.len() as u64);
        let pre_s = 3.0;
        let speed = if s.drive { 12.0 } else { 1.4 };
        let path = scene_path(&city, &street, s, s.lead_m + speed * (seconds + pre_s) + 60.0)?;
        // the offline mixes walk and drive the street surface, without grade-separated roads.
        let ground: Arc<dyn eo_player::world::GroundProvider> = Arc::new(eo_player::street_ground::StreetGround::new(street.clone(), None));
        let mut cw = eo_player::world::CollisionWorld::new(ground, buildings.clone(), 2);
        let mut start = glam::DVec3::new(path[0][0], elevation.ground(path[0][0], path[0][1]), path[0][1]);
        cw.load_blocking(start, eo_player::world::LOAD_RADIUS_M);
        start.y = cw.surface_y(start.x, start.z);
        let yaw0 = (path[1][0] - path[0][0]).atan2(path[1][1] - path[0][1]);
        let mut player = eo_player::Player::new(start, yaw0);
        if s.drive {
            player.spawn_vehicle(&mut cw, path[0][0], path[0][1], yaw0);
            let side = start + glam::DVec3::new(yaw0.cos() * 3.0, 0.0, -yaw0.sin() * 3.0);
            player.character.teleport_feet(glam::DVec3::new(side.x, cw.surface_y(side.x, side.z), side.z));
            for _ in 0..30 {
                player.fixed_step(&mut cw, &eo_player::StepInput::default());
            }
            player.fixed_step(&mut cw, &eo_player::StepInput { vehicle_toggle: true, ..Default::default() });
        }
        let mut walk = eo_player::routes::WalkPilot::new(path.clone(), false);
        let mut drive = eo_player::routes::DrivePilot::new(path.clone(), speed);
        // The simulation around the start, as the game's agents runtime builds it.
        let mut world = {
            let tiles = eo_sim::native::tiles_around(start.x, start.z, crate::agents::SIM_RADIUS_M);
            let mut net = eo_sim::Network::new(source.timing.clone());
            net.add(source.build(&tiles));
            let mut w = eo_sim::World::new(net);
            let mut cfg = eo_sim::region::RegionConfig::game_default(crate::agents::SEED_INT);
            cfg.vehicle_pool *= s.density as usize;
            if let eo_sim::region::People::Bubble(b) = &mut cfg.people {
                b.max_bodies *= s.density as usize;
            }
            w.regions.push(eo_sim::region::Region::new(&w.net, 0, cfg, eo_sim::region::Focus { x: start.x, z: start.z, yaw: yaw0 }));
            for _ in 0..600 {
                w.step();
            }
            w
        };
        let weather = weather_of(&eo_sky::weather::preset(s.weather));
        let dt = 1.0 / 60.0;
        let frames_total = ((seconds + pre_s) / dt) as usize;
        let per = (rate as f64 * dt) as usize;
        let mut mix: Vec<f32> = Vec::with_capacity((seconds * rate as f64) as usize * 2 + 4096);
        let mut cars = vec![];
        let mut last_stream = [start.x, start.z];
        let (mut cost, mut cpu, mut cmds, mut mixed_max, mut steps0) = (vec![], vec![], vec![], 0u32, 0u64);
        let t_run = Instant::now();
        let (mut stuck_s, mut nudges) = (0.0f64, 0u32);
        for i in 0..frames_total {
            let input = if s.drive { drive.input(&player, &cw) } else { walk.input(&mut player, &cw) };
            player.advance(&mut cw, &input, dt);
            let pos = player.position(&cw);
            cw.pump(pos);
            // A scripted walker held by an obstacle (a tree well, a pole base) for a second is
            // moved 1.5 m on toward its next waypoint; the run is for its sound, not its path.
            if !s.drive {
                stuck_s = if player.ground_speed < 0.2 { stuck_s + dt } else { 0.0 };
                if stuck_s > 1.0 {
                    stuck_s = 0.0;
                    nudges += 1;
                    let f = player.character.feet();
                    let done = (f.x - path[0][0]).hypot(f.z - path[0][1]);
                    let tgt = path.iter().map(|q| glam::DVec3::new(q[0], f.y, q[1])).find(|q| (q.x - f.x).hypot(q.z - f.z) > 2.0 && (q.x - path[0][0]).hypot(q.z - path[0][1]) > done).unwrap_or(f);
                    let to = f + (tgt - f).normalize_or_zero() * 1.5;
                    player.character.teleport_feet(glam::DVec3::new(to.x, cw.surface_y(to.x, to.z), to.z));
                }
            }
            let view = player.camera(&cw, dt, 16.0 / 9.0);
            world.set_focus(0, eo_sim::region::Focus { x: pos.x, z: pos.z, yaw: player.yaw });
            if (pos.x - last_stream[0]).hypot(pos.z - last_stream[1]) > 32.0 {
                last_stream = [pos.x, pos.z];
                eo_sim::native::stream(&mut world, &source, crate::agents::SIM_RADIUS_M);
            }
            world.advance(dt);
            let eye = [view.eye.x as f32, view.eye.y as f32, view.eye.z as f32];
            let fwd = view.forward.normalize_or(glam::DVec3::Z);
            // The game asks for the surface on a worker thread (a new street tile may need its surface built): not timed here either.
            let surface = surface_of(Some(street.as_ref()), land.as_ref(), player.character.feet().x, player.character.feet().z);
            let (t0, c0) = (Instant::now(), eo_render::hitch::thread_cycles());
            let walkers = cars_near(world.regions.iter().map(|r| &r.out), eye, &elevation, None, &mut cars);
            let ci = CityInput {
                dt: dt as f32,
                listener: Listener { pos: eye, forward: [fwd.x as f32, fwd.y as f32, fwd.z as f32], up: [0.0, 1.0, 0.0], vel: [0.0; 3] },
                player: player_audio(&player, &cw, surface),
                cars: &cars,
                walkers_near: walkers,
                weather,
                hour: s.hour,
                place: grid.at(eye[0], eye[2]),
                ui: 0,
                menu: Menu::None,
                volume: 1.0,
            };
            let n = director.frame(&mut engine, &ci);
            cost.push(t0.elapsed().as_secs_f64() * 1e3);
            cpu.push(eo_render::hitch::on_cpu_ms(c0, eo_render::hitch::thread_cycles()));
            cmds.push(n as f64);
            let pre = i < (pre_s / dt) as usize;
            if pre {
                let mut scratch = vec![];
                off.render(&mut scratch, per);
                steps0 = director.stats.steps;
            } else {
                off.render(&mut mix, per);
            }
            mixed_max = mixed_max.max(engine.stats.mixed.load(Ordering::Relaxed));
        }
        let wav = out_dir.join(format!("{}.wav", s.name));
        let mut w = hound::WavWriter::create(&wav, hound::WavSpec { channels: 2, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int })?;
        for v in &mix {
            w.write_sample((v.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
        }
        w.finalize()?;
        let peak = mix.iter().fold(0f32, |m, v| m.max(v.abs()));
        let rms = (mix.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / mix.len().max(1) as f64).sqrt();
        let end = player.position(&cw);
        let st = &engine.stats;
        println!(
            "[{}] {:.0} s at {} h, {:?}, density {}: travelled {:.0} m; peak {:.1} dBFS, RMS {:.1} dBFS, limiter > 1 dB on {:.2} % of frames; voices mixed max {} (sources max {}); director per frame median {:.4} / max {:.4} ms wall, on-CPU median {:.4} / max {:.4} ms, {:.0} commands; {} steps, {} one-shots, {} nudges past obstacles; rendered in {:.1} s\n  wrote {}",
            s.name,
            seconds,
            s.hour,
            s.weather,
            s.density,
            (end - start).length(),
            20.0 * (peak.max(1e-9) as f64).log10(),
            20.0 * rms.max(1e-12).log10(),
            st.limited_frames.load(Ordering::Relaxed) as f64 * 100.0 / (frames_total * per) as f64,
            mixed_max,
            st.max_active.load(Ordering::Relaxed),
            pct(&cost, 50.0),
            pct(&cost, 100.0),
            pct(&cpu, 50.0),
            pct(&cpu, 100.0),
            pct(&cmds, 50.0),
            director.stats.steps - steps0,
            director.stats.one_shots,
            nudges,
            t_run.elapsed().as_secs_f64(),
            wav.display()
        );
        let d = &director.stats;
        println!(
            "  events (with the 3 s pre-roll): horns {}, birds {}, thunder {}, foghorns {}, ships {}, streetcars {}, BART/Muni under Market {}, sirens {}, cable in its slot {:.0} s; place density {:.2} water {:.2} green {:.2}",
            d.horns, d.birds, d.thunder, d.foghorns, d.ships, d.streetcars, d.subway, d.sirens, d.cable_s,
            grid.at(end.x as f32, end.z as f32).density,
            grid.at(end.x as f32, end.z as f32).water,
            grid.at(end.x as f32, end.z as f32).green
        );
    }
    Ok(())
}
