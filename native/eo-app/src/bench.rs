//! Offscreen benchmark: fixed camera paths, no window, no vsync.

use crate::models::{ModelRuntime, make_renderer};
use crate::{Args, World};
use anyhow::{Context, Result, anyhow};
use eo_render::camera::Camera;
use eo_render::{COUNTER_WORDS, GpuContext, GpuOptions, QUERIES_PER_FRAME, Renderer, Targets, hitch, read_mapped, wgpu};
use glam::Vec3;
use serde_json::json;
use std::time::Instant;

/// The game's spawn near Folsom and 4th, surveyed city metres (x east, z
/// south) at 1:1; `spawn()` is where it is on the scaled ground plan.
pub const SPAWN_SURVEYED: [f32; 2] = [1539.0, -366.0];
/// Eye height above ground for the street walk.
pub(crate) const EYE_HEIGHT_M: f32 = 1.7;
/// The bench's animals line: sampled every this many frames, "near" within this of the eye.
const ANIMALS_EVERY: usize = 10;
const ANIMALS_NEAR_M: f32 = 30.0;
/// Walking speed, metres per frame at a nominal 60 frames per second.
const WALK_M_PER_FRAME: f32 = 1.4 / 60.0;
/// Length of the authored-street walk over one segment.
const AUTHORED_WALK_M: f32 = 150.0;
/// The kit street: Castro Street from 19th toward 18th (x east, z south,
/// surveyed at 1:1; `kit_street()` on the scaled plan), 478 m from the
/// nearest Blender-built building; 150 m of it (x the ground scale) are walked.
const KIT_STREET_SURVEYED: [[f32; 2]; 2] = [[-1348.0, 2246.0], [-1369.0, 1949.0]];
const KIT_WALK_M: f32 = 150.0;
/// The drive: Geary Boulevard westbound from x = -1600, at 60 km/h, the
/// frames paced to 60 Hz of wall time so the streamers get real time.
const DRIVE_STREET: &str = "Geary Boulevard";
const DRIVE_FROM_X: f32 = -1600.0;
const DRIVE_SPEED_MS: f32 = 60.0 / 3.6;
const DRIVE_EYE_M: f32 = 1.3;
const FRAME_PERIOD_S: f64 = 1.0 / 60.0;

/// the ground-plan scale as f32 (1.25 by default, the approved deviation).
pub fn gsf() -> f32 {
    eo_data::groundscale::scale() as f32
}

/// a surveyed (1:1) point on the scaled ground plan: x and z
/// scaled about the map origin, y (a height) kept.
pub fn on_plan(v: Vec3) -> Vec3 {
    Vec3::new(v.x * gsf(), v.y, v.z * gsf())
}

/// the spawn on the scaled ground plan (the same spot on the street).
pub fn spawn() -> [f32; 2] {
    eo_data::groundscale::plan32(SPAWN_SURVEYED)
}

/// the kit street on the scaled ground plan.
pub fn kit_street() -> [[f32; 2]; 2] {
    KIT_STREET_SURVEYED.map(eo_data::groundscale::plan32)
}

/// Direction of the Folsom Street segment nearest the spawn, oriented east.
fn folsom_heading(world: &World) -> Vec3 {
    let s = glam::Vec2::from(spawn()); // spawn()
    let mut best = (f32::MAX, glam::Vec2::new(1.0, -1.0));
    for r in world.city.roads.iter().filter(|r| r.name == "Folsom Street") {
        for w in r.points.windows(2) {
            let (a, b) = (glam::Vec2::from(w[0]), glam::Vec2::from(w[1]));
            let ab = b - a;
            let t = ((s - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let d = (a + ab * t).distance(s);
            if d < best.0 {
                best = (d, ab);
            }
        }
    }
    let mut dir = best.1.normalize_or(glam::Vec2::new(1.0, -1.0).normalize());
    if dir.x < 0.0 {
        dir = -dir;
    }
    Vec3::new(dir.x, 0.0, dir.y)
}

/// close views beside the kit street (Castro) and the authored street
/// (Folsom): from the segment's camera at a fixed frame, step `side` metres
/// across the street and look square at the frontage (`turn` +-1 picks the
/// side), eye 1.7 m above the ground there, `pitch` up.
fn facade_cameras(segs: &[Segment], world: &World, far: f32) -> Vec<(&'static str, Camera)> {
    let mut out = vec![];
    let views: [(&str, &str, f32, f32, f32, f32); 6] = [
        // (name, segment, t along the walk, turn, metres across, pitch)
        ("kit-wall", "kit_street", 0.30, 1.0, 6.5, 0.10),
        ("kit-window", "kit_street", 0.30, 1.0, 6.5, 0.42),
        ("kit-shop", "kit_street", 0.62, -1.0, 6.5, 0.02),
        ("kit-wall-b", "kit_street", 0.80, -1.0, 6.5, 0.12),
        ("authored-window", "authored_street", 0.30, 1.0, 5.0, 0.30),
        ("authored-wall", "authored_street", 0.55, -1.0, 5.0, 0.08),
    ];
    for (name, seg, t, turn, across, pitch) in views {
        let Some(s) = segs.iter().find(|s| s.name == seg) else { continue };
        let n = 1024;
        let i = (t * n as f32) as usize;
        let a = (s.camera)(i, n).eye;
        let b = (s.camera)(i + 8, n).eye;
        let along = Vec3::new(b.x - a.x, 0.0, b.z - a.z).normalize_or(Vec3::X);
        let side = Vec3::new(-along.z, 0.0, along.x) * turn;
        let mut p = a + side * across;
        // when the fixed step across lands in or against the building
        // (the street-size change moved the frontage), stand FACADE_STANDOFF_M in front of it.
        let at = |q: Vec3| Vec3::new(q.x, world.elevation.ground(q.x as f64, q.z as f64) as f32 + EYE_HEIGHT_M, q.z);
        let probe = Camera::new(at(p), yaw_of(side), 0.0, 1.0);
        if blocked_view(&probe, CAPTURE_WALL_WARN_M).is_some() {
            if let Some(d) = wall_ahead(at(a), side, 60.0) {
                p = a + side * (d - FACADE_STANDOFF_M);
                println!("capture: facade-{name}: {across} m across is in or against the building; now {FACADE_STANDOFF_M} m in front of it ({:.1} m across)", d - FACADE_STANDOFF_M);
            }
        }
        let eye = at(p);
        out.push((name, Camera { far, ..Camera::new(eye, yaw_of(side), pitch, (s.camera)(i, n).aspect) }));
    }
    out
}

fn yaw_of(dir: Vec3) -> f32 {
    // yaw 0 looks north (-z), positive toward east (+x).
    dir.x.atan2(-dir.z)
}

pub(crate) fn look_at(eye: Vec3, at: Vec3, far: f32, aspect: f32, fov: f32) -> Camera {
    let d = at - eye;
    let pitch = (d.y / Vec3::new(d.x, 0.0, d.z).length().max(1e-3)).atan();
    Camera { far, fov_y_deg: fov, ..Camera::new(eye, yaw_of(d), pitch, aspect) }
}

#[cfg(any(target_os = "macos", test))]
pub(crate) mod submissions;
mod city_lists;
mod frame_timer;
pub(crate) use frame_timer::{FrameTimer, frame_times};
mod fig_bench; // explicit approach and zoom over tree 190157
pub(crate) mod fix3_shots;
pub(crate) mod landmarks_bench; // landmarks
mod light_shots; // bench JSON stats helpers for lighting passes
mod occlusion_check; // occlusion
mod sky_shots; // sky bench paths and sky metadata
pub(crate) mod street_bench;
mod structures_bench; // the grade-separated roads' paths (`--structures`)
mod veg_bench; // the vegetation paths (`--segments veg`, VEGETATION-PLAN 8.2)
mod view_bench;
pub(crate) mod water_bench; // water
pub(crate) use water_bench::dive_camera;
pub(crate) mod scene_cards; // the visual gate's eight scene cards (`--scene-cards`)
mod scale_card; // the scale check card (`--scale-card`)
mod depth_probe; // the scale card's read of the scene depth
#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use depth_probe::{read as fig_scene_depth, read_view as fig_layer_depth};
mod clip; // moving clips along camera paths (`--clip FILE.json`)
mod clip_drive; // (`player_car`) the player's own car in a clip
mod clip_foot; // (`player`) one person playing: walk, doors, car, camera as in play
mod clip_lane; // (`drive`) the right-hand lane and its lights, from the traffic's own lanes
mod clip_hud; // (`hud`) the game's HUD on a clip's frames
pub(crate) mod lab; // A/B jobs in one loaded world: the shared live game (`EO_LIVE_AB=1`) or a bench (`EO_LAB_DIR`)
pub(crate) mod shots; // offscreen geo-referenced shots (`--shots FILE.json`); play.rs's tests read `look_digest`

struct Segment {
    name: &'static str,
    description: String,
    camera: Box<dyn Fn(usize, usize) -> Camera>,
    /// Frames measured (after the warm-up).
    frames: usize,
    /// Pace frames to 60 Hz of wall time (the drive).
    paced: bool,
    /// Kit packs keep streaming during the measured frames (no settle wait inside).
    streams: bool,
}

/// Blender buildings whose footprint-frame centre (from the manifest, so the
/// path is the same with models on or off; moved with its record)
/// is within `lateral` metres of the walk from `start` along `dir` for `len` metres.
fn authored_along(world: &World, start: Vec3, dir: Vec3, len: f32, lateral: f32) -> usize {
    let list = eo_assets::load_blender_buildings(&world.paths.repo_root).unwrap_or_default();
    list.iter()
        .filter(|b| {
            let d = eo_data::groundscale::record_shift(b.record_key()).unwrap_or([0.0, 0.0]);
            let p = Vec3::new((b.frame.center.x + d[0]) as f32, 0.0, (-b.frame.center.z + d[1]) as f32) - start;
            let t = p.dot(dir);
            t >= 0.0 && t <= len && (p - dir * t).length() <= lateral
        })
        .count()
}

/// Kit buildings with their footprint centroid within `lateral` of a line.
fn kit_along(cents: &[Vec3], start: Vec3, dir: Vec3, len: f32, lateral: f32) -> usize {
    cents
        .iter()
        .filter(|c| {
            let p = **c - start;
            let t = p.dot(dir);
            t >= 0.0 && t <= len && (p - dir * t).length() <= lateral
        })
        .count()
}

/// Footprint centroids of the kit buildings.
fn kit_centroids(world: &World) -> Vec<Vec3> {
    let Some(k) = &world.kit else { return vec![] };
    world
        .city
        .buildings
        .iter()
        .enumerate()
        .filter(|(i, _)| k.building_group[*i] != eo_render::scene::NO_GROUP)
        .map(|(_, b)| {
            let (sx, sz) = b.ring.iter().fold((0.0f32, 0.0f32), |a, p| (a.0 + p[0], a.1 + p[1]));
            let n = b.ring.len() as f32;
            Vec3::new(sx / n, 0.0, sz / n)
        })
        .collect()
}

/// The drive path: Geary's points west of DRIVE_FROM_X, smoothed along x
/// (the boulevard is two carriageways), as an arc-length polyline.
fn drive_path(world: &World) -> Vec<Vec3> {
    let mut pts: Vec<[f32; 2]> = world
        .city
        .roads
        .iter()
        .filter(|r| r.name == DRIVE_STREET)
        .flat_map(|r| r.points.iter().copied())
        .filter(|p| p[0] <= DRIVE_FROM_X * gsf() + 50.0) // * gsf()
        .collect();
    pts.sort_by(|a, b| b[0].partial_cmp(&a[0]).unwrap());
    let mut out = vec![];
    let mut x = DRIVE_FROM_X * gsf(); // * gsf()
    let x_end = pts.last().map(|p| p[0]).unwrap_or(DRIVE_FROM_X * gsf() - 1000.0); // * gsf()
    while x > x_end {
        let near: Vec<f32> = pts.iter().filter(|p| (p[0] - x).abs() <= 40.0).map(|p| p[1]).collect();
        if !near.is_empty() {
            let z = near.iter().sum::<f32>() / near.len() as f32;
            out.push(Vec3::new(x, 0.0, z));
        }
        x -= 10.0;
    }
    out
}

fn along(path: &[Vec3], s: f32) -> (Vec3, Vec3) {
    let mut left = s;
    for w in path.windows(2) {
        let d = w[1] - w[0];
        let l = d.length();
        if left <= l {
            return (w[0] + d * (left / l.max(1e-6)), d.normalize_or(Vec3::NEG_X));
        }
        left -= l;
    }
    let n = path.len();
    (path[n - 1], (path[n - 1] - path[n - 2]).normalize_or(Vec3::NEG_X))
}

fn segments(world: &World, args: &Args, aspect: f32, far: f32) -> Vec<Segment> {
    let frames = args.frames;
    let heading = folsom_heading(world);
    let start = Vec3::new(spawn()[0], 0.0, spawn()[1]); // spawn()
    let ground: Vec<f32> = (0..=1024)
        .map(|i| {
            let p = start + heading * WALK_M_PER_FRAME * i as f32;
            world.elevation.ground(p.x as f64, p.z as f64) as f32
        })
        .collect();
    let base_yaw = yaw_of(heading);
    // the same orbit over the scaled plan (centre and radius scaled, altitude real).
    let center = on_plan(Vec3::new(1200.0, 0.0, -1200.0));
    let (radius, altitude) = (1800.0f32 * gsf(), 350.0f32);
    let (east, west) = (
        authored_along(world, start, heading, AUTHORED_WALK_M, 45.0),
        authored_along(world, start, -heading, AUTHORED_WALK_M, 45.0),
    );
    let walk_dir = if west > east { -heading } else { heading };
    let lined = east.max(west);
    let walk_yaw = yaw_of(walk_dir);
    let elev = &world.elevation;
    let walk_ground: Vec<f32> = (0..=1024)
        .map(|i| {
            let p = start + walk_dir * AUTHORED_WALK_M * (i as f32 / 1024.0);
            elev.ground(p.x as f64, p.z as f64) as f32
        })
        .collect();
    // Kit street.
    let ksp = kit_street(); // kit_street(), KIT_WALK_M * gsf() (the same stretch of the street)
    let kit_walk_m = KIT_WALK_M * gsf();
    let ks = Vec3::new(ksp[0][0], 0.0, ksp[0][1]);
    let kdir = (Vec3::new(ksp[1][0], 0.0, ksp[1][1]) - ks).normalize();
    let kit_yaw = yaw_of(kdir);
    let cents = kit_centroids(world);
    let kit_lined = kit_along(&cents, ks, kdir, kit_walk_m, 30.0);
    let kit_ground: Vec<f32> = (0..=1024)
        .map(|i| {
            let p = ks + kdir * kit_walk_m * (i as f32 / 1024.0);
            elev.ground(p.x as f64, p.z as f64) as f32
        })
        .collect();
    // Drive.
    let path = drive_path(world);
    let drive_frames = args.drive_frames;
    let drive_len = DRIVE_SPEED_MS * (drive_frames + args.warmup) as f32 * FRAME_PERIOD_S as f32;
    let lift = world.city.meta.street_design.as_ref().and_then(|s| s.road_surface_lift).unwrap_or(0.0) as f32;
    let drive_samples: Vec<(Vec3, Vec3)> = (0..drive_frames + args.warmup + 1)
        .map(|i| {
            let (p, d) = along(&path, DRIVE_SPEED_MS * i as f32 * FRAME_PERIOD_S as f32);
            let y = elev.ground(p.x as f64, p.z as f64) as f32 + lift + DRIVE_EYE_M;
            (Vec3::new(p.x, y, p.z), d)
        })
        .collect();
    let drive_start = drive_samples.first().map(|s| s.0).unwrap_or(Vec3::ZERO);
    let drive_end = drive_samples.last().map(|s| s.0).unwrap_or(Vec3::ZERO);
    let overview = eo_data::groundscale::plan32(OVERVIEW_CENTER);
    let drive_kit = path.windows(2).map(|w| kit_along(&cents, w[0], (w[1] - w[0]).normalize_or(Vec3::X), (w[1] - w[0]).length(), 40.0)).sum::<usize>();
    vec![
        Segment {
            name: "street_walk",
            description: format!(
                "eye {EYE_HEIGHT_M} m above ground at the spawn ({}, {}), walking 1.4 m/s (per frame at a nominal 60 fps) along the nearest Folsom Street segment while the view turns one full 360 degrees over the segment",
                spawn()[0], spawn()[1]
            ),
            camera: Box::new(move |i, n| {
                let p = start + heading * WALK_M_PER_FRAME * i as f32;
                let eye = Vec3::new(p.x, ground[i.min(1024)] + EYE_HEIGHT_M, p.z);
                let yaw = base_yaw + std::f32::consts::TAU * i as f32 / n as f32;
                Camera { far, ..Camera::new(eye, yaw, 0.0, aspect) }
            }),
            frames,
            paced: false,
            streams: false,
        },
        Segment {
            name: "elevated_sweep",
            description: format!(
                "orbit of radius {radius} m at {altitude} m around ({}, {}), looking at the orbit centre, one revolution over the segment",
                center.x, center.z
            ),
            camera: Box::new(move |i, n| {
                let a = std::f32::consts::TAU * i as f32 / n as f32;
                let eye = center + Vec3::new(a.sin() * radius, altitude, a.cos() * radius);
                let to = (center + Vec3::new(0.0, 20.0, 0.0)) - eye;
                let yaw = yaw_of(to);
                let pitch = (to.y / Vec3::new(to.x, 0.0, to.z).length()).atan();
                Camera { far, ..Camera::new(eye, yaw, pitch, aspect) }
            }),
            frames,
            paced: false,
            streams: true,
        },
        Segment {
            name: "city_overview",
            description: format!(
                "stress: eye {OVERVIEW_ALTITUDE_M} m above the city centre ({}, {}) looking almost straight down (pitch -1.45 rad), far plane past the ground, the view turning one revolution; the whole city is in view",
                overview[0], overview[1]
            ),
            camera: Box::new(move |i, n| {
                let eye = Vec3::new(overview[0], OVERVIEW_ALTITUDE_M, overview[1]);
                let yaw = std::f32::consts::TAU * i as f32 / n as f32;
                Camera { far: OVERVIEW_ALTITUDE_M * 1.5, ..Camera::new(eye, yaw, -1.45, aspect) }
            }),
            frames,
            paced: false,
            streams: false,
        },
        Segment {
            name: "authored_street",
            description: format!(
                "eye {EYE_HEIGHT_M} m above ground from the spawn ({}, {}) along Folsom Street ({}), {AUTHORED_WALK_M} m over the segment (faster than walking, to pass more frontage in the measured frames), the view swinging +-70 degrees across the street one and a half times; {lined} Blender-built buildings have their footprint-frame centre within 45 m of this line",
                spawn()[0],
                spawn()[1],
                if west > east { "west" } else { "east" }
            ),
            camera: Box::new(move |i, n| {
                let t = i as f32 / n.max(1) as f32;
                let p = start + walk_dir * AUTHORED_WALK_M * t;
                let eye = Vec3::new(p.x, walk_ground[((t * 1024.0) as usize).min(1024)] + EYE_HEIGHT_M, p.z);
                let yaw = walk_yaw + 70f32.to_radians() * (std::f32::consts::TAU * 1.5 * t).sin();
                Camera { far, ..Camera::new(eye, yaw, 0.04, aspect) }
            }),
            frames,
            paced: false,
            streams: false,
        },
        Segment {
            name: "kit_street",
            description: format!(
                "eye {EYE_HEIGHT_M} m above ground on Castro Street from ({}, {}) toward ({}, {}), {KIT_WALK_M} m over the segment, the view swinging +-70 degrees across the street one and a half times; {kit_lined} kit buildings have their footprint centroid within 30 m of this line; the nearest Blender-built building is 478 m away",
                ksp[0][0], ksp[0][1], ksp[1][0], ksp[1][1]
            ),
            camera: Box::new(move |i, n| {
                let t = i as f32 / n.max(1) as f32;
                let p = ks + kdir * kit_walk_m * t; // kit_walk_m
                let eye = Vec3::new(p.x, kit_ground[((t * 1024.0) as usize).min(1024)] + EYE_HEIGHT_M, p.z);
                let yaw = kit_yaw + 70f32.to_radians() * (std::f32::consts::TAU * 1.5 * t).sin();
                Camera { far, ..Camera::new(eye, yaw, 0.04, aspect) }
            }),
            frames,
            paced: false,
            streams: true,
        },
        Segment {
            name: "drive",
            description: format!(
                "{DRIVE_STREET} westbound from ({:.0}, {:.0}) to ({:.0}, {:.0}), {drive_len:.0} m at 60 km/h ({DRIVE_SPEED_MS:.2} m/s), eye {DRIVE_EYE_M} m above the carriageway, looking along the road; frames paced to 60 Hz of wall time; kit packs stream in and out during the measured frames (nothing is pre-loaded beyond the start); {drive_kit} kit buildings within 40 m of the route",
                drive_start.x, drive_start.z, drive_end.x, drive_end.z
            ),
            camera: Box::new(move |i, _n| {
                let (eye, d) = drive_samples[i.min(drive_samples.len() - 1)];
                Camera { far, ..Camera::new(eye, yaw_of(d), -0.02, aspect) }
            }),
            frames: drive_frames,
            paced: true,
            streams: true,
        },
    ]
    .into_iter()
    .chain(["house_bedroom", "house_roof", "house_dining", "house_garden", "house_frontage", "house_windows", "house_porch"].into_iter().filter_map(|name| {
            let selected = args.segments.as_ref()?.iter().any(|s| s == name);
            if !selected { return None; }
            let house = world.house.as_ref()?;
            let (left, right, target, description) = if name == "house_garden" {
                (house.point(5.35, 0.98, -5.13).as_vec3(), house.point(5.72, 1.46, -3.17).as_vec3(),
                 house.point(2.89, 0.05, -1.11).as_vec3(), "Walking from the sloped approach to the stoop, facing the planted bed")
            } else if name == "house_porch" {
                (house.point(4.6,0.,-3.6).as_vec3() + EYE_HEIGHT_M*Vec3::Y,
                 house.point(5.9,0.,-0.70).as_vec3() + EYE_HEIGHT_M*Vec3::Y,
                 house.point(5.37,1.78,0.17).as_vec3(), "Approaching the fitted porch lamp and closed entrance")
            } else if name == "house_windows" {
                (house.point(-1.98, 1.73, -7.26).as_vec3(), house.point(5.66, 1.73, -5.56).as_vec3(),
                 house.point(2.75, 5.12, 0.062).as_vec3(), "Crossing the approach while following the tree reflection in the upstairs sash")
            } else if name == "house_frontage" {
                (house.point(-1.3, 2.7, -10.3).as_vec3(), house.point(5.35, 1.70, -6.8).as_vec3(),
                 house.point(3.0, 4.30, 0.).as_vec3(), "Walking across the street frontage, facing the upper arcade")
            } else if name == "house_dining" {
                (house.point(4.5,0.,2.0).as_vec3() + EYE_HEIGHT_M * Vec3::Y,
                 house.point(3.9,0.,5.2).as_vec3() + EYE_HEIGHT_M * Vec3::Y,
                 house.point(2.4,0.52,7.6).as_vec3(),
                 "Approaching the dining table with the pendant-lit floor in view")
            } else if name == "house_roof" {
                (house.point(9.6, 12.8, -5.6).as_vec3(), house.point(7.7, 12.0, -3.7).as_vec3(),
                 house.point(5.0, 10.65, 0.7).as_vec3(), "Moving over the rounded bay and along the Mission tile courses")
            } else {
                let storey = 10. / 3.;
                (house.point(4.0, storey, 8.1).as_vec3() + EYE_HEIGHT_M * Vec3::Y,
                 house.point(4.7, storey, 8.8).as_vec3() + EYE_HEIGHT_M * Vec3::Y,
                 house.point(2.3,storey+0.72,11.8).as_vec3(),
                 "Standing inside the upstairs terrace, moving past the foot of the bed toward the rear sash")
            };
            Some(Segment {
                name,
                description: description.into(),
                camera: Box::new(move |i, n| {
                    let t = i as f32 / n.max(1) as f32;
                    let eye = left.lerp(right,t);
                    let d = (target-eye).normalize();
                    Camera { far, ..Camera::new(eye,yaw_of(d),d.y.asin(),aspect) }
                }),
                frames, paced: false, streams: false,
            })
        }))
    .chain(street_bench::sidewalk_segment(world, frames, aspect, far))
    .chain(water_bench::waterfront_segment(world, frames, aspect, far)) // water
    .chain(water_bench::bay_segment(world, frames, aspect, far)) // water
    .chain(water_bench::dive_segment(world, frames, aspect, far))
    .chain(water_bench::habitat_segments(world, args, frames, aspect, far))
    .chain(structures_bench::freeway_drive_segment(world, frames, aspect, far)) // structures: None without built decks
    .chain(structures_bench::under_viaduct_segment(world, frames, aspect, far))
    .chain(landmarks_bench::segments(world, frames, aspect, far)) // landmarks
    .chain(veg_bench::segments(world, args, frames, aspect, far)) // (`--segments veg` or their names) none by default
    .chain(view_bench::turn_segments(world, frames, args.warmup, aspect, far))
    .chain(subway_segment(world, frames, aspect, far)) // (`--subway`) None without the stations
    .collect()
}

/// (`--subway`; with `--subway-art` the station's baked art) Embarcadero from the street down:
/// the eye down the first street flight to the concourse, then along each level's walk (its
/// floor's centre, the box's axis +-30 m), teleporting between levels. The waypoints are the
/// deck's (on eo-net's ground, as station.rs builds it), not literals.
fn subway_segment(world: &World, frames: usize, aspect: f32, far: f32) -> Option<Segment> {
    if !eo_landmarks::features::subway() {
        return None;
    }
    let elev = &world.elevation;
    let b = eo_landmarks::subway_deck::build_on_terrain(eo_landmarks::subway::station(crate::station::STATION).ok()?, eo_landmarks::subway::dimensions().ok()?, &|x, z| elev.sample(x, z).unwrap_or(0.0)).ok()?;
    let ramp = b.ramps.iter().find(|r| r.upper == 0)?;
    let eye = |p: [f64; 3]| Vec3::new(p[0] as f32, p[1] as f32 + EYE_HEIGHT_M, p[2] as f32);
    let axis = {
        let h = b.deck.view.heading_deg.to_radians() as f32;
        Vec3::new(h.sin(), 0.0, -h.cos())
    };
    // each level's walk: the mean of its walkable triangles at its height
    let centre = |level: i32| -> Option<Vec3> {
        let y = *b.level_y.get(&level)?;
        let pts: Vec<[f64; 3]> = b.deck.walk.iter().filter(|t| t.iter().all(|p| (p[1] - y).abs() < 0.05)).map(|t| [(t[0][0] + t[1][0] + t[2][0]) / 3.0, y, (t[0][2] + t[1][2] + t[2][2]) / 3.0]).collect();
        (!pts.is_empty()).then(|| {
            let n = pts.len() as f64;
            eye([pts.iter().map(|p| p[0]).sum::<f64>() / n, y, pts.iter().map(|p| p[2]).sum::<f64>() / n])
        })
    };
    let mut legs: Vec<(Vec3, Vec3)> = vec![(eye(ramp.line[0]) + Vec3::Y * 0.3, eye(ramp.line[ramp.line.len() - 1]))];
    for level in [-1, -2, -3] {
        let c = centre(level)?;
        legs.push((c - axis * 30.0, c + axis * 30.0));
    }
    let total: f32 = legs.iter().map(|(a, z)| a.distance(*z)).sum();
    Some(Segment {
        name: "subway_walk",
        description: format!(
            "Embarcadero station (--subway{}): down the street flight from ({:.0}, {:.0}), then 60 m along the concourse, the Muni and the BART platforms' walks (the eye {EYE_HEIGHT_M} m up, looking along the way), {total:.0} m over the segment",
            if eo_landmarks::features::subway_art() { " --subway-art" } else { "" },
            ramp.line[0][0],
            ramp.line[0][2]
        ),
        camera: Box::new(move |i, n| {
            let mut d = total * i as f32 / n.max(1) as f32;
            let last = legs[legs.len() - 1];
            let (mut pos, mut dir) = (last.1, (last.1 - last.0).normalize_or(axis));
            for l in &legs {
                let len = l.0.distance(l.1);
                if d <= len {
                    pos = l.0.lerp(l.1, d / len.max(1e-3));
                    dir = (l.1 - l.0).normalize_or(axis);
                    break;
                }
                d -= len;
            }
            Camera { far, ..Camera::new(pos, yaw_of(dir), (dir.y * 0.6).asin(), aspect) }
        }),
        frames,
        paced: false,
        streams: false,
    })
}

/// Middle of the drawn buildings' extent (x -8348..5434, z -5964..8100), surveyed (`plan32` scales it).
const OVERVIEW_CENTER: [f32; 2] = [-1457.0, 1068.0];
const OVERVIEW_ALTITUDE_M: f32 = 18000.0;

/// with `Pace::Realtime` at most this many frames per camera position
/// (back-to-back frames of ~1.5-3 ms against 16.7 ms positions).
const REALTIME_FRAME_CAP: usize = 16;

/// All timestamp sets roll over together. The busiest set determines the batch size.
const fn timestamp_frames(frame: u32, lighting: u32, props: u32) -> usize {
    let busiest = if frame > lighting { frame } else { lighting };
    let busiest = if props > busiest { props } else { busiest };
    (wgpu::QUERY_SET_MAX_QUERIES / busiest) as usize
}

pub(crate) const TS_FRAMES: usize = timestamp_frames(
    QUERIES_PER_FRAME,
    eo_render::lighting::QUERIES_PER_FRAME,
    eo_render::props::QUERIES_PER_FRAME,
);

#[test]
fn timestamp_batches_fit_each_gpu_query_set() {
    for (frame, lighting, props) in [(42, 46, 6), (46, 42, 6), (42, 42, 48)] {
        let batch = timestamp_frames(frame, lighting, props) as u32;
        let peak = frame.max(lighting).max(props);
        assert!(batch > 0 && batch * peak <= wgpu::QUERY_SET_MAX_QUERIES);
        assert!((batch + 1) * peak > wgpu::QUERY_SET_MAX_QUERIES);
    }
}

/// Timestamp query sets per path, used in turn: each is resolved as soon as
/// its `TS_FRAMES` frames have finished on the GPU, then reused. Metal keeps at most 32 sets
/// alive (each is a counter sample buffer; one more loses the device), and the
/// realtime drive draws thousands of frames.
const TS_RING: usize = 4;

/// Bytes one resolved set of `per_frame` queries a frame takes in a resolve
/// target (resolve offsets are 256-byte aligned).
pub(crate) fn ts_chunk_stride(per_frame: u32) -> u64 {
    (per_frame as u64 * TS_FRAMES as u64 * 8).div_ceil(256) * 256
}

/// The timestamps of the first `chunks` sets resolved into `target` at
/// `stride` bytes each (the alignment padding dropped).
pub(crate) fn read_resolved(ctx: &GpuContext, target: &wgpu::Buffer, chunks: usize, per_frame: u32, stride: u64) -> Result<Vec<u64>> {
    let bytes = chunks as u64 * stride;
    if bytes == 0 {
        return Ok(vec![]);
    }
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ts-read"), size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(target, 0, &read, 0, bytes);
    eo_render::pace::submit(&ctx.queue, [enc.finish()]); // counted
    let raw = read_mapped(ctx, &read)?;
    let n = per_frame as usize * TS_FRAMES * 8;
    Ok(raw.chunks(stride as usize).flat_map(|c| c[..n].chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap()))).collect())
}

/// The whole-frame target at 1920x1080 on the reference desktop GPU.
pub const FRAME_BUDGET_MS: f64 = 10.0;

// The native play target is stricter than the High tier's standalone test.
// A lower tier may already have a tighter budget. Keep explicit diagnostic
// limits and other resolutions independent of the 1080p play target.
fn frame_budget(quality: crate::quality::Quality, play_1080: bool, requested: Option<f64>) -> (f64, &'static str) {
    match requested {
        Some(ms) => (ms, "--budget-ms"),
        None if play_1080 && quality.budget_ms() > FRAME_BUDGET_MS => (FRAME_BUDGET_MS, "1080p play"),
        None => (quality.budget_ms(), "quality tier"),
    }
}

fn complete_gpu_timings(gpu: &[f64], frames: usize) -> bool {
    frames > 0 && gpu.len() == frames && gpu.iter().all(|ms| ms.is_finite() && *ms > 0.)
}

/// set by the device-lost callback (`run`).
static DEVICE_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Segments the budget check enforces (median frame total).
const STANDARD_SEGMENTS: &[&str] = &["street_walk", "elevated_sweep", "authored_street", "kit_street", "sidewalk_walk"];

/// The budget check's verdict: "not run" when none of `STANDARD_SEGMENTS` ran,
/// else PASS or FAIL over the ones that did.
fn budget_verdict(ran: &[&str], failures: &[String]) -> &'static str {
    if ran.is_empty() {
        "not run"
    } else if failures.is_empty() {
        "PASS"
    } else {
        "FAIL"
    }
}

fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let rank = (p / 100.0 * (s.len() - 1) as f64).round() as usize;
    s[rank.min(s.len() - 1)]
}

// Keep throughput separate from the non-overlapping CPU + GPU budget.
fn wall_intervals(ms: &[f64]) -> serde_json::Value {
    let mut result = summary(ms);
    result["elapsed_ms"] = json!(ms.iter().sum::<f64>());
    result
}

fn summary(v: &[f64]) -> serde_json::Value {
    json!({ "median": percentile(v, 50.0), "p95": percentile(v, 95.0), "p99": percentile(v, 99.0), "min": percentile(v, 0.0), "max": percentile(v, 100.0), "n": v.len() })
}

// each pass's serial share: its end minus the previous pass's end in the frame's
// order (Apple GPUs start a pass's clock while earlier passes still run, so
// begin-to-end windows overlap; the serial shares add up to the frame). The lab reads it too.
pub(crate) const SERIAL: [(&str, u32); 21] = [
    ("cull", 0), ("shadow_cull", eo_render::look::Q_SHADOW_CULL), ("shadow_depth", eo_render::look::Q_SHADOW_DRAW), ("probe", eo_render::Q_PROBE),
    ("cloud_shadow", eo_render::sky::Q_CLOUD_SHADOW), ("sky_lights", eo_render::sky::Q_SKY_LIGHTS), ("liquid_sim", eo_render::Q_LIQUID_SIM), ("city", 2), ("pyramid_late_cull", eo_render::Q_OCCLUSION),
    ("late_city", eo_render::Q_LATE_DRAW), ("water_fft", eo_render::Q_WATER_FFT), ("water_copy_and_ppr", eo_render::Q_WATER_PPR), ("water_and_glass", eo_render::Q_WATER),
    ("ao", eo_render::look::Q_AO), ("sky_fx_and_velocity", eo_render::sky::Q_SKY_FX), ("sky_volume", eo_render::sky::Q_SKY_VOLUME), ("sky_resolve", eo_render::sky::Q_SKY_RESOLVE),
    ("sky_bloom", eo_render::sky::Q_SKY_BLOOM), ("wire_overlay", eo_render::Q_WIRE_OVERLAY), ("scene_meter", eo_render::Q_SCENE_METER), ("post", eo_render::look::Q_POST),
];

// The main timestamp set jumps from late opaque draws to the water passes.
// Lighting timestamps share its GPU clock. Split that interval separately
// so the original serial shares stay comparable with earlier builds.
pub(crate) const LATE_TO_WATER: [&str; 6] = ["lighting_before_composite", "rt_composite", "city_rest", "water_fft", "water_copy_and_ppr", "water_and_glass"];

fn late_to_water(start: u64, lights: &[u64], frame: &[u64]) -> Option<[u64; LATE_TO_WATER.len()]> {
    use eo_render::lighting as l;
    let lights = lights.get(..l::QUERIES_PER_FRAME as usize)?;
    let frame = frame.get(..QUERIES_PER_FRAME as usize)?;
    let composite = lights[l::Q_RT_COMPOSITE as usize + 1];
    let rest = lights[l::Q_CITY_REST as usize + 1];
    let water = frame[eo_render::Q_WATER as usize + 1];
    if start == 0 || composite == 0 || rest == 0 || water == 0 {
        return None;
    }
    let before = [l::Q_RT_SHARC, l::Q_RT_PRE_VEL, l::Q_RT_RESTIR_DI, l::Q_RT_GI, l::Q_RT_REFLECT,
                  l::Q_RT_GLASS, l::Q_RT_SHADOW, l::Q_RESTIR_DI]
        .into_iter()
        .map(|q| lights[q as usize + 1])
        .max()?;
    let fft = frame[eo_render::Q_WATER_FFT as usize + 1];
    let ppr = frame[eo_render::Q_WATER_PPR as usize + 1];
    let last = water.max(fft).max(ppr).max(start);
    let mut cursor = start;
    Some([before, composite, rest, fft, ppr, water].map(|end| {
        // End timestamps can overlap. A skipped pass can leave a zero.
        let next = end.clamp(cursor, last);
        let ticks = next - cursor;
        cursor = next;
        ticks
    }))
}

// Frame inputs used by shared shading, distinct from surface-specific
// attenuation and per-pixel visibility in the linear raster diagnostics.
fn light_sources(look: &eo_render::look::LookGpu) -> serde_json::Value {
    let frame = look.frame();
    json!({
        "day_of_year": eo_look::sun::day_of_year(),
        "bore_probe": look.bore_probe_enabled(),
        "sun_altitude_deg": frame.model.sun.altitude_deg,
        "key_direction": frame.key_dir,
        "key_rgb": frame.key,
        "rim_rgb": frame.rim,
        "hemi_sky_rgb": frame.hemi_sky,
        "hemi_ground_rgb": frame.hemi_ground,
        "ambient_rgb": frame.ambient,
        "shadow_strength": frame.shadow_strength,
        "shadows_requested": look.options.shadows,
        "soft_shadows": look.options.soft_shadows,
        "shadow_refresh_mask": look.encoded_shadow_mask(),
        "shadow_cascade_vps": look.shadow_cascade_vps(),
    })
}

/// The shader features selected for this view, independent of whether a bright
/// source or an out-of-focus surface lies in the frame. A photo overrides the
/// normal depth of field, even when the shot has no aperture set.
fn optics_json(look: &eo_render::look::LookOptions, rt_live: bool, photo_dof: Option<bool>) -> serde_json::Value {
    let f = eo_render::look::shader_features();
    // The cinematic camera retains its legacy gather without the dedicated DoF pass.
    let dof = photo_dof.unwrap_or_else(|| f.dof || crate::photo::dof_enabled());
    let mut optics = json!({
        "anamorphic": {
            "asked": look.anamorphic,
            "live": f.anamorphic,
            "streaks": f.anamorphic && f.camera_bits & eo_render::cine_post::CAM_BIT_FLARE != 0 && eo_render::lens_streaks::on(),
            "bokeh": f.anamorphic && dof,
        },
        "cinematic_reflections": f.cinematic_reflections,
        "rt_reflect": { "asked": look.lighting.rt_reflect, "live": rt_live },
        "shader_features": {
            "glass_rt": f.glass_rt,
            "physical_materials": f.physical_materials,
            "surface_lighting": f.surface_lighting,
            "stable_reflections": f.physical_materials && f.stable_reflections,
            "brushed_metal": f.brushed_metal_active(),
            "continuous_surfaces": f.continuous_surfaces,
            "cladding_finish": f.cladding_finish,
            "cladding_flood": !f.skip_cladding_flood,
            "enclosed_light": f.enclosed_light,
            "source_lighting": f.source_lighting,
            "lamp_ownership": f.lamp_ownership_active(), // (`--lamp-ownership`: live only with source lighting)
            "far_lamp_photometry": f.far_lamp_photometry_active(), // (`--far-lamp-photometry`: live only with lamp ownership)
            "pool_return": f.pool_return_active(), // (`--pool-return`, `--cluster-fit`, `--true-lamp-colour`: live only with source lighting)
            "cluster_fit": f.cluster_fit_active(),
            "true_lamp_colour": f.true_lamp_colour_active(),
            "shop_luminance": f.shop_luminance, // (`--shop-luminance`: live only beside the hybrid rooms, `ShaderFeatures::of`)
            "lit_windows": f.lit_windows, // (`--lit-windows`)
            "visible_bounce": f.visible_bounce,
            "sky_transport": f.sky_transport,
            "shadow_grain": f.shadow_grain,
            "light_balance": f.light_balance, // (`--light-balance`, also on with `--photoreal`: a static, in no `Args` field)
            "gi_visibility": f.gi_visibility,
            "contact_visibility": f.contact_visibility, // (`--contact-visibility`: live only with its traced pass, models.rs)
            "night_sky": f.night_sky, // (`--night-sky`)
            "cache_precision": f.cache_precision,
            "cache_visibility": f.cache_visibility,
            "stable_shadows": f.stable_shadows,
            "daylight_highlights": f.daylight_highlights,
            "shade_tone": f.shade_tone,
            "tree_tone": f.tree_tone,
            "hyper_tonemap": f.hyper_tonemap,
            "natural_grade": f.natural_grade,
            "scene_tonemap": f.scene_tonemap,
            "radiance_cache": f.radiance_cache,
            "dynamic_lighting": f.dynamic_lighting && f.radiance_cache,
            "light_field": f.light_field, // (`--light-field`: live only with ray queries, the gather and the cache, models.rs)
            "global_patina": f.global_patina,
        },
    });
    optics["agx"] = json!({"active": eo_render::agx::enabled(), "reference_table": eo_render::agx::reference_table()});
    optics["cylindrical_flare"] = json!(f.camera && f.camera_bits & eo_render::cine_post::CAM_BIT_ANAMORPHIC != 0);
    optics["shader_features"]["neutral_sun_key"] = json!(f.neutral_sun_key);
    optics["shader_features"]["daylight_shoulder"] = json!(f.daylight_shoulder_active());
    optics
}

const CAVEAT: &str = "Slice renderer only: the game's Blender-built building exteriors (hash-verified GLBs, kit materials baked as the JS bakes them), the kit (archetype) buildings planned by a Rust port of the JS planner (near rung 0, mid rung 2, footprint boxes far), extruded footprints for anything not yet streamed, (slice 4) the street surface ported from the JS street-surface-v2 (carriageway, gutters, kerbs, kerb ramps, footways, frontage, banks, junction pads, corner returns, lane paint, crosswalks, limit lines) near and flat strips far, buildings on their street-front floor with a foundation skirt, 8 m terrain with a coarse far level, a sea plane; the JS game's light rig, analytic sky, distance fog, 3 sun shadow cascades, HDR + ACES + grade (eo-look). No AO, bloom, clouds, interiors, landmarks, pedestrian-only paths and plazas, street furniture, vegetation or physics; (agents) the simulated cars and people (eo-sim, the JS game's traffic bodies and the MetaHuman residents) are drawn unless --no-agents. This is NOT the game's frame time.";

/// Stream around `cam` until everything it wants is resident (or `timeout_s`).
fn settle(ctx: &GpuContext, renderer: &Renderer, world: &World, models: &mut ModelRuntime, cam: &Camera, timeout_s: f64) -> Result<f64> {
    settle_p(ctx, renderer, world, models, None, cam, timeout_s)
}

/// (`--no-settle-pace` clears it) A settle that only waits on worker threads
/// pumps once a frame (`SETTLE_IDLE_PERIOD`), as play does, not every millisecond.
static SETTLE_PACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// A settle's pump period while nothing is left for this thread to write or
/// evict (60 Hz). Every pump updates the streaming camera, which steps the
/// world clock a frame (the shots pin it): at a millisecond's pause the clocks
/// that run ran several times the wall (some 500 pumps a second) for the whole wait.
const SETTLE_IDLE_PERIOD: std::time::Duration = std::time::Duration::from_micros(16_667);
/// ... and its pause while something is (as before the pacing).
const SETTLE_BUSY_PAUSE: std::time::Duration = std::time::Duration::from_millis(1);

/// (`EO_GPU_GATE_HOLD_SETTLE=1`) Hold the GPU gate across inter-segment streaming settles
/// as before; by default the bench releases the gate between paths so parallel A/B runs
/// overlap their CPU/streaming settles and take the GPU only for RT builds and measured drawing.
fn hold_gpu_gate_across_settle() -> bool {
    matches!(std::env::var("EO_GPU_GATE_HOLD_SETTLE").as_deref(), Ok("1" | "true" | "TRUE" | "yes"))
}

/// `settle`, also until the street props around `cam` are resident.
fn settle_p(ctx: &GpuContext, renderer: &Renderer, world: &World, models: &mut ModelRuntime, props: Option<&mut crate::props::PropsRuntime>, cam: &Camera, timeout_s: f64) -> Result<f64> {
    settle_p_mode(ctx, renderer, world, models, props, cam, timeout_s, true).map(|(ms, _)| ms)
}

/// `settle_p`, optionally deferring RT acceleration-structure builds (`run_rt = false`) so CPU
/// and streaming settles can run outside an `EO_GPU_GATE` turn without touching GPU compute/RT.
/// Return milliseconds and whether the full readiness check passed before timing out.
fn settle_p_mode(ctx: &GpuContext, renderer: &Renderer, world: &World, models: &mut ModelRuntime, mut props: Option<&mut crate::props::PropsRuntime>, cam: &Camera, timeout_s: f64, run_rt: bool) -> Result<(f64, bool)> {
    let t = Instant::now();
    models.set_camera(cam.eye);
    let mut last = Instant::now(); // the view clock moves with the wall while settling
    let mut next_note_s = 60.0; // a long settle says what it waits on once a minute
    let pace = SETTLE_PACE.load(std::sync::atomic::Ordering::Relaxed);
    let ready = loop {
        let now = Instant::now();
        let vis_writes = renderer.vis_writes();
        renderer.observe_view(cam, Some(view_bench::advance((now - last).as_secs_f64())));
        last = now;
        let pumped = models.pump(ctx, renderer, world, &cam)?;
        if let Some(p) = props.as_deref_mut() {
            p.pump(ctx, renderer, &mut models.uploads, cam.eye, None, 0.0); // props
            if !p.on && let Some(error) = p.errors.first() {
                anyhow::bail!("cannot capture or benchmark a failed props load: {error}");
            }
        }
        // Keep the GPU fed so the LOD state follows (and queued writes land).
        renderer.update_streaming(&ctx.queue, cam);
        eo_render::pace::submit_tick(&ctx.device, &ctx.queue); // always counted (an empty submit counts only with queued writes)
        // (`--rt-gi`) the traced scene round the camera built before a frame is drawn (nothing without the pass).
        let rt_ready = !run_rt || renderer.rt_prepare();
        // Reclaim finished submissions' staging memory, as a presenting loop would.
        let _ = ctx.device.poll(wgpu::PollType::Poll);
        if models.settled() && props.as_deref().is_none_or(|p| p.settled()) && renderer.ambient.settled() && rt_ready { // props // the ambient volume (lighting)
            break true;
        }
        if t.elapsed().as_secs_f64() > timeout_s {
            // say what never settled instead of passing silently.
            eprintln!("settle: timed out after {timeout_s:.0} s at eye ({:.0}, {:.0}, {:.0}): {}, props settled {}{} {}", cam.eye.x, cam.eye.y, cam.eye.z, models.unsettled(), props.as_deref().is_none_or(|p| p.settled()), props.as_deref().map(|p| p.unsettled()).unwrap_or_default(), renderer.ambient.unsettled());
            break false;
        }
        if t.elapsed().as_secs_f64() > next_note_s {
            eprintln!("settle: still waiting after {next_note_s:.0} s: {}, props settled {}{} {}", models.unsettled(), props.as_deref().is_none_or(|p| p.settled()), props.as_deref().map(|p| p.unsettled()).unwrap_or_default(), renderer.ambient.unsettled());
            next_note_s += 60.0;
        }
        // Pumping faster lands sooner only what this thread writes or evicts a
        // slice a pump (the upload queue, the far layer's and the distant trees'
        // writes, stale packs and props, the ambient volume, the traced scene);
        // with none of it left the settle waits on worker threads, a pump a frame.
        let busy = pumped.bytes > 0
            || renderer.vis_writes() != vis_writes
            || models.pump_bound()
            || props.as_deref().is_some_and(|p| p.pump_bound())
            || !renderer.ambient.settled()
            || !rt_ready;
        std::thread::sleep(if pace && !busy { SETTLE_IDLE_PERIOD.saturating_sub(now.elapsed()) } else { SETTLE_BUSY_PAUSE });
    };
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    Ok((t.elapsed().as_secs_f64() * 1e3, ready))
}

/// Finish the RT acceleration-structure builds for `cam` (runs inside a GPU turn).
fn settle_rt(ctx: &GpuContext, renderer: &Renderer, cam: &Camera, timeout_s: f64) -> Result<f64> {
    if renderer.rt_scene().is_none() {
        return Ok(0.0);
    }
    let t = Instant::now();
    renderer.update_streaming(&ctx.queue, cam);
    loop {
        if renderer.rt_prepare() {
            break;
        }
        let _ = ctx.device.poll(wgpu::PollType::Poll);
        if t.elapsed().as_secs_f64() > timeout_s {
            eprintln!("settle: RT scene timed out after {timeout_s:.0} s at eye ({:.0}, {:.0}, {:.0})", cam.eye.x, cam.eye.y, cam.eye.z);
            break;
        }
        std::thread::sleep(SETTLE_BUSY_PAUSE);
    }
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    Ok(t.elapsed().as_secs_f64() * 1e3)
}

pub fn run(args: &Args, process_start: Instant) -> Result<()> {
    shots::preflight()?; // a shots file that does not parse stops here, before the world loads
    SETTLE_PACE.store(args.perf.settle_pace, std::sync::atomic::Ordering::Relaxed);
    // (`--one-cascade C`, refused by the parser outside the timed paths) before the renderer
    // starts: every frame after the first refreshes that sun cascade alone
    eo_render::look::set_one_cascade(args.perf.one_cascade);
    // the render thread above normal (workers lower themselves when started).
    hitch::set_worker_priority_lowered(args.perf.thread_priority);
    let raised = args.perf.thread_priority && hitch::raise_render_thread();
    eo_render::alloc::claim_render_thread(); // this thread allocates from a heap no worker takes
    // the check compares two frames pixel for pixel; the AO pass
    // (surfaces) differs between two identical frames on its own (about 0.7 M
    // pixels of 2 M with occlusion off on both), so the check runs without it
    // and compares the AO pass's inputs (depth, HDR scene) instead.
    let check_args;
    let args = if args.perf.occlusion_check {
        // and without the sky slice's temporal stages (jitter, rain, the moving clouds).
        check_args = Args { look: eo_render::look::LookOptions { ao: false, sky: eo_render::sky::SkyOptions::off(), ..args.look }, ..args.clone() };
        &check_args
    } else {
        args
    };
    eprintln!("hitch: render thread priority {} (raised: {raised}); thread cycles per ms {:.0}", hitch::thread_priority(), hitch::cycles_per_ms());
    // (with play's own solids: a clip's player walks among the walls the game has)
    let mut world = crate::load_world_with_footways(args, crate::agents::crowd_on(), true)?;
    if let Some(s) = &world.street {
        let _ = CAPTURE_BUILDINGS.set(s.world.clone()); // say when a camera stands inside a building
    }
    let load_data_ms = process_start.elapsed().as_secs_f64() * 1e3;
    let opts = GpuOptions {
        indirect_validation: args.indirect_validation,
        force_no_indirect_count: args.no_indirect_count,
        force_no_count_emulation: args.no_count_emulation,
        bounded_draws: args.bounded_draws,
        ..Default::default()
    };
    // EO_GPU_GATE: the renderer builds beside other benches' turns; this one takes a turn to draw.
    eo_render::gpu_turn::defer();
    let t_ctx = Instant::now();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    crate::startup::phase("gpu: device", t_ctx);
    let (w, h) = (args.width, args.height);
    let format = crate::display::capture_format(args.hdr && !args.perf.occlusion_check);
    let t_r = Instant::now();
    // the check renders object ids (ground truth).
    #[allow(unused_mut)] // (`EO_LAB_DIR`) the lab rebuilds passes in place
    let (mut renderer, bases) = make_renderer(&ctx, &mut world, args, format, args.perf.occlusion_check)?;
    crate::perf_log::log_config("bench", &ctx, args, &renderer);
    eprintln!("startup: gpu ready at {:.0} ms, renderer {:.0} ms", t_r.duration_since(process_start).as_secs_f64() * 1e3, t_r.elapsed().as_secs_f64() * 1e3);
    crate::startup::phase("gpu: renderer", t_r);
    let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color.create_view(&Default::default());
    let targets = Targets::new(&ctx.device, w, h, format, args.msaa);
    let lab_smoke = (args.shader_lab && args.lab_smoke && !args.perf.occlusion_check).then(||
        eo_render::lab_smoke::Smoke::new(&ctx.device, format, &targets.depth, args.msaa));
    let (attach, resolve) = match &targets.msaa {
        Some(m) => (m, Some(&color_view)),
        None => (&color_view, None),
    };
    let aspect = w as f32 / h as f32;
    let capture_mode = shots::requested();
    let skip_segments = capture_mode.is_some() || args.capture_park;
    let t_s = Instant::now();
    let mut segs = if skip_segments { Vec::new() } else { segments(&world, args, aspect, args.far) };
    // the night, rain and fog paths (the same cameras under another hour or weather).
    if !skip_segments && !args.perf.occlusion_check {
        segs.extend(sky_shots::extra_segments(segments(&world, args, aspect, args.far)));
    }
    // `EO_BENCH_POSES=<pose file>` (the `EO_CAPTURE_POSES` format, or a `--shots` file such as
    // the critic cards): a held camera at each pose, timed as a path `pose-<name>`
    // (`--segments pose-a,pose-b` runs just those).
    if let Ok(f) = std::env::var("EO_BENCH_POSES") {
        let path = std::path::Path::new(&f);
        let poses = match shots::bench_cameras(&world, args, aspect, path)? {
            Some(cams) => cams,
            None => crate::props::read_poses(path)?.into_iter().map(|p| (p.name, p.camera)).collect(),
        };
        for (name, mut cam) in poses {
            cam.aspect = aspect;
            let name: &'static str = Box::leak(format!("pose-{name}").into_boxed_str());
            segs.push(Segment { name, description: format!("held camera at pose {name} of {f}"), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
    }
    eprintln!("startup: segments {:.0} ms", t_s.elapsed().as_secs_f64() * 1e3);
    if let Some(only) = &args.segments {
        if !skip_segments && !args.perf.occlusion_check {
            segs.extend(fig_bench::segments(only, args.frames, args.warmup, aspect, args.far));
        }
        let park_names = ["park_overview", "park_lake"];
        if only.iter().any(|s| park_names.contains(&s.as_str())) {
            for ((_, cam), name) in crate::park::cameras(&world, aspect, args.far).into_iter().zip(park_names) {
                segs.push(Segment { name, description: "Fixed Golden Gate Park camera".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
            }
        }
        if only.iter().any(|s| s == "park_conservatory") {
            let cam = crate::park::conservatory_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_conservatory", description: "Standing on the Conservatory Valley garden path".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        if only.iter().any(|s| s == "park_conservatory_interior") {
            let cam = crate::park::conservatory_interior_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_conservatory_interior", description: "Eye-level inside the Conservatory South Vestibule / Central Palm Dome".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        if only.iter().any(|s| s == "park_conservatory_wing") {
            let cam = crate::park::conservatory_wing_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_conservatory_wing", description: "Eye-level inside the Conservatory West Aquatic Plants wing".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        if only.iter().any(|s| s == "park_conservatory_east") {
            let cam = crate::park::conservatory_east_wing_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_conservatory_east", description: "Eye-level inside the Conservatory East Potted Plants wing".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        // Match the standing and aerial review cameras for the cycling oval.
        for (name, description, eye, target, fov) in [
            ("park_cycle_verge", "Standing at the mown edge of the cycle track",
             [-6482.914, 41.49736, 1015.8105], [-6486.8613, 39.81027, 1018.1113], 58.0),
            ("park_upper_wear", "At the observed mineral-to-grass transition on the upper track",
             [-6463.79717, 43.89720, 990.67771], [-6465.15892, 42.62998, 988.85904], 57.0),
            ("park_polo_hedge", "Looking across the track into the measured low canopy",
             [-6408.26778, 44.65991, 960.04293], [-6411.83377, 45.18376, 950.48659], 58.0),
            ("park_upper_track", "Running path above the cycling oval at standing eye height",
             [-6491.39491, 44.531619, 991.50386], [-6500.34079, 43.366991, 997.56391], 58.0),
            ("park_polo_aerial", "Looking down on both arcs of the cycle track",
             [-6424.0, 390.0, 1180.0], [-6444.0, 37.0, 1047.0], 54.0),
        ] {
            if only.iter().any(|segment| segment == name) {
                let position = |[x, y, z]: [f64; 3]| {
                    let [x, z] = eo_data::groundscale::plan32([x as f32, z as f32]);
                    glam::Vec3::new(x, eo_data::groundscale::lift(y) as f32, z)
                };
                let cam = look_at(position(eye), position(target), args.far, aspect, fov);
                segs.push(Segment {
                    name, description: description.into(), camera: Box::new(move |_, _| cam),
                    frames: args.frames, paced: false, streams: false,
                });
            }
        }
        if only.iter().any(|s| s == "park_north_bank") {
            let cam = crate::park::north_bank_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_north_bank", description: "Standing beside the swimming area at North Lake".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        if only.iter().any(|s| s == "park_flowerbeds") {
            let cam = crate::park::flowerbed_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_flowerbeds", description: "At the eastern Conservatory beds at player eye height".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        if only.iter().any(|s| s == "park_windmill_interior") {
            let cam = crate::park::windmill_interior_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_windmill_interior", description: "Eye-level inside the Dutch Windmill octagonal timber ground chamber".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        if only.iter().any(|s| s == "park_rustic_bridge") {
            let cam = crate::park::rustic_bridge_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_rustic_bridge", description: "Close-up oblique view of the Rustic Stone Bridge across Blue Heron Lake".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        if only.iter().any(|s| s == "park_roman_bridge") {
            let cam = crate::park::roman_bridge_camera(&world, aspect, args.far);
            segs.push(Segment { name: "park_roman_bridge", description: "Close-up oblique view of the Roman Bridge across Blue Heron Lake".into(), camera: Box::new(move |_, _| cam), frames: args.frames, paced: false, streams: false });
        }
        // (`--segments veg`) the vegetation paths by their group's name too
        segs.retain(|s| only.iter().any(|o| o == s.name) || veg_bench::in_group(only, s.name));
    }
    anyhow::ensure!(!segs.is_empty() || skip_segments, "no matching benchmark path");
    // `--shots` / `--scene-cards`: stream in at the first shot, not at the first path.
    let mut tracked_uploads = Default::default();
    let first_cam = if args.capture_park {
        crate::park::cameras(&world, aspect, args.far)[0].1
    } else {
        let first = match &capture_mode {
            Some(shots::Mode::Clip(path)) => clip::opening(path, args.far, aspect, Some(&mut tracked_uploads))?,
            _ => shots::first_camera(&world, args, aspect)?,
        };
        first.unwrap_or_else(|| (segs[0].camera)(0, args.warmup + segs[0].frames))
    };
    let mut models = ModelRuntime::start(&mut world, args, bases, first_cam.eye, process_start);
    models.tracked_uploads = tracked_uploads;
    // the simulation, feed and agent library, live while the paths run.
    let mut agents = crate::agents::AgentRuntime::start(&world, args, crate::agents::AgentRuntime::focus_of(first_cam.eye, first_cam.forward()));
    let mut props = crate::props::PropsRuntime::start(&world, args); // props
    let mut audio = crate::audio::AudioRuntime::start(&world, eo_audio::Output::Null, args); // the null output (a bench never sounds); `--no-audio` for A/B

    // First frame: the load-time end point (footprints stand in for everything streamed).
    let hold_settle = hold_gpu_gate_across_settle();
    let is_capture_run = skip_segments || std::env::var_os("EO_CAPTURE_POSES").is_some();
    if is_capture_run {
        eo_render::gpu_turn::take_shared()?;
    } else {
        eo_render::gpu_turn::take()?; // EO_GPU_GATE: everything drawn from here on is drawn in a turn
    }
    {
        renderer.update(&ctx.queue, &first_cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        // a debug-ids renderer (the check) draws into an ids target too.
        let ids = args.perf.occlusion_check.then(|| {
            ctx.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("first-frame-ids"),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: args.msaa,
                    dimension: wgpu::TextureDimension::D2,
                    format: eo_render::IDS_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        renderer.encode_with_ids(&mut enc, attach, resolve, &targets.depth, ids.as_ref(), None);
        eo_render::pace::submit(&ctx.queue, [enc.finish()]); // counted
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    }
    if is_capture_run {
        eo_render::gpu_turn::release_shared(&ctx.device)?;
    }
    let first_frame_ms = process_start.elapsed().as_secs_f64() * 1e3;
    // Stream the models, the maps and the first path's kit packs in before measuring.
    let first_settle_ms = settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &first_cam, 600.0)?;
    if !agents.wait_ready(&ctx, &renderer, crate::agents::AgentRuntime::focus_of(first_cam.eye, first_cam.forward()), 300.0) {
        eprintln!("agents: not ready after 300 s ({:?}); paths run without them", agents.errors); // agents
    }
    // (`EO_LAB_DIR=<dir>`) the resident lab: the world loaded once, then shader A/B jobs from <dir>/queue (bench/lab.rs).
    if let Some(dir) = lab::requested() {
        let mut io = lab::Io { ctx: &ctx, renderer: &mut renderer, world: &world, models: &mut models, props: &mut props, agents: &mut agents, args, color: &color, attach, resolve, targets: &targets, segs: &segs, here: None, world_s: args.look.sky.world_time_s };
        return lab::run(&mut io, &dir);
    }
    // Settle each camera before rendering a pose file or `--capture-golden-gate-park`.
    let poses_env = std::env::var("EO_CAPTURE_POSES").ok();
    if poses_env.is_some() || args.capture_park {
        let dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
        std::fs::create_dir_all(&dir)?;
        let poses = match &poses_env {
            Some(f) => crate::props::read_poses(std::path::Path::new(f))?,
            None => crate::park::cameras(&world, aspect, args.far)
                .into_iter()
                .map(|(name, camera)| crate::props::CapturePose { name: name.into(), camera, player: None, vehicles: None })
                .collect(),
        };
        let label = args.label.as_deref().unwrap_or("props2");
        let mut previous_staged = false;
        for crate::props::CapturePose { name, camera: cam, player, vehicles } in poses {
            let refresh_player = player.is_some() || !agents.extras.is_empty() || previous_staged;
            agents.extras.clear();
            if let Some(p) = player {
                let body = agents.capture_player(p.feet, p.yaw, p.time)?;
                let lib = agents.lib.as_ref().expect("capture has an agent library");
                let height = lib.meta.people_models.iter().position(|&model| model == body.model)
                    .and_then(|pool| lib.meta.family_heights.get(pool).copied());
                agents.extras.push(body);
                println!("scale reference {name}: {} at {:?}, model height {height:?} m, drawn scale {} (drawn height {:?} m)", lib.meta.model_names[body.model as usize], p.feet, body.scale, height.map(|h| h * body.scale));
            }
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            crate::props::sync_parked(&ctx, &renderer, &mut props, &mut agents, &cam);
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            if refresh_player {
                agents.pump(&ctx, &renderer, crate::agents::AgentRuntime::focus_of(cam.eye, cam.forward()), 0.0);
            }
            previous_staged = vehicles.is_some();
            if let Some(vehicles) = vehicles {
                let lib = agents.lib.as_ref().context("vehicle capture needs the agent library")?;
                let catalogue = eo_agents::catalog::AgentsJs::load()?;
                for car in vehicles {
                    let rotation = (glam::Quat::from_rotation_y(car.yaw) * glam::Quat::from_rotation_x(-car.pitch))
                        .to_array().map(f64::from);
                    let paint = &catalogue.pick_paint(crate::agents::SEED_INT, car.id, &car.model).hex;
                    let mut body = eo_agents::feed::player_car(lib, &car.model, car.datum, rotation, 0.0, 0.0, car.speed, car.braking, paint)
                        .with_context(|| format!("vehicle capture model {} is unavailable", car.model))?;
                    crate::agents::bus_livery::launched(&mut body, lib); // (`--bus-livery`)
                    agents.extras.push(body);
                }
                agents.mark_bores();
                let gpu = renderer.agents.get().context("vehicle capture needs the agent renderer")?;
                gpu.upload(&ctx.queue, &agents.extras);
            }
            let p = dir.join(format!("capture-{label}-{name}.png"));
            eo_render::gpu_turn::take_shared()?;
            let cap_res = capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p);
            let rel_res = eo_render::gpu_turn::release_shared(&ctx.device);
            cap_res?;
            rel_res?;
            let lighting = renderer.look.frame();
            println!("wrote {} (exposure {:.6}, key {:?})", p.display(), lighting.exposure, lighting.key);
        }
        return Ok(());
    }
    let streamed_ms = process_start.elapsed().as_secs_f64() * 1e3;
    let ms = models.stats.clone();
    let kit_at_start = models.kit.as_ref().map(|k| (k.stats.clone(), k.arena_use()));
    println!(
        "models: {} resident ({} from cache, {} cooked from GLB, {} failed), {:.2} M triangles; kit maps baked in {:.0} ms; models and the first path's kit packs resident {:.0} ms after process start (first frame at {:.0} ms, settle {:.0} ms)",
        ms.resident,
        ms.from_cache,
        ms.cooked,
        ms.failed.len(),
        ms.triangles_resident as f64 / 1e6,
        ms.kit_bake_ms.unwrap_or(f64::NAN),
        streamed_ms,
        first_frame_ms,
        first_settle_ms
    );
    if let Some((ks, _)) = &kit_at_start {
        println!(
            "kit at the first path: {} near + {} mid packs resident, {:.2} M triangles, {:.1} MB vertices + {:.1} MB indices; {} packs from cache, {} cooked ({} buildings planned)",
            ks.resident_near,
            ks.resident_mid,
            ks.resident_triangles as f64 / 1e6,
            ks.resident_vertex_bytes as f64 / 1e6,
            ks.resident_index_bytes as f64 / 1e6,
            ks.packs_from_cache,
            ks.packs_cooked,
            ks.cooked_buildings
        );
    }
    for (id, e) in &ms.failed {
        eprintln!("  model failed: {id}: {e}");
    }
    // `--shots FILE.json` and `--scene-cards` write their settled shots instead of the timing.
    if let Some(mode) = capture_mode {
        let dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out").join(mode.default_dir()));
        let mut io = shots::Io { ctx: &ctx, renderer: &renderer, world: &world, models: &mut models, props: &mut props, agents: &mut agents, args, color: &color, attach, resolve, targets: &targets };
        return shots::run(&mut io, mode, &dir);
    }
    // `--occlusion-check` runs the ground-truth test instead of the timing.
    if args.perf.occlusion_check {
        if args.msaa != 1 {
            anyhow::bail!("--occlusion-check runs without MSAA");
        }
        let (report, ok) = occlusion_check::run(&ctx, &renderer, &world, &mut models, &segs, args.warmup, w, h)?;
        let dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
        std::fs::create_dir_all(&dir)?;
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
        let path = dir.join(format!("occlusion-check-{}-{stamp}.json", args.label.as_deref().unwrap_or("default")));
        std::fs::write(&path, serde_json::to_string_pretty(&report)?)?;
        println!("wrote {}", path.display());
        if !ok {
            anyhow::bail!("occlusion check failed (see above)");
        }
        return Ok(());
    }

    // a lost device (a GPU fault or timeout) fails every later submission silently and the
    // next wait reports a "submission index" error: say what happened, and when, instead.
    {
        let t0 = Instant::now();
        ctx.device.set_device_lost_callback(move |r, m| {
            DEVICE_LOST.store(true, std::sync::atomic::Ordering::Relaxed);
            eprintln!("bench: the GPU device was lost {:.1} s into the run ({r:?}: {m})", t0.elapsed().as_secs_f64());
        });
    }
    // `--photo-bench`: every path through photo mode's pipeline, at the depth
    // of field's heaviest (photo.rs `bench_params`), for its frame cost (A/B with `--no-dof`).
    if crate::photo::bench_requested() {
        renderer.photo_mode.set(Some(crate::photo::bench_params()));
        eprintln!("photo-bench: photo mode on every path ({:?}; depth of field {})", crate::photo::bench_params(), if crate::photo::dof_enabled() { "on" } else { "off (--no-dof)" });
        // the passes' own GPU time at each path's first camera, settled (with and without the depth of field).
        let mut costs = serde_json::Map::new();
        for seg in &segs {
            let cam = (seg.camera)(0, args.warmup + seg.frames);
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            let c = crate::photo::gpu_cost(&ctx, &renderer, attach, resolve, &targets.depth, &cam, 120);
            println!("photo-bench [{}] {w} x {h}: photo passes GPU {}", seg.name, c);
            costs.insert(seg.name.to_string(), c);
        }
        // and one saved photo at twice the size (the window's capture path, offscreen), when a photos folder is set.
        if std::env::var("EO_PHOTOS_DIR").is_ok() {
            let cam = (segs[0].camera)(0, args.warmup + segs[0].frames);
            match crate::photo::capture(&ctx, &renderer, &cam, (w, h), format, 2, serde_json::json!({ "bench": true })) {
                Ok(p) => println!("photo-bench: a 2x capture saved to {}", p.display()),
                Err(e) => println!("photo-bench: the 2x capture failed: {e:#}"),
            }
        }
        let dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(format!("photo-cost-{}.json", args.label.as_deref().unwrap_or("default"))), serde_json::to_string_pretty(&serde_json::Value::Object(costs))?)?;
    }
    let period_ns = ctx.queue.get_timestamp_period() as f64;
    let mut seg_reports = vec![];
    let mut budget_failures: Vec<String> = vec![];
    let mut max_failures: Vec<String> = vec![]; // hitch
    let measure_submissions = std::env::var_os("EO_METAL_FRAME_TIMES").as_deref() == Some(std::ffi::OsStr::new("1"));
    if measure_submissions && !cfg!(target_os = "macos") {
        anyhow::bail!("EO_METAL_FRAME_TIMES requires macOS and Metal");
    }
    let play_1080 = args.play_globals.is_some() && (w, h) == (1920, 1080);
    let (budget_ms, budget_source) = frame_budget(args.quality, play_1080, args.budget_ms);
    let budget_note = format!("[quality {}, budget {budget_ms} ms from {budget_source}]", args.quality.name());
    // the standard segments that ran (the budget line says "not run" when none did).
    let mut standard_ran: Vec<&str> = vec![];
    let cw = COUNTER_WORDS as u64 * 4;
    let mut kit_after_paths = vec![];
    let max_contention_retries: u32 = match std::env::var("EO_BENCH_IN_PROCESS_RETRY").as_deref() {
        Ok("0" | "false" | "FALSE" | "no") => 0,
        Ok(v) => v.parse::<u32>().unwrap_or(1).min(2),
        Err(_) => u32::from(eo_render::gpu_turn::active()),
    };
    for (k, seg) in segs.iter().enumerate() {
        let mut attempt = 0u32;
        loop {
        if hold_settle && k > 0 && attempt == 0 {
            eo_render::gpu_turn::pass(&ctx.device)?; // EO_GPU_GATE: another bench's path may run between two of ours
        }
        // camera positions along the path; with `Pace::Realtime` the
        // drive's camera follows the wall clock and frames are rendered back
        // to back, so more frames than positions are drawn (up to `total`).
        let path_frames = args.warmup + seg.frames;
        let (paced, realtime) = match args.perf.pace {
            crate::Pace::Realtime => (false, seg.paced),
            crate::Pace::Hz60 => (seg.paced, false),
            crate::Pace::All60 => (true, false),
            crate::Pace::None => (false, false),
        };
        let total = if realtime { path_frames * REALTIME_FRAME_CAP } else { path_frames };
        // a night, rain or fog path runs under its own hour and weather.
        let sky_restore = sky_shots::enter(&renderer, args, seg.name);
        // Settle at the path's start (the drive streams from there on).
        let start_cam = (seg.camera)(0, path_frames);
        let mut vd = view_bench::PathTrack::begin(&models, &props);
        let settle_ms = if hold_settle || k == 0 || attempt > 0 {
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &start_cam, 600.0)?
        } else {
            // Stream tiles, models, props and ambient outside the GPU gate, then take the turn
            // for RT scene builds and timed frames so concurrent A/B runs overlap their settles.
            let (stream_ms, _) = settle_p_mode(&ctx, &renderer, &world, &mut models, Some(&mut props), &start_cam, 600.0, false)?;
            eo_render::gpu_turn::take()?;
            stream_ms + settle_rt(&ctx, &renderer, &start_cam, 600.0)?
        };
        // the path's view clock is its camera time from here.
        vd.settled(&models, &props);
        let path_t0 = view_bench::clock();
        let streams = seg.streams;
        let mut vd_caps = view_bench::capture_frames(seg.name);
        // a ring of `TS_RING` sets, resolved per `TS_FRAMES` frames into one target.
        let chunks = total.div_ceil(TS_FRAMES);
        let ring = chunks.min(TS_RING);
        let qsets: Vec<wgpu::QuerySet> = if ctx.timestamps {
            (0..ring)
                .map(|_| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("frame-timestamps"), ty: wgpu::QueryType::Timestamp, count: QUERIES_PER_FRAME * TS_FRAMES as u32 }))
                .collect()
        } else {
            vec![]
        };
        // the props' own passes (cascade cull, casters, wires), a query set beside each.
        let pq = eo_render::props::QUERIES_PER_FRAME;
        let props_qsets: Vec<wgpu::QuerySet> = if ctx.timestamps && renderer.props.get().is_some() {
            (0..ring).map(|_| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("props-timestamps"), ty: wgpu::QueryType::Timestamp, count: pq * TS_FRAMES as u32 })).collect()
        } else {
            vec![]
        };
        // the lighting additions' passes, a query set beside each, only with one of them on
        // (all off, the frame records no lighting pass and the bench runs as before).
        let lq = eo_render::lighting::QUERIES_PER_FRAME;
        let lighting_qsets: Vec<wgpu::QuerySet> = if ctx.timestamps
            && (args.look.lighting.any()
                || args.look.virtual_shadow_maps
                || args.look.rt_shadows
                || args.look.sky.dof
                || args.look.sky.motion_blur
                || args.look.sky.cine_camera)
        {
            (0..ring).map(|_| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("lighting-timestamps"), ty: wgpu::QueryType::Timestamp, count: lq * TS_FRAMES as u32 })).collect()
        } else {
            vec![]
        };
        let (ts_stride, pr_stride, li_stride) = (ts_chunk_stride(QUERIES_PER_FRAME), ts_chunk_stride(pq), ts_chunk_stride(lq));
        let resolve_target = |label: &'static str, stride: u64, on: bool| {
            on.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: chunks.max(1) as u64 * stride, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }))
        };
        let ts_resolve = resolve_target("ts-resolve", ts_stride, !qsets.is_empty());
        let pr_resolve = resolve_target("props-ts-resolve", pr_stride, !props_qsets.is_empty());
        let li_resolve = resolve_target("lighting-ts-resolve", li_stride, !lighting_qsets.is_empty());
        // set `k` (frames k * TS_FRAMES ..) resolved into the targets, its ring slot free again.
        let resolve_chunk = |enc: &mut wgpu::CommandEncoder, k: usize| {
            if let Some(t) = &ts_resolve {
                enc.resolve_query_set(&qsets[k % ring], 0..QUERIES_PER_FRAME * TS_FRAMES as u32, t, k as u64 * ts_stride);
            }
            if let Some(t) = &pr_resolve {
                enc.resolve_query_set(&props_qsets[k % ring], 0..pq * TS_FRAMES as u32, t, k as u64 * pr_stride);
            }
            if let Some(t) = &li_resolve {
                enc.resolve_query_set(&lighting_qsets[k % ring], 0..lq * TS_FRAMES as u32, t, k as u64 * li_stride);
            }
        };
        let mut resolved = 0usize;
        let stats_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats-readback"),
            size: total as u64 * cw,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // shadow casters drawn per cascade (commands, triangles).
        let scw = eo_render::look::SHADOW_COUNTER_WORDS as u64 * 4;
        let shadow_stats_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow-stats-readback"),
            size: total as u64 * scw,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // the patch cull's counters per frame (drawn, in the frustum, land, occluded).
        let water_stats_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water-stats-readback"),
            size: total as u64 * 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let water_before = renderer.water.get().map(|w| w.stats());
        let mut cpu_ms = Vec::with_capacity(total);
        let mut encode_ms = Vec::with_capacity(total);
        let mut submit_ms = Vec::with_capacity(total);
        let mut pump_ms = Vec::with_capacity(total);
        let mut pump_bytes = Vec::with_capacity(total);
        let mut starts = Vec::with_capacity(total + 1);
        let mut subs: Vec<wgpu::SubmissionIndex> = Vec::with_capacity(total);
        // (fixed-slot lists) the slots issued per frame and the slots the lists hold (eo-render draw_ranges).
        let mut range_slots: Vec<(f64, f64)> = Vec::with_capacity(total);
        // per-frame breakdown, the thread's on-CPU time, and the wait for the frame two back.
        let mut traces: Vec<FrameRecord> = Vec::with_capacity(total);
        let mut warmup = args.warmup;
        let mut cam_last = 0;
        let mut animals: Vec<[u32; 4]> = vec![]; // the dogs and pigeons drawn, every `ANIMALS_EVERY`th frame after the warm-up
        let mut idle_ms = 0.0; // the last frame's wait for the GPU (prepay included)
        let bounds_before = renderer.bound_stats(); // (`--bounded-draws`) the bounded lists over this path (warm-up included)
        let counted_before = renderer.counts.as_ref().map(|c| c.stats()); // (the count emulation) its lists over this path, the same way
        // (`--dynamic-res`) Zero-stall 4-slot async timestamp readback ring feeding `observe_drs_gpu_ms`.
        // Strictly `None` (zero allocations / zero overhead) when DRS is off.
        struct DrsBenchSlot {
            resolve: wgpu::Buffer,
            readback: wgpu::Buffer,
            state: std::sync::Arc<std::sync::atomic::AtomicU8>, // 0 = free, 1 = mapping, 2 = ok, 3 = err
        }
        let drs_on = renderer.look.drs_active();
        if drs_on {
            renderer.set_drs_config(eo_render::drs::DrsConfig {
                target_fps: args.look.sky.drs_target_fps,
                min_scale: args.look.sky.drs_min_scale,
                ..Default::default()
            });
        }
        let mut drs_ring: Option<Vec<DrsBenchSlot>> = (drs_on && !qsets.is_empty()).then(|| {
            (0..4)
                .map(|_| DrsBenchSlot {
                    resolve: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("drs-bench-ts-resolve"),
                        size: 256,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    readback: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("drs-bench-ts-readback"),
                        size: 80,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    state: std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0)),
                })
                .collect()
        });
        #[cfg(target_os = "macos")]
        let mut metal = measure_submissions.then(submissions::Recorder::default);
        let mut drs_scales: Vec<f64> = Vec::new();
        let seg_start = Instant::now();
        for i in 0..total {
            let cam_i = if realtime { (seg_start.elapsed().as_secs_f64() / FRAME_PERIOD_S) as usize } else { i };
            if cam_i >= path_frames {
                break;
            }
            if realtime && cam_i < args.warmup {
                warmup = i + 1;
            }
            cam_last = cam_i;
            if paced {
                let due = seg_start + std::time::Duration::from_secs_f64(i as f64 * FRAME_PERIOD_S);
                let now = Instant::now();
                if due > now {
                    std::thread::sleep(due - now);
                }
            }
            // when the driver's submission spike is due, it is taken
            // here by tiny submissions, if the wait the last frame had can
            // absorb it (`eo_render::pace`). A prepay the GPU did not outlast
            // (the wait after it under PREPAY_FREE_WAIT_MS) is charged to this
            // frame's CPU time.
            #[cfg(target_os = "macos")]
            let metal_frame = metal.as_ref().map(|_| eo_render::pace::frame_timing::Capture::begin());
            let tpre = Instant::now();
            let prepay = if args.perf.submit_pacing && i >= 2 { eo_render::pace::prepay(&ctx.device, &ctx.queue, idle_ms) } else { Default::default() };
            let prepay_ms = tpre.elapsed().as_secs_f64() * 1e3;
            // Two frames in flight, as a double-buffered swapchain would allow.
            let tw = Instant::now();
            if i >= 2 {
                ctx.device
                    .poll(wgpu::PollType::Wait { submission_index: Some(subs[i - 2].clone()), timeout: None })
                    .map_err(|e| if DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed) { anyhow!("[{}] the GPU device was lost before frame {i} (see the line above): {e}", seg.name) } else { anyhow!("{e}") })?;
            }
            #[cfg(target_os = "macos")]
            if i >= 2 && let Some(recorder) = &mut metal {
                recorder.poll();
            }
            if let Some(slots) = drs_ring.as_mut() {
                let _ = ctx.device.poll(wgpu::PollType::Poll);
                for sl in slots.iter_mut() {
                    let st = sl.state.load(std::sync::atomic::Ordering::Acquire);
                    if st == 2 {
                        let gpu_ms = sl.readback.slice(..).get_mapped_range().ok().and_then(|view| {
                            let ts: &[u64] = bytemuck::cast_slice(&view);
                            (ts.len() >= 10 && ts[9] >= ts[0] && ts[0] != 0)
                                .then(|| (ts[9] - ts[0]) as f64 * period_ns / 1e6)
                        });
                        sl.readback.unmap();
                        sl.state.store(0, std::sync::atomic::Ordering::Release);
                        if let Some(ms) = gpu_ms {
                            renderer.observe_drs_gpu_ms(ms);
                        }
                    } else if st == 3 {
                        sl.state.store(0, std::sync::atomic::Ordering::Release);
                    }
                }
            }
            let wait_ms = tw.elapsed().as_secs_f64() * 1e3;
            let overran = prepay.submissions > 0 && wait_ms < PREPAY_FREE_WAIT_MS;
            let charged_ms = if overran { prepay_ms } else { 0.0 };
            idle_ms = if overran { wait_ms } else { prepay_ms + wait_ms };
            let alloc: Option<(u32, u64)> = None;
            hitch::take();
            let c0 = hitch::thread_cycles();
            let t0 = Instant::now();
            starts.push(t0);
            let cam = (seg.camera)(cam_i, path_frames);
            renderer.observe_view(&cam, Some(path_t0 + cam_i as f64 * FRAME_PERIOD_S)); // camera time
            // Streaming on the render thread: queue arrivals, write <= the upload budget.
            let mut pf = if streams {
                models.set_camera(cam.eye);
                models.pump(&ctx, &renderer, &world, &cam)?
            } else {
                Default::default()
            };
            if !streams && !props.on {
                pf.bytes = renderer.cc0.pump_virtual(&ctx.queue, args.upload_budget).0;
            }
            // with the realtime drive the simulation advances by the wall time of the last frame.
            let sim_dt = if realtime { starts.len().checked_sub(2).map(|k| (t0 - starts[k]).as_secs_f64()).unwrap_or(FRAME_PERIOD_S).min(0.1) } else { FRAME_PERIOD_S };
            if props.on {
                // tiles, lamps on the simulation clock, the parked cars to the agent renderer.
                hitch::timed(hitch::Phase::PropsPump, || props.pump(&ctx, &renderer, &mut models.uploads, cam.eye, Some(agents.sim_time), sim_dt)); // timed
                if !streams {
                    let _s = hitch::span(hitch::Phase::Uploads); // timed
                    let (uploads, _) = models.uploads.pump(&renderer, &ctx.queue);
                    if eo_render::virtual_texture::enabled() { pf.bytes = uploads.bytes; }
                }
                agents.parked = hitch::timed(hitch::Phase::ParkedAgents, || props.parked_agents(agents.lib.as_deref(), cam.eye).to_vec()); // timed
            }
            agents.driver_eye = Some(cam.eye);
            hitch::timed(hitch::Phase::Agents, || agents.pump(&ctx, &renderer, crate::agents::AgentRuntime::focus_of(cam.eye, cam.forward()), sim_dt)); // agents (counted in the pump)
            audio.frame(crate::audio::FrameIn::camera(&cam, sim_dt, &mut agents, &renderer, &world.elevation)); // audio (counted in the pump)
            if cam_i >= args.warmup && i % ANIMALS_EVERY == 0 {
                animals.push(agents.animals_drawn(cam.eye, ANIMALS_NEAR_M));
            }
            let tp = Instant::now();
            if let Some(w) = renderer.water.get() {
                w.set_time(cam_i as f64 * FRAME_PERIOD_S); // the sea's clock follows the path's
            }
            hitch::timed(hitch::Phase::CameraUpdate, || renderer.update(&ctx.queue, &cam));
            let enc_span = hitch::span(hitch::Phase::Encode);
            #[cfg(target_os = "macos")]
            if let Some(p) = &metal_frame { p.begin_encoder(); }
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            let slot = (!qsets.is_empty()).then(|| (i / TS_FRAMES) % ring);
            let ts = slot.map(|k| (&qsets[k], QUERIES_PER_FRAME * (i % TS_FRAMES) as u32));
            if let Some(p) = renderer.props.get() {
                p.set_timestamps(slot.filter(|_| !props_qsets.is_empty()).map(|k| (props_qsets[k].clone(), pq * (i % TS_FRAMES) as u32)));
            }
            if !lighting_qsets.is_empty() {
                renderer.set_lighting_timestamps(slot.map(|k| (lighting_qsets[k].clone(), lq * (i % TS_FRAMES) as u32)));
            }
            renderer.arm_split_finish(); // (`--split-finish`; off: nothing) its parts finish on workers
            renderer.encode(&mut enc, attach, resolve, &targets.depth, ts);
            if let Some(smoke) = &lab_smoke {
                smoke.encode(&ctx, &mut enc, &color_view, &cam, &renderer.look.frame(),
                    crate::shader_lab::center(), cam_i as f32 * FRAME_PERIOD_S as f32, 1.2, None);
            }
            enc.copy_buffer_to_buffer(renderer.counter_buffer(), 0, &stats_buf, i as u64 * cw, cw);
            enc.copy_buffer_to_buffer(renderer.look.shadow_counter_buffer(), 0, &shadow_stats_buf, i as u64 * scw, scw);
            if let Some(w) = renderer.water.get().filter(|_| renderer.water_active()) {
                enc.copy_buffer_to_buffer(w.counter_buffer(), 0, &water_stats_buf, i as u64 * 16, 16); // water
            }
            // a set is resolved once its last frame has finished on the GPU (the
            // wait above for frame i - 2), in the next set's second frame. On Metal
            // a resolve right behind a frame (in its command buffer or the next)
            // reads that frame's last end-of-pass timestamp before the GPU writes
            // it, and the frame went untimed (its total the wall interval).
            if i % TS_FRAMES == 1 && i > TS_FRAMES && slot.is_some() {
                resolve_chunk(&mut enc, i / TS_FRAMES - 1); // its frames are all done: resolve, free the slot
                resolved = i / TS_FRAMES;
            }
            let drs_pending_slot = if i >= 2 {
                drs_ring.as_mut().and_then(|slots| {
                    let idx = slots.iter().position(|sl| sl.state.load(std::sync::atomic::Ordering::Acquire) == 0)?;
                    let prev = i - 2;
                    let prev_qs = (prev / TS_FRAMES) % ring;
                    let prev_base = QUERIES_PER_FRAME * (prev % TS_FRAMES) as u32;
                    enc.resolve_query_set(&qsets[prev_qs], prev_base..prev_base + 10, &slots[idx].resolve, 0);
                    enc.copy_buffer_to_buffer(&slots[idx].resolve, 0, &slots[idx].readback, 0, 80);
                    Some(idx)
                })
            } else {
                None
            };
            drop(enc_span);
            if let Some((issued, slots)) = renderer.draw_range_stats() {
                range_slots.push((issued as f64, slots as f64));
            }
            let cmds = hitch::timed(hitch::Phase::Finish, || renderer.finish_frame(enc)); // (and the parts' workers)
            let t1 = Instant::now();
            #[cfg(target_os = "macos")]
            if let Some(p) = &metal_frame { p.begin_main_submit(); }
            subs.push(hitch::timed(hitch::Phase::Submit, || eo_render::pace::submit(&ctx.queue, cmds))); // counted
            #[cfg(target_os = "macos")]
            if let Some(p) = &metal_frame { p.end_main_submit(); }
            if let (Some(slots), Some(idx)) = (drs_ring.as_mut(), drs_pending_slot) {
                slots[idx].state.store(1, std::sync::atomic::Ordering::Release);
                let st = std::sync::Arc::clone(&slots[idx].state);
                slots[idx].readback.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                    st.store(if res.is_ok() { 2 } else { 3 }, std::sync::atomic::Ordering::Release);
                });
            }
            if drs_on && i >= warmup {
                drs_scales.push(renderer.drs_scale() as f64);
            }
            let t2 = Instant::now();
            let c1 = hitch::thread_cycles();
            #[cfg(target_os = "macos")]
            if let (Some(recorder), Some(frame)) = (&mut metal, metal_frame) {
                recorder.submit(frame);
            }
            traces.push(FrameRecord { trace: hitch::take(), on_cpu_ms: hitch::on_cpu_ms(c0, c1), wait_ms, alloc, prepay: (prepay, prepay_ms, charged_ms) }); // + prepay
            pump_ms.push((tp - t0).as_secs_f64() * 1e3);
            pump_bytes.push(pf.bytes as f64);
            encode_ms.push((t1 - tp).as_secs_f64() * 1e3);
            submit_ms.push((t2 - t1).as_secs_f64() * 1e3);
            let cpu_work_ms = (t2 - t0).as_secs_f64() * 1e3 + charged_ms;
            cpu_ms.push(cpu_work_ms);
            if drs_on {
                renderer.observe_drs_cpu_ms(cpu_work_ms);
            }
            // what is on screen at a lower level than its zone wants (outside the frame's timing).
            vd.frame(&world, &models, &cam, cam_i as f64 * FRAME_PERIOD_S * 1e3, pf.bytes, cam_i >= args.warmup);
            if vd_caps.first().is_some_and(|&f| cam_i >= f) {
                let f = vd_caps.remove(0);
                let dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
                std::fs::create_dir_all(&dir)?;
                let p = dir.join(format!("capture-vd-{}-{}-f{f}.png", args.label.as_deref().unwrap_or("default"), seg.name));
                let c = (seg.camera)(f, path_frames);
                renderer.observe_view(&c, Some(path_t0 + f as f64 * FRAME_PERIOD_S));
                capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &c, &p)?;
                println!("wrote {} (path frame {f}, drawn at frame {cam_i}: the streaming state of that moment)", p.display());
            }
        }
        if !qsets.is_empty() && resolved < cpu_ms.len().div_ceil(TS_FRAMES) {
            // the sets the loop left (the last, partly used, and the one before it
            // if the path ended within a frame of the last one's start), once
            // every frame has finished on the GPU, as above.
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            for k in resolved..cpu_ms.len().div_ceil(TS_FRAMES) {
                resolve_chunk(&mut enc, k);
            }
            eo_render::pace::submit(&ctx.queue, [enc.finish()]); // counted
        }
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
        starts.push(Instant::now());
        view_bench::set_clock(path_t0 + cam_last as f64 * FRAME_PERIOD_S);
        let vd_json = vd.finish(&models, &props, args.perf.view_detail.enabled);
        sky_shots::leave(&renderer, sky_restore); // sky
        if let Some(p) = renderer.props.get() {
            p.set_timestamps(None);
        }
        renderer.set_lighting_timestamps(None); // the path's sets are dropped with it
        // frames actually drawn (realtime: as many as the clock allowed).
        let total = cpu_ms.len();
        // the props' own passes, per measured frame.
        let (mut pr_cull, mut pr_casters, mut pr_wires) = (vec![], vec![], vec![]);
        if let Some(target) = &pr_resolve {
            let ts = read_resolved(&ctx, target, total.div_ceil(TS_FRAMES), pq, pr_stride)?;
            let ms = |a: u64, b: u64| if b >= a { (b - a) as f64 * period_ns / 1e6 } else { 0.0 };
            for i in warmup.min(total)..total {
                let b = i * pq as usize;
                if b + 5 < ts.len() {
                    pr_cull.push(ms(ts[b], ts[b + 1]));
                    pr_casters.push(ms(ts[b + 2], ts[b + 3]));
                    pr_wires.push(ms(ts[b + 4], ts[b + 5]));
                }
            }
        }
        // the lighting additions' passes, per measured frame (empty spans for those off).
        let mut li_passes: Vec<Vec<f64>> = vec![vec![]; eo_render::lighting::PASSES.len()];
        let lighting_ticks = li_resolve.as_ref().map(|target| read_resolved(&ctx, target, total.div_ceil(TS_FRAMES), lq, li_stride)).transpose()?;
        if let Some(ts) = &lighting_ticks {
            let ms = |a: u64, b: u64| if b >= a { (b - a) as f64 * period_ns / 1e6 } else { 0.0 };
            for i in warmup.min(total)..total {
                let b = i * lq as usize;
                if b + lq as usize <= ts.len() {
                    for (k, (_, q)) in eo_render::lighting::PASSES.iter().enumerate() {
                        li_passes[k].push(ms(ts[b + *q as usize], ts[b + *q as usize + 1]));
                    }
                }
            }
        }
        let mut lighting_passes = serde_json::Map::new();
        lighting_passes.insert("on".into(), json!(!lighting_qsets.is_empty()));
        for (k, (name, _)) in eo_render::lighting::PASSES.iter().enumerate() {
            lighting_passes.insert((*name).into(), summary(&li_passes[k]));
        }
        if realtime {
            println!(
                "\n[{}] realtime: {total} frames drawn ({warmup} warm-up) over {:.1} s of wall time for {path_frames} camera positions (last {cam_last}); frames rendered back to back",
                seg.name,
                seg_start.elapsed().as_secs_f64()
            );
        }
        // From here on `args.warmup` is this segment's warm-up frame count.
        let args = &Args { warmup, ..args.clone() };
        let interval_ms: Vec<f64> = (warmup..total).map(|i| (starts[i + 1] - starts[i]).as_secs_f64() * 1e3).collect();
        let stats_bytes = read_mapped(&ctx, &stats_buf)?;
        let stats: Vec<u32> = eo_render::scene::cast_u32(&stats_bytes);
        let word = |i: usize, k: usize| stats[i * COUNTER_WORDS + k] as f64;
        let range = args.warmup..total;
        let (drawn_objects, city_counts) = city_lists::report(&stats, range.clone(), measure_submissions);
        // what the frustum + LOD pass would draw, and the early pass's share.
        let frustum_objects: Vec<f64> = range.clone().map(|i| word(i, 11)).collect();
        let frustum_tris: Vec<f64> = range.clone().map(|i| word(i, 12)).collect();
        let early_objects: Vec<f64> = range.clone().map(|i| word(i, 13)).collect();
        let late_new_objects: Vec<f64> = range.clone().map(|i| word(i, 10)).collect();
        let occluded_objects: Vec<f64> = range.clone().map(|i| word(i, 14)).collect();
        let drawn_blend: Vec<f64> = range.clone().map(|i| word(i, 1)).collect();
        let drawn_tris: Vec<f64> = range.clone().map(|i| word(i, 2)).collect();
        let model_parts: Vec<f64> = range.clone().map(|i| word(i, 3)).collect();
        let model_tris: Vec<f64> = range.clone().map(|i| word(i, 4)).collect();
        let standins: Vec<f64> = range.clone().map(|i| word(i, 5)).collect();
        let kit_objs: Vec<f64> = range.clone().map(|i| word(i, 6)).collect();
        let kit_tris: Vec<f64> = range.clone().map(|i| word(i, 7)).collect();
        let street_objs: Vec<f64> = range.clone().map(|i| word(i, 8)).collect();
        let street_tris: Vec<f64> = range.clone().map(|i| word(i, 9)).collect();
        let structure_tris: Vec<f64> = range.clone().map(|i| word(i, 15)).collect(); // the grade-separated roads (0 without them)
        let sstats: Vec<u32> = eo_render::scene::cast_u32(&read_mapped(&ctx, &shadow_stats_buf)?);
        let sw = eo_render::look::SHADOW_COUNTER_WORDS;
        let shadow_cmds: Vec<f64> = range.clone().map(|i| (0..3).map(|c| sstats[i * sw + c] as f64).sum()).collect();
        let shadow_tris: Vec<f64> = range.clone().map(|i| (3..6).map(|c| sstats[i * sw + c] as f64).sum()).collect();
        // patches drawn / in the frustum / culled as land / occluded per frame.
        let wstats: Vec<u32> = eo_render::scene::cast_u32(&read_mapped(&ctx, &water_stats_buf)?);
        let water_patch = |k: usize| -> Vec<f64> { range.clone().map(|i| wstats[i * 4 + k] as f64).collect() };
        let (water_drawn, water_frustum, water_land, water_occluded) = (water_patch(0), water_patch(1), water_patch(2), water_patch(3));
        let water_frames = renderer.water.get().map(|w| w.stats()).zip(water_before).map(|(a, b)| (a.frames - b.frames, a.fft_frames - b.fft_frames, a.copy_frames - b.copy_frames, a.fogged_frames - b.fogged_frames));

        let mut gpu = json!(null);
        let mut gpu_serial = json!(null);
        let mut gpu_total_ms = vec![];
        let (mut cull, mut draw) = (vec![], vec![]);
        let (mut sh_cull, mut sh_draw, mut post) = (vec![], vec![], vec![]);
        let mut ao_pass = vec![]; // surfaces
        let mut probe_pass = vec![]; // facade
        let mut sky_passes: [Vec<f64>; 6] = Default::default(); // the sky passes, then the cloud-shadow map
        let (mut water_fft, mut water_copy, mut water_pass) = (vec![], vec![], vec![]); // water
        let mut measured_water_gaps = Vec::new();
        let (mut water_ppr, mut scene_meter, mut wire_overlay) = (vec![], vec![], vec![]); // the gap's projected-reflection pass, the scene meter, the bridges' wire overlay
        // each pass's serial share: its end minus the previous pass's end in the frame's
        // order (Apple GPUs start a pass's clock while earlier passes still run, so
        // begin-to-end windows overlap; the serial shares add up to the frame).
        let mut serial: Vec<Vec<f64>> = vec![vec![]; SERIAL.len()];
        let mut water_detail = [const { Vec::new() }; LATE_TO_WATER.len()];
        let (mut occ_ms, mut late_draw, mut early_draw) = (vec![], vec![], vec![]); // occlusion
        if let Some(target) = &ts_resolve {
            let ts = read_resolved(&ctx, target, total.div_ceil(TS_FRAMES), QUERIES_PER_FRAME, ts_stride)?;
            let ms = |a: u64, b: u64| b.wrapping_sub(a) as f64 * period_ns / 1e6;
            let (qo, ql) = (eo_render::Q_OCCLUSION as usize, eo_render::Q_LATE_DRAW as usize); // occlusion
            // the frames with timestamps (a realtime path may draw more than its sets time).
            let timed = total.min(ts.len() / QUERIES_PER_FRAME as usize);
            for i in args.warmup..timed {
                let b = i * QUERIES_PER_FRAME as usize;
                cull.push(ms(ts[b], ts[b + 1]));
                // the city is the early pass + the late pass.
                early_draw.push(ms(ts[b + 2], ts[b + 3]));
                late_draw.push(ms(ts[b + ql], ts[b + ql + 1]));
                occ_ms.push(ms(ts[b + qo], ts[b + qo + 1]));
                draw.push(ms(ts[b + 2], ts[b + 3]) + ms(ts[b + ql], ts[b + ql + 1]));
                sh_cull.push(ms(ts[b + 4], ts[b + 5]));
                sh_draw.push(ms(ts[b + 6], ts[b + 7]));
                post.push(ms(ts[b + 8], ts[b + 9]));
                ao_pass.push(ms(ts[b + 10], ts[b + 11])); // occlusion + bounce (before post)
                let qp = eo_render::Q_PROBE as usize; // the scene probe's face (+ fill on a capture's last face)
                probe_pass.push(ms(ts[b + qp], ts[b + qp + 1]));
                // lights, fx (rain, luminaires, velocity), volume, resolve, bloom.
                for (k, q) in [eo_render::sky::Q_SKY_LIGHTS, eo_render::sky::Q_SKY_FX, eo_render::sky::Q_SKY_VOLUME, eo_render::sky::Q_SKY_RESOLVE, eo_render::sky::Q_SKY_BLOOM, eo_render::sky::Q_CLOUD_SHADOW].iter().enumerate() {
                    sky_passes[k].push(ms(ts[b + *q as usize], ts[b + *q as usize + 1]));
                }
                // FFT (+ plain cull), the copy (the gap before the water pass), the water pass (+ the glass after the water).
                let (qf, qw) = (eo_render::Q_WATER_FFT as usize, eo_render::Q_WATER as usize);
                water_fft.push(ms(ts[b + qf], ts[b + qf + 1]));
                // Optional passes can have an unwritten (zero) timestamp, or
                // overlap on tile GPUs. Neither gives a measured serial gap.
                let gap_start = ts[b + qf + 1];
                let gap_end = ts[b + qw];
                water_copy.push((ts[b] != 0 && ts[b] <= gap_start && gap_start <= gap_end && gap_end <= ts[b + 9]).then(|| ms(gap_start, gap_end)));
                let (qr, qm) = (eo_render::Q_WATER_PPR as usize, eo_render::Q_SCENE_METER as usize);
                water_ppr.push(ms(ts[b + qr], ts[b + qr + 1]));
                scene_meter.push(ms(ts[b + qm], ts[b + qm + 1]));
                let qwo = eo_render::Q_WIRE_OVERLAY as usize;
                wire_overlay.push(ms(ts[b + qwo], ts[b + qwo + 1]));
                water_pass.push(ms(ts[b + qw], ts[b + qw + 1]));
                // Frame order: cull, shadow cull, shadow depth, city (early), pyramid + late cull, city (late) + sky, AO, post.
                // A post end before the cull begin (a timestamp the GPU did not write; seen on
                // Metal) leaves the frame untimed (NaN): its total is its wall interval.
                gpu_total_ms.push(if ts[b + 9] >= ts[b] { ms(ts[b], ts[b + 9]) } else { f64::NAN });
                let mut prev = ts[b];
                for (k, &(_, q)) in SERIAL.iter().enumerate() {
                    let end = ts[b + q as usize + 1];
                    // (a pass that ended before the one before it counts 0)
                    let d = if end.wrapping_sub(prev) as i64 > 0 { ms(prev, end) } else { 0.0 };
                    serial[k].push(d);
                    prev = prev.max(end);
                    if q == eo_render::Q_LATE_DRAW
                        && let Some(lights) = lighting_ticks.as_ref().and_then(|ticks| ticks.get(i * lq as usize..))
                        && let Some(parts) = late_to_water(prev, lights, &ts[b..])
                    {
                        for (values, ticks) in water_detail.iter_mut().zip(parts) {
                            values.push(ms(0, ticks));
                        }
                    }
                }
            }
            measured_water_gaps.extend(water_copy.iter().flatten().copied());
            let probe_json = {
                let p = renderer.probe.stats(); // facade
                json!({ "captures": p.captures, "faces": p.faces, "transfer": p.transfer, "frames_per_capture": p.last_capture_frames, "look_transfer_in_use": renderer.look.transfer(), "face_count_passes": p.count_passes, "face_count_waits": p.count_waits, "faces_without_count": p.uncounted_faces })
            };
            let serial_json: serde_json::Map<String, serde_json::Value> = SERIAL.iter().zip(&serial).map(|((n, _), v)| (n.to_string(), json!(percentile(v, 50.0)))).collect();
            println!("  GPU serial shares (median ms, end minus the previous pass's end): {}", SERIAL.iter().zip(&serial).map(|((n, _), v)| format!("{n} {:.2}", percentile(v, 50.0))).collect::<Vec<_>>().join(", "));
            gpu_serial = json!(serial_json);
            gpu = json!({
                "frame_ms_cull_begin_to_post_end": summary(&gpu_total_ms.iter().copied().filter(|g| g.is_finite()).collect::<Vec<_>>()),
                "frames_untimed (timestamps out of order)": gpu_total_ms.iter().filter(|g| !g.is_finite()).count(),
                "cull_pass_ms (lod + cull dispatches)": summary(&cull),
                "draw_pass_ms (city + sky into HDR)": summary(&draw),
                "occlusion_early_draw_ms": summary(&early_draw),
                "occlusion_pyramid_and_late_cull_ms": summary(&occ_ms),
                "occlusion_late_draw_ms (late opaque + sky + glass)": summary(&late_draw),
                "shadow_cull_pass_ms": summary(&sh_cull),
                "shadow_depth_passes_ms (3 cascades)": summary(&sh_draw),
                "post_pass_ms (tone map, grade, finish)": summary(&post),
                "ao_pass_ms (surfaces: occlusion + bounce, half resolution)": summary(&ao_pass),
                "probe_pass_ms (facade: scene probe face cull + draw, fill/levels on a capture's last face; 0 when idle)": summary(&probe_pass),
                "probe": probe_json,
                // sky
                "sky_lights_pass_ms (gather + clusters)": summary(&sky_passes[0]),
                "sky_fx_pass_ms (luminaires, rain, agent velocity)": summary(&sky_passes[1]),
                "sky_volume_pass_ms (shafts, marine layer, clouds; half resolution)": summary(&sky_passes[2]),
                "sky_resolve_pass_ms (volume composite + TAA)": summary(&sky_passes[3]),
                "sky_bloom_pass_ms": summary(&sky_passes[4]),
                "sky_cloud_shadow_pass_ms (the cloud-shadow map)": summary(&sky_passes[5]),
                "sky": sky_shots::describe(&renderer),
                // water
                "water_fft_pass_ms (FFT when water was seen lately, + the patch cull without occlusion)": summary(&water_fft),
                "water_copy_ms (the frame copy: the gap before the water pass)": summary(&measured_water_gaps),
                "water_copy_frames_unmeasured": water_copy.iter().filter(|v| v.is_none()).count(),
                "water_ppr_pass_ms (the projected reflection, inside that gap)": summary(&water_ppr),
                "scene_meter_pass_ms (the reflected-light meter's histogram, before post)": summary(&scene_meter),
                "wire_overlay_pass_ms (the bridges' wires over the resolved frame, before the scene meter)": summary(&wire_overlay),
                "water_pass_ms (the sea, then the glass drawn after it)": summary(&water_pass),
                "shadow_casters_drawn_per_frame (3 cascades summed)": summary(&shadow_cmds),
                "shadow_triangles_drawn_per_frame (3 cascades summed)": summary(&shadow_tris),
            });
        }
        // Whole frame = CPU (streaming pump + encode + submit) + GPU (cull
        // begin -> draw end), summed per frame as if nothing overlapped.
        let cpu_meas = &cpu_ms[args.warmup..];
        let frame_total: Vec<f64> =
            if gpu_total_ms.is_empty() { interval_ms.clone() } else { cpu_meas.iter().zip(&gpu_total_ms).zip(&interval_ms).map(|((c, g), w)| if g.is_finite() { c + g } else { *w }).collect() };
        let (tot_med, tot_p95, tot_max) = (percentile(&frame_total, 50.0), percentile(&frame_total, 95.0), percentile(&frame_total, 100.0));
        let fully_timed = complete_gpu_timings(&gpu_total_ms, cpu_meas.len());
        let unverified = play_1080 && !fully_timed;
        let verdict = |v: f64| if unverified || !v.is_finite() || v >= budget_ms { "FAIL" } else { "PASS" };
        let enc_m = &encode_ms[args.warmup..];
        let sub_m = &submit_ms[args.warmup..];
        let pump_m = &pump_ms[args.warmup..];
        let pump_b = &pump_bytes[args.warmup..];
        let worst = frame_total.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(k, _)| k).unwrap_or(0);
        let budget = json!({
            "budget_ms": budget_ms,
            "budget_source": budget_source,
            "complete_gpu_timings": fully_timed,
            "frame_total_definition": if gpu_total_ms.is_empty() { "wall interval (no timestamps)" } else { "CPU (streaming pump + encode + submit) + GPU cull-begin..draw-end, summed per frame" },
            "frame_total_ms": summary(&frame_total),
            "median_verdict": verdict(tot_med),
            "p95_verdict": verdict(tot_p95),
            "max_verdict": verdict(tot_max),
            "headroom_ms_at_median": budget_ms - tot_med,
            "headroom_ms_at_p95": budget_ms - tot_p95,
            "worst_frame": {
                "frame": worst + args.warmup,
                "total_ms": frame_total.get(worst),
                "cpu_pump_ms": pump_m.get(worst),
                "cpu_encode_ms": enc_m.get(worst),
                "cpu_submit_ms": sub_m.get(worst),
                "gpu_ms": gpu_total_ms.get(worst),
                "upload_bytes": pump_b.get(worst),
            },
            "used_split_ms_median": {
                "gpu_culling": percentile(&cull, 50.0),
                "gpu_draw": percentile(&draw, 50.0),
                "gpu_shadow_cull": percentile(&sh_cull, 50.0),
                "gpu_shadow_depth": percentile(&sh_draw, 50.0),
                "gpu_post": percentile(&post, 50.0),
                "cpu_streaming_pump": percentile(pump_m, 50.0),
                "cpu_encode": percentile(enc_m, 50.0),
                "cpu_submit": percentile(sub_m, 50.0),
            },
            "used_split_ms_p95": {
                "gpu_culling": percentile(&cull, 95.0),
                "gpu_draw": percentile(&draw, 95.0),
                "gpu_shadow_cull": percentile(&sh_cull, 95.0),
                "gpu_shadow_depth": percentile(&sh_draw, 95.0),
                "gpu_post": percentile(&post, 95.0),
                "cpu_streaming_pump": percentile(pump_m, 95.0),
                "cpu_encode": percentile(enc_m, 95.0),
                "cpu_submit": percentile(sub_m, 95.0),
            },
        });
        println!(
            "\n[{}] BUDGET {budget_ms} ms (quality {}): frame total median {tot_med:.3} [{}]  p95 {tot_p95:.3} [{}]  MAX {tot_max:.3} [{}]\n    split (median ms): GPU cull {:.3}, GPU draw {:.3}, CPU pump {:.3}, CPU encode {:.3}, CPU submit {:.3}; uploads/frame median {:.0} B, max {:.0} B",
            seg.name,
            args.quality.name(),
            verdict(tot_med),
            verdict(tot_p95),
            verdict(tot_max),
            percentile(&cull, 50.0),
            percentile(&draw, 50.0),
            percentile(pump_m, 50.0),
            percentile(enc_m, 50.0),
            percentile(sub_m, 50.0),
            percentile(pump_b, 50.0),
            percentile(pump_b, 100.0),
        );
        audio.segment_report(seg.name, warmup); // audio
        if animals.iter().any(|n| n[0] + n[2] > 0) {
            let most = |k: usize| animals.iter().map(|n| n[k]).max().unwrap_or(0);
            let share = |k: usize| 100.0 * animals.iter().filter(|n| n[k] > 0).count() as f64 / animals.len().max(1) as f64;
            println!(
                "    animals drawn (every {ANIMALS_EVERY}th frame): dogs at most {} ({} within {ANIMALS_NEAR_M} m, one or more near in {:.0} % of frames); pigeons at most {} ({} within {ANIMALS_NEAR_M} m, {:.0} %)",
                most(0), most(1), share(1), most(2), most(3), share(3)
            );
        }
        println!(
            "    look (median / p95 ms): shadow cull {:.3} / {:.3}, shadow depth (3 cascades) {:.3} / {:.3}, ao {:.3} / {:.3}, probe {:.3} / {:.3} max {:.3}, post {:.3} / {:.3}; shadow casters {:.0}, shadow triangles {:.2} M",
            percentile(&sh_cull, 50.0),
            percentile(&sh_cull, 95.0),
            percentile(&sh_draw, 50.0),
            percentile(&sh_draw, 95.0),
            percentile(&ao_pass, 50.0),
            percentile(&ao_pass, 95.0),
            percentile(&probe_pass, 50.0),
            percentile(&probe_pass, 95.0),
            percentile(&probe_pass, 100.0),
            percentile(&post, 50.0),
            percentile(&post, 95.0),
            percentile(&shadow_cmds, 50.0),
            percentile(&shadow_tris, 50.0) / 1e6,
        );
        // sky
        if !sky_passes[0].is_empty() {
            println!(
                "    sky (median / p95 ms): lights {:.3} / {:.3}, fx {:.3} / {:.3}, volume {:.3} / {:.3}, resolve {:.3} / {:.3}, bloom {:.3} / {:.3}, cloud shadow {:.3} / {:.3}",
                percentile(&sky_passes[0], 50.0),
                percentile(&sky_passes[0], 95.0),
                percentile(&sky_passes[1], 50.0),
                percentile(&sky_passes[1], 95.0),
                percentile(&sky_passes[2], 50.0),
                percentile(&sky_passes[2], 95.0),
                percentile(&sky_passes[3], 50.0),
                percentile(&sky_passes[3], 95.0),
                percentile(&sky_passes[4], 50.0),
                percentile(&sky_passes[4], 95.0),
                percentile(&sky_passes[5], 50.0),
                percentile(&sky_passes[5], 95.0),
            );
        }
        // water
        println!(
            "    water {}: patches drawn median {:.0} / p95 {:.0} (in frustum {:.0}, land {:.0}, occluded {:.0}); FFT {:.3} / {:.3}, copy {:.3} / {:.3}, water pass (+ glass) {:.3} / {:.3} ms (median / p95); FFT ran {} and the copy {} of {} frames, {} wholly past the fog (not drawn)",
            if renderer.water_active() { "ON" } else { "OFF" },
            percentile(&water_drawn, 50.0),
            percentile(&water_drawn, 95.0),
            percentile(&water_frustum, 50.0),
            percentile(&water_land, 50.0),
            percentile(&water_occluded, 50.0),
            percentile(&water_fft, 50.0),
            percentile(&water_fft, 95.0),
            percentile(&measured_water_gaps, 50.0),
            percentile(&measured_water_gaps, 95.0),
            percentile(&water_pass, 50.0),
            percentile(&water_pass, 95.0),
            water_frames.map(|f| f.1).unwrap_or(0),
            water_frames.map(|f| f.2).unwrap_or(0),
            water_frames.map(|f| f.0).unwrap_or(0),
            water_frames.map(|f| f.3).unwrap_or(0),
        );
        // what the frustum alone would draw, and what was drawn.
        println!(
            "    occlusion {}: objects in frustum median {:.0} -> drawn {:.0} (early {:.0} + late new {:.0}; occluded {:.0}); triangles in frustum {:.2} M -> drawn {:.2} M; GPU early draw {:.3}, pyramid + late cull {:.3}, late draw {:.3} ms (medians)",
            if renderer.occlusion_on() { "ON" } else { "OFF" },
            percentile(&frustum_objects, 50.0),
            percentile(&drawn_objects, 50.0),
            percentile(&early_objects, 50.0),
            percentile(&late_new_objects, 50.0),
            percentile(&occluded_objects, 50.0),
            percentile(&frustum_tris, 50.0) / 1e6,
            percentile(&drawn_tris, 50.0) / 1e6,
            percentile(&early_draw, 50.0),
            percentile(&occ_ms, 50.0),
            percentile(&late_draw, 50.0),
        );
        // the props' own GPU passes.
        if !pr_cull.is_empty() {
            println!(
                "    props (median / p95 / max ms): cascade cull {:.3} / {:.3} / {:.3}, casters {:.3} / {:.3} / {:.3}, wires {:.3} / {:.3} / {:.3} (props camera cull: inside pyramid + late cull; props draw: inside late draw)",
                percentile(&pr_cull, 50.0),
                percentile(&pr_cull, 95.0),
                percentile(&pr_cull, 100.0),
                percentile(&pr_casters, 50.0),
                percentile(&pr_casters, 95.0),
                percentile(&pr_casters, 100.0),
                percentile(&pr_wires, 50.0),
                percentile(&pr_wires, 95.0),
                percentile(&pr_wires, 100.0),
            );
        }
        // every frame over the budget, and the worst frames, with where the time went.
        let meas = &traces[args.warmup..];
        let gpu_parts = |k: usize| -> Vec<(&'static str, f64)> {
            if cull.is_empty() {
                return vec![];
            }
            let mut v = vec![
                ("gpu_cull", cull[k]),
                ("gpu_early_draw", early_draw[k]),
                ("gpu_shadow_cull", sh_cull[k]),
                ("gpu_shadow_depth", sh_draw[k]),
                ("gpu_pyramid_late_cull", occ_ms[k]),
                ("gpu_late_draw", late_draw[k]),
                ("gpu_ao", ao_pass[k]),
                ("gpu_post", post[k]),
                ("gpu_water_fft", water_fft[k]), // water
                ("gpu_water_ppr", water_ppr[k]),
                ("gpu_scene_meter", scene_meter[k]),
                ("gpu_wire_overlay", wire_overlay[k]),
                ("gpu_water_and_glass", water_pass[k]),
                // every timed pass of the frame, and what no pass accounts for
                ("gpu_probe", probe_pass[k]),
                ("gpu_sky_lights", sky_passes[0][k]),
                ("gpu_sky_fx", sky_passes[1][k]),
                ("gpu_sky_volume", sky_passes[2][k]),
                ("gpu_sky_resolve", sky_passes[3][k]),
                ("gpu_sky_bloom", sky_passes[4][k]),
                ("gpu_cloud_shadow", sky_passes[5][k]),
                ("gpu_props_cascade_cull", pr_cull.get(k).copied().unwrap_or(0.0)),
                ("gpu_props_casters", pr_casters.get(k).copied().unwrap_or(0.0)),
                ("gpu_props_wires", pr_wires.get(k).copied().unwrap_or(0.0)),
            ];
            let mut timed: f64 = v.iter().map(|p| p.1).sum();
            if let Some(gap) = water_copy[k] {
                v.push(("gpu_water_copy", gap));
                timed += gap - water_ppr[k]; // The PPR pass lies inside a measured water gap.
            }
            v.push(("gpu_untimed (agents compute/casters, gaps, other processes)", (gpu_total_ms[k] - timed).max(0.0)));
            v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            v
        };
        let mut order: Vec<usize> = (0..frame_total.len()).collect();
        order.sort_by(|a, b| frame_total[*b].partial_cmp(&frame_total[*a]).unwrap());
        let keep = order.iter().take_while(|&&k| frame_total[k] >= budget_ms).count().max(args.perf.worst_frames).min(order.len());
        let mut worst_frames = vec![];
        let mut over = 0;
        for &k in &order[..keep] {
            let r = &meas[k];
            let cpu = cpu_meas[k];
            let gpu_ms = gpu_total_ms.get(k).copied().unwrap_or(f64::NAN);
            let gp = gpu_parts(k);
            let (top, top_ms) = r.trace.top();
            let ran = r.on_cpu_ms + r.prepay.2; // a charged prepay ran on the CPU
            let cause = if gpu_ms > cpu {
                format!("GPU {:.2} ms (longest pass {} {:.2})", gpu_ms, gp.first().map(|g| g.0).unwrap_or("?"), gp.first().map(|g| g.1).unwrap_or(f64::NAN))
            } else if ran < 0.6 * cpu && cpu - ran > 1.0 {
                format!("render thread off the CPU: wall {cpu:.2} ms, ran {ran:.2} ms (longest phase {top} {top_ms:.2})")
            } else {
                format!("render thread CPU {cpu:.2} ms (ran {ran:.2}; longest phase {top} {top_ms:.2})")
            };
            if frame_total[k] >= budget_ms {
                over += 1;
                // + the frame's marks and bytes by target
                println!(
                    "    HITCH frame {}: total {:.2} ms = CPU {:.2} + GPU {:.2}; {cause}\n      phases {:?}; writes {} ({} B, largest {} B, {:.2} ms); arrivals {}, evictions {}, jobs done {}, cancelled {}; wait for frame-2 {:.2} ms; gpu {:?}{}\n      gpu serial {:?}\n      marks {:?}; bytes by target {:?}",
                    k + args.warmup,
                    frame_total[k],
                    cpu,
                    gpu_ms,
                    r.trace.phases().iter().map(|(n, v)| format!("{n} {v:.2}")).collect::<Vec<_>>(),
                    r.trace.write_calls,
                    r.trace.write_bytes,
                    r.trace.largest_write,
                    r.trace.write_ms,
                    r.trace.arrivals,
                    r.trace.evictions,
                    r.trace.jobs_done,
                    r.trace.jobs_cancelled,
                    r.wait_ms,
                    gp.iter().filter(|(_, v)| *v >= 0.05).map(|(n, v)| format!("{n} {v:.2}")).collect::<Vec<_>>(), // every pass over 0.05 ms
                    r.alloc
                        .map(|(b, res)| {
                            // what the frame added to the allocator (its record is taken before the frame, the next one's after it).
                            let next = meas.get(k + 1).and_then(|n| n.alloc);
                            format!("; allocator blocks {b}, reserved {:.1} MB{}", res as f64 / 1e6, next.map(|(nb, nr)| format!(" (this frame: {:+} blocks, {:+.1} MB)", nb as i64 - b as i64, (nr as f64 - res as f64) / 1e6)).unwrap_or_default())
                        })
                        .unwrap_or_default(),
                    // each pass's own share (its end minus the previous pass's end): Apple GPUs start a pass's
                    // clock while earlier passes run, so the windows above overlap and the longest misleads.
                    SERIAL.iter().zip(&serial).filter_map(|((n, _), v)| v.get(k).filter(|d| **d >= 0.05).map(|d| format!("{n} {d:.2}"))).collect::<Vec<_>>(),
                    r.trace.marks(),
                    r.trace.target_bytes(),
                );
            }
            let mut phases = serde_json::Map::new();
            for (n, v) in r.trace.phases() {
                phases.insert(format!("{n}_ms"), json!(v));
            }
            worst_frames.push(json!({
                "frame": k + args.warmup,
                "total_ms": frame_total[k],
                "cpu_wall_ms": cpu,
                "cpu_on_thread_ms": ran,
                "gpu_ms": gpu_ms,
                "cause": cause,
                "cpu_phases": phases,
                "gpu_passes_ms": gp.iter().map(|(n, v)| json!({n.to_string(): v})).collect::<Vec<_>>(),
                "writes": { "calls": r.trace.write_calls, "bytes": r.trace.write_bytes, "largest": r.trace.largest_write, "ms": r.trace.write_ms },
                "streaming": { "arrivals": r.trace.arrivals, "evictions": r.trace.evictions, "jobs_done": r.trace.jobs_done, "jobs_cancelled": r.trace.jobs_cancelled },
                "wait_for_frame_minus_2_ms": r.wait_ms,
                "submission_prepay": json!({"tiny_submissions": r.prepay.0.submissions, "took_the_spike": r.prepay.0.spiked, "ms": r.prepay.1, "charged_ms": r.prepay.2}),
                "allocator": r.alloc.map(|(b, res)| json!({"blocks": b, "reserved_bytes": res, "after_frame": meas.get(k + 1).and_then(|n| n.alloc).map(|(nb, nr)| json!({"blocks": nb, "reserved_bytes": nr}))})), // + after
                // the frame's named events and its bytes by target
                "marks": r.trace.marks().into_iter().map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
                "write_bytes_by_target": r.trace.target_bytes().into_iter().map(|(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
            }));
        }
        let off_cpu: Vec<f64> = meas.iter().zip(cpu_meas).map(|(r, c)| (c - r.prepay.2 - r.on_cpu_ms).max(0.0)).collect(); // a charged prepay is not off-CPU time
        println!(
            "    hitch: {over} frames >= {budget_ms} ms; render thread off-CPU time per frame median {:.3} / max {:.3} ms; priority {}",
            percentile(&off_cpu, 50.0),
            percentile(&off_cpu, 100.0),
            hitch::thread_priority()
        );
        // the driver's submission spike: where it fell in the measured frames.
        let in_frames: u64 = meas.iter().map(|r| r.trace.marks[hitch::Mark::SubmitSpike as usize]).sum();
        let pre: Vec<&FrameRecord> = meas.iter().filter(|r| r.prepay.0.submissions > 0).collect();
        let taken = pre.iter().filter(|r| r.prepay.0.spiked).count();
        let charged = pre.iter().filter(|r| r.prepay.2 > 0.0).count();
        let max_prepay = pre.iter().map(|r| r.prepay.1).fold(0.0, f64::max);
        let min_wait_after = pre.iter().filter(|r| r.prepay.0.spiked).map(|r| r.wait_ms).fold(f64::INFINITY, f64::min);
        println!(
            "    submission spike: {in_frames} inside frames, {taken} taken in the wait for the GPU (prepay frames {}, tiny submissions {}, longest prepay {max_prepay:.2} ms, shortest wait after a taken spike {:.2} ms, charged to their frame {charged}){}",
            pre.len(),
            pre.iter().map(|r| r.prepay.0.submissions as u64).sum::<u64>(),
            if min_wait_after.is_finite() { min_wait_after } else { 0.0 },
            if args.perf.submit_pacing { "" } else { "; pacing off" },
        );
        let pacing_json = json!({
            "on": args.perf.submit_pacing,
            "spikes_inside_frames": in_frames,
            "spikes_taken_in_wait": taken,
            "prepay_frames": pre.len(),
            "tiny_submissions": pre.iter().map(|r| r.prepay.0.submissions as u64).sum::<u64>(),
            "longest_prepay_ms": max_prepay,
            "shortest_wait_after_taken_spike_ms": if min_wait_after.is_finite() { json!(min_wait_after) } else { json!(null) },
            "prepays_charged_to_their_frame": charged,
        });
        if !measure_submissions && attempt < max_contention_retries {
            let finite_gpu: Vec<f64> = gpu_total_ms.iter().copied().filter(|g| g.is_finite()).collect();
            let gpu_p10 = percentile(&finite_gpu, 10.0);
            let gpu_p50 = percentile(&finite_gpu, 50.0);
            let gpu_p95 = percentile(&finite_gpu, 95.0);
            let gpu_contested = finite_gpu.len() >= 16 && (gpu_p95 - gpu_p10) > (0.35 * gpu_p50).max(3.5);
            let max_spike_contested = args.perf.check_max && tot_med < budget_ms && tot_max >= budget_ms * 2.0;
            if gpu_contested || max_spike_contested {
                eprintln!(
                    "bench: [{}] external GPU contention detected (gpu p10/p50/p95={:.2}/{:.2}/{:.2} ms, max={:.2} ms); passing turn and retrying segment in-process ({}/{})",
                    seg.name, gpu_p10, gpu_p50, gpu_p95, tot_max, attempt + 1, max_contention_retries
                );
                eo_render::gpu_turn::pass(&ctx.device)?;
                attempt += 1;
                continue;
            }
        }
        if unverified {
            max_failures.push(format!("{} incomplete GPU timings", seg.name));
        }
        if STANDARD_SEGMENTS.contains(&seg.name) {
            standard_ran.push(seg.name);
            if unverified {
                budget_failures.push(format!("{} incomplete GPU timings", seg.name));
            }
            if tot_med >= budget_ms {
                budget_failures.push(format!("{} median {tot_med:.3} ms", seg.name));
            }
        }
        // the MAX check (every path), enforced with --check-max.
        if tot_max >= budget_ms {
            max_failures.push(format!("{} MAX {tot_max:.3} ms", seg.name));
        }
        let kit_now = models.kit.as_ref().map(|k| {
            let s = &k.stats;
            let a = k.arena_use();
            json!({
                "resident_near_packs": s.resident_near, "resident_mid_packs": s.resident_mid,
                "resident_triangles": s.resident_triangles, "resident_vertex_bytes": s.resident_vertex_bytes, "resident_index_bytes": s.resident_index_bytes,
                "arena_vertices_used_peak": [a.0, a.1], "arena_indices_used_peak": [a.2, a.3], "arena_objects_used_peak": [a.4, a.5],
                "packs_from_cache": s.packs_from_cache, "packs_cooked": s.packs_cooked, "packs_uploaded": s.packs_uploaded, "packs_evicted": s.packs_evicted,
                "packs_dropped_unneeded": s.packs_dropped_unneeded, "packs_skipped_arena_full": s.packs_skipped_arena_full,
                "cooked_buildings": s.cooked_buildings, "unplanned": s.unplanned, "worker_ms_sum": s.worker_ms,
                "requested_now": k.requested(),
            })
        });
        kit_after_paths.push(json!({ "after": seg.name, "kit": kit_now }));
        let fixed_slot_json = if range_slots.is_empty() {
            json!(null)
        } else {
            let from = args.warmup.min(range_slots.len());
            json!({
                "slots_issued_per_frame": summary(&range_slots[from..].iter().map(|r| r.0).collect::<Vec<_>>()),
                "slots_in_the_lists_per_frame": summary(&range_slots[from..].iter().map(|r| r.1).collect::<Vec<_>>()),
            })
        };
        let mut report = json!({
            "name": seg.name,
            "budget": budget,
            "camera_path": seg.description,
            "frames_measured": total - args.warmup,
            "pace": format!("{:?}", args.perf.pace), // hitch
            "realtime_camera": realtime,
            "warmup_frames": args.warmup,
            "paced_60hz": paced,
            "streams_during_measurement": streams, // + --stream-all-paths
            "settle_before_ms": settle_ms,
            "cpu_encode_submit_ms": summary(&cpu_ms[args.warmup..]),
            "cpu_streaming_pump_ms": summary(pump_m),
            "upload_bytes_per_frame": summary(pump_b),
            "upload_budget_bytes": args.upload_budget,
            "wall_interval_ms_two_frames_in_flight": wall_intervals(&interval_ms),
            "gpu": gpu,
            "objects_drawn_per_frame": summary(&drawn_objects),
            "transparent_objects_drawn_per_frame": summary(&drawn_blend),
            // without multi-draw-indirect-count: slots the fixed-slot lists issued (draw_ranges) and held, per frame
            "triangles_drawn_per_frame": summary(&drawn_tris),
            "model_parts_drawn_per_frame": summary(&model_parts),
            "model_triangles_drawn_per_frame": summary(&model_tris),
            "footprint_standins_drawn_per_frame": summary(&standins),
            "kit_objects_drawn_per_frame": summary(&kit_objs),
            "kit_triangles_drawn_per_frame": summary(&kit_tris),
            "kit_after": kit_now,
            "street_objects_drawn_per_frame": summary(&street_objs),
            "street_triangles_drawn_per_frame": summary(&street_tris),
            "street_after": models.street.as_ref().map(street_bench::stats_json),
            // water
            "water": {
                "on": renderer.water_active(),
                "water_optics": args.look.water_optics,
                "bridge_detail": crate::bridge_detail(),
                "patches_drawn_per_frame": summary(&water_drawn),
                "patches_in_frustum_per_frame": summary(&water_frustum),
                "patches_culled_land_per_frame": summary(&water_land),
                "patches_culled_occluded_per_frame": summary(&water_occluded),
                "frames": water_frames.map(|f| f.0), "fft_frames": water_frames.map(|f| f.1), "copy_frames": water_frames.map(|f| f.2), "fogged_frames": water_frames.map(|f| f.3),
            },
            // occlusion
            "occlusion": {
                "on": renderer.occlusion_on(),
                "objects_in_frustum_per_frame": summary(&frustum_objects),
                "triangles_in_frustum_per_frame": summary(&frustum_tris),
                "objects_drawn_per_frame": summary(&drawn_objects),
                "triangles_drawn_per_frame": summary(&drawn_tris),
                "objects_drawn_early_per_frame": summary(&early_objects),
                "objects_drawn_late_new_per_frame": summary(&late_new_objects),
                "objects_occluded_per_frame": summary(&occluded_objects),
                "gpu_early_draw_ms": summary(&early_draw),
                "gpu_pyramid_and_late_cull_ms": summary(&occ_ms),
                "gpu_late_draw_ms": summary(&late_draw),
            },
            "props_passes_ms": {
                "cascade_cull": summary(&pr_cull),
                "casters": summary(&pr_casters),
                "wires": summary(&pr_wires),
            },
            // hitch
            "hitch": {
                "frames_over_budget": over,
                "paced_60hz_actual": paced,
                "render_thread_priority": hitch::thread_priority(),
                "render_thread_off_cpu_ms_per_frame": summary(&off_cpu),
                "wait_for_frame_minus_2_ms": summary(&meas.iter().map(|r| r.wait_ms).collect::<Vec<_>>()),
                "submission_spike": pacing_json,
                "worst_frames": worst_frames,
            },
        });
        report["water"]["underwater_habitats"] = args.underwater_habitats.into();
        report["water"]["dive_exposure"] = args.look.dive_exposure.into();
        report["view_detail"] = vd_json; // outside the json! above: its recursion limit
        report["city_cull_lists"] = city_counts;
        #[cfg(target_os = "macos")]
        if let Some(recorder) = metal {
            let (mut timings, worst) = recorder.finish(warmup, cpu_meas, &gpu_total_ms);
            for (k, row) in timings["frames"].as_array_mut().unwrap().iter_mut().enumerate() {
                row["cpu_pump_ms"] = json!(pump_m[k]);
                row["upload_bytes"] = json!(pump_b[k]);
                row["wall_interval_ms"] = json!(interval_ms[k]);
                row["active_ms"] = json!(traces[k + warmup].on_cpu_ms);
            }
            let median = worst.and_then(|_| timings["frame_total_ms"]["median"].as_f64());
            timings["budget_ms"] = json!(budget_ms);
            timings["max_verdict"] = json!(worst.map_or("FAIL", verdict));
            timings["median_verdict"] = json!(median.map_or("FAIL", verdict));
            report["rendering_at_path_end"] = crate::flags::rendering_status(&renderer);
            report["metal_submissions"] = timings;
            if STANDARD_SEGMENTS.contains(&seg.name) && median.is_none_or(|v| v >= budget_ms) {
                budget_failures.push(format!("{} incomplete or over budget including Metal submissions", seg.name));
            }
            match worst {
                None => max_failures.push(format!("{} incomplete Metal submission timings", seg.name)),
                Some(ms) if ms >= budget_ms => max_failures.push(format!("{} including Metal submissions MAX {ms:.3} ms", seg.name)),
                Some(_) => {}
            }
        }
        if args.look.virtual_shadow_maps {
            report["virtual_shadow_maps"] = renderer.virtual_shadow_stats();
        }
        report["lighting_passes_ms"] = serde_json::Value::Object(lighting_passes); // on: whether this path timed them
        if let Some(r) = renderer.rt_gi() {
            // (`--rt-gi`) what was traced on this path so far (cumulative over the run's paths).
            report["rt_gi"] = r.stats().json();
        }
        if let Some(r) = renderer.rt_reflect() {
            report["rt_reflect"] = r.stats().json();
        }
        if let Some(r) = renderer.rt_shadow() {
            report["rt_shadow"] = r.stats().json();
        }
        if let Some(r) = renderer.rt_path_trace() {
            report["rt_path_trace"] = r.stats().json();
        }
        if let Some(r) = renderer.rt_sharc() {
            report["rt_sharc"] = r.stats().json();
        }
        if let Some(r) = renderer.rt_restir_di() {
            report["rt_restir_di"] = r.stats().json();
        }
        if let Some(c) = crate::cluster_scene::stats(&renderer) {
            report["cluster_geometry"] = c;
        }
        if let Some(c) = renderer.city_clusters_status() {
            report["city_clusters"] = c; // (`--city-clusters`) what it drew, not only that it was asked for
        }
        if let Some(c) = renderer.radiance_cache() {
            report["radiance_cache"] = c.stats().json(c.target_bytes());
        }
        if let Some(s) = renderer.rt_scene() {
            report["rt_scene"] = s.stats().json();
        }
        if renderer.structures.get().is_some() {
            // the grade-separated roads (`--structures`; absent without them).
            report["structures"] = json!({
                "triangles_drawn_per_frame": summary(&structure_tris),
                "near_after": models.structures.as_ref().map(structures_bench::stats_json),
            });
        }
        if drs_on {
            let st = renderer.drs_stats();
            let act = renderer.drs_active_size();
            report["drs"] = json!({
                "target_fps": args.look.sky.drs_target_fps,
                "min_scale_cfg": args.look.sky.drs_min_scale,
                "final_scale": st.scale,
                "min_scale_seen": st.min_seen,
                "max_scale_seen": st.max_seen,
                "active_size": [act.0, act.1],
                "ema_gpu_ms": st.ema_gpu_ms,
                "budget_ms": st.budget_ms,
                "changes": st.changes,
                "scale_per_frame": summary(&drs_scales),
            });
        }
        println!("  street objects/frame   median {:.0}  p95 {:.0}  (street triangles median {:.0}, p95 {:.0})", percentile(&street_objs, 50.0), percentile(&street_objs, 95.0), percentile(&street_tris, 50.0), percentile(&street_tris, 95.0));
        if range_slots.len() > args.warmup {
            let m: Vec<f64> = range_slots[args.warmup..].iter().map(|r| r.0).collect();
            let all: Vec<f64> = range_slots[args.warmup..].iter().map(|r| r.1).collect();
            println!("  fixed-slot draws/frame median {:.0}  p95 {:.0}  of {:.0} slots in the lists (draw_ranges)", percentile(&m, 50.0), percentile(&m, 95.0), percentile(&all, 50.0));
        }
        println!(
            "\n[{}] {} frames after {} warm-up (settle {:.0} ms)\n  CPU pump+encode+submit ms median {:.3}  p95 {:.3}  max {:.3}\n  wall ms/frame          median {:.3}  p95 {:.3}\n  GPU ms (cull->draw)    median {}  p95 {}\n  objects drawn/frame    median {:.0}  p95 {:.0}  (transparent median {:.0})\n  triangles drawn/frame  median {:.0}  p95 {:.0}\n  model parts/frame      median {:.0}  (model triangles median {:.0}, footprint stand-ins median {:.0})\n  kit objects/frame      median {:.0}  p95 {:.0}  (kit triangles median {:.0}, p95 {:.0})",
            seg.name,
            total - args.warmup,
            args.warmup,
            settle_ms,
            percentile(&cpu_ms[args.warmup..], 50.0),
            percentile(&cpu_ms[args.warmup..], 95.0),
            percentile(&cpu_ms[args.warmup..], 100.0),
            percentile(&interval_ms, 50.0),
            percentile(&interval_ms, 95.0),
            fmt_opt(&gpu_total_ms, 50.0),
            fmt_opt(&gpu_total_ms, 95.0),
            percentile(&drawn_objects, 50.0),
            percentile(&drawn_objects, 95.0),
            percentile(&drawn_blend, 50.0),
            percentile(&drawn_tris, 50.0),
            percentile(&drawn_tris, 95.0),
            percentile(&model_parts, 50.0),
            percentile(&model_tris, 50.0),
            percentile(&standins, 50.0),
            percentile(&kit_objs, 50.0),
            percentile(&kit_objs, 95.0),
            percentile(&kit_tris, 50.0),
            percentile(&kit_tris, 95.0),
        );
        let mut report = report;
        // (`--bounded-draws`) the bounded lists over the path: commands drawn, guards used, overflows.
        if let (Some(now), Some(before)) = (renderer.bound_stats(), &bounds_before) {
            let lists: Vec<(&str, eo_render::bounds::BoundStats)> = now.iter().zip(before.iter()).map(|((n, a), (_, b))| (*n, a.since(b))).collect();
            let total_cmds = lists.iter().map(|(_, s)| s.drawn as f64).sum::<f64>() / lists[0].1.frames.max(1) as f64;
            let overflows: u64 = lists.iter().map(|(_, s)| s.overflows).sum();
            let at_cap: u64 = lists.iter().map(|(_, s)| s.at_capacity).sum();
            println!(
                "    bounded lists (no indirect count; warm-up included): {:.0} commands/frame in all ({}), list-frames at capacity {at_cap}, overflows {overflows}",
                total_cmds,
                lists.iter().filter(|(_, s)| s.frames > 0).map(|(n, s)| format!("{n} {:.0}", s.drawn as f64 / s.frames as f64)).collect::<Vec<_>>().join(", ")
            );
            report["bounded_lists"] = json!(lists.iter().map(|(n, s)| (n.to_string(), s.json())).collect::<serde_json::Map<String, serde_json::Value>>());
        }
        // (the count emulation) per emulated count buffer, each list's mean bound a frame over the path (warm-up included).
        if let (Some(now), Some(before)) = (renderer.counts.as_ref().map(|c| c.stats()), &counted_before) {
            let per: Vec<(&str, Vec<f64>, u64, [u64; 2])> = now
                .iter()
                .map(|a| {
                    let b = before.iter().find(|b| b.label == a.label);
                    let frames = a.frames - b.map_or(0, |b| b.frames);
                    let mean = a.encoded.iter().enumerate().map(|(k, &e)| (e - b.and_then(|b| b.encoded.get(k).copied()).unwrap_or(0)) as f64 / frames.max(1) as f64).collect();
                    // (the motion-aware bounds) frames with the late lists at their own reserve, and with an exact early bound
                    let tight = [a.steady_frames - b.map_or(0, |b| b.steady_frames), a.chained_frames - b.map_or(0, |b| b.chained_frames)];
                    (a.label, mean, a.overflows - b.map_or(0, |b| b.overflows), tight)
                })
                .collect();
            if !per.is_empty() {
                println!(
                    "    count emulation (warm-up included): mean bound a frame {}",
                    per.iter().map(|(l, m, o, t)| format!("{l} [{}] overflows {o} steady {} chained {}", m.iter().map(|v| format!("{v:.0}")).collect::<Vec<_>>().join(", "), t[0], t[1])).collect::<Vec<_>>().join("; ")
                );
            }
            report["count_emulation_path"] = json!(per.iter().map(|(l, m, o, t)| json!({ "label": l, "mean_bounds": m, "overflows": o, "steady_frames": t[0], "chained_frames": t[1] })).collect::<Vec<_>>());
        }
        if eo_render::perf_log::enabled() {
            let finite_gpu: Vec<f64> = gpu_total_ms.iter().copied().filter(|g| g.is_finite()).collect();
            let g_min = finite_gpu.iter().copied().fold(f64::INFINITY, f64::min);
            let g_med = percentile(&finite_gpu, 50.0);
            let g_max = finite_gpu.iter().copied().fold(0.0_f64, f64::max);
            let e_min = early_draw.iter().copied().fold(f64::INFINITY, f64::min);
            let e_med = percentile(&early_draw, 50.0);
            let serial_top: String = SERIAL
                .iter()
                .zip(&serial)
                .map(|((n, _), v)| (*n, percentile(v, 50.0)))
                .filter(|(_, ms)| *ms >= 0.05)
                .map(|(n, ms)| format!("{n}={ms:.2}"))
                .collect::<Vec<_>>()
                .join(" ");
            let lighting_top: String = eo_render::lighting::PASSES
                .iter()
                .enumerate()
                .filter_map(|(k, (n, _))| {
                    let v = &li_passes[k];
                    if v.is_empty() {
                        return None;
                    }
                    let m = percentile(v, 50.0);
                    (m >= 0.01).then(|| format!("{n}={m:.2}"))
                })
                .collect::<Vec<_>>()
                .join(" ");
            let props_s = if pr_cull.is_empty() {
                String::new()
            } else {
                format!(
                    " props_med=[cull={:.2} casters={:.2} wires={:.2}]",
                    percentile(&pr_cull, 50.0),
                    percentile(&pr_casters, 50.0),
                    percentile(&pr_wires, 50.0),
                )
            };
            let lighting_s = if lighting_top.is_empty() { String::new() } else { format!(" lighting_med=[{lighting_top}]") };
            eo_render::perf_log::emit(
                eo_render::perf_log::Tag::Gpu,
                &format!(
                    "segment={} frame_tot(med/p95/max)={tot_med:.2}/{tot_p95:.2}/{tot_max:.2} gpu_tot(min/med/max)={:.2}/{:.2}/{:.2} early(min/med)={:.2}/{:.2} sh_depth={:.2} pyr={:.2} late={:.2} water={:.2} ao={:.2} sky_vol={:.2} post={:.2} objs={:.0} tris={:.0} serial_med=[{serial_top}]{lighting_s}{props_s}",
                    seg.name,
                    if g_min.is_finite() { g_min } else { 0.0 },
                    g_med,
                    g_max,
                    if e_min.is_finite() { e_min } else { 0.0 },
                    e_med,
                    percentile(&sh_draw, 50.0),
                    percentile(&occ_ms, 50.0),
                    percentile(&late_draw, 50.0),
                    percentile(&water_pass, 50.0),
                    percentile(&ao_pass, 50.0),
                    percentile(&sky_passes[2], 50.0),
                    percentile(&post, 50.0),
                    percentile(&drawn_objects, 50.0),
                    percentile(&drawn_tris, 50.0),
                ),
            );
            eo_render::perf_log::emit(
                eo_render::perf_log::Tag::Cpu,
                &format!(
                    "segment={} cpu_tot(min/med/p95/max)={:.2}/{:.2}/{:.2}/{:.2} pump={:.2} encode={:.2} submit={:.2} wall_med={:.2}ms",
                    seg.name,
                    cpu_ms[args.warmup..].iter().copied().fold(f64::INFINITY, f64::min),
                    percentile(&cpu_ms[args.warmup..], 50.0),
                    percentile(&cpu_ms[args.warmup..], 95.0),
                    percentile(&cpu_ms[args.warmup..], 100.0),
                    percentile(pump_m, 50.0),
                    percentile(enc_m, 50.0),
                    percentile(sub_m, 50.0),
                    percentile(&interval_ms, 50.0),
                ),
            );
            eo_render::perf_log::emit(
                eo_render::perf_log::Tag::Draws,
                &format!("segment={} {}", seg.name, renderer.perf_draw_bounds_summary()),
            );
        }
        // the far layer after the path, and its last frame's counters (entries drawn, triangles, entries in the frustum, entries occluded).
        report["fixed_slot_lists"] = fixed_slot_json;
        if !water_detail[0].is_empty() {
            report["late_to_water_serial_ms"] = LATE_TO_WATER.into_iter().zip(&water_detail).map(|(k, v)| (k, summary(v))).collect();
        }
        report["gpu_serial_ms"] = gpu_serial; // each pass's end minus the previous pass's end (frame order), median // without multi-draw-indirect-count: slots issued (draw_ranges) and held, per frame
        report["hlod_after"] = json!(models.hlod.as_ref().map(|h| h.stats_json()));
        report["hlod_last_frame"] = json!(renderer.hlod.get().map(|h| h.readback(&ctx.queue)));
        seg_reports.push(report);
        if !hold_settle {
            eo_render::gpu_turn::release(&ctx.device)?; // EO_GPU_GATE: hand the GPU back before the next path settles
        }
        break;
        }
    }

    let st = &world.scene.stats;
    let info = &ctx.info;
    let set = &world.authored;
    let alloc = ctx.device.generate_allocator_report();
    let b = renderer.bytes;
    let ms = models.stats.clone();
    let kit_set = world.kit.as_ref().map(|k| {
        json!({
            "kit_buildings": k.buildings, "excluded_authored": k.excluded, "tiles": k.tiles.len(), "tile_m": eo_render::kit::KIT_TILE_M,
            "palette": k.palette.len(), "palette_base_material": k.palette_base,
            "lod_radii_m (near enter, near exit, mid enter, mid exit)": eo_render::kit::DEFAULT_KIT_RADII,
            "stream_radii_m": { "near_load": args.kit_radii.near_load, "near_drop": args.kit_radii.near_drop, "mid_load": args.kit_radii.mid_load, "mid_drop": args.kit_radii.mid_drop },
            "arena_capacity": { "vertices": args.kit_vertices, "indices": args.kit_indices, "objects": args.kit_objects },
            "split_materials": args.kit_split_materials,
            "threads": args.kit_threads,
            "at_first_path": kit_at_start.as_ref().map(|(s, a)| json!({
                "resident_near_packs": s.resident_near, "resident_mid_packs": s.resident_mid, "resident_triangles": s.resident_triangles,
                "resident_vertex_bytes": s.resident_vertex_bytes, "resident_index_bytes": s.resident_index_bytes,
                "packs_from_cache": s.packs_from_cache, "packs_cooked": s.packs_cooked, "cooked_buildings": s.cooked_buildings,
                "unknown_materials": s.unknown_materials, "arena_vertices_peak": a.1, "arena_indices_peak": a.3, "arena_objects_peak": a.5,
                "city_ready_at_ms": s.city_ready_at_ms,
            })),
            "after_each_path": kit_after_paths,
        })
    });
    let rss = process_memory();
    // counted submissions, the driver's spikes seen, those taken in a wait, tiny submissions
    let pacer = eo_render::pace::stats();
    let pacer_json = json!({"on": args.perf.submit_pacing, "submissions": pacer.submissions, "spikes": pacer.spikes, "taken_in_wait": pacer.prepaid, "tiny_submissions": pacer.tiny});
    let mut out = json!({
        "caveat": CAVEAT,
        "adapter": { "name": info.name, "backend": format!("{:?}", info.backend), "device_type": format!("{:?}", info.device_type), "driver": info.driver, "driver_info": info.driver_info },
        "features": {
            "multi_draw_indirect_count_available": ctx.adapter_features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            "multi_draw_indirect_count_used": renderer.compact && ctx.indirect_count,
            "lists_compacted": renderer.compact,
            "count_emulation": renderer.counts.is_some(),
            // how the lists were drawn (eo-render `GpuContext::draw_lists`): indirect-count, count-emulation, bounded or slots
            "draw_lists": ctx.draw_lists(),
            // per emulated count buffer: read-backs, overflows (a count past its bound), frames drawn whole, bounds
            "count_emulation_lists": renderer.counts.as_ref().map(|c| c.stats().iter().map(|s| serde_json::json!({
                "label": s.label, "readbacks": s.readbacks, "overflows": s.overflows, "full_frames": s.full_frames,
                "steady_frames": s.steady_frames, "chained_frames": s.chained_frames,
                "bounds_now": s.bounds, "peak_counts": s.peak_counts, "peak_bounds": s.peak_bounds,
            })).collect::<Vec<_>>()),
            "indirect_first_instance": ctx.first_instance,
            "texture_arrays_used": true,
            "timestamp_query": ctx.timestamps,
            "wgpu_indirect_call_validation": args.indirect_validation,
            "split_finish": args.split_finish,
            "timestamp_period_ns": period_ns,
        },
        "settings": {
            "width": w, "height": h, "msaa": args.msaa, "vsync": false, "present": false,
            "fov_y_deg": eo_render::camera::GAME_FOV_Y_DEG, "near_m": eo_render::camera::GAME_NEAR_M, "far_m": args.far,
            "label": args.label, "object_multiplier": args.multiply, "models": args.models, "kit": args.kit, "terrain_lod": args.terrain_lod,
            "terrain_lod_distance_m": eo_render::TERRAIN_LOD_DISTANCE_M, "hlod_enter_exit_m": [renderer.hlod_enter_m, renderer.hlod_exit_m],
            "cache_dir": crate::cache_dir(args).map(|p| p.display().to_string()), "stream_threads": args.stream_threads,
            "upload_budget_bytes_per_frame": args.upload_budget,
        },
        "look": {
            "time_of_day_h": renderer.look.time_of_day(),
            "sun_altitude_deg": renderer.look.frame().model.sun.altitude_deg,
            "exposure": renderer.look.frame().exposure,
            "fog_near_far_m": [renderer.look.frame().aerial.near, renderer.look.frame().aerial.far],
            "shadow_map": renderer.look.options.shadow_map,
            "shadows": renderer.look.options.shadows,
            "shadow_slope_bias": renderer.look.options.shadow_slope_bias,
            "stable_car_shadows": renderer.look.options.stable_car_shadows,
            "virtual_shadow_maps": renderer.look.options.virtual_shadow_maps,
            "z_stabilize": renderer.look.options.z_stabilize,
            "rail_lighting": renderer.look.options.rail_lighting,
            "rail_finish": renderer.look.options.rail_lighting && renderer.look.options.rail_finish,
            "liquid_physics": renderer.look.options.liquid_physics,
            "liquid_micro": renderer.look.options.liquid_micro,
            "aerial_ocean": (renderer.look.options.water_features & eo_render::water::FEAT_AERIAL_OCEAN) != 0,
            "cascades_far_m_and_texel_m": renderer.look.cascade_summary(),
            "hdr_target_bytes": renderer.look.hdr_bytes(),
            "render_scale": renderer.look.effective_render_scale(),
            "render_size": renderer.look.render_size(),
            "dof_bytes": renderer.dof_bytes(),
            "motion_blur_bytes": renderer.motion_blur_bytes(),
        },
        "loaded": {
            "static_objects": st.objects, "objects_in_gpu_table": renderer.object_count, "static_triangles": st.triangles, "static_vertices": st.vertices,
            "buildings": st.buildings, "building_triangles": st.building_triangles, "footprints_standing_in_for_models": st.authored_footprints,
            "footprints_as_kit_far_boxes": st.kit_boxes, "terrain_tiles": st.terrain_tiles, "terrain_triangles_full": st.terrain_triangles,
            "terrain_triangles_coarse": st.terrain_coarse_triangles, "road_objects": st.road_objects, "road_triangles": st.road_triangles,
        },
        "authored": {
            "manifest_entries": set.manifest_entries, "placed_and_drawn_from_model": set.buildings.len(),
            "skipped": set.skipped.iter().map(|(id, why)| json!({"id": id, "why": why})).collect::<Vec<_>>(),
            "model_parts_reserved": set.object_capacity, "model_triangles_reserved": set.triangles_reserved, "model_vertices_reserved": set.vertex_capacity,
            "resident": ms.resident, "from_cache": ms.from_cache, "cooked_from_glb": ms.cooked,
            "failed": ms.failed.iter().map(|(id, e)| json!({"id": id, "error": e})).collect::<Vec<_>>(),
            "triangles_resident": ms.triangles_resident, "worker_ms_sum": ms.worker_ms, "materials_resident": renderer.material_count,
            "kit_materials": set.materials.kit_materials, "factor_materials": set.materials.factor_materials, "texture_layers": renderer.texture_layers,
            "texture_res": renderer.texture_res, "kit_map_sources": set.materials.layers,
            "kit_bake_deviations": set.materials.deviations.iter().map(|(n, w)| json!({"material": n, "why": w})).collect::<Vec<_>>(),
        },
        "kit": kit_set,
        "hlod": models.hlod.as_ref().map(|h| h.stats_json()), // hlod
        "hlod_gpu_bytes": renderer.hlod.get().map(|h| serde_json::json!({ "vertex": h.bytes[0], "index": h.bytes[1], "pages": h.bytes[2], "tables": h.bytes[3] })), // hlod
        "props": props.report(renderer.props.get().map(|p| p.bytes)), // props
        "cc0": models.cc0.as_ref().map(|c| c.report()), // cc0
        "virtual_texturing": renderer.cc0.virtual_report(),
        "streaming": {
            "bytes_uploaded_total": ms.bytes_uploaded, "largest_upload_in_one_frame_bytes": ms.max_pump_bytes,
            "longest_render_thread_pump_ms": ms.max_pump_ms, "upload_budget_bytes_per_frame": args.upload_budget,
            // the upload stager (chunks mapped and ready, chunks, times it grew, bytes staged)
            "stager": models.uploads.stager_stats().map(|(ready, n, grew, bytes)| json!({"chunks_ready": ready, "chunks": n, "grew": grew, "bytes_staged": bytes, "on": args.perf.upload_ring})),
            // counted submissions, the driver's spikes seen, those taken in a wait, tiny submissions
            "submission_pacer": pacer_json,
        },
        "vram_bytes": {
            "vertex": b.vertex, "index": b.index, "objects": b.objects, "draw_lists_and_counters": b.draws,
            "materials": b.materials, "lod_groups": b.groups, "textures": b.textures, "total_allocated_by_renderer": b.total(),
            // the pyramid (made at the first frame) and the per-object flags (also in draw_lists_and_counters)
            "occlusion_pyramid_and_flags": renderer.occlusion.bytes(),
            // buffers, the cloud sheet and noise (in `textures` above), and the
            // size-dependent targets (volume, histories, velocity, bloom), not counted above.
            "sky_fixed": renderer.look.sky.bytes,
            "sky_targets": renderer.look.sky.target_bytes(),
            "props": renderer.props.get().map(|p| p.bytes), // props
            "agents": renderer.agents.get().map(|a| a.bytes), // reported beside
            // (`--car-wear`) the bodies' masks loaded so far and their corner table, beside `agents`
            "car_wear_masks": renderer.agents.get().map(|a| a.car_wear_loaded().0),
            // (`--car-decals`) the sticker atlas from 2048 and its table, beside `agents`
            "car_decals": renderer.agents.get().map(|a| a.car_decals_loaded().0),
            // (in `textures` above) the material arrays, the decal arrays, the tables + street decal grid and records.
            "cc0_material_arrays": renderer.cc0.bytes_by_part().0,
            "cc0_decal_arrays": renderer.cc0.bytes_by_part().1,
            "cc0_tables_and_decal_grid": renderer.cc0.bytes_by_part().2,
            "wgpu_allocator_total_allocated": alloc.as_ref().map(|a| a.total_allocated_bytes),
            "wgpu_allocator_total_reserved": alloc.as_ref().map(|a| a.total_reserved_bytes),
        },
        "system_memory_bytes": { "working_set": rss.0, "peak_working_set": rss.1, "private_bytes": rss.2 },
        "load_ms": {
            "city_json": world.load_ms.city_ms, "elevation": world.load_ms.elevation_ms, "land_cover": world.load_ms.land_cover_ms,
            "authored_prepare (manifest, placement, GLB headers)": world.load_ms.authored_prepare_ms,
            "kit_prepare (groups, tiles, palette)": world.load_ms.kit_prepare_ms,
            "scene_build": world.load_ms.scene_build_ms, "process_start_to_data_and_scene_ready": load_data_ms,
            "process_start_to_first_frame": first_frame_ms, "kit_bake_or_cache_read": ms.kit_bake_ms,
            "process_start_to_kit_maps_on_gpu": ms.kit_ready_at_ms, "process_start_to_all_models_resident": ms.all_resident_at_ms,
            "process_start_to_first_path_settled": streamed_ms,
            // EO_GPU_GATE: time spent waiting for GPU turns (before the first frame and between paths), part of the times after the data and scene.
            "gpu_turn_wait": eo_render::gpu_turn::wait_ms(),
            // every start-up phase (`startup.rs`): its milliseconds and when it ended after process start
            "phases": crate::startup::report(),
        },
        "segments": seg_reports,
        "budget_check": { "budget_ms": budget_ms, "enforced_on": STANDARD_SEGMENTS, "ran": standard_ran, "verdict": budget_verdict(&standard_ran, &budget_failures), "rule": "median frame total (CPU pump+encode+submit + GPU) under the budget", "failures": budget_failures },
        // every path's worst frame against the budget (enforced with --check-max).
        "max_check": { "budget_ms": budget_ms, "enforced": args.perf.check_max, "failures": max_failures },
    });
    if measure_submissions {
        let paths = &seg_reports;
        let complete = !paths.is_empty() && paths.iter().all(|p| p["metal_submissions"]["complete"] == true);
        let pass = complete && paths.iter().all(|p| p["metal_submissions"]["max_verdict"] == "PASS");
        out["metal_submission_check"] = json!({"complete": complete, "max_verdict": if pass { "PASS" } else { "FAIL" },
            "budget_ms":budget_ms, "paths":paths.len(), "enforced":args.perf.check_max});
    }
    println!(
        "\nadapter: {} ({:?})\nVRAM (renderer allocations): {:.1} MB (vertex {:.1}, index {:.1}, objects {:.1}, textures {:.1}); allocator report: {}\nsystem memory: working set {:.0} MB (peak {:.0} MB)\nstreaming: {:.1} MB uploaded, largest frame {:.2} MB (budget {:.2} MB), longest pump {:.2} ms\nload: first frame {:.0} ms; first path settled {:.0} ms\n{}",
        info.name,
        info.backend,
        b.total() as f64 / 1e6,
        b.vertex as f64 / 1e6,
        b.index as f64 / 1e6,
        b.objects as f64 / 1e6,
        b.textures as f64 / 1e6,
        alloc.as_ref().map(|a| format!("{:.1} MB allocated, {:.1} MB reserved", a.total_allocated_bytes as f64 / 1e6, a.total_reserved_bytes as f64 / 1e6)).unwrap_or("n/a".into()),
        rss.0 as f64 / 1e6,
        rss.1 as f64 / 1e6,
        ms.bytes_uploaded as f64 / 1e6,
        ms.max_pump_bytes as f64 / 1e6,
        args.upload_budget as f64 / 1e6,
        ms.max_pump_ms,
        first_frame_ms,
        streamed_ms,
        CAVEAT
    );
    if let Some(c) = &renderer.counts {
        // the count emulation (no MULTI_DRAW_INDIRECT_COUNT): what every list drew against its count.
        for s in c.stats() {
            println!(
                "count emulation [{}]: {} read-backs, {} overflows (a count past its bound; {} recovered from the window), {} recovery culls waited for, {} frames drawn whole; peak count {:?}, peak bound {:?}, bound now {:?}",
                s.label, s.readbacks, s.overflows, s.window_recoveries, s.recovery_syncs, s.full_frames, s.peak_counts, s.peak_bounds, s.bounds
            );
        }
    }
    let dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
    std::fs::create_dir_all(&dir)?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
    let label = args.label.as_deref().unwrap_or("default");
    let path = dir.join(format!("bench-{label}-{stamp}.json"));
    // the switch and its numbers, the arenas (outside the json! above: its recursion limit).
    out["settings"]["view_detail"] = json!({
        "on": args.perf.view_detail.enabled, "margin_deg": args.perf.view_detail.margin_deg, "predict_s": args.perf.view_detail.predict_s,
        "hold_s": args.perf.view_detail.hold_s,
        "model_load_drop_ring_m": [crate::models::MODEL_LOAD_M, crate::models::MODEL_DROP_M, crate::models::MODEL_RING_M],
        "kit_arena": models.kit.as_ref().map(|k| [k.arena.vertex_capacity, k.arena.index_capacity, k.arena.object_capacity]),
        "kit_near_part": models.kit.as_ref().and_then(|k| k.near_pool_capacity()),
        "street_arena": models.street.as_ref().map(|s| [s.arena.vertex_capacity, s.arena.index_capacity, s.arena.object_capacity]),
        "model_arena": models.model_arena_use(),
        "model_slots_all": [set.vertex_capacity, set.index_capacity],
    });
    // the quality tier and the budget the checks used; every lighting option.
    out["settings"]["quality"] = json!(args.quality.name());
    out["settings"]["budget_ms"] = json!(budget_ms);
    // (`--one-cascade C`) the one sun cascade every frame refreshed, for every caster; null: the usual rotation
    out["settings"]["one_cascade"] = json!(eo_render::look::one_cascade());
    out["lighting"] = crate::quality::lighting_json(args);
    out["rt"] = crate::quality::rt_json(args, &renderer); // (`--rt-gi`, `--rt-reflect`, `--glass-rt`, `--rt-shadows`) whether the passes ran, their settings and what they traced
    out["glass_rt"] = serde_json::json!(args.look.glass_rt); // true 3D hardware ray-traced glass reflections (`--glass-rt`)
    out["adaptive_glass"] = serde_json::json!(args.look.glass_rt && eo_render::rt_reflect::adaptive_glass_from_args());
    out["glass_reproject"] = serde_json::json!(args.look.glass_rt && eo_render::rt_reflect::glass_reproject_from_args());
    out["traced_windows"] = serde_json::json!(eo_render::rt_reflect::traced_windows_from_args()); // the windows the traced glass meets (`--traced-windows`)
    out["car_rt"] = serde_json::json!(eo_render::agents::car_rt()); // the near cars' traced reflections (`--car-rt`)
    out["car_rt_maps"] = serde_json::json!(eo_render::agents::car_rt_maps()); // their paint from per-car traced maps (`--car-rt-maps`)
    out["car_split"] = serde_json::json!(eo_render::agents::car_split()); // their pipelines per list (`--car-split`)
    out["car_glass_master"] = serde_json::json!(eo_render::agents::car_glass_master()); // their windows by position and body type (`--car-glass-master`)
    out["car_day_glass"] = serde_json::json!(eo_render::agents::car_day_glass()); // their cabins lit through the glass (`--car-day-glass`)
    out["car_fleet_finish"] = serde_json::json!(eo_render::agents::car_fleet_finish()); // the fleet's metallic paint by record (`--car-fleet-finish`)
    out["bus_livery"] = serde_json::json!(eo_render::agents::bus_livery()); // the city bus's paint schemes (`--bus-livery`)
    out["car_lamp_master"] = serde_json::json!(eo_render::car_lamp_master::car_lamp_master()); // the lamps from their records (`--car-lamp-master`)
    out["car_wheel_master"] = serde_json::json!(eo_render::car_wheel_master::car_wheel_master()); // the wheels from their records (`--car-wheel-master`)
    out["car_paint_master"] = serde_json::json!(eo_render::agents::car_paint_master()); // the layered paint (`--car-paint-master`)
    out["car_damage"] = serde_json::json!(eo_player::damage::car_damage()); // the cars' crash record (`--car-damage`)
    out["car_wear"] = serde_json::json!(eo_render::car_wear::active()); // the bodies' baked masks (`--car-wear`, on a device that has their features)
    out["car_live_look"] = serde_json::json!(eo_render::car_records::live_look()); // the look constants from the material buffer (`--car-live-look`)
    out["car_decals"] = serde_json::json!(eo_render::car_decals::car_decals()); // the cars' stickers (`--car-decals`)
    out["rt_shadows"] = serde_json::json!(args.look.rt_shadows); // primary hardware RT sun shadows (`--rt-shadows`)
    out["rt_local_lights"] = serde_json::json!(args.look.rt_local_lights); // real `lt_frame` local lights inside `RtScene` (`--rt-local-lights`)
    out["neon_lights"] = serde_json::json!(args.look.sky.neon_lights); // analytical neon sign local lights & wet streaks (`--neon-lights`)
    out["wet_override"] = serde_json::json!(args.look.sky.wet_override); // explicit damp/wet ground override (`--wet [0..1]` / `--no-wet`)
    out["vehicle_signal_lights"] = serde_json::json!(args.look.sky.vehicle_signal_lights); // decoupled compute turn/hazard/strobe ground lights (`--vehicle-signal-lights`)
    out["god_rays"] = serde_json::json!(args.look.sky.god_rays); // 3D shadow-occluded froxel + far sun shafts (`--god-rays`)
    out["marine_fog"] = serde_json::json!(args.look.sky.marine_fog); // 2D SF geographic marine layer & 16-step march (`--marine-fog`)
    out["hybrid_rooms"] = serde_json::json!({
        "enabled": args.look.hybrid_rooms,
        "live": renderer.hybrid_rooms_live(),
        "atlas_hybrid": renderer.rooms.is_hybrid,
        "furnished": eo_render::furnished_rooms::status(),
        "stats": renderer.hybrid_rooms_stats().map(|s| serde_json::json!({
            "resident_tiles": s.resident_tiles,
            "resident_rooms": s.resident_rooms,
            "resident_instances": s.resident_instances,
            "kits_loaded": s.kits_loaded,
            "gpu_bytes": s.gpu_bytes,
        })),
    });
    out["grime"] = crate::quality::grime_json(args); // surface weathering (`--grime`)
    out["street_life"] = crate::quality::street_life_json(args); // litter, graffiti, posters (`--street-life`)
    out["stand_ins"] = crate::quality::stand_ins_json(args); // procedural models for absent prop GLBs (`--stand-ins`)
    out["surveyed_furniture"] = crate::quality::surveyed_furniture_json(args); // the furniture walk's mode (`--surveyed-furniture`)
    out["tree_basins"] = crate::quality::tree_basins_json(args); // the street trees' basins (`--tree-basins`)
    let street_pbr_on = crate::models::street_material_enabled(args);
    out["street_pbr"] = serde_json::json!(street_pbr_on); // the street's physically based surface (`--street-pbr`)
    out["road_wear"] = serde_json::json!(eo_render::cc0_decals::road_wear()); // the lanes' traffic wear (`--road-wear`)
    out["pavement_age"] = serde_json::json!(eo_render::cc0_decals::pavement_age()); // the pavement by the city's survey (`--pavement-age`)
    out["streetscape"] = serde_json::json!(eo_street::options::streetscape()); // worldwide streetscape layout & semantics (`--streetscape`)
    out["streetscape_far_lod"] = serde_json::json!(eo_street::options::streetscape_far_lod()); // streetscape far/coarse static levels (`--streetscape-far-lod`)
    out["auto_merge_gaps"] = serde_json::json!(eo_street::options::auto_merge_gaps()); // Phase I safe auto-merge (`--no-auto-merge`)
    out["procedural_signs"] = serde_json::json!(eo_street::options::procedural_signs()); // S7/props procedural traffic signs (`--no-procedural-signs`)
    out["streetscape_traffic_laws"] = serde_json::json!(eo_street::options::streetscape_traffic_laws()); // StreetContract traffic laws (`--no-streetscape-traffic-laws`)
    out["streetscape_look"] = serde_json::json!(eo_render::street::streetscape_look()); // layout-driven street/sidewalk PBR (`--streetscape-look`)
    out["aged_signs"] = serde_json::json!(eo_render::props::aged_signs()); // physically weathered traffic & storefront signage (`--aged-signs`)
    out["optics_pbr"] = serde_json::json!(eo_render::optics_pbr::enabled()); // roughness-first PBR, reflection purity & 4K micro-detail (`--optics-pbr`)
    out["pbr_pipeline"] = eo_render::pbr_pipeline::report_json();
    out["smooth_curb_step"] = serde_json::json!(crate::smooth_curb_step()); // smooth angled pedestrian curb traversal (`--smooth-curb-step`)
    out["sidewalk_blend"] = serde_json::json!(eo_street::options::sidewalk_blend()); // walkable sidewalk-to-ground blending (`--sidewalk-blend`)
    out["dynamic_lighting"] = serde_json::json!(args.look.dynamic_lighting);
    out["light_field"] = serde_json::json!(eo_render::look::shader_features().light_field);
    out["enclosed_light"] = serde_json::json!(crate::last_switch("enclosed-light").unwrap_or(false));
    // (the critic-gated lighting switches, eo-ui light_switches: a tier, the play look or a preset can turn
    // them on, so each as the shaders were compiled with it, not as the line alone named it)
    out["source_lighting"] = serde_json::json!(eo_render::look::shader_features().source_lighting);
    // what the shaders were compiled with: lamp ownership only with source lighting, the far lamps' photometry only with ownership
    out["lamp_ownership"] = serde_json::json!(eo_render::look::shader_features().lamp_ownership_active());
    out["far_lamp_photometry"] = serde_json::json!(eo_render::look::shader_features().far_lamp_photometry_active());
    out["pool_return"] = serde_json::json!(eo_render::look::shader_features().pool_return_active());
    out["cluster_fit"] = serde_json::json!(eo_render::look::shader_features().cluster_fit_active());
    out["true_lamp_colour"] = serde_json::json!(eo_render::look::shader_features().true_lamp_colour_active());
    out["visible_bounce"] = serde_json::json!(eo_render::look::shader_features().visible_bounce);
    out["sky_transport"] = serde_json::json!(eo_render::look::shader_features().sky_transport);
    // what the shaders were compiled with, as `optics.shader_features` reports it (models.rs): the grain
    // limiter only where the camera has it, the cache's two only with the compact cache on a device with ray queries
    out["shadow_grain"] = serde_json::json!(eo_render::look::shader_features().shadow_grain);
    out["gi_visibility"] = serde_json::json!(crate::last_switch("gi-visibility").unwrap_or(false));
    out["contact_visibility"] = serde_json::json!(eo_render::look::shader_features().contact_visibility);
    out["night_sky"] = serde_json::json!(eo_render::look::shader_features().night_sky);
    out["cache_precision"] = serde_json::json!(eo_render::look::shader_features().cache_precision);
    out["cache_visibility"] = serde_json::json!(eo_render::look::shader_features().cache_visibility);
    out["stable_shadows"] = serde_json::json!(crate::last_switch("stable-shadows").unwrap_or(false));
    out["daylight_highlights"] = serde_json::json!(crate::last_switch("daylight-highlights").unwrap_or(false));
    out["shade_tone"] = serde_json::json!(eo_render::look::shader_features().shade_tone);
    out["continuous_surfaces"] = serde_json::json!(crate::last_switch("continuous-surfaces").unwrap_or(false));
    let features = eo_render::look::shader_features();
    out["physical_materials"] = serde_json::json!(features.physical_materials);
    out["surface_lighting"] = serde_json::json!(features.surface_lighting);
    out["stable_reflections"] = serde_json::json!(features.physical_materials && features.stable_reflections);
    out["brushed_metal"] = serde_json::json!(features.brushed_metal_active());
    out["water_reprojection"] = serde_json::json!(eo_render::water::water_reprojection_from_args());
    out["surveyed_frontages"] = serde_json::json!(eo_street::options::surveyed_frontages());
    out["bike_separators"] = serde_json::json!(eo_street::options::bike_separators());
    out["driveway_cuts"] = serde_json::json!(eo_street::options::driveway_cuts()); // 3D depressed driveway & lot curb cuts (`--driveway-cuts`)
    out["real_paving"] = serde_json::json!(eo_street::options::real_paving() || eo_render::street_pbr::real_paving()); // 3-tier 4K CC0 paving materials (`--real-paving`)
    out["structure_weather"] = serde_json::json!(args.look.structure_weather); // bridge/viaduct/tunnel weathering (`--structure-weather`)
    out["car_signals"] = serde_json::json!(args.look.car_signals); // live vehicle signals & emergency strobes (`--car-signals`)
    out["injury_fx"] = serde_json::json!(args.look.injury_fx); // optional incident smoke/debris (`--no-injury-fx`)
    out["street_tapers"] = serde_json::json!(eo_street::options::tapers()); // the kerbs tapered at plain joints (`--street-tapers`)
    out["market_brick"] = serde_json::json!(eo_street::options::market_brick()); // Market Street's surveyed brick footways (`--market-brick`)
    out["urban_curb_edges"] = serde_json::json!(eo_street::options::urban_curb_edges()); // vertical concrete curb edges on paved sidewalks (`--urban-curb-edges`)
    out["bikeways"] = serde_json::json!(eo_street::options::bikeways()); // the bike lanes as the network builds them (`--bikeways`)
    out["bike_lane_green"] = serde_json::json!(eo_street::options::bike_lane_green()); // their green at the standards' colour (`--bike-lane-green`)
    out["white_posts"] = serde_json::json!(eo_render::weathering::white_posts()); // their tubular markers white (`--white-posts`)
    out["matte_lane_paint"] = serde_json::json!(eo_render::weathering::matte_lane_paint()); // a wide coloured surfacing matte (`--matte-lane-paint`)
    out["survey_parking"] = serde_json::json!(eo_street::options::survey_parking()); // parking from the city's survey (`--survey-parking`)
    out["midblock_crossings"] = serde_json::json!(eo_street::options::midblock()); // mid-block crossings (`--midblock-crossings`)
    let street_line = std::env::args().skip(1).collect::<Vec<_>>();
    let street_bits = crate::models::street_detail_bits(&street_line, street_pbr_on);
    for (name, mask) in crate::models::STREET_DETAILS {
        out[name.replace('-', "_")] = serde_json::json!(street_bits & mask != 0);
    }
    out["quay_fill"] = serde_json::json!(crate::quay_fill()); // the promenade paved on to the street's walk (`--quay-fill`)
    out["car_detail"] = crate::quality::car_detail_json(args); // far bodies and nearer full-detail cars (`--car-detail`)
    out["sf_patrol_sedan"] = serde_json::json!(args.sf_patrol_sedan); // the new patrol sedan (`--sf-patrol-sedan`)
    out["fleet_v4"] = serde_json::json!(args.fleet_v4); // the fleet-v4 car bodies (`--fleet-v4`)
    out["studio_cars"] = serde_json::json!(args.studio_cars);
    out["fleet_v5"] = serde_json::json!(args.fleet_v5); // the next road cars (`--fleet-v5`)
    out["sf_city_bus"] = serde_json::json!(args.sf_city_bus); // the city bus from its own files (`--sf-city-bus`)
    // the CC0 set A uses on (`--roof-bitumen`, ..., eo-render cc0.rs `SET_A_SWITCHES`; `--rock-variety`, eo-landmarks)
    let set_a = eo_render::cc0::set_a_uses();
    let mut cc0_set_a: Vec<&str> = eo_render::cc0::SET_A_SWITCHES.iter().filter(|(_, b)| set_a & b != 0).map(|(n, _)| *n).collect();
    if eo_landmarks::rocks::scan::switches().variety {
        cc0_set_a.push("rock-variety");
    }
    out["cc0_set_a"] = serde_json::json!(cc0_set_a);
    out["photo_finish"] = crate::quality::photo_finish_json(args); // the camera, the air, the lens (`--photo-finish`)
    out["facade_clutter"] = crate::quality::facade_clutter_json(args); // fire escapes, awnings, signs (`--facade-clutter`)
    out["shop_light"] = crate::quality::shop_light_json(args, eo_render::shop_lights::census().as_ref()); // lit shop windows (`--shop-light`)
    out["look_profile"] = crate::quality::look_profile_json(args); // the look profile (`--look cinematic`)
    out["grade_retune"] = serde_json::json!(eo_render::look::shader_features().grade_retune); // the cinematic grade's retuned day and golden hours (`--grade-retune`)
    let photo_dof = renderer.photo_mode.params().map(|p| p.dof.is_some() && renderer.photo_mode.options.dof);
    out["optics"] = optics_json(&args.look, renderer.rt_reflect().is_some(), photo_dof);
    out["cine_camera"] = json!({ "on": args.look.sky.cine_camera && args.look.look.is_cinematic() }); // the camera model (`--cine-camera`)
    {
        // (camera track, round 2) the model's later features (`--camera-tone`, `--white-balance`, `--lens-halation`,
        // `--camera-sharpen`, `--lens-flare`, `--camera-resolve`, `--camera-print`)
        let on = args.look.sky.cine_camera && args.look.look.is_cinematic();
        let bit = |b: u32| on && args.look.sky.cam_bits & b != 0;
        use eo_render::cine_post::{CAM_BIT_FLARE, CAM_BIT_HALATION, CAM_BIT_PRINT, CAM_BIT_RESOLVE, CAM_BIT_SHARPEN, CAM_BIT_TONE, CAM_BIT_WB};
        out["cine_camera"]["camera_tone"] = json!(bit(CAM_BIT_TONE));
        out["cine_camera"]["white_balance"] = json!(bit(CAM_BIT_WB));
        out["cine_camera"]["lens_halation"] = json!(bit(CAM_BIT_HALATION));
        out["cine_camera"]["camera_sharpen"] = json!(bit(CAM_BIT_SHARPEN));
        out["cine_camera"]["lens_flare"] = json!(bit(CAM_BIT_FLARE));
        out["cine_camera"]["camera_resolve"] = json!(bit(CAM_BIT_RESOLVE));
        out["cine_camera"]["camera_print"] = json!(bit(CAM_BIT_PRINT));
        out["cine_camera"]["camera_hue"] = json!(bit(eo_render::cine_post::CAM_BIT_HUE));
        out["cine_camera"]["photo_meter"] = json!(bit(eo_render::cine_post::CAM_BIT_METER));
        out["cine_camera"]["photo_meter_ev"] = json!(bit(eo_render::cine_post::CAM_BIT_METER).then(eo_render::cine_post::photo_meter_ev));
        out["cine_camera"]["wb_luma_weight"] = json!(bit(eo_render::cine_post::CAM_BIT_WB_LUMA));
        out["cine_camera"]["sunlit_meter"] = json!(bit(eo_render::cine_post::CAM_BIT_SUNLIT));
        out["cine_camera"]["shade_balance"] = json!(bit(eo_render::cine_post::CAM_BIT_SHADE_BAL));
        out["cine_camera"]["anamorphic_lens"] = json!(bit(eo_render::cine_post::CAM_BIT_ANAMORPHIC));
        out["cine_camera"]["shade_exposure"] = json!(bit(eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE));
        out["cine_camera"]["daylight_shoulder"] = json!(bit(eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER));
        out["cine_camera"]["adapt_glare"] = json!(bit(eo_render::cine_post::CAM_BIT_ADAPT_GLARE));
    }
    if renderer.far_shadow.attached() {
        // the far sun shadow maps (`--far-shadows`): rings, bytes, what they drew over the run.
        let s = renderer.far_shadow.stats();
        out["far_shadow"] = json!({
            "rings": renderer.far_shadow.rings(), "map_px": eo_render::far_shadow::FAR_MAP_SIZE, "ring_radius_m": eo_render::far_shadow::FAR_RING_RADIUS_M,
            "bytes": renderer.far_shadow.bytes(), "tiles_per_map": eo_render::far_shadow::SLICES,
            "redraws_started": s.redraws_started, "maps_completed": s.maps_completed, "tiles_drawn": s.tiles_drawn,
            "for_sun": s.for_sun, "for_camera": s.for_camera, "for_first": s.for_first, "for_overflow": s.for_overflow, "for_trees": s.for_trees,
        });
    }
    if renderer.probe_grid.attached() {
        // the probe grid (`--probe-grid`): its size and what it captured over the run (cadence: frames a cube).
        out["probe_grid"] = light_shots::probe_grid_json(&renderer);
    }
    if args.look.lighting.lit_fog > 0 {
        // the lit fog (`--lit-fog`): its froxels, bytes, frames run and skipped (no lamp lit).
        out["lit_fog"] = light_shots::lit_fog_json(&renderer);
    }
    if args.look.lighting.light_shadows > 0 || args.look.lighting.headlight_shadows > 0 {
        // the lamp and headlight shadows (`--light-shadows`, `--headlight-shadows`): the atlas, its bytes, frames run and skipped (no lamp lit).
        out["light_shadows"] = light_shots::light_shadows_stats_json(&renderer);
    }
    out["structures"] = crate::structures::json(args, &world); // the grade-separated roads (`--structures`)
    std::fs::write(&path, serde_json::to_string_pretty(&out)?)?;
    println!("wrote {}", path.display());
    audio.final_report(); // audio
    if standard_ran.is_empty() {
        // nothing it enforces ran: no verdict (a PASS here would claim paths that were not measured)
        println!("budget check: not run (none of {STANDARD_SEGMENTS:?} ran) {budget_note}");
    } else if budget_failures.is_empty() {
        println!("budget check: PASS (median frame total under {budget_ms} ms on {standard_ran:?} of {STANDARD_SEGMENTS:?}) {budget_note}");
    } else {
        println!("budget check: FAIL {budget_failures:?} {budget_note}");
    }
    if ms.max_pump_bytes > args.upload_budget {
        println!("upload budget: largest frame {} B over the {} B budget", ms.max_pump_bytes, args.upload_budget);
        budget_failures.push(format!("upload {} B in one frame over the {} B budget", ms.max_pump_bytes, args.upload_budget));
    }
    if args.capture {
        if let Some(w) = renderer.water.get() {
            w.set_time(20.0);
            w.set_always(true);
        }
        for (name, cam, what) in landmarks_bench::capture_cameras(&world, aspect, args.far) {
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            crate::props::sync_parked(&ctx, &renderer, &mut props, &mut agents, &cam);
            let p = dir.join(format!("capture-landmarks-{label}-{name}.png"));
            capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
            println!("wrote {} (eye {:.1} {:.2} {:.1}: {what})", p.display(), cam.eye.x, cam.eye.y, cam.eye.z);
        }
        for (name, cam, what) in water_bench::capture_cameras(&world, aspect, args.far) {
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            crate::props::sync_parked(&ctx, &renderer, &mut props, &mut agents, &cam);
            let p = dir.join(format!("capture-water-{label}-{name}.png"));
            capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
            println!("wrote {} (eye {:.1} {:.2} {:.1}: {what})", p.display(), cam.eye.x, cam.eye.y, cam.eye.z);
        }
        // the bay from the city_overview path's first camera.
        if let Some(seg) = segs.iter().find(|s| s.name == "city_overview") {
            let cam = (seg.camera)(0, args.warmup + seg.frames);
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            let p = dir.join(format!("capture-water-{label}-city_overview.png"));
            capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
            println!("wrote {} (eye {:.1} {:.2} {:.1}: the city_overview path's first frame)", p.display(), cam.eye.x, cam.eye.y, cam.eye.z);
        }
        for seg in &segs {
            let total = args.warmup + seg.frames;
            let frames: Vec<usize> = match seg.name {
                "authored_street" | "kit_street" => vec![0, total / 6, total / 3, total / 2, 2 * total / 3, 5 * total / 6],
                "drive" => vec![0, total / 2, total - 1],
                _ => vec![0, total / 4],
            };
            // the night, rain and fog paths under the hour and weather they are measured in
            // (the frames were captured at the default noon, clear, before).
            let sky = sky_shots::enter(&renderer, args, seg.name);
            for i in frames {
                // a frame looking into a wall or standing in a building moves on along the path
                // (except interior showcase segments which intentionally stand inside walkable landmarks).
                let is_interior = matches!(
                    seg.name,
                    "park_conservatory_interior"
                        | "park_conservatory_wing"
                        | "park_conservatory_east"
                        | "park_windmill_interior"
                        | "park_rustic_bridge"
                        | "park_roman_bridge"
                );
                let (i, moved) = if is_interior { (i, None) } else { clear_path_frame(seg, i, total) };
                if let Some(m) = moved {
                    println!("capture: {}: {m}", seg.name);
                }
                let cam = (seg.camera)(i, total);
                settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
                crate::props::sync_parked(&ctx, &renderer, &mut props, &mut agents, &cam); // props
                let p = dir.join(format!("capture-{label}-{}-frame{i}.png", seg.name));
                capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
                println!("wrote {}", p.display());
            }
            sky_shots::leave(&renderer, sky);
        }
        // kit_street from near, mid and far: evidence the frame contains kit
        // buildings at each level (rung 0, rung 2, boxes), not a quality judgement.
        let ksp = kit_street();
        let ks = Vec3::new(ksp[0][0], 0.0, ksp[0][1]);
        let kdir = (Vec3::new(ksp[1][0], 0.0, ksp[1][1]) - ks).normalize();
        let mid_pt = ks + kdir * 75.0 * gsf();
        let g = world.elevation.ground(mid_pt.x as f64, mid_pt.z as f64) as f32;
        let side = Vec3::new(-kdir.z, 0.0, kdir.x);
        for (name, back, up) in [("near", 0.0f32, EYE_HEIGHT_M), ("mid", 260.0, 60.0), ("far", 900.0, 160.0)] {
            let eye = if back == 0.0 {
                // On the street 40 m along, looking along it at eye height.
                let p = ks + kdir * 40.0;
                Vec3::new(p.x, world.elevation.ground(p.x as f64, p.z as f64) as f32 + up, p.z)
            } else {
                mid_pt + side * back + Vec3::new(0.0, g + up, 0.0)
            };
            let to = if back == 0.0 { kdir + Vec3::new(0.0, 0.03, 0.0) } else { Vec3::new(mid_pt.x, g + 8.0, mid_pt.z) - eye };
            let cam = Camera { far: args.far, ..Camera::new(eye, yaw_of(to), (to.y / Vec3::new(to.x, 0.0, to.z).length().max(1e-3)).atan(), aspect) };
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            let p = dir.join(format!("capture-{label}-kit_street-{name}.png"));
            capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
            println!("wrote {}", p.display());
        }
        // close views of walls, windows and a shopfront (kit and
        // Blender-built), for matched before/after captures of the facade pass.
        for (name, cam) in facade_cameras(&segs, &world, args.far) {
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            let p = dir.join(format!("capture-{label}-facade-{name}.png"));
            capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
            println!("wrote {} (eye {:.1} {:.2} {:.1})", p.display(), cam.eye.x, cam.eye.y, cam.eye.z);
        }
        // Slice 4: the street and grounding views.
        for (name, cam, what) in street_bench::s4_cameras(&world, aspect, args.far) {
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            let p = dir.join(format!("capture-s4-{name}.png"));
            capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
            println!("wrote {} (eye {:.1} {:.2} {:.1}: {what})", p.display(), cam.eye.x, cam.eye.y, cam.eye.z);
        }
        // a signalised junction, a tree-lined street, a kerb with parked cars.
        for (name, cam, what) in crate::props::capture_cameras(&world, aspect, args.far) {
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            crate::props::sync_parked(&ctx, &renderer, &mut props, &mut agents, &cam);
            let p = dir.join(format!("capture-{label}-props-{name}.png"));
            capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
            println!("wrote {} (eye {:.1} {:.2} {:.1}: {what})", p.display(), cam.eye.x, cam.eye.y, cam.eye.z);
        }
        // a wall per finish class, a shop pane, the bank step, the hill.
        for (name, cam, what) in fix3_shots::cameras(&world, aspect, args.far) {
            settle_p(&ctx, &renderer, &world, &mut models, Some(&mut props), &cam, 600.0)?;
            crate::props::sync_parked(&ctx, &renderer, &mut props, &mut agents, &cam);
            let p = dir.join(format!("capture-{label}-fix3-{name}.png"));
            capture(&ctx, &renderer, &color, attach, resolve, &targets.depth, &cam, &p)?;
            println!("wrote {} (eye {:.1} {:.2} {:.1}: {what})", p.display(), cam.eye.x, cam.eye.y, cam.eye.z);
        }
    }
    if max_failures.is_empty() {
        println!("max check: PASS (every path's worst frame under {budget_ms} ms) {budget_note}");
    } else {
        println!("max check: FAIL {max_failures:?} {budget_note}");
    }
    if args.check_budget && !budget_failures.is_empty() {
        anyhow::bail!("frame budget exceeded: {budget_failures:?} {budget_note}");
    }
    if args.perf.check_max && !max_failures.is_empty() {
        anyhow::bail!("worst frame over the budget: {max_failures:?} {budget_note}");
    }
    Ok(())
}

/// Working set, peak working set, private bytes of this process (Windows; on
/// macOS resident, peak resident and the physical footprint, which also holds
/// the GPU's private allocations on unified memory; zeros elsewhere).
pub(crate) fn process_memory() -> (u64, u64, u64) {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
            fn getrusage(who: i32, usage: *mut i64) -> i32;
            fn getpid() -> i32;
        }
        // `struct rusage_info_v4` (sys/resource.h, 296 bytes): ri_resident_size and
        // ri_phys_footprint are its 9th and 10th u64 (after the 16-byte uuid and 6 counters).
        const RUSAGE_INFO_V4: i32 = 4;
        let mut ri = [0u64; 64];
        // `struct rusage`: two 16-byte timevals, then ru_maxrss (bytes on macOS).
        let mut ru = [0i64; 32];
        // SAFETY: both buffers are larger than the structs the calls fill.
        let ok = unsafe { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, ri.as_mut_ptr()) == 0 && getrusage(0, ru.as_mut_ptr()) == 0 };
        if ok {
            return (ri[8], ru[4].max(0) as u64, ri[9]);
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
            private_usage: usize,
        }
        #[link(name = "psapi")]
        unsafe extern "system" {
            fn GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
        }
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
        // SAFETY: plain Win32 call with a correctly sized, writable struct.
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        if ok != 0 {
            return (c.working_set_size as u64, c.peak_working_set_size as u64, c.private_usage as u64);
        }
    }
    (0, 0, 0)
}

/// Render one camera into the offscreen target and save it as PNG. Used only
/// to confirm the bench frames contain the city; not a visual-quality claim.
#[allow(clippy::too_many_arguments)]
/// the street world (its building footprints), set once the bench's
/// world is loaded, so every capture can say when its eye stands inside a
/// building (a pose that drifted into a building when the plan changed).
static CAPTURE_BUILDINGS: std::sync::OnceLock<std::sync::Arc<eo_street::StreetWorld>> = std::sync::OnceLock::new();

/// The street world of this capture (the shots log its tile caches).
pub(crate) fn capture_street_world() -> Option<&'static std::sync::Arc<eo_street::StreetWorld>> {
    CAPTURE_BUILDINGS.get()
}

/// an eye higher than this above the ground is an aerial view; a
/// footprint under it is a roof, not a wall in front of it.
const CAPTURE_STREET_LEVEL_M: f32 = 30.0;
/// a wall nearer than this straight ahead fills the frame (warned).
const CAPTURE_WALL_WARN_M: f32 = 3.0;
/// a path frame moves on until no wall is nearer than this straight ahead.
const CAPTURE_WALL_CLEAR_M: f32 = 6.0;
/// a facade close-up stands this far in front of the frontage when
/// its fixed step across the street would put it in or against the building.
const FACADE_STANDOFF_M: f32 = 5.0;

/// the street world and whether `eye` is at street level there.
fn capture_street(eye: Vec3) -> Option<&'static eo_street::StreetWorld> {
    let w = CAPTURE_BUILDINGS.get()?;
    let ground = w.terrain.grid.ground(eye.x as f64, eye.z as f64) as f32;
    (eye.y - ground <= CAPTURE_STREET_LEVEL_M).then_some(&**w)
}

/// the footprint a street-level eye stands in, if any.
pub(crate) fn eye_inside_building(eye: Vec3) -> Option<u32> {
    capture_street(eye)?.buildings.at(eye.x as f64, eye.z as f64)
}

/// metres from a street-level eye to the first building footprint
/// straight ahead along `dir` (level), if one starts within `max` metres.
fn wall_ahead(eye: Vec3, dir: Vec3, max: f32) -> Option<f32> {
    let w = capture_street(eye)?;
    let f = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
    if f == Vec3::ZERO {
        return None;
    }
    let mut d = 0.0f32;
    while d <= max {
        let p = eye + f * d;
        if w.buildings.contains(p.x as f64, p.z as f64) {
            return Some(d);
        }
        d += 0.1;
    }
    None
}

/// whether the level line between two street-level points crosses no
/// building footprint (every 0.1 m; true off the street or without the
/// capture's buildings).
pub(crate) fn ground_line_clear(a: Vec3, b: Vec3) -> bool {
    let Some(w) = capture_street(a) else { return true };
    let v = Vec3::new(b.x - a.x, 0.0, b.z - a.z);
    let len = v.length();
    let steps = (len / 0.1).ceil() as usize;
    (0..=steps).all(|k| {
        let p = a + v * (k as f32 / steps.max(1) as f32);
        !w.buildings.contains(p.x as f64, p.z as f64)
    })
}

/// why a camera would not show the street (inside a building, or a
/// wall within `clear` metres straight ahead), or None when its view is clear.
fn blocked_view(cam: &Camera, clear: f32) -> Option<String> {
    if let Some(b) = eye_inside_building(cam.eye) {
        return Some(format!("eye inside building footprint {b}"));
    }
    wall_ahead(cam.eye, cam.forward(), clear).map(|d| format!("a wall {d:.1} m ahead"))
}

/// the frame to capture for a path's nominal frame `i`: `i` itself,
/// or, when its view is blocked, the nearest frame of the path (either way, at
/// most a quarter of the path off) whose view is clear, with the reason it moved.
/// (street_walk turns a full circle from a spot 1.7 m off a wall, so its
/// quarter frame has always looked into that wall.)
fn clear_path_frame(seg: &Segment, i: usize, total: usize) -> (usize, Option<String>) {
    let Some(why) = blocked_view(&(seg.camera)(i, total), CAPTURE_WALL_CLEAR_M) else {
        return (i, None);
    };
    let reach = total / 4;
    let clear = |j: usize| j < total && blocked_view(&(seg.camera)(j, total), CAPTURE_WALL_CLEAR_M).is_none();
    let found = (1..=reach).find_map(|k| [Some(i + k), i.checked_sub(k)].into_iter().flatten().find(|&j| clear(j)));
    match found {
        Some(j) => (j, Some(format!("frame {i} moved to {j}: {why}"))),
        None => (i, Some(format!("frame {i} kept, no clear view within {reach} frames either way: {why}"))),
    }
}

/// The period every capture's frames start on a multiple of (`capture`): a
/// multiple of every frame-seeded period (the jitter's 8, the grain's 64, the
/// lit fog's 1024, the photo seed's 4096, the clouds' 4 x 4096). The counter
/// only moves forward to it: a fixed restart value made a capture's last frame
/// stamp equal the card before's, and the lit fog's composite took that card's
/// volume when its own passes were skipped (no lamp lit).
pub(crate) const CAPTURE_PHASE_PERIOD: u32 = eo_render::CAPTURE_PHASE_PERIOD;

pub(crate) fn capture(
    ctx: &GpuContext,
    renderer: &Renderer,
    color: &wgpu::Texture,
    attach: &wgpu::TextureView,
    resolve: Option<&wgpu::TextureView>,
    depth: &wgpu::TextureView,
    cam: &Camera,
    path: &std::path::Path,
) -> Result<()> {
    if let Some(why) = blocked_view(cam, CAPTURE_WALL_WARN_M) {
        // a frame from inside a building, or against a wall, shows its back faces or a blank wall, not the street.
        println!("capture: BLOCKED VIEW: {why} at eye ({:.1}, {:.1}, {:.1}) for {}", cam.eye.x, cam.eye.y, cam.eye.z, path.display());
    }
    // Two frames: the first settles the LOD hysteresis for this camera.
    // twenty: the scene probe captures at most one cube face a frame
    // (six faces and the levels after a move of more than 16 m; a face waits
    // on a frame that refreshes a middle or far cascade), so with two frames
    // every capture reflected the probe of the previous camera, often a
    // kilometre away; the occlusion/bounce history settles with it.
    // (lighting) The probe grid (`--probe-grid`): its set at this camera is
    // captured and faded in first (nine probes of six faces take more than
    // twenty frames). Without it, nothing more is drawn here.
    for _ in 0..eo_render::probe_grid::SETTLE_FRAMES_MAX {
        if renderer.probe_grid.settled() {
            break;
        }
        draw(ctx, renderer, attach, resolve, depth, cam);
    }
    // The frames below start at one fixed frame phase (TAA jitter, the
    // frame-seeded jitter of the reflections, lit fog and volume, the grain):
    // the settle before them renders as many frames as its wall-clock bound
    // allowed, and a phase carried from it made two runs of one card differ
    // by a sub-pixel shift and their noise (the night cards' run-to-run floor).
    renderer.look.align_frame_phase(CAPTURE_PHASE_PERIOD);
    for _ in 0..20 {
        draw(ctx, renderer, attach, resolve, depth, cam);
    }
    write_capture(ctx, color, path)?;
    write_scene_light(ctx, renderer, path).map(|_| ())
}

/// (`--scene-light-capture`, plan step CA0) Beside the PNG `png` just written, the
/// frame's scene light (`<stem>.scene.pfm`, linear cd/m2) and its record
/// (`<stem>.scene.json`: units, exposure, the meter); returns the record. Off:
/// nothing is read or written (Null).
pub(crate) fn write_scene_light(ctx: &GpuContext, renderer: &Renderer, png: &std::path::Path) -> Result<serde_json::Value> {
    if !eo_render::scene_light::enabled() {
        return Ok(serde_json::Value::Null);
    }
    let s = eo_render::scene_light::read(ctx, renderer)?;
    let pfm = png.with_extension("scene.pfm");
    s.write_pfm(&pfm)?;
    let mut rec = s.record();
    rec["png"] = serde_json::json!(png.file_name().map(|n| n.to_string_lossy().to_string()));
    std::fs::write(png.with_extension("scene.json"), serde_json::to_string_pretty(&rec)?)?;
    eprintln!("scene-light: {} ({}x{}, ev100_hour {:?}, gain {:?})", pfm.display(), s.width, s.height, rec["ev100_hour"], rec["cam_state"]["gain"]);
    Ok(rec)
}

/// Write a PNG preview and, for HDR, a linear RGB float map beside it.
pub(crate) fn write_capture(ctx: &GpuContext, color: &wgpu::Texture, path: &std::path::Path) -> Result<()> {
    crate::display::Frame::read(ctx, color)?.write(path)
}

/// Draw `cam` once into the offscreen target and return the submission for pacing.
fn draw(ctx: &GpuContext, renderer: &Renderer, attach: &wgpu::TextureView, resolve: Option<&wgpu::TextureView>, depth: &wgpu::TextureView, cam: &Camera) -> wgpu::SubmissionIndex {
    renderer.update(&ctx.queue, cam);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    renderer.arm_split_finish(); // (`--split-finish`; off: nothing) the captures take the frame loops' path
    renderer.encode(&mut enc, attach, resolve, depth, None);
    eo_render::pace::submit(&ctx.queue, renderer.finish_frame(enc)) // counted
}

/// The offscreen colour target read back, tightly packed RGBA8 rows.
pub(crate) fn read_color(ctx: &GpuContext, color: &wgpu::Texture) -> Result<Vec<u8>> {
    Ok(crate::display::Frame::read(ctx, color)?.rgba)
}

/// Write tightly packed RGBA8 rows as a PNG.
pub(crate) fn write_png(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    if lab::Host::requested() {
        enc.set_compression(png::Compression::Fast); // (someone waits for it: larger files, the same pixels)
    }
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}

/// one measured frame's render-thread record.
struct FrameRecord {
    trace: hitch::FrameTrace,
    /// The render thread's own CPU time over the frame's CPU part.
    on_cpu_ms: f64,
    /// Waiting for the frame two back (not part of the frame total).
    wait_ms: f64,
    /// Allocator blocks and reserved bytes before the frame (EO_HITCH_ALLOC=1).
    alloc: Option<(u32, u64)>,
    /// the submission spike's prepay before the wait (what it did,
    /// its time, the part charged to the frame).
    prepay: (eo_render::pace::Prepay, f64, f64),
}

/// a prepay followed by a wait for the GPU at least this long (ms)
/// ran in time the render thread would have spent waiting.
const PREPAY_FREE_WAIT_MS: f64 = eo_render::pace::PREPAY_FREE_WAIT_MS; // one value for every loop

fn fmt_opt(v: &[f64], p: f64) -> String {
    if v.is_empty() { "n/a".into() } else { format!("{:.3}", percentile(v, p)) }
}

#[test]
fn anamorphic_diagnostics_distinguish_camera_flare_aperture_and_ray_queries() {
    use eo_render::look::{LookOptions, LookProfile, ShaderFeatures, with_shader_features};
    let mut look = LookOptions { look: LookProfile::Cinematic, anamorphic: true, cinematic_reflections: true, ..Default::default() };
    look.lighting.rt_reflect = true;
    look.sky.dof = true;
    let report = |o: &LookOptions, live, photo_dof| {
        with_shader_features(ShaderFeatures::of(o, false, false, false), || optics_json(o, live, photo_dof))
    };
    look.sky.cine_camera = false;
    let off = report(&look, false, None);
    assert_eq!(off["anamorphic"], json!({"asked": true, "live": false, "streaks": false, "bokeh": false}));
    assert_eq!(off["cinematic_reflections"], true);
    assert_eq!(off["rt_reflect"], json!({"asked": true, "live": false}));
    look.sky.cine_camera = true;
    look.sky.cam_bits = 0;
    let lens = report(&look, true, None);
    assert_eq!(lens["anamorphic"], json!({"asked": true, "live": true, "streaks": false, "bokeh": true}));
    assert_eq!(lens["rt_reflect"]["live"], true);
    look.sky.cam_bits = eo_render::cine_post::CAM_BIT_FLARE;
    let photo = report(&look, true, Some(false));
    // (the lamps' long line needs `--lens-streaks` too, eo-render lens_streaks.rs: this process has no such word)
    assert_eq!(photo["anamorphic"], json!({"asked": true, "live": true, "streaks": false, "bokeh": false}));
    assert_eq!(report(&look, true, Some(true))["anamorphic"]["bokeh"], true);
}

#[cfg(test)]
mod budget_tests {
    use super::budget_verdict;

    #[test]
    fn lighting_before_water_has_its_own_serial_share() {
        use eo_render::lighting as l;
        let mut lights = [0; l::QUERIES_PER_FRAME as usize];
        let mut frame = [0; eo_render::QUERIES_PER_FRAME as usize];
        lights[l::Q_RT_REFLECT as usize + 1] = 30;
        lights[l::Q_RESTIR_DI as usize + 1] = 27; // overlaps reflection
        lights[l::Q_RT_COMPOSITE as usize + 1] = 42;
        lights[l::Q_CITY_REST as usize + 1] = 45;
        frame[eo_render::Q_WATER as usize + 1] = 60;
        // Inland, the optional FFT and copy can both be absent.
        assert_eq!(super::late_to_water(10, &lights, &frame), Some([20, 12, 3, 0, 0, 15]));
        frame[eo_render::Q_WATER_FFT as usize + 1] = 48;
        frame[eo_render::Q_WATER_PPR as usize + 1] = 53;
        assert_eq!(super::late_to_water(10, &lights, &frame), Some([20, 12, 3, 3, 5, 7]));
        // The mirror pass is timed separately and can finish after reflection.
        lights[l::Q_RT_GLASS as usize + 1] = 39;
        assert_eq!(super::late_to_water(10, &lights, &frame), Some([29, 3, 3, 3, 5, 7]));
        // The light-field feed belongs after water. It must never move this boundary.
        lights[l::Q_LIGHT_FIELD as usize + 1] = 71;
        assert_eq!(super::late_to_water(10, &lights, &frame), Some([29, 3, 3, 3, 5, 7]));
        assert_eq!(super::late_to_water(10, &[], &frame), None);
        lights[l::Q_CITY_REST as usize + 1] = 0;
        assert_eq!(super::late_to_water(10, &lights, &frame), None);
    }

    #[test]
    fn play_budget_caps_high_at_ten_and_keeps_tighter_tiers_and_diagnostics() {
        use super::frame_budget;
        use crate::quality::Quality::*;
        assert_eq!(frame_budget(High, true, None), (10., "1080p play"));
        assert_eq!(frame_budget(Hyper, true, None).0, 10.);
        assert_eq!(frame_budget(Low, true, None).0, 8.);
        assert_eq!(frame_budget(Medium, true, None).0, 10.);
        assert_eq!(frame_budget(High, false, None).0, 16.6);
        assert_eq!(frame_budget(Hyper, false, None).0, 33.3);
        assert_eq!(frame_budget(High, true, Some(7.)).0, 7.);
        assert_eq!(frame_budget(High, true, Some(12.)).0, 12.);
    }

    #[test]
    fn play_budget_rejects_non_finite_and_non_positive_overrides() {
        crate::switch_census::isolated_test("bench::budget_tests::play_budget_rejects_non_finite_and_non_positive_overrides", check_play_budget);
    }

    fn check_play_budget() {
        let parse = |ms: &str| crate::parse_args_from(&["--bench".into(), "--play-look".into(), "--budget-ms".into(), ms.into()]);
        for invalid in ["NaN", "inf", "-1", "0"] {
            assert!(parse(invalid).is_err(), "accepted {invalid}");
        }
        let args = parse("9.5").unwrap();
        assert!(args.play_globals.is_some());
        assert_eq!(args.budget_ms, Some(9.5));
    }

    #[test]
    fn wall_intervals_include_hitches_in_elapsed_time() {
        let times = super::wall_intervals(&[5., 5., 50.]);
        assert_eq!(times["n"], 3);
        assert_eq!(times["elapsed_ms"], 60.);
        assert_eq!(times["median"], 5.);
    }

    #[test]
    fn wall_intervals_cannot_certify_a_whole_frame_without_gpu_times() {
        use super::complete_gpu_timings;
        assert!(complete_gpu_timings(&[3., 6.], 2));
        assert!(!complete_gpu_timings(&[], 0));
        assert!(!complete_gpu_timings(&[], 2));
        assert!(!complete_gpu_timings(&[2.], 2));
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(!complete_gpu_timings(&[bad, 5.], 2));
        }
    }

    #[test]
    fn the_budget_line_has_no_verdict_when_no_standard_segment_ran() {
        assert_eq!(budget_verdict(&[], &[]), "not run");
        assert_eq!(budget_verdict(&["street_walk"], &[]), "PASS");
        assert_eq!(budget_verdict(&["street_walk"], &["street_walk median 12.000 ms".into()]), "FAIL");
    }
}

#[cfg(test)]
mod memory_tests {
    /// The bench's (and each shot's) process memory is read on macOS too: a
    /// live process has pages resident and a footprint, and its peak is at
    /// least what it holds now.
    #[cfg(any(windows, target_os = "macos"))]
    #[test]
    fn process_memory_reads_this_process() {
        let held = vec![1u8; 64 << 20];
        let (resident, peak, private) = super::process_memory();
        assert!(resident >= 64 << 20 && private >= 64 << 20, "resident {resident}, private {private}");
        assert!(peak >= resident, "peak {peak} below resident {resident}");
        drop(held);
    }
}
