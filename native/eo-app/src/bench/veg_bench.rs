//! The vegetation bench paths (VEGETATION-PLAN 8.2): seven walks, orbits and an aerial
//! ring where the city's plants are drawn, so what vegetation costs can be measured per
//! place. Opt-in: `--segments veg` runs all seven, or name any of them; none is in the
//! default list or in `STANDARD_SEGMENTS`, so a bench without them is unchanged.
//!
//! Every pose is a latitude and longitude converted through the city's `GeoFrame` (no map
//! metres here), so a path stands on the same ground at any plan scale. The paths are
//! meant to run with `--play-look`: without it the park, the arbor trees and the ground
//! plants are off, and each path's description says so (`NOT THE PLAY LOOK`, `PARK OFF`).
//!
//! Where each one is and why. Every number below is measured from tracked files by
//! `native/tools/check_veg_bench_paths.py`: sf-city.json.gz (its projection, and its roads,
//! which are OSM ways with their ids and tags), sf-lots-parks.json.gz (the OSM greens and
//! water), sf-tree-sizes.json.gz (the DataSF inventory), sf-tree-allometry.json and
//! golden-gate-park-canopy.bin.gz. None needs `external/`. The tests below check the same
//! places at run time.
//!
//! - `tree_street`: Octavia Boulevard, 150 m at heading 165, from 35 m south of Page Street,
//!   past Rose Street, across Haight Street at its middle, to 38 m short of Market Street.
//!   142 DataSF inventory trees stand within 20 m of the walk (86 Chinese elms, 30 Lombardy
//!   poplars, 5 London planes, 4 Canary Island date palms). The plan asks for the densest
//!   street-tree block; that this one is the densest comes from a city-wide search made
//!   outside the repository and is not checked here, the count is. The line follows the
//!   boulevard's carriageway; the eye is moved onto the nearest drawn sidewalk across it
//!   (`footway`), and the description says how much of the walk found one.
//! - `under_crown`: DataSF tree 13461, a London plane of 50 in DBH in a 4 x 4 ft cutout at
//!   Drumm and California Streets. Its crown is about 18 m across (the Urban Tree Database
//!   equation for Platanus x acerifolia in Berkeley, in the inventory's allometry file,
//!   McPherson et al. 2016), so a 3 m orbit is under it.
//! - `park_trail`: Golden Gate Park's North Creek Trail, OSM way 498095285 (a dirt footway
//!   of three nodes, 86 m), out and back, inside the park polygon (way 158602261).
//! - `forest_walk`: 150 m east through Mount Sutro's forest (OSM nature reserve relation
//!   3307684, wood way 1300650498). PENDING: the plan's 400 stems per hectare stand is the
//!   synthetic stand of a later step (B7); until then this walks whatever is drawn there.
//! - `hill_scrub`: Twin Peaks, 150 m at heading 38 inside OSM scrub way 699313766
//!   (8,516 m2), every sample inside it (the game plants scrub on mapped scrub), downhill
//!   (about 7.5 m lower at its end on the elevation grid).
//! - `lawn_walk`: Golden Gate Park's Polo Field, 150 m west to east through the infield, 56
//!   of 61 samples on the grass pitches (OSM ways 1092676135 and 1092676137).
//! - `canopy_aerial`: a ring 600 m round the park's middle (37.76986, -122.48646), 200 m
//!   over the ground there (the plan's 150-300 m), looking at the middle, once round; 500
//!   of the park's mapped crowns stand within 300 m of the middle, and the ring leaves the
//!   park to the north and the south, over the Richmond and the Sunset.
//!
//! Framing values with no measured source (sweeps, pitches, the orbit's pitch, the aerial
//! ring's radius, the footway search's step) are INFERRED: chosen to frame the subject.
//! The hour, weather and day are the run's (`--time-of-day`, `--weather`), as for every
//! other path: pinning them is an owner decision.

use super::{EYE_HEIGHT_M, Segment, yaw_of};
use crate::World;
use eo_data::geo::GeoFrame;
use eo_render::camera::Camera;
use glam::Vec3;

/// `--segments veg`: every path below.
pub const GROUP: &str = "veg";

/// Samples along a path (the eyes are looked up per frame, as `landmarks_bench` does).
const SAMPLES: usize = 1024;

/// A point by latitude and longitude (degrees, WGS 84 as the city's projection takes them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatLon(pub f64, pub f64);

/// How a path moves the eye.
#[derive(Clone, Copy, Debug)]
pub enum Route {
    /// Along `line` at eye height over the drawn ground, looking along the walk with a
    /// `sweep_deg` swing (1.5 cycles) at `pitch_deg`; `out_and_back` walks it there and
    /// back; `footway` moves the eye onto the nearest drawn sidewalk across the line.
    Walk { line: &'static [LatLon], sweep_deg: f32, pitch_deg: f32, out_and_back: bool, footway: bool },
    /// Once round `centre` at `radius_m`, eye height over the drawn ground, facing it, the
    /// pitch rising from `pitch_deg[0]` to `pitch_deg[1]` and back.
    Orbit { centre: LatLon, radius_m: f64, pitch_deg: [f32; 2] },
    /// Once round `centre` at `radius_m`, `height_m` over the ground at the centre, looking at it.
    Aerial { centre: LatLon, radius_m: f64, height_m: f32 },
}

/// One vegetation bench path.
#[derive(Clone, Copy, Debug)]
pub struct VegPath {
    pub name: &'static str,
    /// What it stresses (VEGETATION-PLAN 8.2).
    pub stresses: &'static str,
    /// Where it is.
    pub place: &'static str,
    pub route: Route,
    /// Why it is not yet the path the plan asks for, if it is not.
    pub pending: Option<&'static str>,
    /// In Golden Gate Park, whose plants are drawn only with `--golden-gate-park` (on in the
    /// play look).
    pub in_park: bool,
}

/// Octavia Boulevard, from 35 m south of Page Street across Haight Street to 38 m short of
/// Market Street (heading 165, 150 m).
const OCTAVIA: [LatLon; 2] = [LatLon(37.77357, -122.42402), LatLon(37.77226, -122.42358)];
/// OSM way 498095285, North Creek Trail (its three nodes).
const NORTH_CREEK_TRAIL: [LatLon; 3] = [LatLon(37.769591, -122.462658), LatLon(37.769540, -122.463331), LatLon(37.769418, -122.463592)];
/// 150 m east through 37.7585, -122.4575 (Mount Sutro).
const SUTRO: [LatLon; 2] = [LatLon(37.7585, -122.458352), LatLon(37.7585, -122.456648)];
/// 150 m at heading 38 inside OSM scrub way 699313766 (Twin Peaks).
const TWIN_PEAKS_SCRUB: [LatLon; 2] = [LatLon(37.748688, -122.448657), LatLon(37.749757, -122.447607)];
/// 150 m west to east through 37.76853, -122.49264 (the Polo Field's infield).
const POLO_FIELD: [LatLon; 2] = [LatLon(37.76853, -122.493492), LatLon(37.76853, -122.491788)];

/// The seven paths, in the plan's order.
pub static PATHS: [VegPath; 7] = [
    VegPath {
        name: "tree_street",
        stresses: "near street trees and the leaf cap",
        place: "Octavia Boulevard from 35 m south of Page Street, past Rose Street and across Haight Street, to 38 m short of Market Street (142 inventory trees within 20 m)",
        route: Route::Walk { line: &OCTAVIA, sweep_deg: 60.0, pitch_deg: 5.0, out_and_back: false, footway: true },
        pending: None,
        in_park: false,
    },
    VegPath {
        name: "under_crown",
        stresses: "one large crown overhead: leaves and overdraw at their worst",
        place: "under DataSF tree 13461, a London plane of 50 in DBH at Drumm and California Streets",
        route: Route::Orbit { centre: LatLon(37.793598, -122.396169), radius_m: 3.0, pitch_deg: [10.0, 60.0] },
        pending: None,
        in_park: false,
    },
    VegPath {
        name: "park_trail",
        stresses: "a park interior under canopy: layers, shade, ground",
        place: "Golden Gate Park's North Creek Trail (OSM way 498095285), out and back",
        route: Route::Walk { line: &NORTH_CREEK_TRAIL, sweep_deg: 45.0, pitch_deg: 0.0, out_and_back: true, footway: false },
        pending: None,
        in_park: true,
    },
    VegPath {
        name: "forest_walk",
        stresses: "closed canopy at 400 stems per hectare",
        place: "Mount Sutro's forest (OSM relation 3307684), 150 m east",
        route: Route::Walk { line: &SUTRO, sweep_deg: 45.0, pitch_deg: 0.0, out_and_back: false, footway: false },
        pending: Some("the 400 stems per hectare stand is the synthetic stand of step B7, not built: this walks what is drawn there today"),
        in_park: false,
    },
    VegPath {
        name: "hill_scrub",
        stresses: "a scrub and grass slope",
        place: "Twin Peaks, down OSM scrub way 699313766 to the north-east",
        route: Route::Walk { line: &TWIN_PEAKS_SCRUB, sweep_deg: 45.0, pitch_deg: 0.0, out_and_back: false, footway: false },
        pending: None,
        in_park: false,
    },
    VegPath {
        name: "lawn_walk",
        stresses: "open lawn at walking height: the ground generator",
        place: "Golden Gate Park's Polo Field infield, west to east",
        route: Route::Walk { line: &POLO_FIELD, sweep_deg: 60.0, pitch_deg: -6.0, out_and_back: false, footway: false },
        pending: None,
        in_park: true,
    },
    VegPath {
        name: "canopy_aerial",
        stresses: "impostors and the canopy surface from 150-300 m",
        place: "a ring round Golden Gate Park's middle, over the park and the Richmond and Sunset",
        route: Route::Aerial { centre: LatLon(37.76986, -122.48646), radius_m: 600.0, height_m: 200.0 },
        pending: None,
        in_park: true,
    },
];

/// Whether `--segments` (`only`) asks for the path `name` through the group.
pub fn in_group(only: &[String], name: &str) -> bool {
    only.iter().any(|s| s == GROUP) && PATHS.iter().any(|p| p.name == name)
}

/// The paths `--segments` asks for (by name or through the group); none without `--segments`.
pub fn wanted(only: Option<&[String]>) -> Vec<&'static VegPath> {
    let Some(only) = only else { return vec![] };
    PATHS.iter().filter(|p| only.iter().any(|o| o == p.name) || in_group(only, p.name)).collect()
}

fn xz(gf: &GeoFrame, p: LatLon) -> Vec3 {
    let [x, z] = gf.plan_xz(p.0, p.1);
    Vec3::new(x as f32, 0.0, z as f32)
}

/// `n + 1` points evenly along a polyline (game x, z), with the direction there.
fn along(line: &[Vec3], n: usize) -> Vec<(Vec3, Vec3)> {
    let lens: Vec<f32> = line.windows(2).map(|w| w[0].distance(w[1])).collect();
    let total: f32 = lens.iter().sum();
    (0..=n)
        .map(|i| {
            let mut s = total * i as f32 / n as f32;
            for (k, w) in line.windows(2).enumerate() {
                if s <= lens[k] || k + 2 == line.len() {
                    let d = (w[1] - w[0]).normalize_or(Vec3::X);
                    return (w[0] + d * s.min(lens[k]), d);
                }
                s -= lens[k];
            }
            unreachable!("a path has two points")
        })
        .collect()
}

/// The path's eye positions on the plan (game x, z; y 0) at `n + 1` samples, before the
/// footway and the ground: the walk's points, the orbit's ring, the aerial ring. The
/// runtime and the tests share it.
pub fn route_xz(gf: &GeoFrame, route: &Route, n: usize) -> Vec<Vec3> {
    match *route {
        Route::Walk { line, out_and_back, .. } => {
            let pts: Vec<Vec3> = line.iter().map(|p| xz(gf, *p)).collect();
            if out_and_back {
                let half = along(&pts, n);
                (0..=n).map(|i| half[(2 * i).min(2 * n - 2 * i)].0).collect()
            } else {
                along(&pts, n).into_iter().map(|(p, _)| p).collect()
            }
        }
        Route::Orbit { centre, radius_m, .. } | Route::Aerial { centre, radius_m, .. } => {
            let c = xz(gf, centre);
            let r = (radius_m * gf.scale) as f32;
            (0..=n)
                .map(|i| {
                    let a = std::f32::consts::TAU * i as f32 / n as f32;
                    c + Vec3::new(a.sin(), 0.0, -a.cos()) * r
                })
                .collect()
        }
    }
}

/// Where the footway search looks across a walk: the 20 m each side of the line the
/// inventory count used, in steps of 0.5 m, from stations 2.5 m apart.
const FOOTWAY_REACH_M: f32 = 20.0;
const FOOTWAY_STEP_M: f32 = 0.5;
const FOOTWAY_STATION_M: f32 = 2.5;

/// Each sample moved onto the nearest drawn sidewalk across the walk (`sidewalk`: whether a
/// plan point is on one; the runtime asks the street world), on the side with more of it; a
/// station with none takes the nearest finding station's offset, and the offsets are
/// averaged over 7 stations so the eye does not jump between sidewalk pieces. Returns the
/// moved samples and the share of stations that found a sidewalk (0: the line as it is).
fn on_footway(sidewalk: impl Fn(Vec3) -> bool, eyes: &[Vec3], len_m: f32) -> (Vec<Vec3>, f32) {
    let stations = ((len_m / FOOTWAY_STATION_M).round() as usize).max(1);
    let line = [eyes[0], eyes[eyes.len() - 1]];
    let samples = along(&line, stations);
    let steps = (FOOTWAY_REACH_M / FOOTWAY_STEP_M) as i32;
    // per station, the nearest sidewalk on each side (right of the walk: +).
    let found: Vec<[Option<f32>; 2]> = samples
        .iter()
        .map(|(p, d)| {
            let right = Vec3::new(-d.z, 0.0, d.x);
            let near = |sign: f32| (1..=steps).map(|k| sign * k as f32 * FOOTWAY_STEP_M).find(|&u| sidewalk(*p + right * u));
            [near(1.0), near(-1.0)]
        })
        .collect();
    let (r, l) = (found.iter().filter(|f| f[0].is_some()).count(), found.iter().filter(|f| f[1].is_some()).count());
    let side = if r >= l { 0 } else { 1 };
    let mut off: Vec<Option<f32>> = found.iter().map(|f| f[side]).collect();
    let hits = off.iter().filter(|o| o.is_some()).count();
    if hits == 0 {
        return (eyes.to_vec(), 0.0);
    }
    // fill the gaps from the nearest station that found one.
    let known: Vec<(usize, f32)> = off.iter().enumerate().filter_map(|(i, o)| o.map(|u| (i, u))).collect();
    for (i, o) in off.iter_mut().enumerate() {
        if o.is_none() {
            *o = known.iter().min_by_key(|(k, _)| k.abs_diff(i)).map(|(_, u)| *u);
        }
    }
    let off: Vec<f32> = off.into_iter().map(|o| o.unwrap_or(0.0)).collect();
    let smooth: Vec<f32> = (0..off.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(3), (i + 3).min(off.len() - 1));
            off[a..=b].iter().sum::<f32>() / (b - a + 1) as f32
        })
        .collect();
    let d = (line[1] - line[0]).normalize_or(Vec3::X);
    let right = Vec3::new(-d.z, 0.0, d.x);
    let moved = eyes
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let t = i as f32 / (eyes.len() - 1).max(1) as f32 * stations as f32;
            let (k, f) = (t.floor() as usize, t.fract());
            let u = smooth[k.min(stations)] * (1.0 - f) + smooth[(k + 1).min(stations)] * f;
            *e + right * u
        })
        .collect();
    (moved, hits as f32 / found.len() as f32)
}

/// What a run leaves out that the path is meant to show, as the start of its description:
/// the paths are meant for `--play-look`, and the park's for a run with the park.
fn left_out(p: &VegPath, play_look: bool, park: bool) -> String {
    let mut s = String::new();
    if !play_look {
        s += "NOT THE PLAY LOOK (run with --play-look: without it the plants are the free camera's defaults, the arbor trees and the ground plants off). ";
    }
    if p.in_park && !park {
        s += "PARK OFF (Golden Gate Park's plants are not drawn without --golden-gate-park or --play-look). ";
    }
    s
}

fn segment(world: &World, gf: &GeoFrame, p: &'static VegPath, left_out: &str, frames: usize, aspect: f32, far: f32) -> Segment {
    let ground = |v: Vec3| super::landmarks_bench::ground(world, v.x, v.z);
    let pending = p.pending.map(|why| format!("PENDING ({why}). ")).unwrap_or_default();
    let head = format!("{left_out}{pending}vegetation path ({}): {}", p.stresses, p.place);
    let flat = route_xz(gf, &p.route, SAMPLES);
    match p.route {
        Route::Walk { sweep_deg, pitch_deg, out_and_back, footway, line } => {
            let len_m: f32 = line.windows(2).map(|w| xz(gf, w[0]).distance(xz(gf, w[1]))).sum();
            let (flat, share) = match (&world.street, footway) {
                (Some(s), true) => on_footway(|v| s.world.paved_layer_at(v.x as f64, v.z as f64) == Some(eo_street::Layer::Sidewalk), &flat, len_m),
                _ => (flat, 0.0),
            };
            let footway_note = if footway { format!(", the eye on the nearest drawn sidewalk at {:.0} % of the walk's stations (else the line)", share * 100.0) } else { String::new() };
            let eyes: Vec<Vec3> = flat.iter().map(|v| Vec3::new(v.x, ground(*v) + EYE_HEIGHT_M, v.z)).collect();
            let (a, b) = (eyes[0], eyes[SAMPLES / if out_and_back { 2 } else { 1 }]);
            Segment {
                name: p.name,
                description: format!(
                    "{head}; eye {EYE_HEIGHT_M} m over the drawn ground, {len_m:.0} m from ({:.0}, {:.0}) to ({:.0}, {:.0}){}{footway_note}, looking along the walk +-{sweep_deg} degrees at pitch {pitch_deg}",
                    a.x,
                    a.z,
                    b.x,
                    b.z,
                    if out_and_back { " and back" } else { "" }
                ),
                camera: Box::new(move |i, n| {
                    let t = i as f32 / n.max(1) as f32;
                    let k = ((t * SAMPLES as f32) as usize).min(SAMPLES);
                    let (from, to) = if k == SAMPLES { (eyes[k - 1], eyes[k]) } else { (eyes[k], eyes[k + 1]) };
                    let dir = Vec3::new(to.x - from.x, 0.0, to.z - from.z).normalize_or(Vec3::NEG_Z);
                    let yaw = yaw_of(dir) + sweep_deg.to_radians() * (std::f32::consts::TAU * 1.5 * t).sin();
                    Camera { far, ..Camera::new(eyes[k], yaw, pitch_deg.to_radians(), aspect) }
                }),
                frames,
                paced: false,
                streams: true,
            }
        }
        Route::Orbit { centre, radius_m, pitch_deg } => {
            let c = xz(gf, centre);
            let eyes: Vec<Vec3> = flat.iter().map(|v| Vec3::new(v.x, ground(*v) + EYE_HEIGHT_M, v.z)).collect();
            Segment {
                name: p.name,
                description: format!(
                    "{head}; once round ({:.1}, {:.1}) at {radius_m} m, eye {EYE_HEIGHT_M} m over the drawn ground, facing it, pitch {} to {} and back degrees",
                    c.x, c.z, pitch_deg[0], pitch_deg[1]
                ),
                camera: Box::new(move |i, n| {
                    let t = i as f32 / n.max(1) as f32;
                    let eye = eyes[((t * SAMPLES as f32) as usize).min(SAMPLES)];
                    let pitch = pitch_deg[0] + (pitch_deg[1] - pitch_deg[0]) * (std::f32::consts::PI * t).sin();
                    Camera { far, ..Camera::new(eye, yaw_of(Vec3::new(c.x - eye.x, 0.0, c.z - eye.z)), pitch.to_radians(), aspect) }
                }),
                frames,
                paced: false,
                streams: true,
            }
        }
        Route::Aerial { centre, radius_m, height_m } => {
            let c = xz(gf, centre);
            let at = Vec3::new(c.x, ground(c), c.z);
            let y = at.y + height_m * gf.height_scale as f32;
            let eyes: Vec<Vec3> = flat.iter().map(|v| Vec3::new(v.x, y, v.z)).collect();
            Segment {
                name: p.name,
                description: format!("{head}; once round ({:.0}, {:.0}) at {radius_m} m, {height_m} m over the ground there (y {y:.0}), looking at it", c.x, c.z),
                camera: Box::new(move |i, n| {
                    let t = i as f32 / n.max(1) as f32;
                    super::look_at(eyes[((t * SAMPLES as f32) as usize).min(SAMPLES)], at, far, aspect, eo_render::camera::GAME_FOV_Y_DEG)
                }),
                frames,
                paced: false,
                streams: true,
            }
        }
    }
}

/// The paths `--segments` asks for; none without it (the default list is unchanged).
pub fn segments(world: &World, args: &crate::Args, frames: usize, aspect: f32, far: f32) -> Vec<Segment> {
    let wanted = wanted(args.segments.as_deref());
    if wanted.is_empty() {
        return vec![];
    }
    let gf = GeoFrame::of_city(&world.city.meta);
    let (play_look, park) = (args.play_globals.is_some(), args.golden_gate_park);
    wanted
        .into_iter()
        .map(|p| {
            let note = left_out(p, play_look, park);
            if !note.is_empty() {
                eprintln!("bench: {}: {}", p.name, note.trim_end());
            }
            segment(world, &gf, p, &note, frames, aspect, far)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::groundscale;
    use eo_data::roof_colours::PlanFrame;

    fn frame(scale: f64) -> GeoFrame {
        let f = eo_data::Frame::sf();
        GeoFrame::new(PlanFrame { center_lat: f.center_lat, center_lon: f.center_lon, m_per_deg_lat: f.m_per_deg_lat, m_per_deg_lon: f.m_per_deg_lon }, scale, groundscale::height_scale())
    }

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    const NAMES: [&str; 7] = ["tree_street", "under_crown", "park_trail", "forest_walk", "hill_scrub", "lawn_walk", "canopy_aerial"];

    #[test]
    fn the_group_names_the_seven_paths() {
        assert_eq!(PATHS.map(|p| p.name), NAMES);
        let names = |only: &[&str]| wanted(Some(&strings(only))).iter().map(|p| p.name).collect::<Vec<_>>();
        assert_eq!(names(&["veg"]), NAMES, "the group is the seven, in order");
        assert_eq!(names(&["street_walk", "veg", "tree_street"]), NAMES, "each once");
        assert_eq!(names(&["street_walk", "lawn_walk"]), ["lawn_walk"], "by name without the group");
        assert!(in_group(&strings(&["veg"]), "under_crown"));
        assert!(!in_group(&strings(&["veg"]), "street_walk"));
        assert!(!in_group(&strings(&["under_crown"]), "under_crown"), "by name, not through the group");
        assert_eq!(wanted(None).len(), 0, "no path without --segments");
        assert_eq!(wanted(Some(&strings(&["street_walk"]))).len(), 0);
        assert_eq!(PATHS.iter().filter(|p| p.pending.is_some()).map(|p| p.name).collect::<Vec<_>>(), ["forest_walk"]);
    }

    #[test]
    fn the_default_paths_are_unchanged() {
        assert_eq!(super::super::STANDARD_SEGMENTS, ["street_walk", "elevated_sweep", "authored_street", "kit_street", "sidewalk_walk"]);
        for p in &PATHS {
            assert!(!super::super::STANDARD_SEGMENTS.contains(&p.name), "{} is not a budget path", p.name);
        }
    }

    #[test]
    fn every_pose_is_on_land_inside_the_map() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let land = eo_data::LandCover::load(&paths).unwrap();
        let (_, water) = eo_landmarks::plaza::load_areas(&paths.repo_root).unwrap();
        let wet = |p: Vec3| water.iter().any(|w| eo_landmarks::plaza::in_rings(std::slice::from_ref(&w.polygon), p.x as f64, p.z as f64) && !eo_landmarks::plaza::in_rings(&w.holes, p.x as f64, p.z as f64));
        let gf = frame(groundscale::scale());
        for p in &PATHS {
            let pts = route_xz(&gf, &p.route, 64);
            // the aerial ring's eye is in the air: its middle is on land, the ring over the map
            let ground_pts: Vec<Vec3> = match p.route {
                Route::Aerial { centre, .. } => vec![xz(&gf, centre)],
                _ => pts.clone(),
            };
            for v in &pts {
                assert!(elevation.sample_surveyed(v.x as f64, v.z as f64).is_some(), "{}: ({:.0}, {:.0}) is off the elevation grid", p.name, v.x, v.z);
                assert_ne!(land.class_at(v.x as f64, v.z as f64), 0, "{}: ({:.0}, {:.0}) is off the land-cover raster", p.name, v.x, v.z);
            }
            for v in &ground_pts {
                let y = elevation.sample_surveyed(v.x as f64, v.z as f64).unwrap();
                assert!(y > eo_data::SEA_LEVEL_Y, "{}: ({:.0}, {:.0}) at {y:.1} m is under the sea", p.name, v.x, v.z);
                assert_ne!(land.class_at(v.x as f64, v.z as f64), 80, "{}: ({:.0}, {:.0}) is open water (land cover)", p.name, v.x, v.z);
                assert!(!wet(*v), "{}: ({:.0}, {:.0}) is in an OSM water polygon", p.name, v.x, v.z);
            }
        }
    }

    #[test]
    fn the_paths_stand_where_their_data_says() {
        let paths = eo_data::DataPaths::discover().unwrap();
        // the inventory's metres are the survey's (1:1)
        let survey = frame(1.0);
        let trees = eo_data::tree_sizes::TreeSizes::load(&paths).unwrap();
        let path = |n: &str| PATHS.iter().find(|p| p.name == n).unwrap();
        // under_crown: on tree 13461, a London plane of 50 in DBH
        let Route::Orbit { centre, .. } = path("under_crown").route else { panic!("under_crown orbits") };
        let c = xz(&survey, centre);
        let t = trees.trees.iter().find(|t| t.treeid == 13461).expect("tree 13461 in the inventory");
        assert!(((t.x - c.x as f64).powi(2) + (t.z - c.z as f64).powi(2)).sqrt() < 0.5, "tree 13461 at ({}, {}), the orbit's centre at ({}, {})", t.x, t.z, c.x, c.z);
        assert!(trees.species[t.species as usize].contains("Platanus"), "{}", trees.species[t.species as usize]);
        assert_eq!(t.dbh_in, Some(50.0));
        // tree_street: at least 100 inventory trees within 20 m of the walk (142 on the list in the repository, 2026-12)
        let Route::Walk { line, .. } = path("tree_street").route else { panic!("tree_street walks") };
        let (a, b) = (xz(&survey, line[0]), xz(&survey, line[1]));
        let near = trees
            .trees
            .iter()
            .filter(|t| {
                let p = Vec3::new(t.x as f32, 0.0, t.z as f32);
                let d = b - a;
                let s = ((p - a).dot(d) / d.length_squared()).clamp(0.0, 1.0);
                p.distance(a + d * s) <= FOOTWAY_REACH_M
            })
            .count();
        assert!(near >= 100, "{near} inventory trees within {FOOTWAY_REACH_M} m of tree_street");
        // the park and hill walks inside their OSM polygons (the greens at this process's plan)
        let (greens, _) = eo_landmarks::plaza::load_areas(&paths.repo_root).unwrap();
        let gf = frame(groundscale::scale());
        let inside = |id: &str, v: Vec3| {
            let g = greens.iter().find(|g| g.id == format!("osm-green-{id}")).unwrap_or_else(|| panic!("green {id}"));
            eo_landmarks::plaza::in_rings(std::slice::from_ref(&g.polygon), v.x as f64, v.z as f64) && !eo_landmarks::plaza::in_rings(&g.holes, v.x as f64, v.z as f64)
        };
        let share = |name: &str, ids: &[&str]| {
            let pts = route_xz(&gf, &path(name).route, 60);
            pts.iter().filter(|v| ids.iter().any(|id| inside(id, **v))).count() as f64 / pts.len() as f64
        };
        assert_eq!(share("park_trail", &["w158602261"]), 1.0, "park_trail inside Golden Gate Park");
        assert_eq!(share("hill_scrub", &["w699313766"]), 1.0, "hill_scrub inside the scrub");
        assert_eq!(share("forest_walk", &["r3307684"]), 1.0, "forest_walk inside the Mount Sutro reserve");
        assert_eq!(share("lawn_walk", &["w158602261"]), 1.0, "lawn_walk inside Golden Gate Park");
        let lawn = share("lawn_walk", &["w1092676135", "w1092676137"]);
        assert!(lawn >= 0.9, "lawn_walk {:.0} % on the Polo Field's pitches", lawn * 100.0);
        let Route::Aerial { centre, .. } = path("canopy_aerial").route else { panic!("canopy_aerial is aerial") };
        assert!(inside("w158602261", xz(&gf, centre)), "canopy_aerial round the park");
        // `in_park` (the PARK OFF note) is set on the paths in Golden Gate Park, and only on them
        for p in &PATHS {
            let in_park = match p.route {
                Route::Aerial { centre, .. } | Route::Orbit { centre, .. } => inside("w158602261", xz(&gf, centre)),
                Route::Walk { .. } => share(p.name, &["w158602261"]) > 0.5,
            };
            assert_eq!(p.in_park, in_park, "{}: in_park", p.name);
        }
        // hill_scrub walks down the hill (its description says so)
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let Route::Walk { line, .. } = path("hill_scrub").route else { panic!("hill_scrub walks") };
        let [a, b] = [line[0], line[line.len() - 1]].map(|q| {
            let v = xz(&gf, q);
            elevation.sample_surveyed(v.x as f64, v.z as f64).unwrap()
        });
        assert!(b < a, "hill_scrub descends: {a:.1} m to {b:.1} m");
    }

    #[test]
    fn walks_are_their_measured_lengths() {
        let gf = frame(1.0);
        for p in &PATHS {
            if let Route::Walk { line, .. } = p.route {
                let len: f32 = line.windows(2).map(|w| xz(&gf, w[0]).distance(xz(&gf, w[1]))).sum();
                let want = if p.name == "park_trail" { 86.1 } else { 150.0 };
                assert!((len - want).abs() < 1.0, "{}: {len:.1} m", p.name);
            }
        }
        // out and back returns to the start, through the far end at the middle
        let Route::Walk { line, .. } = PATHS[2].route else { unreachable!() };
        let pts = route_xz(&gf, &PATHS[2].route, 64);
        assert!(pts[0].distance(pts[64]) < 1e-3);
        assert!(pts[32].distance(xz(&gf, line[2])) < 1e-3);
    }

    /// A 100 m walk east along z = 0 (the right of the walk is +z, south), sampled as a path is.
    fn east_walk() -> Vec<Vec3> {
        along(&[Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)], SAMPLES).into_iter().map(|(p, _)| p).collect()
    }

    #[test]
    fn the_footway_moves_the_eye_onto_the_nearest_sidewalk() {
        let eyes = east_walk();
        // a sidewalk band 6-9 m to the right, missing for 40 <= x < 60: 8 of the 41 stations
        // (2.5 m apart) find none and take the nearest finding station's 6 m
        let band = |p: Vec3| (6.0..=9.0).contains(&p.z) && !(40.0..60.0).contains(&p.x);
        let (moved, share) = on_footway(band, &eyes, 100.0);
        assert!((share - 33.0 / 41.0).abs() < 1e-6, "share {share}");
        assert_eq!(moved.len(), eyes.len());
        for (m, e) in moved.iter().zip(&eyes) {
            assert!((m.x - e.x).abs() < 1e-4 && (m.z - 6.0).abs() < 1e-4, "{e} moved to {m}, not onto the band's near edge");
        }
        // no sidewalk in reach: the line as it is, share 0
        let (moved, share) = on_footway(|_| false, &eyes, 100.0);
        assert_eq!(share, 0.0);
        assert_eq!(moved, eyes);
        // a band past the 20 m reach is not found
        let (moved, share) = on_footway(|p: Vec3| p.z > FOOTWAY_REACH_M + 0.25, &eyes, 100.0);
        assert_eq!((share, moved == eyes), (0.0, true));
    }

    #[test]
    fn the_footway_takes_the_side_with_more_sidewalk_and_eases_between_offsets() {
        let eyes = east_walk();
        // the left (north, -z) has a band 3-5 m out all along; the right one only near the start
        let both = |p: Vec3| (-5.0..=-3.0).contains(&p.z) || ((6.0..=9.0).contains(&p.z) && p.x < 20.0);
        let (moved, share) = on_footway(both, &eyes, 100.0);
        assert_eq!(share, 1.0, "every station finds the left band");
        assert!(moved.iter().all(|m| (m.z + 3.0).abs() < 1e-4), "on the left band's near edge");
        // the band steps from 4 m to 8 m out at x = 50: the eye eases across it over the
        // 7-station average (15 m), and never jumps more than a station's share of the step
        let step = |p: Vec3| if p.x < 50.0 { (4.0..=5.0).contains(&p.z) } else { (8.0..=9.0).contains(&p.z) };
        let (moved, _) = on_footway(step, &eyes, 100.0);
        assert!((moved[0].z - 4.0).abs() < 1e-4 && (moved[SAMPLES].z - 8.0).abs() < 1e-4);
        assert!(moved.windows(2).all(|w| w[1].z >= w[0].z - 1e-5), "monotonic across the step");
        let max_jump = moved.windows(2).map(|w| w[1].z - w[0].z).fold(0.0f32, f32::max);
        assert!(max_jump < 4.0 / 7.0, "a jump of {max_jump} m between samples");
        let eased: Vec<f32> = moved.iter().filter(|m| (m.x - 50.0).abs() < 7.5).map(|m| m.z).collect();
        assert!(eased.iter().any(|&z| z > 4.5 && z < 7.5), "eased across the step, not stepped");
    }

    #[test]
    fn the_description_says_when_the_run_is_not_the_play_look() {
        let parse = |a: &[&str]| crate::parse_args_from(&strings(a)).unwrap();
        let play = parse(&["--bench", "--play-look", "--segments", "veg"]);
        assert!(play.play_globals.is_some() && play.golden_gate_park, "the play look draws the park");
        for p in &PATHS {
            assert_eq!(left_out(p, true, true), "", "{}", p.name);
            let plain = left_out(p, false, false);
            assert!(plain.starts_with("NOT THE PLAY LOOK"), "{}: {plain}", p.name);
            assert_eq!(plain.contains("PARK OFF"), p.in_park, "{}: {plain}", p.name);
            assert_eq!(left_out(p, false, true).contains("PARK OFF"), false, "{}: the park is on", p.name);
        }
        let free = parse(&["--bench", "--segments", "veg"]);
        assert!(free.play_globals.is_none() && !free.golden_gate_park, "a plain bench is not the play look and has no park");
    }
}
