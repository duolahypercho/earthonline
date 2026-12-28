//! The scale check card: `eo-app --scale-card --out DIR` (1920 x 1080 unless
//! a size is given), the acceptance test for a true 1:1 world. Six stills,
//! each with the player's body standing at a known spot, taken as the
//! `--shots` stills are (shots.rs: settled, converged, a manifest each):
//!
//! * `a-garage-door`: beside the roller garage door of a stucco row; its
//!   front's width judged against the same building's surveyed footprint;
//! * `b-front-door`: beside a house's front door at grade, a door the camera sees;
//! * `c-stoop`: on the top step of a row house's stoop, at its door;
//! * `d-parked-car`: on the footway beside a parked sedan, a man beside her;
//! * `e-bedroom`: in the 21 Beaver Street house (`--beaver-house`), beside the
//!   bed (judged against a queen, the owner's target), the bedroom's doorway in view;
//! * `f-street`: the street in front of pose a's stucco row, looked along from
//!   its centreline at its plain section nearest the row (`find_section`): kerb
//!   to kerb, each sidewalk, the right of way and facade to facade (where a
//!   facade stands on each side), each judged against the street's and the
//!   footprints' surveyed (1:1) records, so a run on a wider ground plan fails them.
//!
//! Every place is found from the data, nearest the anchor first
//! (`--scale-card-at LAT,LON`; the Sunset's 37th Avenue by default): the kit
//! buildings as the kit tiles cook them (eo-kit `plan_building` on the floor
//! eo-render's `kit_floor` gives), the parked cars the props place, the
//! house's own collision boxes, the street world's drawn layers. The targets
//! a plan scale changes come from the files as surveyed, before the ground
//! plan scales them: the footprints through eo-data `City::load_at(.., 1.0)`,
//! the street records as `street-city.json.gz` carries them, the sidewalk
//! standards through eo-data `standards.rs`.
//!
//! After each still the frame is drawn twice more with its depth kept
//! (`depth_probe`): with the people and without them. The difference is the
//! drawn bodies: each person's height is read from the frame (crown over the
//! drawn ground under the feet) and her feet are judged on that ground
//! (floating, sunk or hidden fail). The depth also says what is in view: a door
//! is judged only when the camera sees it, and no ruler is drawn over
//! anything out of view.
//!
//! Beside each `<pose>.png` and its manifest `<pose>.json` (whose
//! `scale_card` entry holds the measurements, each with where it was taken
//! from), `<pose>-ruler.png` draws every measurement in view as a ruler projected
//! through the shot's camera, the real target ticked on it and written
//! beside the measured value, with a pass or a fail within the tolerance
//! (`--scale-card-tolerance`, 0.03). `scale-card.json` sums the card up and
//! `scale-card-sheet.png` puts the ruler frames side by side. The traffic and
//! people (and the parked cars, but the one measured) between a camera and
//! what it measures are left out of the frame. `--shots-only` picks poses;
//! `--scale-card-match FILE` takes each pose's camera from an earlier card's
//! `scale-card.json` (same lens, pitch and place relative to the subject), so
//! a before/after pair is camera-matched.

use super::depth_probe::{self, Depth};
use super::shots::{self, Io, Shot};
use crate::agents::AgentRuntime;
use crate::{Args, World};
use anyhow::{Context, Result};
use eo_agents::GpuAgent;
use eo_agents::library::Library;
use eo_data::geo::GeoFrame;
use eo_kit::city::KitCity;
use eo_kit::elevation::Shape;
use eo_kit::frame::Edge;
use eo_kit::pipeline::Planned;
use eo_render::camera::Camera;
use eo_render::kit::KitSet;
use eo_render::sky::WeatherMode;
use eo_sky::Kind;
use eo_street::{Layer, StreetWorld};
use eo_ui::text::{ATLAS_SIZE, Stack, TextStyle, TextSystem};
use glam::{DVec2, DVec3, Vec3};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// The owner's real targets (2026-12-03), metres: a woman and a man in
/// shoes (CDC NHANES mean statures 1.613 / 1.750 m barefoot plus about 3 cm).
const WOMAN_M: f64 = 1.64;
const MAN_M: f64 = 1.78;
/// The standard entry door leaf, 6 ft 8 in.
const DOOR_LEAF_M: f64 = 2.03;
/// An interior door, 2 ft 8 in by 6 ft 8 in.
const INTERIOR_DOOR_M: (f64, f64) = (0.81, 2.03);
/// A garage door opening, 7 ft.
const GARAGE_OPENING_M: f64 = 2.13;
/// The upper storey of a Sunset tract house (SF Planning sections, eo-kit stucco_row.rs).
const STUCCO_UPPER_STOREY_M: f64 = 2.67;
/// A mid-size sedan's roof over the road.
const SEDAN_ROOF_M: f64 = 1.45;
/// A made bed's mattress top over the floor.
const BED_TOP_M: f64 = 0.60;
/// The standard US mattresses, width x length (m).
const MATTRESSES: [(&str, f64, f64); 6] = [("twin", 0.97, 1.91), ("twin XL", 0.97, 2.03), ("full", 1.37, 1.91), ("queen", 1.52, 2.03), ("king", 1.93, 2.03), ("California king", 1.83, 2.13)];
/// The bed the owner asked for (2026-12-03): a queen; the bed is judged against it, not the nearest standard.
const BED_ASKED: &str = "queen";
/// A Sunset tract lot's frontage (25 ft): context in the notes only, never a target.
const SUNSET_LOT_M: f64 = 7.62;
/// Pass within this fraction of the target (`--scale-card-tolerance`).
const TOLERANCE: f64 = 0.03;
/// The default anchor (latitude, longitude): the Sunset's 37th Avenue, the scale investigation's stucco row.
const ANCHOR: [f64; 2] = [37.75245, -122.4959];
const HOUR: f64 = 12.5;
/// The camera's lens over the ground (a standing person's eye), m.
const EYE_M: f64 = 1.6;
/// The subject stands this far out from a facade, m.
const STAND_OUT_M: f64 = 0.45;
/// The nearest records tried per pose.
const CANDIDATES: usize = 60_000;
/// Traffic, people and parked cars within this of a camera's line to what it measures are left out, m.
const SIGHT_CLEAR_M: f64 = 1.2;
const POSES: [&str; 6] = ["a-garage-door", "b-front-door", "c-stoop", "d-parked-car", "e-bedroom", "f-street"];
/// A thing is in view when this share of its points is (`depth_probe::Depth::sees`).
const SEEN_MIN: f64 = 0.5;
/// A point is in view when no drawn surface stands nearer than it by more than this (m, plus 1 % of its distance).
const SEEN_SLACK_M: f64 = 0.10;
/// The soles are on the drawn ground within this (m), neither floating nor sunk.
const FEET_TOL_M: f64 = 0.03;
/// Fewer drawn pixels than this and the body is hidden (or off the frame).
const BODY_MIN_PX: usize = 150;
/// A body pixel: the frame with the body nearer there than the frame without it by this (m, plus 0.2 % of the distance).
const BODY_DEPTH_M: f64 = 0.03;
/// The street section is read in steps of this (m) and out to this from the centreline (m).
const SECTION_STEP_M: f64 = 0.02;
const SECTION_REACH_M: f64 = 45.0;
/// Stations for the section are tried this far apart along the street (m), this far clear of its junction trims (m).
const SECTION_STRIDE_M: f64 = 0.25;
const SECTION_TRIM_CLEAR_M: f64 = 3.0;
/// A plain section: the street the same (each kerb and walk's back edge within
/// `SECTION_SAME_M`, no ramp) this far either way along it (m).
const SECTION_GUARD_M: f64 = 0.5;
const SECTION_SAME_M: f64 = 0.03;
/// A wall this close behind the walk's back edge (m) is what ends the walk: not a plain walk.
const SECTION_WALL_M: f64 = 0.05;
/// The street's other runs are tried within this of the subject (m), when its own run has no plain section.
const SECTION_STREET_REACH_M: f64 = 150.0;
/// The street camera stands this far along the centreline from the section (m), the first that frames it.
const STREET_CAMERA_M: [f64; 3] = [22.0, 26.0, 30.0];
/// The surveyed records near pose a's building are kept within this (m).
const SURVEY_REACH_M: f64 = 250.0;
/// Pose b tries this many homes for a door the camera sees.
const DOOR_TRIES: usize = 3;

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

fn anchor() -> Result<[f64; 2]> {
    match arg("--scale-card-at") {
        None => Ok(ANCHOR),
        Some(v) => {
            let p: Vec<f64> = v.split(',').map(|s| s.trim().parse::<f64>()).collect::<std::result::Result<_, _>>().with_context(|| format!("--scale-card-at {v}: LAT,LON"))?;
            anyhow::ensure!(p.len() == 2 && (-90.0..=90.0).contains(&p[0]) && (-180.0..=180.0).contains(&p[1]), "--scale-card-at {v}: LAT,LON");
            Ok([p[0], p[1]])
        }
    }
}

/// `--scale-card-pin a=ID,b=ID,c=ID`: the building a pose tries first (its record id,
/// `sf-building-...`, or its key), so a run on another plan can stand at the same doors.
fn pins() -> Vec<(char, String)> {
    arg("--scale-card-pin")
        .map(|v| v.split(',').filter_map(|p| p.split_once('=')).filter_map(|(k, id)| Some((k.trim().chars().next()?, id.trim().to_string()))).collect())
        .unwrap_or_default()
}

/// `--scale-card-match FILE`: an earlier card's `scale-card.json`; each pose's `camera_local` by name.
fn matches() -> Result<Option<(String, HashMap<String, Value>)>> {
    let Some(path) = arg("--scale-card-match") else { return Ok(None) };
    let v: Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("--scale-card-match {path}"))?).with_context(|| format!("--scale-card-match {path}: not JSON"))?;
    let m = v["poses"].as_array().map(|a| a.iter().filter_map(|c| Some((c["pose"].as_str()?.to_string(), c.get("camera_local")?.clone()))).collect()).unwrap_or_default();
    Ok(Some((path, m)))
}

fn tolerance() -> Result<f64> {
    let t = shots::arg_f64("--scale-card-tolerance")?.unwrap_or(TOLERANCE);
    anyhow::ensure!(t > 0.0 && t < 1.0, "--scale-card-tolerance {t} is not a fraction (0.03 is 3 %)");
    Ok(t)
}

fn anchor_xz(world: &World) -> Result<DVec2> {
    let [lat, lon] = anchor()?;
    let [x, z] = GeoFrame::of_city(&world.city.meta).plan_xz(lat, lon);
    Ok(DVec2::new(x, z))
}

/// The camera the bench streams in at before the card: over the anchor.
pub fn first_camera(world: &World, args: &Args, aspect: f32) -> Result<Camera> {
    let p = anchor_xz(world)?;
    let eye = DVec3::new(p.x, world.elevation.ground(p.x, p.y) + EYE_M, p.y);
    Ok(Camera { far: args.far, ..Camera::new(eye.as_vec3(), 0.0, 0.0, aspect) })
}

// ---------------------------------------------------------------------------
// Measurements.
// ---------------------------------------------------------------------------

/// One measured size: what, how big as drawn (NaN: nothing drawn to measure),
/// the real target (None: recorded, not judged), where it was read from, its
/// ruler in the world and the points of the thing measured (for the in-view test).
#[derive(Clone, Debug)]
struct Item {
    key: &'static str,
    label: String,
    measured: f64,
    target: Option<f64>,
    /// Judged within this many metres of the target instead of the tolerance (a target of 0).
    abs_tol: Option<f64>,
    note: String,
    source: String,
    ruler: Option<[DVec3; 2]>,
    /// Points on the thing measured (empty: the ruler's own).
    probe: Vec<DVec3>,
    /// Judged only when in view (a door): out of view it is UNSEEN, not judged.
    must_see: bool,
    /// The share of `probe` in view in the frame (None: not tested).
    seen: Option<f64>,
    /// A FAIL whatever the numbers say (a body hidden, sunk or floating; a leaf not drawn).
    fail: Option<String>,
}

impl Item {
    fn new(key: &'static str, label: &str, measured: f64, target: Option<f64>, source: &str) -> Self {
        Self { key, label: label.into(), measured, target, abs_tol: None, note: String::new(), source: source.into(), ruler: None, probe: vec![], must_see: false, seen: None, fail: None }
    }
    fn note(mut self, n: impl Into<String>) -> Self {
        self.note = n.into();
        self
    }
    fn ruler(mut self, a: DVec3, b: DVec3) -> Self {
        self.ruler = Some([a, b]);
        self
    }
    fn probe(mut self, pts: Vec<DVec3>) -> Self {
        self.probe = pts;
        self
    }
    fn must_see(mut self) -> Self {
        self.must_see = true;
        self
    }
    fn within(mut self, metres: f64) -> Self {
        self.abs_tol = Some(metres);
        self
    }
    fn failing(mut self, why: Option<String>) -> Self {
        self.fail = why;
        self
    }
    fn unseen(&self) -> bool {
        self.seen.is_some_and(|s| s < SEEN_MIN)
    }
    /// The points the in-view test reads: the probe, else nine along the ruler.
    fn probe_points(&self) -> Vec<DVec3> {
        if !self.probe.is_empty() {
            return self.probe.clone();
        }
        self.ruler.map(|[a, b]| (0..=8).map(|t| a.lerp(b, t as f64 / 8.0)).collect()).unwrap_or_default()
    }
    /// Its ruler is drawn: it has one and it is in view (or the view was not tested).
    fn shows_ruler(&self) -> bool {
        self.ruler.is_some() && !self.unseen()
    }
    /// PASS, FAIL, UNSEEN (a door out of view: not judged) or INFO, with the
    /// difference from the target (a fraction, or metres for an absolute one).
    fn verdict(&self, tol: f64) -> (&'static str, Option<f64>, Option<f64>) {
        let rel = self.target.filter(|t| *t > 0.0 && self.measured.is_finite() && self.abs_tol.is_none()).map(|t| self.measured / t - 1.0);
        let abs = self.target.filter(|_| self.abs_tol.is_some() && self.measured.is_finite()).map(|t| self.measured - t);
        if self.must_see && self.unseen() && self.fail.is_none() {
            return ("UNSEEN", rel, abs);
        }
        if self.fail.is_some() || (self.target.is_some() && !self.measured.is_finite()) {
            return ("FAIL", rel, abs);
        }
        match (rel, abs, self.abs_tol) {
            (_, Some(d), Some(a)) => (if d.abs() <= a { "PASS" } else { "FAIL" }, None, Some(d)),
            (Some(d), _, _) => (if d.abs() <= tol { "PASS" } else { "FAIL" }, Some(d), None),
            _ => ("INFO", None, None),
        }
    }
    fn judged(&self, tol: f64) -> bool {
        matches!(self.verdict(tol).0, "PASS" | "FAIL")
    }
    fn json(&self, tol: f64) -> Value {
        let (v, rel, abs) = self.verdict(tol);
        let r = |x: f64| (x * 1e4).round() / 1e4;
        json!({
            "key": self.key, "label": self.label, "measured_m": self.measured.is_finite().then(|| r(self.measured)), "target_m": self.target,
            "delta_pct": rel.map(|d| (d * 1e3).round() / 10.0), "delta_m": abs.map(r), "tolerance_pct": tol * 100.0, "tolerance_m": self.abs_tol,
            "verdict": v, "fail": self.fail, "in_view_share": self.seen.map(|s| (s * 1e3).round() / 1e3), "judged_only_in_view": self.must_see,
            "ruler_drawn": self.shows_ruler(), "note": self.note, "source": self.source,
            "ruler_world": self.ruler.map(|[a, b]| [a.to_array(), b.to_array()]),
        })
    }
    /// One line for the panel.
    fn line(&self, tol: f64) -> String {
        let (v, rel, abs) = self.verdict(tol);
        let mut t = match (v, self.target) {
            ("UNSEEN", _) => format!("unseen  {}: {:.2} m  ·  not in view: not judged", self.label, self.measured),
            ("INFO", _) if !self.measured.is_finite() => format!("info  {}: not measured", self.label),
            ("INFO", _) => format!("info  {}: {:.2} m", self.label, self.measured),
            (_, Some(t)) if !self.measured.is_finite() => format!("{v}  {}: none drawn  ·  real {t:.2} m", self.label),
            (_, Some(_)) if abs.is_some() => format!("{v}  {}: {:+.2} m  ·  within ±{:.2} m", self.label, self.measured, self.abs_tol.unwrap_or(0.0)),
            (_, Some(t)) => format!("{v}  {}: {:.2} m  ·  real {t:.2} m  ·  {:+.1} %", self.label, self.measured, rel.unwrap_or(0.0) * 100.0),
            (_, None) => format!("{v}  {}", self.label),
        };
        if let Some(f) = &self.fail {
            t.push_str(&format!("  ·  {f}"));
        }
        if self.ruler.is_some() && !self.shows_ruler() && v != "UNSEEN" {
            t.push_str("  (not in view: no ruler)");
        }
        t
    }
}

/// A person in the frame: feet and the people pool index (the body faces the camera).
#[derive(Clone, Copy, Debug)]
struct Person {
    feet: DVec3,
    pool: usize,
}

/// A pose's frame of reference: what it is of (a door's sill, a car's centre,
/// the bed, the street's centreline) and its level axes (`u` along, `n` out
/// toward the camera's side), so a later run can stand its camera at the same place.
#[derive(Clone, Copy, Debug)]
struct Local {
    anchor: DVec3,
    u: DVec2,
    n: DVec2,
}

impl Local {
    fn axes(&self) -> (DVec3, DVec3) {
        (DVec3::new(self.u.x, 0.0, self.u.y), DVec3::new(self.n.x, 0.0, self.n.y))
    }
    /// The camera in this frame: its eye and its forward on (u, up, n), its lens.
    fn json(&self, cam: &Camera) -> Value {
        let (u, n) = self.axes();
        let d = cam.eye.as_dvec3() - self.anchor;
        let f = cam.forward().as_dvec3();
        json!({
            "anchor": self.anchor.to_array(), "u": [self.u.x, self.u.y], "n": [self.n.x, self.n.y],
            "eye": [d.dot(u), d.y, d.dot(n)], "forward": [f.dot(u), f.y, f.dot(n)], "fov_y_deg": cam.fov_y_deg, "pitch_rad": cam.pitch,
        })
    }
    /// The camera an earlier card's `camera_local` stands at in this frame (same lens and pitch).
    fn camera(&self, v: &Value, aspect: f64, far: f32) -> Option<Camera> {
        let three = |k: &str| -> Option<[f64; 3]> {
            let a = v.get(k)?.as_array()?;
            Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?])
        };
        let (e, f, fov) = (three("eye")?, three("forward")?, v.get("fov_y_deg")?.as_f64()?);
        let (u, n) = self.axes();
        let eye = self.anchor + u * e[0] + DVec3::Y * e[1] + n * e[2];
        let fwd = u * f[0] + DVec3::Y * f[1] + n * f[2];
        let (yaw, pitch) = shots::aim(eye, eye + fwd, 0.0);
        Some(shots::camera(eye, yaw, pitch, fov, far, aspect as f32))
    }
}

/// The building pose a stood at, for the street pose in front of it.
#[derive(Clone, Copy, Debug)]
struct Front {
    rec: usize,
    start: DVec2,
    end: DVec2,
    /// Outward (toward the street).
    n: DVec2,
}

/// A pose ready to take.
struct Pose {
    name: &'static str,
    what: String,
    cam: Camera,
    people: Vec<Person>,
    items: Vec<Item>,
    /// The parked car the pose is of (kept in the frame).
    car: Option<[f32; 3]>,
    /// Points the camera's sight lines run to (what is measured), for the clearing.
    sights: Vec<DVec3>,
    place: Value,
    local: Option<Local>,
    front: Option<Front>,
}

/// The drawn body of people pool person `pool` at `feet` facing `toward`: the
/// player's body for person 0, else that person's model at its stature.
fn lead_pool(lib: &Library) -> usize {
    lib.meta.people_models.iter().position(|&m| m == lib.meta.player_model).unwrap_or(usize::MAX)
}

fn body(lib: &Library, p: &Person, toward: DVec3) -> Option<GpuAgent> {
    let yaw = (toward.x - p.feet.x).atan2(toward.z - p.feet.z);
    let mut a = eo_agents::feed::player_body(lib, p.feet.to_array(), yaw, 0.0, 0.0, 0.0)?;
    if p.pool != lead_pool(lib) {
        a.model = *lib.meta.people_models.get(p.pool)?;
        a.scale = lib.meta.model_scale(a.model) as f32;
    }
    Some(a)
}

/// Who a person is: (key stem, label noun, target, drawn model height sole to crown, model name).
fn who(lib: &Library, p: &Person) -> (&'static str, &'static str, Option<f64>, f64, String) {
    let m = &lib.meta;
    let authored = m.family_heights.get(p.pool).copied().unwrap_or(1.75) as f64;
    let name = m.people_models.get(p.pool).and_then(|&k| m.model_names.get(k as usize)).cloned().unwrap_or_default();
    let full = authored * m.people_models.get(p.pool).map_or(1.0, |&model| m.model_scale(model));
    match m.person_female(p.pool) {
        Some(true) => ("woman", "a woman", Some(WOMAN_M), full, name),
        Some(false) => ("man", "a man", Some(MAN_M), full, name),
        None => ("person", "a person", None, full, name),
    }
}

/// The person's height from the model's metadata (bind pose, sole to crown, times the
/// drawn scale): an identity of the data, recorded, not judged (the frame's is).
fn person_item(lib: &Library, p: &Person) -> Item {
    let m = &lib.meta;
    let authored = m.family_heights.get(p.pool).copied().unwrap_or(1.75) as f64;
    let scale = m.people_models.get(p.pool).map_or(1.0, |&model| m.model_scale(model));
    let (stem, noun, _, full, name) = who(lib, p);
    let key = match stem {
        "woman" => "woman_metadata",
        "man" => "man_metadata",
        _ => "person_metadata",
    };
    Item::new(key, &format!("{noun}'s height, authored x drawn scale"), full, None, &format!("eo-agents library: {name} (people pool {}) authored {authored:.3} m sole to crown x drawn scale {scale:.4}", p.pool))
        .note("the model's own data, not the frame: the frame's measure is judged")
}

// ---------------------------------------------------------------------------
// The people read from the frame.
// ---------------------------------------------------------------------------

/// What the frame shows of one person: the body's pixels (nearer in the frame
/// with the bodies than in the frame without them), its crown and lowest point
/// in the world, and the drawn ground round the feet.
#[derive(Clone, Copy, Debug, Default)]
struct Drawn {
    px: usize,
    crown: f64,
    low: f64,
    ground: Option<f64>,
    /// The soles' point is behind something nearer that is not the ground.
    feet_behind: bool,
}

fn drawn_person(a: &Depth, b: &Depth, p: &Person, full: f64, all: &[Person], cam: &Camera) -> Drawn {
    let r = cam.right().as_dvec3();
    let f = cam.forward().as_dvec3().with_y(0.0).normalize_or_zero();
    let mut box_px: Vec<DVec2> = vec![];
    for x in [-0.6, 0.6] {
        for z in [-0.6, 0.6] {
            for y in [-0.3, full + 0.3] {
                if let Some((q, _)) = a.project(p.feet + r * x + f * z + DVec3::Y * y) {
                    box_px.push(q);
                }
            }
        }
    }
    let mut d = Drawn { crown: f64::MIN, low: f64::MAX, ..Default::default() };
    if box_px.len() < 8 {
        return d;
    }
    let x0 = box_px.iter().fold(f64::MAX, |m, q| m.min(q.x)).floor().max(0.0) as i64;
    let x1 = box_px.iter().fold(f64::MIN, |m, q| m.max(q.x)).ceil().min(a.w as f64) as i64;
    let y0 = box_px.iter().fold(f64::MAX, |m, q| m.min(q.y)).floor().max(0.0) as i64;
    let y1 = box_px.iter().fold(f64::MIN, |m, q| m.max(q.y)).ceil().min(a.h as f64) as i64;
    // each pixel to the person whose body axis it is nearest on the frame
    let axis = |q: &Person| a.project(q.feet + DVec3::Y * (full * 0.5)).map(|(c, _)| c.x);
    let mine = axis(p);
    let axes: Vec<f64> = all.iter().filter_map(axis).collect();
    for y in y0..y1 {
        for x in x0..x1 {
            let (Some(za), Some(zb)) = (a.view_z(x, y), b.view_z(x, y)) else { continue };
            if !(zb - za > BODY_DEPTH_M + 0.002 * za) {
                continue;
            }
            if let (Some(m), true) = (mine, axes.len() > 1) {
                let near = axes.iter().copied().min_by(|u, v| (u - x as f64).abs().total_cmp(&(v - x as f64).abs())).unwrap_or(m);
                if (near - m).abs() > 1e-9 {
                    continue;
                }
            }
            let Some(w) = a.world(x, y) else { continue };
            d.px += 1;
            d.crown = d.crown.max(w.y);
            d.low = d.low.min(w.y);
        }
    }
    // the drawn ground round the feet: the frame without the bodies, the median of a 7 x 7 window at the soles' pixel
    if let Some((c, _)) = b.project(p.feet) {
        let (cx, cy) = (c.x.floor() as i64, c.y.floor() as i64);
        let mut ys: Vec<f64> = (-3..=3).flat_map(|j| (-3..=3).map(move |i| (cx + i, cy + j))).filter_map(|(x, y)| b.world(x, y)).map(|w| w.y).collect();
        ys.sort_by(f64::total_cmp);
        d.ground = ys.get(ys.len() / 2).copied();
        // the soles' point hidden by a nearer surface that is not the ground round them
        if !b.sees(p.feet + DVec3::Y * 0.05, 0.15) {
            let hit = b.world(cx, cy);
            d.feet_behind = hit.is_some_and(|w| d.ground.is_none_or(|g| (w.y - g).abs() > 0.08));
        }
    }
    d
}

/// The frame's items for one person: the height (crown over the drawn ground) and the feet on that ground.
fn frame_items(lib: &Library, p: &Person, d: Option<&Drawn>, why_not: Option<&str>, cam: &Camera) -> Vec<Item> {
    let (stem, noun, target, full, name) = who(lib, p);
    let (kh, kf) = match stem {
        "woman" => ("woman", "woman_feet"),
        "man" => ("man", "man_feet"),
        _ => ("person", "person_feet"),
    };
    let pron = if stem == "man" { "his" } else { "her" };
    let src = format!("the frame's depth: {name}'s pixels (the frame with the body less the frame without it), unprojected through the camera; the ground: the frame without the body round the soles' pixel");
    let r = cam.right().as_dvec3() * 0.34;
    let Some(d) = d.filter(|d| d.px >= BODY_MIN_PX) else {
        let why = why_not.map(str::to_string).unwrap_or_else(|| format!("hidden: the body is not in the frame or is hidden ({} pixels drawn)", d.map_or(0, |d| d.px)));
        return vec![
            Item::new(kh, &format!("{noun}'s height, drawn (crown over the ground, from the frame)"), f64::NAN, target, &src).failing(Some(why.clone())),
            Item::new(kf, &format!("{pron} soles on the drawn ground (from the frame)"), f64::NAN, Some(0.0), &src).within(FEET_TOL_M).failing(Some(why)),
        ];
    };
    let ground = d.ground.unwrap_or(p.feet.y);
    let height = d.crown - ground;
    let gap = d.low - ground;
    let sunk = ground - p.feet.y;
    let (feet, state) = if d.feet_behind {
        (gap, Some("hidden: the feet are behind something nearer".to_string()))
    } else if gap > FEET_TOL_M {
        (gap, Some(format!("floating {gap:.2} m over the drawn ground")))
    } else if sunk > FEET_TOL_M {
        (-sunk, Some(format!("sunk: the soles stand {sunk:.2} m under the drawn ground")))
    } else {
        (gap, None)
    };
    let base = DVec3::new(p.feet.x, ground, p.feet.z) + r;
    vec![
        Item::new(kh, &format!("{noun}'s height, drawn (crown over the ground, from the frame)"), height, target, &src)
            .note(format!(
                "target: the mean adult of that sex in shoes ({WOMAN_M} m women, {MAN_M} m men; CDC NHANES 1.613 / 1.750 m barefoot plus about 3 cm); the body drawn {:.3} m crown to lowest visible point over {} pixels; the model's own height {full:.3} m",
                d.crown - d.low,
                d.px
            ))
            .ruler(base, DVec3::new(base.x, d.crown, base.z))
            .failing(if d.feet_behind { state.clone() } else { None }),
        Item::new(kf, &format!("{pron} soles on the drawn ground (from the frame)"), feet, Some(0.0), &src)
            .within(FEET_TOL_M)
            .note(format!("+ floating (the lowest drawn point over the ground), - sunk (the drawn ground over the soles); lowest point {gap:+.3} m, ground over the soles {sunk:+.3} m"))
            .failing(state),
    ]
}

// ---------------------------------------------------------------------------
// The kit buildings.
// ---------------------------------------------------------------------------

struct Kit {
    kc: Arc<KitCity>,
    sw: Arc<StreetWorld>,
    set: Arc<KitSet>,
}

impl Kit {
    fn of(world: &World) -> Result<Self, String> {
        let set = world.kit.clone().ok_or("no kit buildings (--no-kit)")?;
        let sw = set.streets.clone().ok_or("no street world (--no-streets): the kit's floors stand on it")?;
        let kc = eo_render::kit::shared_kit_city(Duration::from_secs(60), Duration::from_secs(900)).ok_or("the kit's planner city was not built")?;
        Ok(Self { kc, sw, set })
    }

    /// Drawn by the kit (not excluded, not claimed by a landmark or a hand-built house).
    fn drawn(&self, i: usize) -> bool {
        let g = self.set.building_group.get(i).copied().unwrap_or(eo_render::scene::NO_GROUP);
        g != eo_render::scene::NO_GROUP && !self.kc.excluded.contains(&i) && self.set.groups.get((g - self.set.group_base) as usize).is_some_and(|gr| gr.kind != eo_render::kit::GROUP_KIND_CLAIMED)
    }

    /// Record indices by the distance of their centroid from `at`.
    fn order(&self, at: DVec2) -> Vec<usize> {
        let mut v: Vec<(f64, usize)> = self
            .kc
            .records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.polygon.len() >= 3)
            .map(|(i, r)| {
                let n = r.polygon.len() as f64;
                let c = r.polygon.iter().fold(DVec2::ZERO, |a, p| a + DVec2::new(p.x, p.z)) / n;
                (c.distance_squared(at), i)
            })
            .collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        v.into_iter().map(|(_, i)| i).collect()
    }

    /// The record `--scale-card-pin` names for `pose`, if any.
    fn pin(&self, pose: char) -> Option<usize> {
        pins().into_iter().filter(|(k, _)| *k == pose).find_map(|(_, id)| {
            let key = id.trim_start_matches("sf-building-").to_string();
            self.kc.records.iter().position(|r| r.key == key || r.id == id)
        })
    }

    /// `order` with the pose's pinned building (`--scale-card-pin`) first.
    fn pinned(&self, order: &[usize], pose: char) -> Vec<usize> {
        let mut v = order.to_vec();
        for (_, id) in pins().into_iter().filter(|(k, _)| *k == pose) {
            let key = id.trim_start_matches("sf-building-");
            if let Some(at) = v.iter().position(|&i| self.kc.records[i].key == key || self.kc.records[i].id == id) {
                let i = v.remove(at);
                v.insert(0, i);
            }
        }
        v
    }

    /// The building planned exactly as its kit tile cooks it: on the street-front floor (eo-render `kit_floor`).
    fn plan(&self, i: usize) -> Option<(Planned, f64)> {
        let (floor, _, _) = eo_render::kit::kit_floor(&self.kc, &self.sw, i as u32);
        eo_kit::pipeline::plan_building(&self.kc.records[i], &self.kc.world, i as u32, floor.y).map(|p| (p, floor.y))
    }

    fn ground(&self, p: DVec2) -> f64 {
        self.sw.surface_at(p.x, p.y, None)
    }

    fn inside(&self, p: DVec2) -> bool {
        self.sw.buildings.contains(p.x, p.y)
    }
}

fn at(edge: &Edge, s: f64, w: f64) -> DVec2 {
    let (x, z) = edge.basis.at(s, w);
    DVec2::new(x, z)
}

fn at3(b: &eo_kit::frame::Basis, s: f64, w: f64, y: f64) -> DVec3 {
    let (x, z) = b.at(s, w);
    DVec3::new(x, y, z)
}

fn v2(a: [f64; 2]) -> DVec2 {
    DVec2::new(a[0], a[1])
}

fn walkway(sw: &StreetWorld, p: DVec2) -> bool {
    matches!(sw.paved_layer_at(p.x, p.y), Some(Layer::Sidewalk | Layer::CurbTop | Layer::Ramp)) && !sw.buildings.contains(p.x, p.y)
}

/// No footprint on the level line from `a` to `b`, short of `b`'s last 0.25 m.
fn line_clear(sw: &StreetWorld, a: DVec2, b: DVec2) -> bool {
    let len = a.distance(b);
    let n = (len / 0.1).ceil().max(1.0) as usize;
    (0..=n).map(|k| a.lerp(b, k as f64 / n as f64)).filter(|p| p.distance(b) > 0.25).all(|p| !sw.buildings.contains(p.x, p.y))
}

/// The placed building's identity for the manifest.
fn place_json(kit: &Kit, i: usize, p: &Planned, floor: f64) -> Value {
    let rec = &kit.kc.records[i];
    json!({
        "building": rec.id, "record_index": i, "archetype": p.classified.archetype, "variant": p.classified.variant,
        "record_height_m": rec.height, "usage": rec.usage, "floor_y": floor, "floor_level_m": p.plan.floor_level,
        "storeys_m": p.plan.storeys.iter().map(|s| (s.height * 1e3).round() / 1e3).collect::<Vec<_>>(),
        "front_edge": p.front.index, "front_source": p.front.source,
    })
}

/// A camera at `eye` turned toward `targets` and widened to hold them all with
/// `margin` of the half-field to spare; None when that needs more than `max_fov` degrees.
fn frame_on(eye: DVec3, targets: &[DVec3], aspect: f64, far: f32, min_fov: f64, max_fov: f64, margin: f64) -> Option<Camera> {
    let mut dir = targets.iter().map(|t| (*t - eye).normalize_or_zero()).sum::<DVec3>().normalize_or_zero();
    if dir == DVec3::ZERO {
        return None;
    }
    let basis = |dir: DVec3| {
        let (yaw, pitch) = shots::aim(eye, eye + dir, 0.0);
        let f = shots::camera(eye, yaw, pitch, 60.0, far, aspect as f32).forward().as_dvec3();
        let r = f.cross(DVec3::Y).normalize();
        (f, r, r.cross(f))
    };
    let tangents = |(f, r, u): (DVec3, DVec3, DVec3)| -> Option<Vec<(f64, f64)>> {
        targets
            .iter()
            .map(|t| {
                let d = *t - eye;
                let z = d.dot(f);
                (z > 0.05).then(|| (d.dot(r) / z, d.dot(u) / z))
            })
            .collect()
    };
    for _ in 0..4 {
        let b = basis(dir);
        let tg = tangents(b)?;
        let (x0, x1) = tg.iter().fold((f64::MAX, f64::MIN), |m, t| (m.0.min(t.0), m.1.max(t.0)));
        let (y0, y1) = tg.iter().fold((f64::MAX, f64::MIN), |m, t| (m.0.min(t.1), m.1.max(t.1)));
        dir = (b.0 + b.1 * ((x0 + x1) * 0.5) + b.2 * ((y0 + y1) * 0.5)).normalize();
    }
    let tg = tangents(basis(dir))?;
    let half = tg.iter().fold(0.0f64, |m, t| m.max((t.0 / aspect).abs()).max(t.1.abs()));
    let fov = (2.0 * (half * (1.0 + margin)).atan()).to_degrees().max(min_fov);
    if fov > max_fov {
        return None;
    }
    let (yaw, pitch) = shots::aim(eye, eye + dir, 0.0);
    Some(shots::camera(eye, yaw, pitch, fov, far, aspect as f32))
}

/// A camera out in the street in front of a facade (`d` metres out along the
/// edge's outward normal, `l` along it from station `s`), at a standing eye
/// over the ground there, its line to `feet` clear of footprints, framing `targets`.
fn facade_camera(kit: &Kit, edge: &Edge, s: f64, side: f64, feet: DVec3, targets: &[DVec3], aspect: f64, far: f32) -> Option<(Camera, f64)> {
    for (d, l) in [(9.0, 1.5), (10.5, 1.8), (8.0, 1.4), (12.0, 2.0), (7.0, 1.2), (6.0, 1.0), (14.0, 2.4), (5.0, 0.8), (9.0, -1.5), (7.0, -1.2)] {
        let p = at(edge, s + l * side, d);
        if kit.inside(p) || !line_clear(&kit.sw, p, DVec2::new(feet.x, feet.z)) {
            continue;
        }
        let eye = DVec3::new(p.x, kit.ground(p) + EYE_M, p.y);
        if let Some(cam) = frame_on(eye, targets, aspect, far, 25.0, 62.0, 0.12) {
            return Some((cam, d));
        }
    }
    None
}

/// A station beside an opening `s0..s1` on a wall of length `len`, `gap` metres
/// clear of it (the far side from the other openings `busy` first).
fn beside(s0: f64, s1: f64, len: f64, gap: f64, busy: &[(f64, f64)]) -> f64 {
    let free = |s: f64| s > 0.35 && s < len - 0.35 && !busy.iter().any(|&(a, b)| s > a - 0.3 && s < b + 0.3);
    [s1 + gap, s0 - gap].into_iter().find(|&s| free(s)).or_else(|| [s1 + gap, s0 - gap].into_iter().find(|&s| s > 0.35 && s < len - 0.35)).unwrap_or(s0 + 0.4 * (s1 - s0))
}

fn front_of(p: &Planned) -> Option<(&eo_kit::elevation::EdgeRecord, &Edge)> {
    let fe = p.plan.edges.iter().find(|e| e.role == "front")?;
    Some((fe, p.frame.edges.get(fe.index)?))
}

/// Points over a door leaf's outer face (3 across, 4 up, inset from its edges): what the in-view test reads.
fn leaf_probe(l: &eo_kit::elevation::Part) -> Vec<DVec3> {
    let mut v = vec![];
    for i in 0..3 {
        for j in 0..4 {
            let s = l.s0 + (l.s1 - l.s0) * (0.2 + 0.3 * i as f64);
            let y = l.y0 + (l.y1 - l.y0) * (0.12 + 0.25 * j as f64);
            v.push(at3(&l.basis, s, l.w1 + 0.01, y));
        }
    }
    v
}

fn local_of(edge: &Edge, anchor: DVec3) -> Local {
    Local { anchor, u: v2(edge.basis.u), n: v2(edge.basis.n) }
}

fn front_ref(i: usize, edge: &Edge) -> Front {
    Front { rec: i, start: DVec2::new(edge.start.x, edge.start.z), end: DVec2::new(edge.end.x, edge.end.z), n: v2(edge.basis.n) }
}

/// a) Beside the roller garage door of the nearest stucco row whose street front stands on flat ground.
fn garage(kit: &Kit, order: &[usize], lib: &Library, aspect: f64, far: f32) -> Result<Pose, String> {
    let mut tried = 0;
    let pin = kit.pin('a');
    for &i in kit.pinned(order, 'a').iter().take(CANDIDATES) {
        // a pinned building says why it is passed over, and may stand 0.35 m off level
        let pinned = pin == Some(i);
        let skip = |why: String| {
            if pinned {
                eprintln!("scale-card: a-garage-door: the pinned {} is passed over: {why}", kit.kc.records[i].id);
            }
        };
        if !kit.drawn(i) || eo_kit::pipeline::classify_loaded(&kit.kc.records[i]).is_none_or(|c| c.archetype != eo_kit::classify::STUCCO_ROW) {
            skip("not a stucco row the kit draws".into());
            continue;
        }
        tried += 1;
        if tried > 400 {
            break;
        }
        let Some((p, floor)) = kit.plan(i) else {
            skip("not planned".into());
            continue;
        };
        if p.front.source != "street" {
            skip(format!("its front faces no street ({})", p.front.source));
            continue;
        }
        let Some((fe, edge)) = front_of(&p) else { continue };
        let Some(g) = fe.openings.iter().find(|o| o.type_ == "roller" && o.storey == 0) else {
            skip("no roller garage on its front".into());
            continue;
        };
        let mid = (g.s0 + g.s1) * 0.5;
        let out = at(edge, mid, 1.2);
        let level = if pinned { 0.35 } else { 0.15 };
        if kit.inside(out) || (kit.ground(out) - g.y0).abs() > level {
            skip(format!("the ground before the garage is {:+.2} m off its sill", kit.ground(out) - g.y0));
            continue;
        }
        let busy: Vec<(f64, f64)> = fe.openings.iter().filter(|o| o.storey == 0 && o.id != g.id).map(|o| (o.s0, o.s1)).collect();
        let s_p = beside(g.s0, g.s1, edge.length, 0.42, &busy);
        // (pinned) further out where the outline runs in front of the front edge (the wider plan's held street line)
        let outs: &[f64] = if pinned { &[STAND_OUT_M, 0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5] } else { &[STAND_OUT_M] };
        let Some(f2) = outs.iter().map(|&w| at(edge, s_p, w)).find(|p| !kit.inside(*p)) else {
            skip(format!("the place beside the garage is in a footprint up to {:.2} m out", outs[outs.len() - 1]));
            continue;
        };
        let feet = DVec3::new(f2.x, kit.ground(f2), f2.y);
        let me = Person { feet, pool: lead_pool(lib) };
        let b = &edge.basis;
        let right_of_person = if s_p > mid { -1.0 } else { 1.0 };
        let mut items = vec![];
        let s_open = if s_p > mid { g.s0 + 0.18 } else { g.s1 - 0.18 };
        items.push(
            Item::new("garage_opening", "garage door opening (height)", g.y1 - g.y0, Some(GARAGE_OPENING_M), "eo-kit plan: the front edge's storey-0 roller opening, y1 - y0")
                .note("target: a 7 ft garage door opening")
                .ruler(at3(b, s_open, 0.03, g.y0), at3(b, s_open, 0.03, g.y1)),
        );
        items.push(
            Item::new("garage_opening_width", "garage door opening (width)", g.s1 - g.s0, None, "eo-kit plan: the roller opening, s1 - s0")
                .note("a single garage door is 8 to 9 ft (2.44 to 2.74 m) wide")
                .ruler(at3(b, g.s0, 0.03, g.y1 + 0.08), at3(b, g.s1, 0.03, g.y1 + 0.08)),
        );
        // the front's width: its target (the surveyed footprint) is set once the survey is read (`run`)
        items.push(
            Item::new("front_width", "the front's width (wall to wall)", edge.length, None, "eo-kit frame: the front edge's length on the drawn plan")
                .ruler(at3(b, 0.0, 0.03, feet.y + 0.06), at3(b, edge.length, 0.03, feet.y + 0.06))
                .probe((0..=8).map(|k| at3(b, edge.length * (0.04 + 0.115 * k as f64), 0.02, feet.y + 0.5)).collect()),
        );
        if let Some(leaf) = p.plan.parts.iter().find(|q| q.kind == "roller-door" && q.edge == Some(fe.index) && q.s0 < g.s1 && q.s1 > g.s0) {
            items.push(Item::new("garage_leaf", "roller door leaf (height)", leaf.y1 - leaf.y0, None, "eo-kit plan: the roller-door part, y1 - y0"));
        }
        // the storeys, at the end of the front on the person's side (clear of the openings' rulers), else the other end
        let s_st = {
            let near_end = if s_p < mid { 0.3 } else { edge.length - 0.3 };
            if (near_end - s_p).abs() >= 0.6 { near_end } else { edge.length - near_end }
        };
        let base = p.plan.base_y;
        if let Some(st) = p.plan.storeys.first() {
            items.push(Item::new("ground_storey", "ground (garage) storey", st.height, None, "eo-kit plan: storeys[0]").note("SF Planning Sunset tract sections: garage storey 2.59 to 2.74 m").ruler(at3(b, s_st, 0.03, base + st.y0), at3(b, s_st, 0.03, base + st.y1)));
        }
        if let Some(st) = p.plan.storeys.get(1) {
            items.push(Item::new("upper_storey", "upper storey", st.height, Some(STUCCO_UPPER_STOREY_M), "eo-kit plan: storeys[1]").note("target: SF Planning Sunset tract sections, living floor 2.67 m").ruler(at3(b, s_st, 0.03, base + st.y0), at3(b, s_st, 0.03, base + st.y1)));
        }
        // the front door at the top of the entry stair: judged only if the camera sees its leaf
        let leaf = p.plan.parts.iter().filter(|q| q.kind == "door-leaf" && q.y1 - q.y0 > 1.5 && q.s1 - q.s0 > 0.5).max_by(|a, b| a.y0.total_cmp(&b.y0));
        let mut top = base + p.plan.storeys.get(1).map_or(p.plan.height, |s| s.y1);
        if let Some(l) = leaf {
            items.push(
                Item::new("entry_leaf", "front door leaf, at the top of the entry stair (height)", l.y1 - l.y0, Some(DOOR_LEAF_M), "eo-kit plan: the highest-placed full door-leaf part, y1 - y0")
                    .note(format!("target: the standard 6 ft 8 in leaf; its sill is {:.2} m over the floor, its face {:.2} m behind the front wall; judged only when the camera sees it", l.y0 - floor, -l.w1))
                    .ruler(at3(&l.basis, l.s1 + 0.04, l.w1 + 0.02, l.y0), at3(&l.basis, l.s1 + 0.04, l.w1 + 0.02, l.y1))
                    .probe(leaf_probe(l))
                    .must_see(),
            );
            top = top.max(l.y1);
        }
        let targets = vec![feet, feet + DVec3::Y * 1.9, at3(b, g.s0, 0.0, feet.y - 0.25), at3(b, g.s1, 0.0, g.y1), at3(b, s_st, 0.0, top + 0.3), at3(b, s_p, 0.0, feet.y - 0.25), at3(b, 0.0, 0.0, feet.y), at3(b, edge.length, 0.0, feet.y)];
        let Some((cam, d)) = facade_camera(kit, edge, mid, -right_of_person, feet, &targets, aspect, far) else {
            skip("no clear street-side camera frames it".into());
            continue;
        };
        items.insert(0, person_item(lib, &me));
        let rec = &kit.kc.records[i];
        return Ok(Pose {
            name: POSES[0],
            what: format!("the player beside the roller garage door of a stucco row ({}, {}), {:.2} m out from the wall; the camera {d:.1} m out in the street at a standing eye", rec.id, p.classified.variant, f2.distance(at(edge, s_p, 0.0))),
            cam,
            people: vec![me],
            items,
            car: None,
            sights: vec![at3(b, mid, 0.0, g.y0 + 1.0), at3(b, s_st, 0.0, base + 3.0)],
            place: place_json(kit, i, &p, floor),
            local: Some(local_of(edge, at3(b, mid, 0.0, g.y0))),
            front: Some(front_ref(i, edge)),
        });
    }
    Err(format!("no stucco row with a street-front roller garage on flat ground among the {tried} nearest the anchor"))
}

/// b) Beside the front door of the nearest home whose door is at grade (its leaf's sill on the
/// floor, the floor on the ground before it; no shopfront on its ground storey), passing
/// over `skip` (homes whose door the camera did not see).
fn front_door(kit: &Kit, order: &[usize], lib: &Library, aspect: f64, far: f32, skip: &[usize]) -> Result<Pose, String> {
    let mut tried = 0;
    for &i in kit.pinned(order, 'b').iter().take(CANDIDATES) {
        let rec = &kit.kc.records[i];
        if !kit.drawn(i) || rec.usage != "residential" || skip.contains(&i) {
            continue;
        }
        tried += 1;
        if tried > 600 {
            break;
        }
        let Some((p, floor)) = kit.plan(i) else { continue };
        if p.front.source != "street" {
            continue;
        }
        let Some((fe, edge)) = front_of(&p) else { continue };
        // a home's door: no shopfront on the ground storey, the leaf in an entrance
        if fe.openings.iter().any(|o| o.storey == 0 && o.type_ == "storefront") {
            continue;
        }
        let entrance = |q: &&eo_kit::elevation::Part| eo_kit::js::JExt::s(&q.meta, "aperture").is_none_or(|a| fe.openings.iter().any(|o| o.id == a && o.type_ == "entrance"));
        let leaves: Vec<_> = p.plan.parts.iter().filter(|q| q.kind == "door-leaf" && q.edge == Some(fe.index) && q.y0 - floor < 0.25 && (1.6..2.8).contains(&(q.y1 - q.y0)) && (0.6..1.3).contains(&(q.s1 - q.s0))).filter(entrance).collect();
        let Some(l) = leaves.first().copied() else { continue };
        let mid = (l.s0 + l.s1) * 0.5;
        let out = at(edge, mid, 1.2);
        if kit.inside(out) || (kit.ground(out) - l.y0).abs() > 0.2 {
            continue;
        }
        let busy: Vec<(f64, f64)> = leaves.iter().map(|q| (q.s0, q.s1)).filter(|&(a, _)| (a - l.s0).abs() > 1e-6).collect();
        let s_p = beside(l.s0, l.s1, edge.length, 0.40, &busy);
        let f2 = at(edge, s_p, STAND_OUT_M);
        if kit.inside(f2) {
            continue;
        }
        let feet = DVec3::new(f2.x, kit.ground(f2), f2.y);
        let me = Person { feet, pool: lead_pool(lib) };
        let b = &l.basis;
        let s_r = if s_p > mid { l.s0 - 0.04 } else { l.s1 + 0.04 };
        let mut items = vec![
            Item::new("door_leaf", "front door leaf (height)", l.y1 - l.y0, Some(DOOR_LEAF_M), "eo-kit plan: the front edge's full door-leaf part at the floor, y1 - y0")
                .note("target: the standard 6 ft 8 in leaf; judged only when the camera sees it")
                .ruler(at3(b, s_r, l.w1 + 0.02, l.y0), at3(b, s_r, l.w1 + 0.02, l.y1))
                .probe(leaf_probe(l))
                .must_see(),
            Item::new("door_leaf_width", "front door leaf (width)", l.s1 - l.s0, None, "eo-kit plan: the door-leaf part, s1 - s0")
                .note("the standard entry leaf is 3 ft (0.91 m) wide")
                .ruler(at3(b, l.s0, l.w1 + 0.02, l.y0 + 0.12), at3(b, l.s1, l.w1 + 0.02, l.y0 + 0.12))
                .probe(leaf_probe(l))
                .must_see(),
            Item::new("threshold", "the door's sill over the ground before it", l.y0 - kit.ground(out), None, "eo-kit leaf sill y0 less the drawn ground 1.2 m out"),
        ];
        if let Some(o) = fe.openings.iter().find(|o| o.type_ == "entrance" && o.s0 <= l.s0 + 0.05 && o.s1 >= l.s1 - 0.05) {
            items.push(Item::new("entrance_opening", "entrance opening (height)", o.y1 - o.y0, None, "eo-kit plan: the front edge's entrance opening, y1 - y0"));
        }
        let targets = vec![feet, feet + DVec3::Y * 1.9, at3(b, l.s0, 0.0, feet.y - 0.25), at3(b, l.s1, 0.0, l.y1 + 0.6), at3(&edge.basis, s_p, 0.0, feet.y - 0.25)];
        let Some((cam, d)) = facade_camera(kit, edge, mid, if s_p > mid { -1.0 } else { 1.0 }, feet, &targets, aspect, far) else { continue };
        items.insert(0, person_item(lib, &me));
        return Ok(Pose {
            name: POSES[1],
            what: format!("the player beside the front door of a {} ({}), {STAND_OUT_M} m out from the wall; the camera {d:.1} m out in the street at a standing eye", p.classified.archetype, rec.id),
            cam,
            people: vec![me],
            items,
            car: None,
            sights: vec![at3(b, mid, 0.0, l.y0 + 1.0)],
            place: place_json(kit, i, &p, floor),
            local: Some(local_of(edge, at3(&edge.basis, mid, 0.0, l.y0))),
            front: Some(front_ref(i, edge)),
        });
    }
    Err(format!("no home with a street-front door at grade among the {tried} nearest residential records"))
}

/// c) On the top step of the nearest stoop, at its door.
fn stoop(kit: &Kit, order: &[usize], lib: &Library, aspect: f64, far: f32) -> Result<Pose, String> {
    let mut tried = 0;
    for &i in kit.pinned(order, 'c').iter().take(CANDIDATES) {
        if !kit.drawn(i) || eo_kit::pipeline::classify_loaded(&kit.kc.records[i]).is_none_or(|c| c.archetype != eo_kit::classify::VICTORIAN_ROW) {
            continue;
        }
        tried += 1;
        if tried > 600 {
            break;
        }
        let Some((p, floor)) = kit.plan(i) else { continue };
        if p.front.source != "street" {
            continue;
        }
        let Some((fe, edge)) = front_of(&p) else { continue };
        let Some((st, pts)) = p.plan.parts.iter().chain(&p.plan.stoop_parts).filter(|q| q.kind == "stoop" && q.edge == Some(fe.index)).find_map(|q| match &q.shape {
            Shape::Profile(pts) if pts.len() >= 5 => Some((q, pts.clone())),
            _ => None,
        }) else {
            continue;
        };
        let top = pts.iter().fold(f64::MIN, |m, p| m.max(p[1]));
        let low = pts.iter().fold(f64::MAX, |m, p| m.min(p[1]));
        let run = pts.iter().fold(f64::MIN, |m, p| m.max(p[0]));
        if top - low < 0.5 {
            continue;
        }
        let Some(l) = p.plan.parts.iter().find(|q| q.kind == "door-leaf" && q.edge == Some(fe.index) && (q.y0 - top).abs() < 0.3 && q.s0 < st.s1 && q.s1 > st.s0 && q.y1 - q.y0 > 1.5 && q.s1 - q.s0 > 0.5) else { continue };
        let foot = at(edge, (st.s0 + st.s1) * 0.5, run + 0.4);
        if !walkway(&kit.sw, foot) {
            continue;
        }
        let landing: Vec<f64> = pts.iter().filter(|p| (p[1] - top).abs() < 1e-6).map(|p| p[0]).collect();
        let (w0, w1) = landing.iter().fold((f64::MAX, f64::MIN), |m, w| (m.0.min(*w), m.1.max(*w)));
        let w_f = ((w0 + w1) * 0.5).max(0.08);
        let s_f = ((l.s0 + l.s1) * 0.5).clamp(st.s0 + 0.3, st.s1 - 0.3);
        let fb = &st.basis;
        let feet = at3(fb, s_f, w_f, top);
        let me = Person { feet, pool: lead_pool(lib) };
        let steps = (pts.len() - 3) / 2;
        let walk = kit.ground(foot);
        let b = &l.basis;
        let mut items = vec![
            Item::new("stoop_top", "the stoop's top step over the footway at its foot", top - walk, None, "eo-kit plan: the stoop profile's top less the drawn ground 0.4 m past its foot")
                .ruler(at3(fb, st.s1 + 0.02, run + 0.02, walk), at3(fb, st.s1 + 0.02, run + 0.02, top)),
            Item::new("riser", "stoop riser", (top - low) / steps.max(1) as f64, None, &format!("eo-kit plan: the stoop profile's rise over its {steps} steps")).note("the California / IRC limit is 7 3/4 in (0.197 m)"),
            Item::new("stoop_door_leaf", "door leaf at the stoop (height)", l.y1 - l.y0, None, "eo-kit plan: the full door-leaf part at the stoop's top, y1 - y0")
                .note(format!("not judged: the standard leaf is {DOOR_LEAF_M} m (6 ft 8 in); a Victorian entry often has an 8 ft (2.44 m) leaf"))
                .ruler(at3(b, l.s1 + 0.04, l.w1 + 0.02, l.y0), at3(b, l.s1 + 0.04, l.w1 + 0.02, l.y1))
                .probe(leaf_probe(l))
                .must_see(),
        ];
        let targets = vec![DVec3::new(foot.x, walk - 0.2, foot.y), feet + DVec3::Y * 1.9, at3(b, l.s0, 0.0, l.y1 + 0.6), at3(fb, st.s0, run, walk), at3(fb, st.s1, run, walk)];
        let Some((cam, d)) = facade_camera(kit, edge, s_f, 1.0, DVec3::new(foot.x, walk, foot.y), &targets, aspect, far) else { continue };
        items.insert(0, person_item(lib, &me));
        let rec = &kit.kc.records[i];
        return Ok(Pose {
            name: POSES[2],
            what: format!("the player on the top step of a {} stoop ({}), at its door; the camera {d:.1} m out in the street at a standing eye", p.classified.archetype, rec.id),
            cam,
            people: vec![me],
            items,
            car: None,
            sights: vec![feet, DVec3::new(foot.x, walk + 0.5, foot.y)],
            place: place_json(kit, i, &p, floor),
            local: Some(local_of(edge, at3(&edge.basis, s_f, 0.0, top))),
            front: None,
        });
    }
    Err(format!("no Victorian row with a street-front stoop among the {tried} nearest the anchor"))
}

/// The sedans first (the target is a sedan's roof).
fn sedan(name: &str) -> bool {
    name.to_ascii_lowercase().starts_with("sedan")
}

/// d) On the footway beside a parked car near `near` (the parked cars the props
/// place round a camera there), a man beside her across the footway.
fn parked_car(io: &mut Io, near: DVec3, timeout: f64, aspect: f64, far: f32) -> Result<Pose, String> {
    let lib = io.agents.lib.clone().ok_or("no agent library")?;
    let sw = io.world.street.as_ref().map(|s| s.world.clone()).ok_or("no street world (--no-streets)")?;
    let probe = Camera { far, ..Camera::new((near + DVec3::Y * EYE_M).as_vec3(), 0.0, 0.0, aspect as f32) };
    io.settle(&probe, timeout).map_err(|e| format!("settle round the place: {e:#}"))?;
    let mut cars: Vec<GpuAgent> = io.props.parked_agents(Some(&lib), probe.eye).to_vec();
    let name = |a: &GpuAgent| lib.meta.model_names.get(a.model as usize).cloned().unwrap_or_default();
    let flat = |p: DVec3| DVec2::new(p.x, p.z);
    cars.sort_by(|a, b| (!sedan(&name(a)), flat(Vec3::from(a.pos).as_dvec3()).distance(flat(near))).partial_cmp(&(!sedan(&name(b)), flat(Vec3::from(b.pos).as_dvec3()).distance(flat(near)))).unwrap_or(std::cmp::Ordering::Equal));
    let man = (0..lib.meta.resident_count()).filter_map(|key| lib.meta.resident_pool(key))
        .find(|&pool| lib.meta.person_female(pool) == Some(false));
    for a in cars.iter().take(40) {
        let Some((mn, mx)) = lib.vehicle_chassis_bounds(a.model) else { continue };
        let q = glam::DQuat::from_array(a.rot.map(f64::from));
        let sc = a.scale as f64;
        let pos = Vec3::from(a.pos).as_dvec3();
        let (mn, mx) = (mn.as_dvec3() * sc, mx.as_dvec3() * sc);
        let local = |x: f64, y: f64, z: f64| pos + q * DVec3::new(x, y, z);
        let fwd = (q * DVec3::Z).with_y(0.0).normalize_or_zero();
        let side = (q * DVec3::X).with_y(0.0).normalize_or_zero();
        let mid_z = (mn.z + mx.z) * 0.5;
        // the footway side: step out from the body until the footway starts
        let mut kerb = None;
        'sides: for k in [1.0, -1.0] {
            let edge_x = if k > 0.0 { mx.x } else { mn.x };
            let mut d = 0.2;
            while d < 2.6 {
                let p = local(edge_x + k * d, 0.0, mid_z);
                if walkway(&sw, flat(p)) {
                    kerb = Some((k, edge_x, d));
                    break 'sides;
                }
                d += 0.1;
            }
        }
        let Some((k, edge_x, d)) = kerb else { continue };
        // she stands on the footway at the car's middle, he across the footway from her and a
        // half step back, so the lens along the footway sees them side by side
        let out = side * k;
        let her = local(edge_x + k * (d + 0.45), 0.0, mid_z);
        if !walkway(&sw, flat(her)) {
            continue;
        }
        let ground = |p: DVec3| DVec3::new(p.x, sw.surface_at(p.x, p.z, None), p.z);
        let corners: Vec<DVec3> = [mn.x, mx.x].iter().flat_map(|&x| [mn.y, mx.y].map(move |y| (x, y))).flat_map(|(x, y)| [mn.z, mx.z].map(move |z| local(x, y, z))).collect();
        // the camera along the footway ahead of (or behind) the car, on the kerb's side of her
        let mut pick = None;
        for (along, ahead) in [(1.0, 6.0), (-1.0, 6.0), (1.0, 4.5), (-1.0, 4.5), (1.0, 3.6), (-1.0, 3.6)] {
            let him = her + out * 0.8 - fwd * along * 0.5;
            let e2 = her + fwd * along * ((mx.z - mn.z) * 0.5 + ahead) - out * 0.3;
            if !walkway(&sw, flat(e2)) || !line_clear(&sw, flat(e2), flat(her)) {
                continue;
            }
            let mut people = vec![Person { feet: ground(her), pool: lead_pool(&lib) }];
            if let Some(m) = man.filter(|_| walkway(&sw, flat(him))) {
                people.push(Person { feet: ground(him), pool: m });
            }
            let mut targets = corners.clone();
            for p in &people {
                targets.push(p.feet);
                targets.push(p.feet + DVec3::Y * 1.9);
            }
            let eye = DVec3::new(e2.x, sw.surface_at(e2.x, e2.z, None) + EYE_M, e2.z);
            if let Some(cam) = frame_on(eye, &targets, aspect, far, 30.0, 70.0, 0.12) {
                pick = Some((cam, people));
                break;
            }
        }
        let Some((cam, people)) = pick else { continue };
        let car_name = name(a);
        let roof = mx.y;
        let to_cam = if (cam.eye.as_dvec3() - pos).dot(out) >= 0.0 { k } else { -k };
        let ex = if to_cam > 0.0 { mx.x } else { mn.x } + to_cam * 0.03;
        let mut items: Vec<Item> = people.iter().map(|p| person_item(&lib, p)).collect();
        items.push(
            Item::new("car_roof", "parked car's roof over the road", roof, sedan(&car_name).then_some(SEDAN_ROOF_M), &format!("eo-agents library: {car_name}'s chassis bounds (finest body, mirrors trimmed) top x its drawn scale {sc}"))
                .note(if sedan(&car_name) { format!("target: a mid-size sedan's roof, {SEDAN_ROOF_M} m") } else { format!("not judged: a {car_name}, no sedan was parked near") })
                .ruler(local(ex, 0.0, mid_z + 0.4), local(ex, roof, mid_z + 0.4)),
        );
        items.push(Item::new("car_length", "parked car's length", mx.z - mn.z, None, &format!("eo-agents library: {car_name}'s chassis bounds")).ruler(local(ex, 0.05, mn.z), local(ex, 0.05, mx.z)));
        let road = DVec3::new(pos.x, sw.surface_at(pos.x, pos.z, None), pos.z);
        return Ok(Pose {
            name: POSES[3],
            what: format!("the player on the footway beside a parked {car_name}{}, the camera along the footway at a standing eye", if people.len() > 1 { ", a man beside her" } else { "" }),
            cam,
            people,
            items,
            car: Some(a.pos),
            sights: vec![pos + DVec3::Y * 0.8],
            place: json!({ "car": car_name, "car_centre": a.pos, "car_yaw_rad": fwd.x.atan2(fwd.z), "parked_nearby": cars.len() }),
            local: Some(Local { anchor: road, u: DVec2::new(fwd.x, fwd.z), n: DVec2::new(out.x, out.z) }),
            front: None,
        });
    }
    Err(format!("no parked car with a footway beside it among the {} the props placed round the place", cars.len()))
}

/// e) In the 21 Beaver Street house: beside the bed, the bedroom's doorway in view.
fn bedroom(world: &World, lib: &Library, aspect: f64, far: f32) -> Result<Pose, String> {
    let house = world.house.as_ref().ok_or("no 21 Beaver Street house (--no-beaver-house)")?;
    let boxes = house.assembly_boxes("double-bed");
    if boxes.is_empty() {
        return Err("the house has no furniture (--beaver-house furnished, or --house-furniture)".into());
    }
    let horiz = |b: &[DVec3; 8]| (b[1] - b[0], b[4] - b[0]);
    let area = |b: &[DVec3; 8]| {
        let (u, v) = horiz(b);
        DVec2::new(u.x, u.z).length() * DVec2::new(v.x, v.z).length()
    };
    let top = |b: &[DVec3; 8]| b.iter().fold(f64::MIN, |m, p| m.max(p.y));
    let bottom = boxes.iter().flat_map(|b| b.iter()).fold(f64::MAX, |m, p| m.min(p.y));
    let centre_of = |b: &[DVec3; 8]| (b[0] + b[1] + b[4] + b[5]) * 0.25;
    let c0 = centre_of(&boxes[0]);
    let floor = house.floor_below(c0.x, c0.z, bottom + 1e-3).unwrap_or(bottom);
    let mattress = boxes.iter().filter(|b| area(b) >= 1.0 && top(b) - floor <= 1.0).max_by(|a, b| top(a).total_cmp(&top(b))).ok_or("no mattress among the bed's boxes")?;
    let (u, v) = horiz(mattress);
    let (lu, lv) = (DVec2::new(u.x, u.z).length(), DVec2::new(v.x, v.z).length());
    let (width, length, wdir, ldir) = if lu <= lv { (lu, lv, u.with_y(0.0).normalize(), v.with_y(0.0).normalize()) } else { (lv, lu, v.with_y(0.0).normalize(), u.with_y(0.0).normalize()) };
    let bed_top = top(mattress);
    let centre = centre_of(mattress).with_y(floor);
    let door = house
        .doorways()
        .into_iter()
        .filter(|d| (d.jambs[0].y - floor).abs() < 0.3)
        .min_by(|a, b| ((a.jambs[0] + a.jambs[1]) * 0.5).distance(centre).total_cmp(&((b.jambs[0] + b.jambs[1]) * 0.5).distance(centre)))
        .ok_or("no doorway on the bed's floor among the house's walls")?;
    let door_mid = (door.jambs[0] + door.jambs[1]) * 0.5;
    let toward = if wdir.dot(door_mid - centre) >= 0.0 { wdir } else { -wdir };
    let f2 = centre + toward * (width * 0.5 + 0.40);
    let feet = f2.with_y(house.floor_below(f2.x, f2.z, floor + 0.3).unwrap_or(floor));
    let me = Person { feet, pool: lead_pool(lib) };
    let bed_side = door.normal.dot(centre - door.jambs[0]).signum();
    let head = (door.jambs[0] + door.jambs[1]) * 0.5 + DVec3::Y * door.height_m;
    let mut targets = vec![feet, feet + DVec3::Y * 1.85, door.jambs[0], door.jambs[1], door.jambs[0] + DVec3::Y * door.height_m, door.jambs[1] + DVec3::Y * door.height_m];
    targets.extend([0usize, 1, 4, 5].map(|k| mattress[k].with_y(bed_top)));
    targets.push(centre);
    // the camera: the standing eye in the room (on the bed's side of the doorway's wall, on its
    // floor, clear of the bed's boxes) that holds them all in the narrowest field.
    let (lo, hi) = house.room_bounds_units();
    let units = (door.floor_units - house.floor_units_of(floor)).abs() < 0.5;
    let fu = if units { door.floor_units } else { house.floor_units_of(floor) };
    let mut best: Option<(f64, Camera)> = None;
    let mut xu = lo[0] as f64 + 0.45;
    while xu <= hi[0] as f64 - 0.45 {
        let mut zu = lo[2] as f64 + 0.45;
        while zu <= hi[2] as f64 - 0.45 {
            let p = house.point(xu, fu, zu);
            zu += 0.2;
            // on the bed's side of the doorway's wall, and in front of the opening (within 60 degrees of its normal)
            let off = (p - door_mid).with_y(0.0);
            if door.normal.dot(p - door.jambs[0]).signum() != bed_side || door.normal.dot(off).abs() < 0.5 * off.length() {
                continue;
            }
            if house.floor_below(p.x, p.z, floor + 0.3).is_none_or(|y| (y - floor).abs() > 0.08) {
                continue;
            }
            let clear = boxes.iter().all(|b| {
                let (bu, bv) = horiz(b);
                let o = p - b[0];
                let (su, sv) = (o.dot(bu) / bu.length_squared(), o.dot(bv) / bv.length_squared());
                let m = 0.5;
                !(su > -m / bu.length() && su < 1.0 + m / bu.length() && sv > -m / bv.length() && sv < 1.0 + m / bv.length())
            });
            if !clear || p.with_y(0.0).distance(feet.with_y(0.0)) < 1.6 {
                continue;
            }
            let eye = p.with_y(floor + EYE_M);
            if let Some(cam) = frame_on(eye, &targets, aspect, far, 40.0, 78.0, 0.08) {
                if best.as_ref().is_none_or(|b| (cam.fov_y_deg as f64) < b.0) {
                    best = Some((cam.fov_y_deg as f64, cam));
                }
            }
        }
        xu += 0.2;
    }
    let (_, cam) = best.ok_or("no standing eye in the bedroom holds the bed, the player and the doorway")?;
    // the bed against the queen the owner asked for (and the nearest standard, for the record)
    let (_, qw, ql) = MATTRESSES.iter().copied().find(|m| m.0 == BED_ASKED).unwrap_or(MATTRESSES[3]);
    let (std_name, nw, nl) = MATTRESSES.iter().copied().min_by(|a, b| ((width / a.1 - 1.0).abs().max((length / a.2 - 1.0).abs())).total_cmp(&((width / b.1 - 1.0).abs().max((length / b.2 - 1.0).abs())))).unwrap();
    let cam_side = |dir: DVec3| if dir.dot(cam.eye.as_dvec3() - centre) >= 0.0 { dir } else { -dir };
    let (near_w, near_l) = (cam_side(wdir), cam_side(ldir));
    let corner = centre + near_w * (width * 0.5) + near_l * (length * 0.5);
    let jamb = if door.jambs[0].distance(cam.eye.as_dvec3()) < door.jambs[1].distance(cam.eye.as_dvec3()) { 0 } else { 1 };
    let into = (door.jambs[1 - jamb] - door.jambs[jamb]).normalize() * 0.06;
    let source_box = "21 Beaver Street's manifest: the double-bed assembly's collision boxes through their metric placement (the mattress: the largest box under 1 m whose top is highest)";
    let asked = format!("target: a {BED_ASKED}, {qw} x {ql} m (the owner's bed); the bed drawn is nearest a {std_name} ({nw} x {nl} m)");
    let mut items = vec![
        person_item(lib, &me),
        Item::new("bed_top", "bed (mattress top over the floor)", bed_top - floor, Some(BED_TOP_M), source_box).note("target: a made bed's mattress top, about 0.60 m").ruler(corner, corner.with_y(bed_top)),
        Item::new("bed_width", &format!("bed (mattress width) against a {BED_ASKED}"), width, Some(qw), source_box)
            .note(asked.clone())
            .ruler(centre + near_l * (length * 0.5) - near_w * (width * 0.5) + DVec3::Y * (bed_top - floor + 0.02), corner.with_y(bed_top + 0.02)),
        Item::new("bed_length", &format!("bed (mattress length) against a {BED_ASKED}"), length, Some(ql), source_box)
            .note(asked)
            .ruler(centre + near_w * (width * 0.5) - near_l * (length * 0.5) + DVec3::Y * (bed_top - floor + 0.02), corner.with_y(bed_top + 0.02)),
        Item::new("interior_door", "bedroom doorway (height)", door.height_m, Some(INTERIOR_DOOR_M.1), "21 Beaver Street's manifest: the shell's collision boxes, the gap between two partition boxes under a head box")
            .note("target: an interior door, 2 ft 8 in x 6 ft 8 in (the opening measured)")
            .ruler(door.jambs[jamb] + into, door.jambs[jamb] + into + DVec3::Y * door.height_m),
        Item::new("interior_door_width", "bedroom doorway (width)", door.width_m, Some(INTERIOR_DOOR_M.0), "21 Beaver Street's manifest: the shell's collision boxes, the gap between the partition boxes")
            .note("target: an interior door, 2 ft 8 in (0.81 m)")
            .ruler(door.jambs[0] + DVec3::Y * (door.height_m - 0.08), door.jambs[1] + DVec3::Y * (door.height_m - 0.08)),
    ];
    // the door leaf in the doorway: a furniture assembly named for a door standing in the opening, else none
    let leaf_boxes: Vec<[DVec3; 8]> = house
        .assembly_components()
        .into_iter()
        .filter(|c| c.contains("door") && !c.starts_with("front-door"))
        .flat_map(|c| house.assembly_boxes(&c))
        .filter(|b| (b.iter().fold(DVec3::ZERO, |a, p| a + *p) / 8.0).with_y(0.0).distance(door_mid.with_y(0.0)) < 0.6)
        .collect();
    if leaf_boxes.is_empty() {
        items.push(
            Item::new("interior_door_leaf", "bedroom door leaf (height)", f64::NAN, Some(INTERIOR_DOOR_M.1), "21 Beaver Street's manifest: no furniture assembly named for a door stands in the bedroom doorway")
                .note("the doorway is an open gap: no leaf is drawn (the Beaver house belongs to another session: noted for it)")
                .failing(Some("no door leaf drawn in the doorway".into())),
        );
    } else {
        let lo_y = leaf_boxes.iter().flat_map(|b| b.iter()).fold(f64::MAX, |m, p| m.min(p.y));
        let hi_y = leaf_boxes.iter().flat_map(|b| b.iter()).fold(f64::MIN, |m, p| m.max(p.y));
        items.push(Item::new("interior_door_leaf", "bedroom door leaf (height)", hi_y - lo_y, Some(INTERIOR_DOOR_M.1), "21 Beaver Street's manifest: the door assembly's collision boxes in the doorway").note("target: an interior door, 6 ft 8 in"));
    }
    Ok(Pose {
        name: POSES[4],
        what: format!("the player in the 21 Beaver Street house's bedroom, beside the bed's long side toward the doorway; the camera at a standing eye in the room ({:.0} degree lens)", cam.fov_y_deg),
        cam,
        people: vec![me],
        items,
        car: None,
        sights: vec![head, centre],
        place: json!({ "house": crate::house::ID, "floor_y": floor, "bed": { "width_m": width, "length_m": length, "nearest_standard": std_name, "asked": BED_ASKED }, "doorway": { "jambs": door.jambs.map(|j| j.to_array()), "width_m": door.width_m, "height_m": door.height_m }, "door_leaf_drawn": !leaf_boxes.is_empty() }),
        local: Some(Local { anchor: centre, u: DVec2::new(ldir.x, ldir.z), n: DVec2::new(toward.x, toward.z) }),
        front: None,
    })
}

// ---------------------------------------------------------------------------
// The surveyed (1:1) records and the street section.
// ---------------------------------------------------------------------------

/// The surveyed (1:1) records the plan-scale items are judged against, near
/// one place: the building footprints as eo-data loads them before the ground
/// plan scales them (`City::load_at(.., 1.0)`), the street records as
/// `street-city.json.gz` carries them (unscaled), and the California street
/// standards (eo-data `standards.rs`).
struct Survey {
    /// This process's frame (the drawn plan) and the surveyed one (scale 1).
    drawn: GeoFrame,
    surveyed: GeoFrame,
    rings: HashMap<String, Vec<DVec2>>,
    index: eo_street::BuildingIndex,
    streets: Vec<eo_street::city::Segment>,
    by_seed: HashMap<String, usize>,
    ca: Option<eo_data::CaStandards>,
}

impl Survey {
    /// The surveyed records within `reach` of the drawn point `near`.
    fn load(world: &World, near: DVec2, reach: f64) -> Result<Self, String> {
        let drawn = GeoFrame::of_city(&world.city.meta);
        let surveyed = GeoFrame::new(drawn.plan, 1.0, 1.0);
        let mut s = Self { drawn, surveyed, rings: HashMap::new(), index: eo_street::BuildingIndex::new(vec![]), streets: vec![], by_seed: HashMap::new(), ca: eo_data::CaStandards::load(&world.paths).ok() };
        let c = s.to_survey(near);
        let close = |p: DVec2| p.distance_squared(c) < reach * reach;
        let city = eo_data::City::load_at(&world.paths, 1.0).map_err(|e| format!("the surveyed footprints: {e:#}"))?;
        let mut rings = vec![];
        for b in city.buildings {
            let pts: Vec<DVec2> = b.points.chunks_exact(2).map(|q| DVec2::new(q[0], q[1])).collect();
            if pts.iter().any(|p| close(*p)) {
                rings.push(pts.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>());
                s.rings.insert(b.id, pts);
            }
        }
        s.index = eo_street::BuildingIndex::new(rings);
        let path = eo_data::native_dir().join("eo-street/data/street-city.json.gz");
        let streets = eo_street::city::StreetCity::load_gz(&path).map_err(|e| format!("the surveyed streets: {e:#}"))?;
        for seg in streets.segments {
            if seg.points.iter().any(|p| close(v2(*p))) {
                s.by_seed.insert(seg.seed().to_string(), s.streets.len());
                s.streets.push(seg);
            }
        }
        eprintln!("scale-card: survey: {} footprints and {} street records within {reach} m (1:1, as their files carry them)", s.rings.len(), s.streets.len());
        Ok(s)
    }

    /// A drawn plan point at its surveyed place (through the geodetic frame: lat/lon, then the 1:1 plan).
    fn to_survey(&self, p: DVec2) -> DVec2 {
        let (lat, lon) = self.drawn.lat_lon(p.x, p.y);
        v2(self.surveyed.plan_xz(lat, lon))
    }
}

/// The surveyed length of a drawn edge from `a` to `b` on a drawn ring: the
/// distance between the surveyed ring's vertices with the indices of the drawn
/// vertices nearest `a` and `b` (the plan keeps a record's vertices, in order).
/// None when the rings do not have the same vertices; with the largest miss of `a` and `b`.
fn surveyed_edge(drawn: &[DVec2], surveyed: &[DVec2], a: DVec2, b: DVec2) -> Option<(f64, f64)> {
    if drawn.len() != surveyed.len() || drawn.len() < 3 {
        return None;
    }
    let near = |p: DVec2| (0..drawn.len()).min_by(|&i, &j| drawn[i].distance(p).total_cmp(&drawn[j].distance(p)));
    let (ia, ib) = (near(a)?, near(b)?);
    if ia == ib {
        return None;
    }
    Some((surveyed[ia].distance(surveyed[ib]), drawn[ia].distance(a).max(drawn[ib].distance(b))))
}

/// a) The front's width judged against the same record's surveyed footprint.
fn judge_front(kit: &Kit, survey: &Survey, front: &Front, item: &mut Item) {
    let rec = &kit.kc.records[front.rec];
    let drawn: Vec<DVec2> = rec.polygon.iter().map(|p| DVec2::new(p.x, p.z)).collect();
    let Some(sv) = survey.rings.get(&rec.key) else {
        item.note = format!("not judged: {} is not among the surveyed footprints", rec.id);
        return;
    };
    match surveyed_edge(&drawn, sv, front.start, front.end) {
        Some((t, miss)) => {
            item.target = Some(t);
            item.source = format!("{}; the target: the same record's surveyed footprint (eo-data City at 1:1: sf-footprints / sf-city as their files carry them), its front corners", item.source);
            item.note = format!("target: the surveyed front {t:.2} m (a Sunset lot is 25 ft, {SUNSET_LOT_M} m); the kit frame's corners within {miss:.2} m of the footprint's");
        }
        None => item.note = format!("not judged: {}'s drawn and surveyed footprints have different vertices", rec.id),
    }
}

/// One side of a street section, outward from the centreline (m along the normal).
#[derive(Clone, Copy, Debug, Default)]
struct Side {
    /// The kerb face: the end of the drawn carriageway.
    kerb: f64,
    /// The sidewalk's back edge: where the drawn walk ends (the frontage paving, the bank or a wall).
    back: f64,
    /// The first drawn footprint.
    facade: Option<f64>,
    ramp: bool,
    frontage: bool,
    road_y: f64,
    walk_y: f64,
}

impl Side {
    /// Why this walk is not plain (None: it is): a ramp across it (a driveway or a
    /// kerb ramp), narrower than `min_walk`, or a wall at its back edge (a footprint
    /// standing in the walk: the back edge is then the wall's, not the walk's own).
    fn not_plain(&self, min_walk: f64) -> Option<&'static str> {
        if self.ramp {
            Some("a ramp or driveway across a walk")
        } else if self.back - self.kerb < min_walk {
            Some("a walk narrower than the street's minimum")
        } else if self.facade.is_some_and(|f| f <= self.back + SECTION_WALL_M) {
            Some("a wall at a walk's back edge")
        } else {
            None
        }
    }
    /// The same section as `o`: no ramp, the kerb and the walk's back edge within `SECTION_SAME_M`.
    fn same(&self, o: &Side) -> bool {
        !o.ramp && (self.kerb - o.kerb).abs() <= SECTION_SAME_M && (self.back - o.back).abs() <= SECTION_SAME_M
    }
}

/// How plain a section is, from its two sides at the station (`here`, `there`)
/// and `SECTION_GUARD_M` either way along the street (`along`; None where the
/// street gives no section there): Err(why) when either walk is not plain or the
/// street changes along it (a driveway, a taper, the frontage paving starting or
/// stopping), else the number of sides with no facade (0: facade to facade is
/// measured; 1: one side is open, as a park or a greenbelt is).
fn plainness(here: &Side, there: &Side, along: &[Option<(Side, Side)>], min_walk: f64) -> Result<u8, &'static str> {
    if let Some(why) = here.not_plain(min_walk).or(there.not_plain(min_walk)) {
        return Err(why);
    }
    if !along.iter().all(|a| a.is_some_and(|(h, t)| here.same(&h) && there.same(&t))) {
        return Err("the section changes along the street (a driveway, a taper or the frontage paving)");
    }
    Ok(here.facade.is_none() as u8 + there.facade.is_none() as u8)
}

/// The street section's station, picked from `cands` (rank, distance from the
/// subject, run, station), ordered by rank (0: the subject's own run of street,
/// 1: the street's other runs) and then distance: within the first rank that has
/// any plain station, the nearest with a facade on each side, else the nearest
/// with the fewest open sides. `eval` grades a station (`plainness`) with what it
/// measured; the reasons stations were turned down are counted.
fn pick_section<T>(cands: &[(u8, f64, usize, f64)], mut eval: impl FnMut(usize, f64) -> Result<(u8, T), &'static str>) -> (Option<(u8, T)>, Vec<(&'static str, usize)>) {
    let mut best: Option<(u8, T)> = None;
    let mut why: Vec<(&'static str, usize)> = vec![];
    for (k, &(rank, _, run, s)) in cands.iter().enumerate() {
        if k > 0 && cands[k - 1].0 != rank && best.is_some() {
            break;
        }
        match eval(run, s) {
            Ok((open, t)) => {
                if best.as_ref().is_none_or(|b| open < b.0) {
                    best = Some((open, t));
                }
                if open == 0 {
                    break;
                }
            }
            Err(w) => match why.iter_mut().find(|(x, _)| *x == w) {
                Some(n) => n.1 += 1,
                None => why.push((w, 1)),
            },
        }
    }
    (best, why)
}

/// A street section picked for pose f.
#[derive(Clone, Copy, Debug)]
struct Section {
    s: f64,
    c: DVec2,
    t: DVec2,
    /// +1 when the subject's side is the tangent's left (`(-t.y, t.x)`), else -1.
    near: f64,
    here: Side,
    there: Side,
    /// Sides with no facade (0: facade to facade is measured).
    open: u8,
    /// On the subject's own run of the street (else another run of the same street).
    own_run: bool,
}

/// The two sides of run `run`'s section at station `s`, the subject's side (toward `mid`) first.
fn section_at(sw: &StreetWorld, run: usize, s: f64, mid: DVec2) -> Option<(DVec2, DVec2, f64, Side, Side)> {
    let (c, t) = station(&sw.plan.entries[run].points, s)?;
    let nl = DVec2::new(-t.y, t.x);
    let near = if (mid - c).dot(nl) >= 0.0 { 1.0 } else { -1.0 };
    Some((c, t, near, side_profile(sw, c, nl * near)?, side_profile(sw, c, -nl * near)?))
}

/// f's section: on the vehicle way the front at `mid` (outward `n`) faces, the
/// plain station nearest the front (`pick_section`); when that run of street has
/// none, the street's other runs (the same name) within `SECTION_STREET_REACH_M`.
/// Read from the drawn street and the plan's runs alone, so it works on any street.
/// With the run it is on, the stations tried and why the others were turned down.
fn find_section(sw: &StreetWorld, mid: DVec2, n: DVec2) -> Result<(Section, usize, usize, Vec<(&'static str, usize)>), String> {
    // the carriageway the front faces: the nearest vehicle way ahead of it
    let (ei, _) = sw
        .plan
        .entries
        .iter()
        .enumerate()
        .filter(|(_, e)| eo_data::standards::is_vehicle_way(&e.highway) && e.points.len() >= 2)
        .filter_map(|(i, e)| on_line(&e.points, mid).filter(|(_, q, _)| (*q - mid).dot(n) > 0.5 && q.distance(mid) < 40.0).map(|x| (i, x)))
        .min_by(|a, b| a.1.1.distance(mid).total_cmp(&b.1.1.distance(mid)))
        .ok_or("no street ahead of the front within 40 m")?;
    let street = sw.city.segments[sw.plan.entries[ei].road].street_name.clone();
    let mut cands: Vec<(u8, f64, usize, f64)> = vec![];
    for (j, e) in sw.plan.entries.iter().enumerate() {
        let rank = if j == ei {
            0
        } else if !street.is_empty()
            && eo_data::standards::is_vehicle_way(&e.highway)
            && e.points.len() >= 2
            && sw.city.segments[e.road].street_name == street
            && on_line(&e.points, mid).is_some_and(|(_, q, _)| q.distance(mid) < SECTION_STREET_REACH_M)
        {
            1
        } else {
            continue;
        };
        let (lo, hi) = (e.trim_start + SECTION_TRIM_CLEAR_M, e.length - e.trim_end - SECTION_TRIM_CLEAR_M);
        let mut s = lo;
        while s <= hi {
            if let Some((c, _)) = station(&e.points, s) {
                let d = c.distance(mid);
                if rank == 0 || d < SECTION_STREET_REACH_M {
                    cands.push((rank, d, j, s));
                }
            }
            s += SECTION_STRIDE_M;
        }
    }
    cands.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let min_walk = sw.o.min_sidewalk_width;
    let mut tried = 0;
    let (best, why) = pick_section(&cands, |run, s| {
        tried += 1;
        let (c, t, near, here, there) = section_at(sw, run, s, mid).ok_or("no carriageway at the centreline")?;
        let along: Vec<Option<(Side, Side)>> = [-SECTION_GUARD_M, SECTION_GUARD_M].iter().map(|g| section_at(sw, run, s + g, mid).filter(|x| x.2 == near).map(|x| (x.3, x.4))).collect();
        let open = plainness(&here, &there, &along, min_walk)?;
        Ok((open, (run, Section { s, c, t, near, here, there, open, own_run: run == ei })))
    });
    match best {
        Some((_, (run, sec))) => Ok((sec, run, tried, why)),
        None => Err(format!(
            "no plain section of {} (both walks without a ramp, as wide as the street's minimum, ended by their own back edge and the same {SECTION_GUARD_M} m either way) on its run in front of the stucco row or within {SECTION_STREET_REACH_M} m: {tried} stations tried; {}",
            if street.is_empty() { "the street" } else { street.as_str() },
            why.iter().map(|(w, k)| format!("{w}: {k}")).collect::<Vec<_>>().join(", ")
        )),
    }
}

/// The drawn street from centre `c` out along unit `dir`: the carriageway, the
/// walk (kerb top, sidewalk, ramps) to its back edge (the frontage paving starts
/// `frontage_lift` proud of the walk), then the first footprint.
fn side_profile(sw: &StreetWorld, c: DVec2, dir: DVec2) -> Option<Side> {
    let step = SECTION_STEP_M;
    let at = |u: f64| c + dir * u;
    let layer = |u: f64| {
        let p = at(u);
        sw.paved_layer_at(p.x, p.y)
    };
    let road = |l: Option<Layer>| matches!(l, Some(Layer::Carriageway | Layer::Marking));
    let walk = |l: Option<Layer>| matches!(l, Some(Layer::CurbFace | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp));
    let top = |u: f64, want: Layer| {
        let p = at(u);
        sw.paved_layers(p.x, p.y).into_iter().filter(|(_, l)| *l == want).map(|(h, _)| h).fold(f64::MIN, f64::max)
    };
    if !road(layer(0.0)) {
        return None;
    }
    let mut s = Side { road_y: top(0.0, Layer::Carriageway), ..Default::default() };
    let mut u = 0.0;
    while u < SECTION_REACH_M && road(layer(u + step)) {
        u += step;
    }
    s.kerb = u + step * 0.5;
    s.back = s.kerb;
    u += step;
    let lift = sw.o.frontage_lift * 0.7;
    let mut last: Option<f64> = None;
    while u < SECTION_REACH_M {
        let p = at(u);
        let l = layer(u);
        if sw.buildings.contains(p.x, p.y) || !walk(l) {
            break;
        }
        if l == Some(Layer::Ramp) {
            s.ramp = true;
        }
        if l == Some(Layer::Sidewalk) {
            let h = top(u, Layer::Sidewalk);
            if last.is_some_and(|y| h - y > lift) {
                s.frontage = true;
                break;
            }
            last = Some(h);
            s.walk_y = h;
        } else {
            last = None;
        }
        s.back = u + step * 0.5;
        u += step;
    }
    if s.walk_y == 0.0 {
        s.walk_y = top(s.kerb + step, Layer::CurbTop).max(s.road_y);
    }
    let mut f = s.back;
    while f < SECTION_REACH_M {
        let p = at(f);
        if sw.buildings.contains(p.x, p.y) {
            s.facade = Some(f);
            break;
        }
        f += step;
    }
    Some(s)
}

/// The first surveyed footprint from `c` out along `dir` (m), None within the reach.
fn surveyed_facade(survey: &Survey, c: DVec2, dir: DVec2, from: f64) -> Option<f64> {
    let mut u = from;
    while u < SECTION_REACH_M {
        let p = c + dir * u;
        if survey.index.contains(p.x, p.y) {
            return Some(u);
        }
        u += SECTION_STEP_M;
    }
    None
}

/// The nearest point of a polyline to `p`: (its arc station, the point, the unit tangent).
fn on_line(points: &[[f64; 2]], p: DVec2) -> Option<(f64, DVec2, DVec2)> {
    let mut best: Option<(f64, f64, DVec2, DVec2)> = None;
    let mut s0 = 0.0;
    for w in points.windows(2) {
        let (a, b) = (v2(w[0]), v2(w[1]));
        let ab = b - a;
        let len = ab.length();
        if len < 1e-9 {
            continue;
        }
        let t = ((p - a).dot(ab) / (len * len)).clamp(0.0, 1.0);
        let q = a + ab * t;
        let d = q.distance(p);
        if best.is_none_or(|b| d < b.0) {
            best = Some((d, s0 + t * len, q, ab / len));
        }
        s0 += len;
    }
    best.map(|(_, s, q, t)| (s, q, t))
}

/// The point and unit tangent at arc station `s` of a polyline (clamped to its ends).
fn station(points: &[[f64; 2]], s: f64) -> Option<(DVec2, DVec2)> {
    let mut s0 = 0.0;
    let mut last = None;
    for w in points.windows(2) {
        let (a, b) = (v2(w[0]), v2(w[1]));
        let len = a.distance(b);
        if len < 1e-9 {
            continue;
        }
        let t = (b - a) / len;
        if s <= s0 + len || last.is_none() && s < s0 {
            return Some((a + t * (s - s0).clamp(0.0, len), t));
        }
        s0 += len;
        last = Some((b, t));
    }
    last
}

/// f) The street in front of pose a's stucco row: kerb to kerb, the sidewalks,
/// the right of way and facade to facade, drawn against surveyed.
fn street(lib: &Library, kit: &Kit, survey: &Survey, front: &Front, aspect: f64, far: f32) -> Result<Pose, String> {
    let sw = &kit.sw;
    let mid = (front.start + front.end) * 0.5;
    // the section: the plain station nearest the front's middle (`find_section`)
    let (sec, run, tried, turned_down) = find_section(sw, mid, front.n)?;
    let Section { s: s_sec, c, t, near, here, there, open, own_run } = sec;
    eprintln!(
        "scale-card: f-street: the section at {s_sec:.2} m along run {run} ({}), {tried} stations tried{}{}",
        if own_run { "the stucco row's own run" } else { "another run of its street" },
        if open > 0 { ", a side with no facade" } else { "" },
        turned_down.iter().map(|(w, k)| format!("; {w}: {k}")).collect::<String>()
    );
    let e = &sw.plan.entries[run];
    let seg = &sw.city.segments[e.road];
    let raw = survey.by_seed.get(seg.seed()).map(|&k| &survey.streets[k]).ok_or_else(|| format!("{} is not among the surveyed street records", seg.seed()))?;
    let nl = DVec2::new(-t.y, t.x);
    let n_near = nl * near;
    let pt = |u: f64, y: f64| {
        let p = c + n_near * u;
        DVec3::new(p.x, y, p.y)
    };
    let (fa, fb) = (here.facade.unwrap_or(here.back), there.facade.unwrap_or(there.back));
    // the surveyed targets: the street record as its file carries it, and the footprints at 1:1,
    // at the same place (the section's centre through the geodetic frame onto the 1:1 plan)
    let c1 = survey.to_survey(c);
    let (q1, t1) = on_line(&raw.points, c1).map(|(_, q, t)| (q, t)).ok_or("the surveyed street record has no line")?;
    let n1 = DVec2::new(-t1.y, t1.x);
    // the near side is the record's left (+n, `sidewalkLeft`) side when its normal points to the stucco row
    let left_near = n1.dot(survey.to_survey(c + n_near) - c1) >= 0.0;
    let n1 = if left_near { n1 } else { -n1 };
    let walk_of = |w: Option<f64>| w.filter(|w| w.is_finite() && *w >= 0.0).or(raw.sidewalk_w.filter(|w| w.is_finite() && *w > 0.0));
    let (w_left, w_right) = (walk_of(raw.sidewalk_left), walk_of(raw.sidewalk_right));
    let (w_near, w_far) = if left_near { (w_left, w_right) } else { (w_right, w_left) };
    // the street type's sidewalk standard (SF Better Streets, through eo-data standards.rs)
    let st = raw.street_type.clone().unwrap_or_default();
    let std_band = survey.ca.as_ref().and_then(|ca| Some((ca.metric_key(&format!("sidewalk-width-sf-{st}"), "minimum").ok()?, ca.metric_key(&format!("sidewalk-width-sf-{st}"), "recommended").ok()?)));
    let walk_target = |w: Option<f64>| -> (Option<f64>, String) {
        match (w.filter(|w| *w > 0.0), std_band) {
            (Some(w), Some((lo, rec))) => (Some(w), format!("target: the street record's sidewalk {w:.2} m (kerb face to property line); SF Better Streets for a {st} street: {lo:.2} m minimum, {rec:.2} m recommended")),
            (Some(w), None) => (Some(w), format!("target: the street record's sidewalk {w:.2} m (no standard for the street type '{st}')")),
            (None, Some((_, rec))) => (Some(rec), format!("target: no sidewalk in the street record, so SF Better Streets' recommended width for a {st} street, {rec:.2} m")),
            (None, None) => (None, "not judged: no sidewalk in the street record and no standard for its type".into()),
        }
    };
    let row = raw.right_of_way.filter(|r| *r > 0.0);
    let row_target = row.or_else(|| Some(raw.width + w_left.unwrap_or(0.0) + w_right.unwrap_or(0.0)).filter(|r| r.is_finite() && *r > 0.0));
    let row_note = match row {
        Some(r) => format!("target: the street record's surveyed right of way, {r:.2} m"),
        None => format!("target: the street record's right of way, kerb to kerb {:.2} m plus its sidewalks {:.2} and {:.2} m (the record carries no separate right of way; eo-street `in_right_of_way` reads it so)", raw.width, w_left.unwrap_or(0.0), w_right.unwrap_or(0.0)),
    };
    // the facade-to-facade target on the 1:1 plan: the surveyed centreline's normal there, the surveyed footprints
    let half1 = raw.width * 0.5;
    let (facade_t, facade_note) = match (surveyed_facade(survey, q1, n1, half1), surveyed_facade(survey, q1, -n1, half1)) {
        (Some(a1), Some(b1)) => {
            let setback = |f: f64, w: Option<f64>| f - half1 - w.unwrap_or(0.0);
            let r = row_target.unwrap_or(0.0);
            (Some(a1 + b1), format!("target: the surveyed footprints across the surveyed centreline, {:.2} m: the right of way {r:.2} m plus the surveyed facades' setbacks behind its lines, {:.2} m this side and {:.2} m across", a1 + b1, setback(a1, w_near), setback(b1, w_far)))
        }
        (a1, b1) => {
            let open = |x: Option<f64>| if x.is_some() { "a facade" } else { "none" };
            let drawn = match (here.facade, there.facade) {
                (Some(a), Some(b)) => format!("drawn: {:.2} m", a + b),
                (a, b) => format!("drawn: {} this side, {} across", open(a), open(b)),
            };
            let which = match (a1, b1) {
                (None, None) => "both sides",
                (None, _) => "this side",
                _ => "the far side",
            };
            (None, format!("not judged: no surveyed footprint on {which} of the surveyed section within {SECTION_REACH_M} m (open ground: a park, a greenbelt or an empty lot); {drawn}"))
        }
    };
    let (wn_t, wn_note) = walk_target(w_near);
    let (wf_t, wf_note) = walk_target(w_far);
    let rec_src = format!("the street record {} ({}), as street-city.json.gz carries it before the ground plan scales it", raw.seed(), raw.street_name);
    let drawn_src = "eo-street's drawn layers along the section (carriageway, kerb top, sidewalk, ramp), the sidewalk's back edge where the frontage paving stands proud of it";
    let ry = here.road_y.max(there.road_y);
    let (wy, wy2) = (here.walk_y.max(ry), there.walk_y.max(ry));
    let lifted = |a: f64, b: f64, y: f64| (pt(a, y), pt(b, y));
    let mut items = vec![];
    let (k0, k1) = lifted(-there.kerb, here.kerb, ry + 0.3);
    items.push(
        Item::new("kerb_to_kerb", "the street, kerb to kerb", here.kerb + there.kerb, Some(raw.width).filter(|w| w.is_finite() && *w > 0.0), &format!("{drawn_src}; target: {rec_src}"))
            .note(format!("target: the street record's width, {:.2} m kerb face to kerb face", raw.width))
            .ruler(k0, k1)
            .probe(vec![pt(-there.kerb, ry), pt(here.kerb, ry)]),
    );
    let (a0, a1) = lifted(here.kerb, here.back, wy + 0.3);
    items.push(Item::new("sidewalk_near", "the sidewalk, this side", here.back - here.kerb, wn_t, &format!("{drawn_src}; target: {rec_src}")).note(wn_note).ruler(a0, a1).probe(vec![pt(here.kerb, wy), pt(here.back, wy)]));
    let (b0, b1) = lifted(-there.back, -there.kerb, wy2 + 0.3);
    items.push(Item::new("sidewalk_far", "the sidewalk, across", there.back - there.kerb, wf_t, &format!("{drawn_src}; target: {rec_src}")).note(wf_note).ruler(b0, b1).probe(vec![pt(-there.kerb, wy2), pt(-there.back, wy2)]));
    let (r0, r1) = lifted(-there.back, here.back, wy.max(wy2) + 1.0);
    items.push(Item::new("right_of_way", "the right of way (walk's back to walk's back)", here.back + there.back, row_target, &format!("{drawn_src}; target: {rec_src}")).note(row_note).ruler(r0, r1).probe(vec![pt(-there.back, wy2), pt(here.back, wy)]));
    // facade to facade: a ruler only with a drawn facade each side; with none across, drawn or
    // surveyed (open ground, as a park or a greenbelt is), not judged
    let ff_src = "the drawn footprints (eo-street's building index) along the section; target: the surveyed footprints (eo-data City at 1:1) along the surveyed street record's normal at the same place";
    let ff = match (here.facade, there.facade) {
        (Some(a), Some(b)) => {
            let (f0, f1) = lifted(-b, a, wy.max(wy2) + 1.9);
            Item::new("facade_to_facade", "facade to facade across the street", a + b, facade_t, ff_src).ruler(f0, f1).probe(vec![pt(-b + 0.05, wy2 + 1.5), pt(a - 0.05, wy + 1.5)])
        }
        _ => Item::new("facade_to_facade", "facade to facade across the street", f64::NAN, facade_t, ff_src),
    };
    items.push(ff.note(facade_note));
    // the player on this side's walk, a step along toward the camera; the camera on the centreline down the street
    let mut pick = None;
    'cams: for d in STREET_CAMERA_M {
        for sgn in [1.0, -1.0] {
            let s_e = s_sec + sgn * d;
            if s_e < e.trim_start || s_e > e.length - e.trim_end {
                continue;
            }
            let Some((e2, _)) = station(&e.points, s_e) else { continue };
            if !matches!(sw.paved_layer_at(e2.x, e2.y), Some(Layer::Carriageway | Layer::Marking)) || !line_clear(sw, e2, c) {
                continue;
            }
            let her2 = c + n_near * (here.kerb + ((here.back - here.kerb) * 0.5).min(1.6)) + t * sgn * 1.5;
            let feet = DVec3::new(her2.x, kit.ground(her2), her2.y);
            let eye = DVec3::new(e2.x, sw.surface_at(e2.x, e2.y, None) + EYE_M, e2.y);
            let mut targets = vec![feet, feet + DVec3::Y * 1.9];
            for (u, y) in [(fa, wy), (-fb, wy2)] {
                targets.push(pt(u, y));
                targets.push(pt(u, y + 3.0));
            }
            targets.extend([pt(here.kerb, ry), pt(-there.kerb, ry)]);
            if let Some(cam) = frame_on(eye, &targets, aspect, far, 30.0, 75.0, 0.35) {
                pick = Some((cam, d, feet));
                break 'cams;
            }
        }
    }
    let (cam, d, feet) = pick.ok_or("no clear spot on the centreline 22 to 30 m down the street frames the section")?;
    let me = Person { feet, pool: lead_pool(lib) };
    let rec = &kit.kc.records[front.rec];
    let sights: Vec<DVec3> = vec![pt(here.kerb, ry), pt(-there.kerb, ry), pt(here.back, wy), pt(-there.back, wy2), pt(fa, wy + 1.0), pt(-fb, wy2 + 1.0)];
    let place = json!({
        "building": rec.id, "street": seg.street_name, "street_record": raw.seed(), "street_type": st, "section_station_m": s_sec,
        "section": {
            "run": e.id, "own_run": own_run, "along_from_front_middle_m": (c - mid).dot(t).abs(), "sides_without_facade": open, "stations_tried": tried,
            "turned_down": turned_down.iter().map(|(w, k)| json!({ "why": w, "stations": k })).collect::<Vec<_>>(),
            "plain": format!("both walks without a ramp, at least {:.2} m wide, ended by their own back edge (not a wall), the same within {SECTION_SAME_M} m {SECTION_GUARD_M} m either way along the street", sw.o.min_sidewalk_width),
        },
        "drawn": { "this_side": { "kerb_m": here.kerb, "walk_back_m": here.back, "facade_m": here.facade, "frontage_paving": here.frontage }, "across": { "kerb_m": there.kerb, "walk_back_m": there.back, "facade_m": there.facade, "frontage_paving": there.frontage } },
        "surveyed": { "width_m": raw.width, "sidewalk_left_m": raw.sidewalk_left, "sidewalk_right_m": raw.sidewalk_right, "sidewalk_m": raw.sidewalk_w, "right_of_way_m": raw.right_of_way, "near_side": if left_near { "left" } else { "right" } },
        "sidewalk_standard_m": std_band.map(|(a, b)| json!({ "minimum": a, "recommended": b })),
    });
    Ok(Pose {
        name: POSES[5],
        what: format!(
            "{} {} the stucco row of pose a ({}), its plain section {:.1} m along the street from the row's front middle drawn against its surveyed records{}; the player on the near sidewalk, the camera on the centreline {d:.0} m down the street at a standing eye",
            seg.street_name,
            if own_run { "in front of" } else { "on another block from" },
            rec.id,
            (c - mid).dot(t).abs(),
            if there.facade.is_none() { " (no facade across: open ground)" } else { "" }
        ),
        cam,
        people: vec![me],
        items,
        car: None,
        sights,
        place,
        local: Some(Local { anchor: DVec3::new(c.x, ry, c.y), u: t, n: n_near }),
        front: None,
    })
}

// ---------------------------------------------------------------------------
// Taking the card.
// ---------------------------------------------------------------------------

/// Distance from `p` to the segment `a`-`b` (level).
fn to_segment(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let t = if ab.length_squared() < 1e-12 { 0.0 } else { ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) };
    p.distance(a + ab * t)
}

/// The frame drawn again with its depth kept, with `bodies` (the people) and,
/// when there are any, without them: (with, without).
fn depth_frames(io: &mut Io, cam: &Camera, focus: [f64; 3], bodies: &[GpuAgent]) -> Result<(Depth, Option<Depth>)> {
    io.renderer.set_keep_depth(true);
    let one = |io: &mut Io, list: &[GpuAgent]| -> Result<Depth> {
        io.agents.extras = list.to_vec();
        io.hold_agents(focus, cam);
        // the frame phase the stills start at: the two frames share their sub-pixel jitter
        io.renderer.look.align_frame_phase(super::CAPTURE_PHASE_PERIOD);
        super::draw(io.ctx, io.renderer, io.attach, io.resolve, &io.targets.depth, cam);
        depth_probe::read(io.ctx, io.renderer, &io.targets.depth, cam)
    };
    let r = one(io, bodies).and_then(|a| Ok((a, if bodies.is_empty() { None } else { Some(one(io, &[])?) })));
    io.agents.extras.clear();
    io.renderer.set_keep_depth(false);
    r
}

fn take(io: &mut Io, common: &Map<String, Value>, pose: &mut Pose, dir: &Path, timeout: f64, tol: f64, ts: &mut TextSystem, matched: Option<&str>) -> Result<Value> {
    let lib = io.agents.lib.clone();
    let flat = |p: DVec3| DVec2::new(p.x, p.z);
    let eye = flat(pose.cam.eye.as_dvec3());
    let mut ends: Vec<DVec2> = pose.people.iter().map(|p| flat(p.feet)).collect();
    ends.extend(pose.sights.iter().map(|p| flat(*p)));
    // stream in round the camera, then leave out the parked cars on its sight lines (not the car measured)
    io.settle(&pose.cam, timeout)?;
    let parked = io.props.parked_agents(lib.as_deref(), pose.cam.eye).to_vec();
    let half = |a: &GpuAgent| lib.as_deref().and_then(|l| l.models.get(a.model as usize)).map_or(1.0, |m| (m.radius as f64 * 0.45).min(1.4));
    let hidden: Vec<[f32; 3]> = parked
        .iter()
        .filter(|a| pose.car.is_none_or(|c| (Vec3::from(c) - Vec3::from(a.pos)).length() > 0.05))
        .filter(|a| {
            let c = flat(Vec3::from(a.pos).as_dvec3());
            ends.iter().any(|e| to_segment(c, eye, *e) < SIGHT_CLEAR_M + half(a))
        })
        .map(|a| a.pos)
        .collect();
    io.agents.hide_parked = hidden.clone();
    // the traffic and the people on those lines and round the subject
    let mut clear = vec![];
    for e in &ends {
        let n = (eye.distance(*e) / 1.5).ceil().max(1.0) as usize;
        for k in 0..=n {
            let p = eye.lerp(*e, k as f64 / n as f64);
            clear.push(([p.x as f32, pose.cam.eye.y, p.y as f32], SIGHT_CLEAR_M as f32));
        }
    }
    io.agents.hide_near = clear;
    let extras: Vec<GpuAgent> = lib.as_deref().map(|l| pose.people.iter().filter_map(|p| body(l, p, pose.cam.eye.as_dvec3())).collect()).unwrap_or_default();
    let mut notes = vec![];
    if extras.len() < pose.people.len() {
        notes.push("no person drawn: the optional people assets are absent".to_string());
    }
    if let Some(m) = matched {
        notes.push(format!("the camera matched to {m}: the same lens and pitch, at the same place relative to the pose's subject"));
    }
    let gf = GeoFrame::of_city(&io.world.city.meta);
    let mut info = Map::new();
    info.insert("scale_card".into(), card_json(pose, tol, &hidden, &notes));
    info.insert("what".into(), json!(pose.what));
    info.insert("resolved".into(), shots::pose_json(&gf, io.world, &pose.cam, None));
    let focus = AgentRuntime::focus_of(pose.cam.eye, pose.cam.forward());
    let shot = Shot {
        name: pose.name.to_string(),
        agent_steps: None,
        cam: pose.cam,
        hour: HOUR,
        weather: WeatherMode::Preset(Kind::Clear),
        focus,
        info,
        extras: extras.clone(),
        notes: notes.clone(),
        photo: None,
        subject: None,
    };
    let r = shots::shoot(io, common, &shot, dir, timeout);
    // the frame's depth, with the people and without them, still clear of the traffic
    let depth = if r.is_ok() { Some(depth_frames(io, &pose.cam, focus, &extras)) } else { None };
    io.agents.hide_parked.clear();
    io.agents.hide_near.clear();
    let manifest = r?;
    match depth {
        Some(Ok((a, b))) => {
            // the people as the frame draws them
            if let Some(l) = lib.as_deref() {
                let mut add = vec![];
                for p in &pose.people {
                    let full = who(l, p).3;
                    let d = b.as_ref().map(|b| drawn_person(&a, b, p, full, &pose.people, &pose.cam));
                    let why = if extras.len() < pose.people.len() { Some("hidden: no body drawn (the people assets are absent)") } else { None };
                    add.extend(frame_items(l, p, d.as_ref(), why, &pose.cam));
                }
                pose.items.splice(0..0, add);
            }
            // what is in view
            for it in pose.items.iter_mut().filter(|i| i.ruler.is_some() || !i.probe.is_empty()) {
                if it.key.ends_with("_feet") || matches!(it.key, "woman" | "man" | "person") {
                    continue;
                }
                it.seen = Some(a.seen_share(&it.probe_points(), SEEN_SLACK_M));
            }
        }
        Some(Err(e)) => {
            let why = format!("not measured: the frame's depth was not read ({e:#})");
            notes.push(why.clone());
            if let Some(l) = lib.as_deref() {
                let add: Vec<Item> = pose.people.iter().flat_map(|p| frame_items(l, p, None, Some(&why), &pose.cam)).collect();
                pose.items.splice(0..0, add);
            }
        }
        None => {}
    }
    let card = card_json(pose, tol, &hidden, &notes);
    // the manifest with the frame's measurements
    let mp = dir.join(format!("{}.json", pose.name));
    let mut m = manifest;
    m["scale_card"] = card.clone();
    std::fs::write(&mp, serde_json::to_string_pretty(&m)?)?;
    let png = dir.join(format!("{}.png", pose.name));
    let ruler = dir.join(format!("{}-ruler.png", pose.name));
    draw_rulers(&png, &ruler, pose, tol, ts).with_context(|| format!("ruler frame {}", ruler.display()))?;
    Ok(card)
}

fn card_json(pose: &Pose, tol: f64, hidden: &[[f32; 3]], notes: &[String]) -> Value {
    let judged = pose.items.iter().filter(|i| i.judged(tol)).count();
    let passed = pose.items.iter().filter(|i| i.verdict(tol).0 == "PASS").count();
    let unseen = pose.items.iter().filter(|i| i.verdict(tol).0 == "UNSEEN").count();
    json!({
        "pose": pose.name, "what": pose.what, "place": pose.place,
        "ground_plan_scale": eo_data::groundscale::scale(), "height_scale": eo_data::groundscale::height_scale(),
        "people_scale": eo_data::groundscale::people(), "real_stature": eo_data::stature::real(), "tolerance": tol,
        "items": pose.items.iter().map(|i| i.json(tol)).collect::<Vec<_>>(),
        "people": pose.people.iter().map(|p| json!({ "feet": p.feet.to_array(), "pool": p.pool })).collect::<Vec<_>>(),
        "camera": { "eye": pose.cam.eye.to_array(), "yaw_rad": pose.cam.yaw, "pitch_rad": pose.cam.pitch, "fov_y_deg": pose.cam.fov_y_deg },
        "camera_local": pose.local.map(|l| l.json(&pose.cam)),
        "hidden": { "parked_cars": hidden.len(), "rule": format!("parked cars (but the one measured), traffic and people within {SIGHT_CLEAR_M} m (plus their half-width) of the camera's level line to each person and to what is measured are left out of the frame") },
        "judged": judged, "passed": passed, "unseen": unseen, "notes": notes,
    })
}

pub fn run(io: &mut Io, dir: &Path, timeout: f64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let tol = tolerance()?;
    let matched = matches()?;
    let (aspect, far) = (io.aspect() as f64, io.args.far);
    let at = anchor_xz(io.world)?;
    let common = shots::common_json(io, "scale-card");
    let mut ts = TextSystem::new(Some(&io.world.paths.repo_root));
    let lib = io.agents.lib.clone().filter(|l| l.meta.people_models.contains(&l.meta.player_model));
    let kit = Kit::of(io.world);
    let order = kit.as_ref().map(|k| k.order(at)).unwrap_or_default();
    let mut cards: Vec<Value> = vec![];
    let mut written = vec![];
    let mut near = None;
    let mut front: Option<Front> = None;
    let mut survey: Option<Result<Survey, String>> = None;
    for name in POSES {
        // pose a places the building and the person pose d and f stand by
        let needed = shots::wanted(name) || (name == POSES[0] && (shots::wanted(POSES[3]) || shots::wanted(POSES[5])));
        if !needed {
            continue;
        }
        let mut skip_b: Vec<usize> = vec![];
        let mut passed_over: Vec<Value> = vec![];
        for attempt in 0..DOOR_TRIES {
            let t = std::time::Instant::now();
            let near_pt = near.unwrap_or_else(|| DVec3::new(at.x, io.world.elevation.ground(at.x, at.y), at.y));
            let pose: Result<Pose, String> = match (name, lib.as_deref(), &kit) {
                (_, None, _) => Err("no agent library: the player's body is not drawn".into()),
                ("e-bedroom", Some(l), _) => bedroom(io.world, l, aspect, far),
                ("d-parked-car", Some(_), _) => parked_car(io, near_pt, timeout, aspect, far),
                (_, Some(_), Err(e)) => Err(e.clone()),
                ("a-garage-door", Some(l), Ok(k)) => garage(k, &order, l, aspect, far),
                ("b-front-door", Some(l), Ok(k)) => front_door(k, &order, l, aspect, far, &skip_b),
                ("c-stoop", Some(l), Ok(k)) => stoop(k, &order, l, aspect, far),
                (_, Some(l), Ok(k)) => match (&front, &survey) {
                    (Some(f), Some(Ok(s))) => street(l, k, s, f, aspect, far),
                    (None, _) => Err("pose a placed no stucco row to stand the street in front of".into()),
                    (_, Some(Err(e))) => Err(format!("no survey: {e}")),
                    (_, None) => Err("no survey".into()),
                },
            };
            let mut pose = pose;
            // pose a: the surveyed records round its building, its front judged against them
            if let (Ok(p), Ok(k)) = (&mut pose, &kit) {
                if p.name == POSES[0] {
                    if let Some(f) = p.front {
                        front = Some(f);
                        let s = survey.get_or_insert_with(|| Survey::load(io.world, (f.start + f.end) * 0.5, SURVEY_REACH_M));
                        if let Some(it) = p.items.iter_mut().find(|i| i.key == "front_width") {
                            match s {
                                Ok(s) => judge_front(k, s, &f, it),
                                Err(e) => it.note = format!("not judged: {e}"),
                            }
                        }
                    }
                }
            }
            // an earlier card's camera, at the same place relative to the subject
            let mut used: Option<&str> = None;
            if let (Ok(p), Some((path, m))) = (&mut pose, &matched) {
                match (m.get(name), &p.local) {
                    (Some(v), Some(l)) => {
                        if let Some(c) = l.camera(v, aspect, far) {
                            p.cam = c;
                            used = Some(path.as_str());
                        }
                    }
                    _ => eprintln!("scale-card: {name}: no camera to match in {path}: framed afresh"),
                }
            }
            eprintln!("scale-card: {name}: placed in {:.1} s{}", t.elapsed().as_secs_f64(), pose.as_ref().err().map(|e| format!(": {e}")).unwrap_or_default());
            if name == POSES[0] {
                near = pose.as_ref().ok().and_then(|p| p.people.first()).map(|p| p.feet);
                if !shots::wanted(name) {
                    break;
                }
            }
            // a pose the world cannot give, or whose shot fails, is recorded as unmet and the card goes on
            let taken = pose.and_then(|mut p| take(io, &common, &mut p, dir, timeout, tol, &mut ts, used).map(|c| (p, c)).map_err(|e| format!("the shot failed: {e:#}")));
            match taken {
                Ok((p, mut card)) => {
                    // b: a home whose door the camera did not see is passed over for the next
                    let unseen_door = p.items.iter().any(|i| i.key == "door_leaf" && i.verdict(tol).0 == "UNSEEN");
                    if name == POSES[1] && unseen_door && used.is_none() && attempt + 1 < DOOR_TRIES {
                        if let Some(i) = p.place["record_index"].as_u64() {
                            eprintln!("scale-card: {name}: the door of {} is not in view: the next home", p.place["building"]);
                            passed_over.push(json!({ "building": p.place["building"], "why": "its door leaf is not in view" }));
                            skip_b.push(i as usize);
                            continue;
                        }
                    }
                    if !passed_over.is_empty() {
                        card["passed_over"] = json!(passed_over);
                    }
                    for it in &p.items {
                        println!("scale-card: {name}: {}", it.line(tol));
                    }
                    cards.push(card);
                    written.push(name);
                }
                Err(why) => {
                    eprintln!("scale-card: {name}: unmet: {why}");
                    let v = json!({ "pose": name, "unmet": why });
                    std::fs::write(dir.join(format!("{name}.json")), serde_json::to_string_pretty(&v)?)?;
                    cards.push(v);
                }
            }
            break;
        }
    }
    let judged: u64 = cards.iter().filter_map(|c| c["judged"].as_u64()).sum();
    let passed: u64 = cards.iter().filter_map(|c| c["passed"].as_u64()).sum();
    let summary = json!({
        "mode": "scale-card", "build": common.get("build"), "command_line": common.get("command_line"),
        "anchor_lat_lon": anchor()?, "ground_plan_scale": eo_data::groundscale::scale(), "people_scale": eo_data::groundscale::people(),
        "real_stature": eo_data::stature::real(), "tolerance": tol, "judged": judged, "passed": passed,
        "camera_match": matched.as_ref().map(|m| m.0.clone()), "poses": cards,
    });
    std::fs::write(dir.join("scale-card.json"), serde_json::to_string_pretty(&summary)?)?;
    let frames: Vec<std::path::PathBuf> = written.iter().map(|n| dir.join(format!("{n}-ruler.png"))).collect();
    if !frames.is_empty() {
        sheet(&frames, &dir.join("scale-card-sheet.png"))?;
    }
    println!("scale-card: {passed} of {judged} judged sizes within the tolerance ({:.0} %); {} poses written to {}: {}", tol * 100.0, written.len(), dir.display(), written.join(", "));
    Ok(())
}

// ---------------------------------------------------------------------------
// The ruler frames.
// ---------------------------------------------------------------------------

struct Canvas {
    w: i32,
    h: i32,
    px: Vec<u8>,
}

impl Canvas {
    fn read(path: &Path) -> Result<Self> {
        let mut reader = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?)).read_info()?;
        let info = reader.info();
        anyhow::ensure!(info.color_type == png::ColorType::Rgba && info.bit_depth == png::BitDepth::Eight, "{} is not RGBA8", path.display());
        let (w, h) = (info.width, info.height);
        let mut px = vec![0; (w * h * 4) as usize];
        reader.next_frame(&mut px)?;
        Ok(Self { w: w as i32, h: h as i32, px })
    }

    fn put(&mut self, x: i32, y: i32, c: [u8; 3], a: f64) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.0 {
            return;
        }
        let i = ((y * self.w + x) * 4) as usize;
        let a = a.min(1.0);
        for k in 0..3 {
            self.px[i + k] = (self.px[i + k] as f64 * (1.0 - a) + c[k] as f64 * a).round() as u8;
        }
        self.px[i + 3] = 255;
    }

    fn rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, c: [u8; 3], a: f64) {
        for y in y0.floor() as i32..y1.ceil() as i32 {
            for x in x0.floor() as i32..x1.ceil() as i32 {
                self.put(x, y, c, a);
            }
        }
    }

    /// An anti-aliased segment `width` pixels across.
    fn line(&mut self, p: DVec2, q: DVec2, width: f64, c: [u8; 3], a: f64) {
        let r = width * 0.5 + 1.0;
        let (x0, x1) = (p.x.min(q.x) - r, p.x.max(q.x) + r);
        let (y0, y1) = (p.y.min(q.y) - r, p.y.max(q.y) + r);
        if x1 < 0.0 || y1 < 0.0 || x0 > self.w as f64 || y0 > self.h as f64 || (x1 - x0) * (y1 - y0) > 4.0e6 {
            return;
        }
        for y in y0.floor() as i32..y1.ceil() as i32 {
            for x in x0.floor() as i32..x1.ceil() as i32 {
                let d = to_segment(DVec2::new(x as f64 + 0.5, y as f64 + 0.5), p, q);
                self.put(x, y, c, a * (width * 0.5 + 0.5 - d).clamp(0.0, 1.0));
            }
        }
    }

    /// Text with its baseline at `y`; returns the advance.
    fn text(&mut self, ts: &mut TextSystem, x: f64, y: f64, s: &str, style: TextStyle, c: [u8; 3]) -> f64 {
        let run = ts.run(s, style).clone();
        for g in &run.glyphs {
            let [u0, v0, u1, v1] = g.uv.map(|v| v as u32);
            for j in 0..v1.saturating_sub(v0) {
                for i in 0..u1.saturating_sub(u0) {
                    let cov = ts.atlas.pixels[((v0 + j) * ATLAS_SIZE + u0 + i) as usize];
                    self.put((x + g.x as f64).round() as i32 + i as i32, (y + g.y as f64).round() as i32 + j as i32, c, cov as f64 / 255.0);
                }
            }
        }
        run.width as f64
    }

    fn width(ts: &mut TextSystem, s: &str, style: TextStyle) -> f64 {
        ts.width(s, style) as f64
    }

    fn write(&self, path: &Path) -> Result<()> {
        super::write_png(path, self.w as u32, self.h as u32, &self.px)
    }
}

/// `p` on the frame of `cam` (`w` x `h` pixels), None behind the lens.
fn project(cam: &Camera, w: f64, h: f64, p: DVec3) -> Option<DVec2> {
    let f = cam.forward().as_dvec3();
    let r = f.cross(DVec3::Y).normalize();
    let u = r.cross(f);
    let d = p - cam.eye.as_dvec3();
    let z = d.dot(f);
    if z < 0.05 {
        return None;
    }
    let t = ((cam.fov_y_deg as f64).to_radians() * 0.5).tan();
    Some(DVec2::new(w * 0.5 + d.dot(r) / (z * t * cam.aspect as f64) * w * 0.5, h * 0.5 - d.dot(u) / (z * t) * h * 0.5))
}

const PASS_C: [u8; 3] = [90, 235, 120];
const FAIL_C: [u8; 3] = [255, 92, 80];
const INFO_C: [u8; 3] = [236, 236, 236];
const UNSEEN_C: [u8; 3] = [150, 156, 168];
const TARGET_C: [u8; 3] = [255, 214, 40];
const INK: [u8; 3] = [12, 14, 18];

fn colour(v: &str) -> [u8; 3] {
    match v {
        "PASS" => PASS_C,
        "FAIL" => FAIL_C,
        "UNSEEN" => UNSEEN_C,
        _ => INFO_C,
    }
}

fn overlaps(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

fn draw_rulers(png: &Path, out: &Path, pose: &Pose, tol: f64, ts: &mut TextSystem) -> Result<()> {
    let mut cv = Canvas::read(png)?;
    let (w, h) = (cv.w as f64, cv.h as f64);
    let k = h / 1080.0;
    let small = TextStyle::new(Stack::HudSans, 600, (19.0 * k).round() as f32);
    let body = TextStyle::new(Stack::HudSans, 500, (21.0 * k).round() as f32);
    let head = TextStyle::new(Stack::HudSans, 700, (26.0 * k).round() as f32);
    // the panel: what, the plan, and each size against its target
    let mut lines: Vec<(String, [u8; 3], TextStyle)> = vec![(format!("SCALE CARD  {}", pose.name), [255, 255, 255], head)];
    lines.push((format!("plan 1:{:.2}  ·  people {}  ·  pass within ±{:.0} %  ·  yellow tick: the real size  ·  rulers only over what is in view", eo_data::groundscale::scale(), if eo_data::stature::real() { "at real stature" } else { "as authored" }, tol * 100.0), [205, 210, 220], small));
    for it in &pose.items {
        lines.push((it.line(tol), colour(it.verdict(tol).0), body));
    }
    let pad = 14.0 * k;
    let lh = |s: &TextStyle| s.size as f64 * 1.38;
    let pw = lines.iter().map(|(s, _, st)| Canvas::width(ts, s, *st)).fold(0.0, f64::max).min(w - 2.0 * pad) + pad * 2.0;
    let ph = lines.iter().map(|(_, _, st)| lh(st)).sum::<f64>() + pad * 2.0;
    // the panel in the corner that hides the fewest of the rulers and the people (top left on a tie)
    let mut marks: Vec<DVec2> = vec![];
    for it in pose.items.iter().filter(|i| i.shows_ruler()) {
        if let Some([a, b]) = it.ruler {
            marks.extend((0..=8).filter_map(|t| project(&pose.cam, w, h, a.lerp(b, t as f64 / 8.0))));
        }
    }
    for p in &pose.people {
        marks.extend((0..=10).filter_map(|t| project(&pose.cam, w, h, p.feet + DVec3::Y * (t as f64 * 0.19))));
    }
    let foot_h = lh(&small) + 14.0 * k;
    let corners = [[pad, pad], [w - pad - pw, pad], [pad, h - foot_h - pad - ph], [w - pad - pw, h - foot_h - pad - ph]];
    let panel = corners
        .iter()
        .map(|c| [c[0], c[1], c[0] + pw, c[1] + ph])
        .min_by_key(|r| marks.iter().filter(|m| m.x >= r[0] && m.x <= r[2] && m.y >= r[1] && m.y <= r[3]).count())
        .unwrap();
    let mut placed = vec![panel];
    // the labels keep off the people's bodies and the rulers' ends
    for p in &pose.people {
        let pts: Vec<DVec2> = (0..=10).filter_map(|t| project(&pose.cam, w, h, p.feet + DVec3::Y * (t as f64 * 0.19))).collect();
        if let (Some(lo), Some(hi)) = (pts.iter().map(|q| q.y).reduce(f64::min), pts.iter().map(|q| q.y).reduce(f64::max)) {
            let x = pts.iter().map(|q| q.x).sum::<f64>() / pts.len() as f64;
            let half = ((hi - lo) * 0.2).max(8.0 * k);
            placed.push([x - half, lo - 4.0 * k, x + half, hi + 4.0 * k]);
        }
    }
    for it in pose.items.iter().filter(|i| i.shows_ruler()) {
        for e in it.ruler.iter().flatten().filter_map(|e| project(&pose.cam, w, h, *e)) {
            placed.push([e.x - 12.0 * k, e.y - 12.0 * k, e.x + 12.0 * k, e.y + 12.0 * k]);
        }
    }
    // the rulers first (only over what is in view), the labels over them
    let mut labels = vec![];
    for it in pose.items.iter().filter(|i| i.shows_ruler()) {
        let Some([a, b]) = it.ruler else { continue };
        let (Some(pa), Some(pb)) = (project(&pose.cam, w, h, a), project(&pose.cam, w, h, b)) else { continue };
        let (v, _, _) = it.verdict(tol);
        let c = colour(v);
        let n = (pb - pa).perp().normalize_or_zero();
        // a ruler lifted over what it measures (the street's kerbs and walk edges): a drop line from
        // each end to the measured point under it, so the frame shows where the size was read
        for (e, pe) in [(a, pa), (b, pb)] {
            let under = it.probe.iter().find(|q| DVec2::new(q.x - e.x, q.z - e.z).length() < 0.02 && e.y - q.y > 0.05);
            if let Some(pq) = under.and_then(|q| project(&pose.cam, w, h, *q)) {
                cv.line(pe, pq, 3.0 * k, INK, 0.45);
                cv.line(pe, pq, 1.5 * k, c, 0.9);
                cv.line(pq - DVec2::X * 7.0 * k, pq + DVec2::X * 7.0 * k, 4.0 * k, INK, 0.5);
                cv.line(pq - DVec2::X * 7.0 * k, pq + DVec2::X * 7.0 * k, 2.0 * k, c, 1.0);
            }
        }
        cv.line(pa, pb, 7.0 * k, INK, 0.55);
        cv.line(pa, pb, 3.0 * k, c, 1.0);
        for e in [pa, pb] {
            cv.line(e - n * 10.0 * k, e + n * 10.0 * k, 6.0 * k, INK, 0.5);
            cv.line(e - n * 10.0 * k, e + n * 10.0 * k, 3.0 * k, c, 1.0);
        }
        if let (Some(t), None) = (it.target, it.abs_tol) {
            let len = (b - a).length();
            if len > 1e-6 && t > 0.0 {
                if let Some(pt) = project(&pose.cam, w, h, a + (b - a) * (t / len)) {
                    cv.line(pt - n * 18.0 * k, pt + n * 18.0 * k, 7.0 * k, INK, 0.6);
                    cv.line(pt - n * 18.0 * k, pt + n * 18.0 * k, 3.5 * k, TARGET_C, 1.0);
                }
            }
        }
        labels.push((it, pa, pb, v));
    }
    for (it, pa, pb, v) in labels {
        let l1 = format!("{} {:.2} m", it.label, it.measured);
        let l2 = match (it.target, it.verdict(tol)) {
            (Some(t), (_, Some(d), _)) => format!("real {t:.2} m  {:+.1} %  {v}", d * 100.0),
            (Some(_), (_, _, Some(d))) => format!("{d:+.2} m  {v}"),
            (Some(_), _) => v.to_string(),
            (None, _) => "not judged".to_string(),
        };
        let bw = Canvas::width(ts, &l1, small).max(Canvas::width(ts, &l2, small)) + 12.0 * k;
        let bh = lh(&small) * 2.0 + 8.0 * k;
        let top = if pb.y < pa.y { pb } else { pa };
        let mid = (pa + pb) * 0.5;
        let mut spots = vec![top + DVec2::new(14.0, -bh * 0.5), top + DVec2::new(-bw - 14.0, -bh * 0.5), mid + DVec2::new(14.0, -bh * 0.5), mid + DVec2::new(-bw - 14.0, -bh * 0.5), top + DVec2::new(14.0, -bh - 10.0), mid + DVec2::new(14.0, 8.0), mid + DVec2::new(-bw - 14.0, 8.0)];
        // then stacked over and under the ruler's middle, nearest first (a crowded street section)
        for j in 1..=8 {
            for dy in [-(bh + 6.0 * k) * j as f64, (bh + 6.0 * k) * j as f64] {
                spots.extend([mid + DVec2::new(-bw * 0.5, dy - bh * 0.5), mid + DVec2::new(14.0, dy - bh * 0.5), mid + DVec2::new(-bw - 14.0, dy - bh * 0.5)]);
            }
        }
        let fits = |p: DVec2| [p.x, p.y, p.x + bw, p.y + bh];
        let inside = |r: [f64; 4]| r[0] >= 0.0 && r[1] >= 0.0 && r[2] <= w && r[3] <= h;
        let at = spots.iter().copied().find(|p| inside(fits(*p)) && !placed.iter().any(|q| overlaps(fits(*p), *q))).unwrap_or_else(|| {
            let p = spots[0];
            DVec2::new(p.x.clamp(0.0, (w - bw).max(0.0)), p.y.clamp(0.0, (h - bh).max(0.0)))
        });
        let r = fits(at);
        placed.push(r);
        cv.rect(r[0], r[1], r[2], r[3], INK, 0.72);
        let c = colour(v);
        cv.text(ts, r[0] + 6.0 * k, r[1] + 4.0 * k + small.size as f64 * 1.05, &l1, small, [255, 255, 255]);
        cv.text(ts, r[0] + 6.0 * k, r[1] + 4.0 * k + lh(&small) + small.size as f64 * 1.05, &l2, small, if it.target.is_some() { c } else { INFO_C });
    }
    cv.rect(panel[0], panel[1], panel[2], panel[3], INK, 0.74);
    let mut y = panel[1] + pad;
    for (s, c, st) in &lines {
        cv.text(ts, panel[0] + pad, y + st.size as f64 * 1.05, s, *st, *c);
        y += lh(st);
    }
    // what the pose is (cut to the frame's width)
    let mut chars: Vec<char> = pose.what.chars().collect();
    let mut foot = pose.what.clone();
    while Canvas::width(ts, &foot, small) > w - 24.0 * k && chars.len() > 8 {
        chars.pop();
        foot = chars.iter().collect::<String>() + "…";
    }
    let fw = Canvas::width(ts, &foot, small) + 16.0 * k;
    cv.rect(0.0, h - foot_h, fw.min(w), h, INK, 0.7);
    cv.text(ts, 8.0 * k, h - 10.0 * k - small.size as f64 * 0.2, &foot, small, [225, 228, 235]);
    cv.write(out)
}

/// The ruler frames side by side at half size, three to a row.
fn sheet(frames: &[std::path::PathBuf], out: &Path) -> Result<()> {
    let imgs: Vec<Canvas> = frames.iter().map(|p| Canvas::read(p)).collect::<Result<_>>()?;
    let (cw, ch) = (imgs[0].w / 2, imgs[0].h / 2);
    let cols = imgs.len().min(3) as i32;
    let rows = (imgs.len() as i32 + cols - 1) / cols;
    let mut s = Canvas { w: cw * cols, h: ch * rows, px: vec![0; (cw * cols * ch * rows * 4) as usize] };
    for (n, im) in imgs.iter().enumerate() {
        let (ox, oy) = ((n as i32 % cols) * cw, (n as i32 / cols) * ch);
        for y in 0..ch.min(im.h / 2) {
            for x in 0..cw.min(im.w / 2) {
                let mut acc = [0u32; 3];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let i = (((2 * y + dy) * im.w + 2 * x + dx) * 4) as usize;
                    for c in 0..3 {
                        acc[c] += im.px[i + c] as u32;
                    }
                }
                s.put(ox + x, oy + y, [(acc[0] / 4) as u8, (acc[1] / 4) as u8, (acc[2] / 4) as u8], 1.0);
            }
        }
    }
    s.write(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_passes_within_the_tolerance_and_info_is_not_judged() {
        let it = |m: f64, t: Option<f64>| Item::new("x", "x", m, t, "test");
        assert_eq!(it(2.03, Some(2.03)).verdict(0.03), ("PASS", Some(0.0), None));
        let (v, d, _) = it(1.95, Some(2.03)).verdict(0.03);
        assert!((d.unwrap() + 0.0394).abs() < 1e-3 && v == "FAIL", "the stucco leaf's 1.95 m fails");
        assert_eq!(it(1.613, Some(WOMAN_M)).verdict(0.03).0, "PASS", "the mean woman barefoot is within 3 % of 1.64 m in shoes");
        assert_eq!(it(2.35, None).verdict(0.03), ("INFO", None, None));
        let j = it(2.15, Some(GARAGE_OPENING_M)).json(0.03);
        assert_eq!(j["verdict"], "PASS");
        assert!((j["delta_pct"].as_f64().unwrap() - 0.9).abs() < 1e-9);
    }

    #[test]
    fn feet_are_judged_in_metres_a_missing_leaf_fails_and_an_unseen_door_is_not_judged() {
        let feet = |m: f64| Item::new("woman_feet", "x", m, Some(0.0), "test").within(FEET_TOL_M);
        assert_eq!(feet(0.01).verdict(0.03).0, "PASS");
        assert_eq!(feet(-0.55).verdict(0.03).0, "FAIL", "the pre card's woman, 0.55 m in the pavement");
        assert_eq!(feet(0.06).verdict(0.03).0, "FAIL", "floating");
        let leaf = Item::new("interior_door_leaf", "x", f64::NAN, Some(2.03), "test").failing(Some("no leaf".into()));
        assert_eq!(leaf.verdict(0.03).0, "FAIL");
        assert!(leaf.judged(0.03));
        let mut door = Item::new("entry_leaf", "x", 2.03, Some(2.03), "test").ruler(DVec3::ZERO, DVec3::Y).must_see();
        door.seen = Some(0.1);
        assert_eq!(door.verdict(0.03).0, "UNSEEN");
        assert!(!door.judged(0.03) && !door.shows_ruler(), "a door hidden behind the stair canopy is neither judged nor ruled");
        door.seen = Some(0.9);
        assert_eq!(door.verdict(0.03).0, "PASS");
        // a plan size out of view is still judged (the geometry says it), only its ruler goes
        let mut wide = Item::new("front_width", "x", 9.35, Some(7.48), "test").ruler(DVec3::ZERO, DVec3::X);
        wide.seen = Some(0.0);
        assert_eq!(wide.verdict(0.03).0, "FAIL");
        assert!(!wide.shows_ruler());
    }

    #[test]
    fn a_wider_plan_fails_the_surveyed_front() {
        // a 7.48 m front surveyed, drawn on the 1.25 plan: the ring's vertices scaled
        let surveyed = vec![DVec2::new(0.0, 0.0), DVec2::new(7.48, 0.0), DVec2::new(7.48, 15.0), DVec2::new(0.0, 15.0), DVec2::new(0.0, 0.0)];
        for s in [1.0, 1.25] {
            let drawn: Vec<DVec2> = surveyed.iter().map(|p| *p * s).collect();
            let (t, miss) = surveyed_edge(&drawn, &surveyed, drawn[0], drawn[1]).unwrap();
            assert!((t - 7.48).abs() < 1e-9 && miss < 1e-9);
            let mut it = Item::new("front_width", "x", drawn[0].distance(drawn[1]), Some(t), "test");
            it.seen = Some(1.0);
            assert_eq!(it.verdict(0.03).0, if s == 1.0 { "PASS" } else { "FAIL" }, "plan {s}");
        }
        assert!(surveyed_edge(&surveyed[..4], &surveyed, surveyed[0], surveyed[1]).is_none(), "different vertices: not judged");
    }

    #[test]
    fn a_camera_matched_to_another_frame_keeps_its_lens_pitch_and_place() {
        let cam = shots::camera(DVec3::new(10.0, 51.6, -3.0), 0.7, 0.12, 41.2, 4000.0, 16.0 / 9.0);
        let a = Local { anchor: DVec3::new(2.0, 50.0, -9.0), u: DVec2::new(0.6, 0.8), n: DVec2::new(-0.8, 0.6) };
        let v = a.json(&cam);
        // the same subject on a 1.25 plan, its frame turned and mirrored
        let b = Local { anchor: DVec3::new(2.5, 50.0, -11.25), u: DVec2::new(0.0, 1.0), n: DVec2::new(1.0, 0.0) };
        let c = b.camera(&v, 16.0 / 9.0, 4000.0).unwrap();
        assert!((c.fov_y_deg - cam.fov_y_deg).abs() < 1e-4 && (c.pitch - cam.pitch).abs() < 1e-5, "{} {}", c.fov_y_deg, c.pitch);
        let (eu, en) = b.axes();
        let (au, an) = a.axes();
        let (da, db) = (cam.eye.as_dvec3() - a.anchor, c.eye.as_dvec3() - b.anchor);
        assert!((da.dot(au) - db.dot(eu)).abs() < 1e-3 && (da.dot(an) - db.dot(en)).abs() < 1e-3 && (da.y - db.y).abs() < 1e-3);
        let (fa, fb) = (cam.forward().as_dvec3(), c.forward().as_dvec3());
        assert!((fa.dot(au) - fb.dot(eu)).abs() < 1e-4 && (fa.dot(an) - fb.dot(en)).abs() < 1e-4);
        // the same frame gives the same camera back
        let same = a.camera(&v, 16.0 / 9.0, 4000.0).unwrap();
        assert!(same.eye.distance(cam.eye) < 1e-3 && (same.yaw - cam.yaw).abs() < 1e-4);
    }

    #[test]
    fn a_polyline_station_and_its_nearest_point_agree() {
        let line = [[0.0, 0.0], [10.0, 0.0], [10.0, 20.0]];
        let (s, q, t) = on_line(&line, DVec2::new(12.0, 5.0)).unwrap();
        assert!((s - 15.0).abs() < 1e-9 && q.distance(DVec2::new(10.0, 5.0)) < 1e-9 && t.distance(DVec2::new(0.0, 1.0)) < 1e-9);
        let (p, t2) = station(&line, 15.0).unwrap();
        assert!(p.distance(q) < 1e-9 && t2.distance(t) < 1e-9);
        assert!(station(&line, 40.0).unwrap().0.distance(DVec2::new(10.0, 20.0)) < 1e-9, "clamped to the end");
    }

    #[test]
    fn a_camera_framed_on_points_holds_them_all() {
        let eye = DVec3::new(0.0, 1.6, 0.0);
        let targets = [DVec3::new(-2.0, 0.0, -9.0), DVec3::new(3.0, 6.5, -9.0), DVec3::new(0.5, 1.8, -8.5)];
        let cam = frame_on(eye, &targets, 16.0 / 9.0, 1000.0, 20.0, 80.0, 0.1).expect("a frame");
        for t in targets {
            let p = project(&cam, 1920.0, 1080.0, t).expect("in front");
            assert!((0.0..=1920.0).contains(&p.x) && (0.0..=1080.0).contains(&p.y), "{t} at {p}");
        }
        // tight: some target near the frame's edge
        let edge = targets.iter().map(|t| project(&cam, 1920.0, 1080.0, *t).unwrap()).map(|p| (p.y.min(1080.0 - p.y) / 1080.0).min(p.x.min(1920.0 - p.x) / 1920.0)).fold(1.0, f64::min);
        assert!(edge < 0.1, "{edge}");
        assert!(frame_on(eye, &[DVec3::new(0.0, 1.6, 5.0)], 1.7, 1000.0, 20.0, 80.0, 0.1).is_some());
        assert!(frame_on(eye, &[DVec3::new(-5.0, 0.0, -1.0), DVec3::new(5.0, 0.0, -1.0)], 1.7, 1000.0, 20.0, 60.0, 0.1).is_none(), "too wide for the lens");
    }

    #[test]
    fn a_projected_point_lands_where_the_lens_puts_it() {
        // looking north (-z), level: a point 10 m ahead and 1 m up is above the centre by
        // 1 / (10 tan 25 deg) of the half-height
        let cam = shots::camera(DVec3::ZERO, 0.0, 0.0, 50.0, 1000.0, 16.0 / 9.0);
        let p = project(&cam, 1920.0, 1080.0, DVec3::new(0.0, 1.0, -10.0)).unwrap();
        assert!((p.x - 960.0).abs() < 1e-6);
        assert!((p.y - (540.0 - 540.0 / (10.0 * 25f64.to_radians().tan()))).abs() < 1e-6);
        let e = project(&cam, 1920.0, 1080.0, DVec3::new(1.0, 0.0, -10.0)).unwrap();
        assert!(e.x > 960.0, "east is to the right looking north");
        assert!(project(&cam, 1920.0, 1080.0, DVec3::new(0.0, 0.0, 10.0)).is_none());
    }

    #[test]
    fn the_cards_switches_parse() {
        let raw = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let a = crate::parse_args_from(&raw(&["--scale-card", "--scale-card-at", "37.75,-122.49", "--scale-card-tolerance", "0.05", "--scale-card-pin", "a=sf-building-ds91422,c=162470893", "--scale-card-match", "card/scale-card.json", "--play-look"])).expect("the card's switches parse");
        assert!(a.bench);
        assert!(crate::parse_args_from(&raw(&["--scale-card-pin"])).is_err(), "a pin needs a value");
        assert!(crate::parse_args_from(&raw(&["--scale-card-match"])).is_err(), "a match needs a file");
    }

    fn side(kerb: f64, back: f64, facade: Option<f64>) -> Side {
        Side { kerb, back, facade, ..Default::default() }
    }

    #[test]
    fn a_plain_section_has_its_own_walk_edges_and_stays_the_same_along_the_street() {
        let (here, there) = (side(5.49, 11.89, Some(14.2)), side(5.49, 11.89, None));
        let same = Some((here, there));
        assert_eq!(plainness(&here, &there, &[same, same], 0.5), Ok(1), "a greenbelt across: one open side");
        assert_eq!(plainness(&here, &side(5.49, 11.89, Some(13.0)), &[Some((here, side(5.49, 11.89, Some(13.5)))); 2], 0.5), Ok(0), "a facade each side (the facade may change along)");
        let ramp = Side { ramp: true, ..here };
        assert!(plainness(&ramp, &there, &[same, same], 0.5).is_err(), "a driveway across the walk");
        assert!(plainness(&here, &there, &[Some((ramp, there)), same], 0.5).is_err(), "a driveway's flare half a metre along");
        assert!(plainness(&side(5.49, 10.8, Some(10.81)), &there, &[same, same], 0.5).is_err(), "a wall stands in the walk: its back edge is the wall's");
        assert!(plainness(&side(5.49, 5.8, None), &there, &[same, same], 0.5).is_err(), "too narrow");
        assert!(plainness(&here, &there, &[Some((side(5.49, 11.2, Some(14.2)), there)), same], 0.5).is_err(), "the frontage paving starts half a metre along");
        assert!(plainness(&here, &there, &[None, same], 0.5).is_err(), "no section half a metre along (the run ends)");
    }

    #[test]
    fn the_section_picker_takes_the_nearest_with_a_facade_each_side_on_the_rows_own_run_first() {
        // stations every metre along run 0 (the row's own) from the front's middle at 50, then run 1
        let mut cands: Vec<(u8, f64, usize, f64)> = (0..100).map(|s| (0, (s as f64 - 50.0).abs(), 0, s as f64)).collect();
        cands.extend((0..100).map(|s| (1, 60.0 + s as f64, 1, s as f64)));
        cands.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        // ramps at 40..60 on run 0, one open side everywhere but 80..85
        let grade = |run: usize, s: f64| -> Result<(u8, f64), &'static str> {
            if run == 0 && (40.0..60.0).contains(&s) {
                Err("ramp")
            } else {
                Ok((if run == 0 && (80.0..85.0).contains(&s) { 0 } else { 1 }, s))
            }
        };
        let (best, why) = pick_section(&cands, grade);
        assert_eq!(best, Some((0, 80.0)), "a facade each side 30 m along beats one open side 10 m along");
        assert_eq!(why, vec![("ramp", 20)]);
        // no facade across anywhere: the nearest plain station
        let (best, _) = pick_section(&cands, |run, s| grade(run, s).map(|(_, s)| (1, s)));
        assert!(matches!(best, Some((1, s)) if s == 60.0 || s == 39.0), "{best:?}");
        // nothing plain on the row's own run: the street's other run, nearest first
        let (best, why) = pick_section(&cands, |run, s| if run == 0 { Err("wall") } else { Ok((1, s)) });
        assert_eq!(best, Some((1, 0.0)));
        assert_eq!(why, vec![("wall", 100)]);
        let (best, why) = pick_section(&cands, |_, _| Err::<(u8, f64), _>("ramp"));
        assert!(best.is_none() && why == vec![("ramp", 200)]);
    }

    #[test]
    fn the_sunset_stucco_row_has_a_plain_section_on_37th_avenue() {
        // the street world as the game builds it (fauna.rs's and agents.rs's tests do the same)
        use eo_data::{City, DataPaths, ElevationGrid};
        let paths = DataPaths::discover().unwrap();
        let city = City::load(&paths).unwrap();
        let elev = ElevationGrid::load(&paths).unwrap();
        let o = eo_street::StreetOptions::load().unwrap();
        let sc = eo_street::StreetCity::load().unwrap();
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let sw = StreetWorld::from_plan(o, sc, plan, eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift }, eo_street::BuildingIndex::new(rings));
        // pose a's stucco row (sf-building-ds91422): its ring's edge nearest 37th Avenue, facing it
        let ring: Vec<DVec2> = city.buildings.iter().find(|b| b.id == "ds91422").expect("the stucco row").ring.iter().map(|p| DVec2::new(p[0] as f64, p[1] as f64)).collect();
        let avenue = sw.plan.entries.iter().filter(|e| sw.city.segments[e.road].street_name == "37th Avenue").min_by(|a, b| on_line(&a.points, ring[0]).unwrap().1.distance(ring[0]).total_cmp(&on_line(&b.points, ring[0]).unwrap().1.distance(ring[0]))).unwrap();
        let gap = |m: DVec2| on_line(&avenue.points, m).unwrap().1.distance(m);
        let mid = ring.windows(2).map(|w| (w[0] + w[1]) * 0.5).min_by(|a, b| gap(*a).total_cmp(&gap(*b))).unwrap();
        let n = (on_line(&avenue.points, mid).unwrap().1 - mid).normalize();
        let (sec, run, tried, why) = find_section(&sw, mid, n).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("{sec:?}, run {run}, {tried} tried, {why:?}");
        let seg = &sw.city.segments[sw.plan.entries[run].road];
        assert_eq!(seg.street_name, "37th Avenue");
        assert!(sec.own_run && (sec.c - mid).dot(sec.t).abs() < 8.0, "in front of the row: {:.1} m along", (sec.c - mid).dot(sec.t));
        // the record: 10.98 m kerb to kerb, 6.40 m walks; the row's walk ends at the frontage paving
        let g = eo_data::groundscale::scale();
        let walk = seg.sidewalk_left.unwrap();
        for (sd, what) in [(sec.here, "this side"), (sec.there, "across")] {
            assert!((sd.kerb - seg.width * 0.5).abs() < 0.05 && (sd.back - sd.kerb - walk).abs() < 0.05, "{what}: {sd:?} against {} and {walk} (plan {g})", seg.width);
        }
        assert!(sec.here.frontage && sec.here.facade.is_some_and(|f| f > sec.here.back + 1.0), "the row behind its paved front yard: {:?}", sec.here);
        // across is Sunset Boulevard's greenbelt: no facade, so facade to facade is not measured there
        assert!(sec.there.facade.is_none() && sec.open == 1, "{:?}", sec.there);
    }

    #[test]
    fn a_station_beside_an_opening_keeps_off_the_others() {
        // a garage 1..3.5 on a 7.6 m front, the entry 4..5.3: the person stands on the garage's far side
        assert!((beside(1.0, 3.5, 7.6, 0.42, &[(4.0, 5.3)]) - 0.58).abs() < 1e-9);
        assert!((beside(1.0, 3.5, 7.6, 0.42, &[]) - 3.92).abs() < 1e-9);
    }
}
