//! Offscreen shots: `eo-app --shots FILE.json --out DIR` renders one PNG per
//! shot of FILE.json into DIR, and `eo-app --scene-cards --out DIR` the
//! visual gate's eight scene cards (scene_cards.rs) the same way. Every frame
//! is taken from the bench's offscreen target after
//!
//! 1. the hour and weather of the shot are set, with the cloud and water
//!    clocks pinned (a still does not depend on how long anything ran);
//! 2. the traffic and people are rebuilt round the shot from the
//!    simulation's seeded warm-up and stepped a fixed number of frames;
//! 3. streaming has settled for that view (`settle_p`: every model, kit and
//!    street tile, far cell and prop the view wants resident, the upload
//!    queue empty), with a time cap;
//! 4. the temporal resolve has converged under the static camera: frames are
//!    drawn until two frames one jitter cycle apart differ by less than
//!    `TAA_RMS` (8-bit RMS), or the difference has stopped changing (what
//!    is left changes every frame: the post pass's display dither, the
//!    rooms' and lamps' noise; not the history), with a frame cap.
//!
//! Beside each PNG, `<name>.json` records the input pose, the resolved eye
//! and orientation in game coordinates (and the eye's latitude, longitude and
//! height), the build's commit, the full command line, the size, the hour,
//! the weather, every switch, and how the settle and the convergence went.
//! With `EO_PROPS_STATS=1` it also records the props' drawn instances and
//! triangles of the last frame (the camera's view and every view summed)
//! and the resident trees by kind (`props_stats`; one log line a shot).
//!
//! Shots are given in a JSON array; each has a `name` (it names the files),
//! one pose, and optional `fov` (vertical, degrees), `far` and `near` (metres),
//! `time_of_day` (hours), `day_of_year` (1-365 of a common year: the sun is
//! placed on that date; the game's 22 September, day 265, without it;
//! `--no-photo-date` ignores it), `weather` (`clear`, `marine`, `overcast`, `fog`,
//! `drizzle`, `light-rain`, `sun-rain`, `rain`, `heavy-rain`, `storm`, `damp`), `sky` (a clear day's sky: `cloudless`,
//! `cirrus` or `fair_cumulus`, the observation of the shot's day; drawn from
//! the month's statistics without it, eo-sky `clouds::sky_state`),
//! `sky_oktas` (a cirrus sky's amount in eighths, the day's METAR: FEW 1-2,
//! SCT 3-4, BKN 5-7; the month's most frequent without it), `game_day` (the
//! game day that draw is for, 0 and up; the weather's own, the world clock's
//! day, without it), `world_time_s` (the world clock the shot is taken at,
//! seconds; `--world-time` without it), `calendar` (`"live"`: the date is the
//! live calendar's at that clock, eo-look `sun::calendar_day`, instead of
//! `day_of_year` or the game's) and `what` (a description):
//!
//! * `{"geo": {"lat", "lon", "alt", "range", "heading", "tilt", "fov"}}`: the
//!   look-at pose of the common web-globe URL convention (`eo_data::geo`):
//!   the target at (lat, lon, alt metres above mean sea level) seen from
//!   `range` metres, facing compass `heading`, `tilt` degrees from straight
//!   down. The same keys at the top level are read as a geo pose too.
//! * `{"eye": [x, y, z], "yaw", "pitch"}`: game metres (x east, y up, z
//!   south); yaw in degrees from north (-z) toward east (+x), pitch in
//!   degrees, up positive.
//! * `{"eye": [x, y, z], "look_at": [x, y, z]}`: game metres.
//! * `{"geo_eye": {"lat", "lon", "height_m", "heading", "pitch", "fov"}}`: a
//!   photographer's stand (a reference photo's EXIF position): the eye
//!   `height_m` metres (times the people's scale) above the drawn street
//!   surface, or the ground off the streets, at (lat, lon); compass `heading`,
//!   `pitch` degrees (up positive, default 0).
//!
//! `"walker": true` (or the eye's height, m) makes the eye a person's on foot, as in a clip:
//! the walk-in house round them is open, and `"open": ["front_door", "back_door"]` names the
//! doors and parts that stand open; the front door stays shut unless it is named.
//!
//! Photo mode (`photo`, `subject`; see `PhotoSpec`): a shot with `"photo"`
//! renders through photo mode's pipeline (eo-render `photo_mode`): `focal_mm`
//! (35 mm equivalent; sets the field of view), `f_number` (no aperture: all
//! sharp), `focus` (metres, `"look_at"` or `"subject"`), `grade`
//! (`neutral`, `warm-film`, `cool`, `monochrome`), `strength` (0..2 of the
//! grade), `filter` (monochrome's contrast filter: `none`, `yellow`,
//! `deep-yellow`, `orange`, `red`, `green`), `fade` (0..1), `ev`, `vignette`,
//! `grain` (0..1; default the grade's), `letterbox` (an aspect),
//! `frame_offset` (-1..1: where the letterbox's opening sits), `roll`
//! (degrees), `blades` (the iris: 0 a circle, else straight blades; default
//! 9 rounded), `rounded` (default true), `cat_eye` (default true) and
//! `peaking` (the window's focus marks, for a review of them). `"subject"` stands the player's body there: `at` [x, z] game
//! metres on the street surface, `facing` (compass degrees; default toward
//! the camera), `model` (an index into the people models), `walking`.
//! `lineup` (1 to 12) centres a row at `at`, with the player first and the
//! same pedestrian identities in every shot. With
//! `--no-photo-mode` the lens's field of view is kept and nothing else of it
//! (no depth of field, grade, finish or roll): the shot as before photo mode.

use super::{CAPTURE_WALL_WARN_M, blocked_view, draw, settle_p};
use crate::agents::AgentRuntime;
use crate::models::ModelRuntime;
use crate::props::PropsRuntime;
use crate::{Args, World};
use anyhow::{Context, Result, anyhow, bail};
use eo_agents::GpuAgent;
use eo_data::geo::{GeoFrame, look_at_camera};
use eo_render::camera::{Camera, GAME_FOV_Y_DEG, GAME_NEAR_M};
use eo_render::sky::{SkyOptions, WeatherMode};
use eo_render::{GpuContext, Renderer, Targets, wgpu};
use eo_sky::Kind;
use glam::{DVec3, Vec3};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The water's clock for every still (as the sky and ocean cards).
pub const WATER_CLOCK_S: f64 = 20.0;
/// Frames of 1/60 s the rebuilt traffic is stepped before a still (it moves, its lights are on).
pub(super) const AGENT_STEPS: usize = 120;
// At most ten seconds of extra simulation after the seeded warm-up.
const MAX_AGENT_STEPS: u64 = 600;
const FRAME_S: f64 = 1.0 / 60.0;
/// The temporal resolve: at least this many frames, compared one jitter cycle
/// (8 frames, the Halton sequence's period) apart, until the 8-bit RMS
/// difference is under `TAA_RMS`, or is stationary: over the last three
/// comparisons (24 frames) the RMS spread is within `TAA_STATIONARY` of its
/// mean and the share of channels more than 8 levels apart within half of
/// its. A history still converging shrinks by about half every comparison
/// (the resolve keeps 0.9 of it a frame); what is left when it stops is what
/// changes every frame (the post pass's display dither alone is about 0.7
/// RMS). At most `TAA_MAX_FRAMES`.
const TAA_MIN_FRAMES: usize = 48;
const TAA_STEP: usize = 8;
const TAA_MAX_FRAMES: usize = 320;
/// (`--one-camera`) the frame cap while the meter converges as well (10 s at
/// `FRAME_S`: the meter rises at `CAM_ADAPT_RATE_RISE`, 1.1 per second).
const ONE_CAMERA_MAX_FRAMES: usize = 600;
const TAA_RMS: f64 = 0.5;
const TAA_STATIONARY: f64 = 0.1;

/// Counts accumulates the issued bounds *after* interior-volume caps. Use
/// their shot delta, since the most recent uncapped prediction can be larger.
fn shot_city_counts(renderer: &Renderer) -> Option<eo_render::counted::Stats> {
    renderer.counts.as_ref()?.stats().into_iter().find(|s| s.label == "city")
}

fn shot_bound_sums(start: &[u64], end: &[u64]) -> Option<Vec<u64>> {
    if start.len() != end.len() {
        return None;
    }
    start.iter().zip(end).map(|(&a, &b)| b.checked_sub(a)).collect()
}

fn shot_city_receipt(start: &eo_render::counted::Stats, end: &eo_render::counted::Stats) -> Option<Value> {
    let frames = end.frames.checked_sub(start.frames).filter(|&n| n > 0)?;
    let sums = shot_bound_sums(&start.encoded, &end.encoded)?;
    // City lists start with opaque, blend and late. Class pairs follow in counter order.
    let near = 3 + (eo_render::NEAR_WORD - eo_render::CLASS_WORD) as usize;
    Some(json!({
        "frames": frames,
        "early_general_near": sums.get(near),
        "early_street_near": sums.get(near + 2),
        "by_city_list": sums,
    }))
}

// The same renderer survives successive poses. Difference its monotonically
// increasing counters, keeping instantaneous residency separate. Feedback
// can cross the pose boundary, so count receipts at their acceptance time.
pub(super) fn shot_shadow_changes(before: &Value, after: &Value) -> Option<Value> {
    let delta = |from: &Value, to: &Value, keys: &[&str]| -> Option<Value> {
        let mut result = json!({});
        for &k in keys {
            result[k] = to[k].as_u64()?.checked_sub(from[k].as_u64()?)?.into();
        }
        Some(result)
    };
    let mut changes = delta(before, after, &[
        "plans", "requested", "mapped", "unmapped", "allocations", "invalidated", "evicted",
        "static_redraws", "static_reuse", "posed_redraws", "receipts",
    ])?;
    let a = &before["depth_samples"];
    let b = &after["depth_samples"];
    let stride = a["stride"].as_u64()?;
    if stride == 0 || b["stride"].as_u64()? != stride { return None; }
    let mut samples = delta(a, b, &["candidates", "mapped", "misses", "overflow",
        "clipmap_address_reads", "clipmap_repeated_reads"])?;
    if samples["mapped"].as_u64()?.checked_add(samples["misses"].as_u64()?)? != samples["candidates"].as_u64()? {
        return None;
    }
    samples["stride"] = stride.into();
    changes["depth_samples"] = samples;
    changes["held_before"] = before["held"].as_u64()?.into();
    changes["held_after"] = after["held"].as_u64()?.into();
    changes["scope"] = "Draws for this pose including convergence. Depth samples count GPU feedback accepted during this window and may lag the drawing frame.".into();
    Some(changes)
}

// The submitted opaque prefix for the saved frame. These are cull results
// before fragment discard, depth testing and any later draws.
fn car_receiver_receipt(slots: u32, commands: &[[u32; 5]]) -> Result<Value> {
    let prefix = commands.get(..slots as usize).ok_or_else(|| anyhow!("truncated car command list"))?;
    let mut meshes = Vec::new();
    let (mut instances, mut triangles) = (0u64, 0u64);
    for (mesh, &[count, n, ..]) in prefix.iter().enumerate() {
        if count == 0 || n == 0 { continue; }
        meshes.push(mesh);
        instances += u64::from(n);
        triangles += u64::from(count / 3) * u64::from(n);
    }
    Ok(json!({
        "encoded_slots": slots, "nonempty_draws": meshes.len(), "mesh_ids": meshes,
        "mesh_instances": instances, "indexed_triangles": triangles
    }))
}

// A diagnostic scene capture can prove depth-tested skin visibility without
// enabling GPU timings or requesting vehicle and crowd command readback.
fn sample_skin_on_candidate(timing_probe: bool, scene_light: bool, devlogs: bool) -> bool {
    timing_probe || (scene_light && devlogs)
}

// Command proof only. Empty and culled slots do not establish a visible person.
// Preserve the source mesh IDs and full indirect words for pose/slot joins.
fn people_receiver_receipt(
    car_slots: u32, mesh_count: u32, paths: [u32; 2],
    ranges: &[std::ops::Range<u32>], commands: &[[u32; 5]],
) -> Result<Value> {
    let [early, late] = paths;
    let mut submitted = Vec::new();
    let mut last = car_slots;
    let mut slots = 0;
    // The readback also contains glass and shadow lists. Only the
    // first mesh_count entries identify the camera's opaque objects.
    anyhow::ensure!(car_slots <= mesh_count, "car prefix exceeds the opaque list");
    if early == 0 && car_slots > 0 && late > 0 {
        anyhow::ensure!(late == mesh_count - car_slots,
            "forward people draw does not cover the original suffix exactly once");
    }
    if early > 0 {
        anyhow::ensure!(car_slots > 0 && mesh_count as usize <= commands.len(),
            "people receiver lacks its opaque command prefix");
        anyhow::ensure!(early.checked_add(late) == Some(mesh_count - car_slots),
            "people command partition does not cover the opaque suffix exactly once");
        for r in ranges {
            anyhow::ensure!(r.start < r.end && r.start >= last && r.end <= mesh_count,
                "invalid or missing people command interval");
            for mesh in r.clone() {
                let cmd = commands[mesh as usize];
                if cmd[0] != 0 && cmd[1] != 0 {
                    submitted.push(json!({"mesh":mesh,"command":cmd}));
                }
            }
            slots += r.end - r.start;
            last = r.end;
        }
        anyhow::ensure!(slots == early,
            "people command counts disagree");
    }
    Ok(json!({
        "car_prefix_slots":car_slots, "opaque_slots":mesh_count,
        "receiver_slots":early, "forward_suffix_slots":late,
        "nonempty_draws":submitted.len(), "submitted":submitted
    }))
}

// A fixed comparison can deliberately follow either path tracer through
// the reference limit. Automatic convergence and other shots keep their caps.
fn fixed_shot_frames(requested: usize, path_trace: bool) -> usize {
    let limit = if path_trace { eo_render::rt_path_trace::REFERENCE_FRAMES } else { TAA_MAX_FRAMES };
    requested.clamp(TAA_MIN_FRAMES + 3 * TAA_STEP, limit) / TAA_STEP * TAA_STEP
}

// A still can first converge at its second read. Fixed captures can
// only end on the requested step. Never draw an extra frame for a probe.
fn shot_candidate(frame: usize, fixed: Option<usize>) -> bool {
    fixed.map_or(frame >= TAA_MIN_FRAMES + TAA_STEP && frame % TAA_STEP == 0, |end| frame == end)
}

/// Still frames can be submitted much faster than play. Retire a full ring
/// before the next draw consumes feedback, independent of the jitter cycle.
struct ShotFeedback {
    limit: usize,
    pending: usize,
    waits: usize,
}

impl ShotFeedback {
    fn new(pages: bool, clusters: bool, grass: bool) -> Self {
        let mut limit = usize::MAX;
        if pages || grass {
            limit = eo_render::bounds::FEEDBACK_SLOTS;
        }
        if clusters {
            limit = limit.min(eo_render::cluster_draw::FEEDBACK_SLOTS);
        }
        // Settle may have left copies outstanding in any of the rings.
        Self { limit, pending: if pages || clusters || grass { limit } else { 0 }, waits: 0 }
    }

    fn before_draw(&mut self) -> bool {
        let wait = self.pending == self.limit;
        if wait {
            self.pending = 0;
            self.waits += 1;
        }
        self.pending += 1;
        wait
    }
}

/// A geodetic shot's far plane when neither the shot nor `--far` gives one:
/// the whole city and the bay (the game camera's 4200 m would cut a view
/// across the city short).
const SHOTS_FAR_M: f32 = 20000.0;
/// Pitch is kept this far off straight up and down (the view basis needs a horizontal).
const MAX_PITCH_DEG: f64 = 89.9;

pub enum Mode {
    File(PathBuf),
    SceneCards,
    /// `--clip FILE.json`: moving clips along camera paths (clip.rs).
    Clip(PathBuf),
    /// `--scale-card`: the scale check card (scale_card.rs).
    ScaleCard,
}

impl Mode {
    /// The output folder under `native/bench-out/` when `--out` is not given.
    pub fn default_dir(&self) -> &'static str {
        match self {
            Mode::File(_) => "shots",
            Mode::SceneCards => "scene-cards",
            Mode::Clip(_) => "clip",
            Mode::ScaleCard => "scale-card",
        }
    }
}

/// Pumps at most spent evicting what an earlier shot left resident (each evicts a few packs and models).
const STALE_PUMPS_MAX: usize = 2000;

/// (`--capture-lock`, default off) Two runs of one build draw one scene: a shot's kit and street
/// packs stream in from empty arenas and the shot waits until their list has stopped changing,
/// and the feed builds every warm-up step of the people. Without it a shot starts from what the
/// shot before left resident: where the view wants more than the kit arena holds, the packs that
/// fit are the ones that arrived first, and a street tile that arrives while another still owns
/// its decal slot is drawn without its decals.
fn cold_camera_banks_requested() -> bool {
    eo_render::lab::enabled()
        && eo_render::lab::toggle("shot_cold_camera_banks").as_deref() == Some("1")
}

pub(super) fn capture_lock() -> bool {
    crate::last_switch("capture-lock").unwrap_or(false)
}

/// (`--capture-lock`) Settle rounds in a row the pack list must stay the same, and the rounds
/// allowed. Neither number is measured.
const LOCK_STABLE_ROUNDS: usize = 8;
const LOCK_ROUNDS_MAX: usize = 400;
/// (`--capture-lock`) Pumps at most spent emptying the pack arenas (each evicts a few packs).
const LOCK_FLUSH_PUMPS_MAX: usize = 4000;
/// (`--capture-lock`) How far from the shot the streaming is pumped to empty the arenas, m (past every load radius).
const LOCK_FLUSH_AWAY_M: f32 = 1.0e6;
/// (`--capture-lock`) The view clock's step over the flush, s: longer than the view hold
/// (eo-render view_detail, 2.5 s), so no tile is kept for the last shot's view, and than the
/// tracker's jump limit (0.5 s), so the cut is not read as a turn that widens the cone.
const LOCK_VIEW_GAP_S: f64 = 10.0;
/// (`--capture-lock`) The longest wait for the feed to build one warm-up step, s.
pub(super) const LOCK_FEED_WAIT_S: f64 = 5.0;

/// (`--capture-lock`) The resident kit packs, the resident street packs, and the packs each defers for space.
type PackState = (Option<Vec<(u32, u8, u32)>>, Option<Vec<(u32, u32, bool)>>, Option<usize>, Option<usize>);

fn packs_flushed((kit, street, kit_deferred, street_deferred): &PackState, idle: bool) -> bool {
    idle && kit.as_ref().is_none_or(Vec::is_empty) && street.as_ref().is_none_or(Vec::is_empty)
        && kit_deferred.unwrap_or(0) == 0 && street_deferred.unwrap_or(0) == 0
}

// A stalled queue can show the same pack list as a fully resident scene.
fn stable_rounds(previous: usize, unchanged: bool, ready: bool, stale: usize) -> usize {
    if unchanged && ready && stale == 0 { previous + 1 } else { 0 }
}

/// FNV-1a of the bytes as 16 hex digits: a list's fingerprint in the sidecar.
fn digest(bytes: &[u8]) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h = (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

pub fn arg_f64(name: &str) -> Result<Option<f64>> {
    arg(name).map(|v| v.trim().parse::<f64>().with_context(|| format!("{name} {v} is not a number"))).transpose()
}

pub fn requested() -> Option<Mode> {
    if let Some(f) = arg("--shots") {
        return Some(Mode::File(f.into()));
    }
    if let Some(f) = arg("--clip") {
        return Some(Mode::Clip(f.into()));
    }
    // (before `--scene-cards`, so a scene-card capture script runs the card by adding the switch)
    if std::env::args().any(|a| a == "--scale-card") {
        return Some(Mode::ScaleCard);
    }
    std::env::args().any(|a| a == "--scene-cards").then_some(Mode::SceneCards)
}

/// `--shots-only a,b`: only the shots whose name contains a or b.
pub fn wanted(name: &str) -> bool {
    arg("--shots-only").is_none_or(|o| o.split(',').map(str::trim).filter(|k| !k.is_empty()).any(|k| name.contains(k)))
}

/// Before the world loads: the shots file parses and something is selected.
pub fn preflight() -> Result<()> {
    if std::env::args().any(|a| a == "--shots") && arg("--shots").is_none() {
        bail!("--shots needs a file");
    }
    if let Some(Mode::File(p)) = requested() {
        let specs = load_specs(&p)?;
        if !specs.iter().any(|s| wanted(&s.name)) {
            bail!("{}: no shot selected ({} in the file, --shots-only {:?})", p.display(), specs.len(), arg("--shots-only"));
        }
        eprintln!("shots: {} shots in {}", specs.len(), p.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The shots file.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub enum Pose {
    /// The look-at pose: degrees, metres above mean sea level, metres.
    Geo { lat: f64, lon: f64, alt: f64, range: f64, heading: f64, tilt: f64 },
    /// Game metres; degrees.
    YawPitch { eye: DVec3, yaw: f64, pitch: f64 },
    LookAt { eye: DVec3, at: DVec3 },
    /// A photographer's stand (`geo_eye`): degrees; metres above the drawn
    /// street surface (or the ground off the streets), as a person's eye (times
    /// the people's scale); compass heading and pitch, degrees.
    GeoEye { lat: f64, lon: f64, height_m: f64, heading: f64, pitch: f64 },
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub name: String,
    pub agent_steps: Option<usize>,
    pub pose: Pose,
    /// Vertical field of view, degrees.
    pub fov: f64,
    pub far: Option<f32>,
    /// The near plane (m); the game's without it.
    pub near: Option<f32>,
    pub hour: Option<f64>,
    /// The day of the year the sun is placed on (`day_of_year`).
    pub day: Option<f64>,
    /// A clear day's sky (`sky`).
    pub sky: Option<eo_sky::clouds::SkyState>,
    /// The game day a clear day's sky is drawn for (`game_day`).
    pub game_day: Option<u32>,
    /// A cirrus sky's amount, eighths (`sky_oktas`).
    pub sky_oktas: Option<f64>,
    /// The world clock the shot is taken at, s (`world_time_s`).
    pub world_time: Option<f64>,
    /// The date from the live calendar at that clock (`"calendar": "live"`).
    pub live_calendar: bool,
    pub weather: Option<Kind>,
    pub what: Option<String>,
    /// The water's clock for this still (s; `WATER_CLOCK_S` when absent): a
    /// run of shots a fraction of a second apart is a clip of the moving sea.
    pub water_clock: Option<f64>,
    /// photo mode: the shot through its pipeline, and a person in it.
    pub photo: Option<PhotoSpec>,
    pub subject: Option<SubjectSpec>,
    /// A person standing in the shot (the player's body): feet, game metres, and the compass heading faced.
    pub person: Option<(DVec3, f64)>,
    /// Vehicles standing in the shot (`"vehicles"`), for a close look at a body.
    pub vehicles: Vec<VehicleSpec>,
    pub transport: eo_render::transport::Selection,
    /// The entry as written.
    pub input: Value,
}

const SHOT_KEYS: &[&str] = &["name", "geo", "geo_eye", "lat", "lon", "alt", "range", "heading", "tilt", "fov", "eye", "yaw", "pitch", "look_at", "far", "near", "time_of_day", "day_of_year", "sky", "sky_oktas", "game_day", "world_time_s", "calendar", "weather", "what", "note", "water_clock", "bay_wind_mps", "photo", "subject", "person", "vehicles", "frame", "agent_steps", "walker_cap", "walker_pool", "agent_sim_time_s", "lift_pose", "transport_only", "walker", "open"];

// ---------------------------------------------------------------------------
// Photo mode's shots.
// ---------------------------------------------------------------------------

/// `"photo"`: lens, focus and finish (eo-render `photo_mode`).
#[derive(Clone, Debug)]
pub struct PhotoSpec {
    pub focal_mm: Option<f64>,
    /// None: no depth of field.
    pub f_number: Option<f64>,
    pub focus: FocusSpec,
    pub grade: eo_render::photo_mode::Grade,
    pub ev: f64,
    pub vignette: f64,
    /// None: the grade's own.
    pub grain: Option<f64>,
    pub letterbox: Option<f64>,
    pub roll_deg: f64,
    pub strength: f64,
    pub filter: eo_render::photo_mode::MonoFilter,
    pub fade: f64,
    pub frame_offset: f64,
    pub aperture: eo_render::photo_mode::Aperture,
    pub peaking: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum FocusSpec {
    Metres(f64),
    /// The shot's look-at target (a geo or look_at pose).
    LookAt,
    /// The subject's eyes.
    Subject,
}

/// `"subject"`: the player's body standing in the shot.
#[derive(Clone, Copy, Debug)]
pub struct SubjectSpec {
    pub at: [f64; 2],
    /// Compass degrees the subject faces; None: toward the camera.
    pub facing_deg: Option<f64>,
    pub model: Option<usize>,
    pub walking: bool,
    pub lineup: usize,
}

/// `"vehicles": [{"body", "lat", "lon", "heading", "paint"}]`: a body of the
/// vehicle library standing still on the drawn street at (lat, lon), its nose
/// toward compass `heading` (degrees), painted `paint` (a hex colour; default
/// the livery set's as-painted white), the simulated traffic near it hidden.
#[derive(Clone, Debug)]
pub struct VehicleSpec {
    pub body: String,
    pub lat: f64,
    pub lon: f64,
    pub heading_deg: f64,
    pub paint: String,
}

const VEHICLE_KEYS: &[&str] = &["body", "lat", "lon", "heading", "paint"];

fn parse_vehicles(name: &str, v: &Value) -> Result<Vec<VehicleSpec>> {
    let a = v.as_array().ok_or_else(|| anyhow!("shot \"{name}\": \"vehicles\" is not a list"))?;
    a.iter()
        .map(|e| {
            let o = e.as_object().ok_or_else(|| anyhow!("shot \"{name}\": a vehicle is not an object"))?;
            let bad = unknown_keys(o, VEHICLE_KEYS);
            if !bad.is_empty() {
                bail!("shot \"{name}\": unknown vehicle keys {bad:?} (known: {VEHICLE_KEYS:?})");
            }
            let f = |k: &str| o.get(k).and_then(Value::as_f64).filter(|x| x.is_finite()).ok_or_else(|| anyhow!("shot \"{name}\": vehicle \"{k}\" is not a number"));
            Ok(VehicleSpec {
                body: o.get("body").and_then(Value::as_str).ok_or_else(|| anyhow!("shot \"{name}\": vehicle \"body\" is not a string"))?.to_string(),
                lat: f("lat")?,
                lon: f("lon")?,
                heading_deg: o.get("heading").and_then(Value::as_f64).unwrap_or(0.0),
                paint: o.get("paint").and_then(Value::as_str).unwrap_or("#ffffff").to_string(),
            })
        })
        .collect()
}

const PHOTO_KEYS: &[&str] = &["focal_mm", "f_number", "focus", "grade", "strength", "filter", "fade", "ev", "vignette", "grain", "letterbox", "frame_offset", "roll", "blades", "rounded", "cat_eye", "peaking"];
const SUBJECT_KEYS: &[&str] = &["at", "facing", "model", "walking", "lineup"];

fn parse_photo(name: &str, v: &Value) -> Result<PhotoSpec> {
    let o = v.as_object().ok_or_else(|| anyhow!("shot \"{name}\": \"photo\" is not an object"))?;
    let bad = unknown_keys(o, PHOTO_KEYS);
    if !bad.is_empty() {
        bail!("shot \"{name}\": unknown \"photo\" keys {bad:?} (known: {PHOTO_KEYS:?})");
    }
    let num = |k: &str| -> Result<Option<f64>> {
        match o.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(x) => x.as_f64().filter(|v| v.is_finite()).map(Some).ok_or_else(|| anyhow!("shot \"{name}\": photo \"{k}\" is not a number")),
        }
    };
    let focal_mm = num("focal_mm")?;
    if focal_mm.is_some_and(|f| !(crate::photo::LENS_MIN_MM..=crate::photo::LENS_MAX_MM).contains(&f)) {
        bail!("shot \"{name}\": focal_mm {focal_mm:?} is not {} to {} mm", crate::photo::LENS_MIN_MM, crate::photo::LENS_MAX_MM);
    }
    let f_number = num("f_number")?;
    if f_number.is_some_and(|n| !(1.0..=32.0).contains(&n)) {
        bail!("shot \"{name}\": f_number {f_number:?} is not 1 to 32");
    }
    let focus = match o.get("focus") {
        None | Some(Value::Null) => FocusSpec::LookAt,
        Some(Value::String(s)) if s == "look_at" => FocusSpec::LookAt,
        Some(Value::String(s)) if s == "subject" => FocusSpec::Subject,
        Some(x) => FocusSpec::Metres(x.as_f64().filter(|m| *m > 0.05).ok_or_else(|| anyhow!("shot \"{name}\": photo focus is metres, \"look_at\" or \"subject\""))?),
    };
    let grade = match o.get("grade") {
        None | Some(Value::Null) => eo_render::photo_mode::Grade::Neutral,
        Some(Value::String(g)) => eo_render::photo_mode::Grade::parse(g).ok_or_else(|| anyhow!("shot \"{name}\": grade \"{g}\" is not neutral, warm-film, cool or monochrome"))?,
        Some(_) => bail!("shot \"{name}\": grade is not a string"),
    };
    let filter = match o.get("filter") {
        None | Some(Value::Null) => eo_render::photo_mode::MonoFilter::DeepYellow,
        Some(Value::String(f)) => eo_render::photo_mode::MonoFilter::parse(f).ok_or_else(|| anyhow!("shot \"{name}\": filter \"{f}\" is not none, yellow, deep-yellow, orange, red or green"))?,
        Some(_) => bail!("shot \"{name}\": filter is not a string"),
    };
    let flag = |k: &str, d: bool| o.get(k).and_then(Value::as_bool).unwrap_or(d);
    let blades = match num("blades")? {
        None => 9,
        Some(b) if b == 0.0 || (3.0..=16.0).contains(&b) => b as u32,
        Some(b) => bail!("shot \"{name}\": blades {b} is not 0 (a circle) or 3 to 16"),
    };
    Ok(PhotoSpec {
        strength: num("strength")?.unwrap_or(1.0).clamp(0.0, 2.0),
        filter,
        fade: num("fade")?.unwrap_or(0.0).clamp(0.0, 1.0),
        frame_offset: num("frame_offset")?.unwrap_or(0.0).clamp(-1.0, 1.0),
        aperture: eo_render::photo_mode::Aperture { blades, rounded: flag("rounded", true), cat_eye: flag("cat_eye", true) },
        peaking: flag("peaking", false),
        focal_mm,
        f_number,
        focus,
        grade,
        ev: num("ev")?.unwrap_or(0.0).clamp(-3.0, 3.0),
        vignette: num("vignette")?.unwrap_or(0.0).clamp(0.0, 1.0),
        grain: num("grain")?.map(|g| g.clamp(0.0, 1.0)),
        letterbox: num("letterbox")?.filter(|a| *a > 0.2),
        roll_deg: num("roll")?.unwrap_or(0.0).clamp(-45.0, 45.0),
    })
}

fn parse_subject(name: &str, v: &Value) -> Result<SubjectSpec> {
    let o = v.as_object().ok_or_else(|| anyhow!("shot \"{name}\": \"subject\" is not an object"))?;
    let bad = unknown_keys(o, SUBJECT_KEYS);
    if !bad.is_empty() {
        bail!("shot \"{name}\": unknown \"subject\" keys {bad:?} (known: {SUBJECT_KEYS:?})");
    }
    let at = match o.get("at") {
        Some(Value::Array(a)) if a.len() == 2 && a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite)) => [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()],
        _ => bail!("shot \"{name}\": subject \"at\" is [x, z] game metres"),
    };
    let lineup = match o.get("lineup") {
        None => 1,
        Some(n) => n.as_u64().filter(|n| (1..=12).contains(n)).ok_or_else(|| anyhow!("shot \"{name}\": subject \"lineup\" must be an integer from 1 to 12"))? as usize,
    };
    Ok(SubjectSpec {
        at,
        lineup,
        facing_deg: o.get("facing").and_then(Value::as_f64),
        model: o.get("model").and_then(Value::as_u64).map(|m| m as usize),
        walking: o.get("walking").and_then(Value::as_bool).unwrap_or(false),
    })
}

/// Drawn surface height at game `(x, z)` for `geo_eye` cameras and `"subject"`
/// feet: prefers scanned CC0 rock outcrops and live 2 m detail relief
/// (`eo_data::detail_ground`) on open hills, then the solved street/carpet
/// surface inside SF, falling back seamlessly to farshore mountain terrain
/// outside the SF elevation grid.
fn shot_ground_y(world: &World, x: f64, z: f64) -> f64 {
    let paved = world.street.as_ref().is_some_and(|st| st.world.paved_at(x, z).is_some());
    let base = world
        .street
        .as_ref()
        .map(|st| st.world.surface_at(x, z, None))
        .unwrap_or_else(|| world.elevation.ground(x, z));
    if !eo_player::world_ground::mountain_collision_enabled() {
        return base;
    }
    if world.elevation.has_data(x, z) {
        let mut y = if !paved {
            eo_data::detail_ground::height(x, z).unwrap_or(base)
        } else {
            base
        };
        if !paved
            && let Some(rock_y) = eo_player::world_ground::outcrop_top_y(x, z)
            && rock_y > y
            && rock_y - y < 8.0
        {
            y = rock_y;
        }
        return y;
    }
    if base <= eo_data::SEA_FLOOR_Y + 0.5
        && let Some(fs) = &world.farshore
    {
        let y = fs.sample_game(x, z, eo_data::groundscale::scale(), eo_data::groundscale::height_scale());
        if y.is_finite() {
            return y;
        }
    }
    base
}

/// The subject's feet on the drawn street (or the ground) and its body yaw
/// (eo-agents: facing (sin yaw, cos yaw) in x, z).
fn subject_place(world: &World, s: &SubjectSpec, eye: DVec3) -> ([f64; 3], f64) {
    let [x, z] = s.at;
    let y = shot_ground_y(world, x, z);
    let face = match s.facing_deg {
        Some(c) => {
            let r = c.to_radians();
            (r.sin(), -r.cos())
        }
        None => (eye.x - x, eye.z - z),
    };
    ([x, y, z], face.0.atan2(face.1))
}
const GEO_KEYS: &[&str] = &["lat", "lon", "alt", "range", "heading", "tilt", "fov"];
const GEO_EYE_KEYS: &[&str] = &["lat", "lon", "height_m", "heading", "pitch", "fov"];

fn unknown_keys(o: &Map<String, Value>, known: &[&str]) -> Vec<String> {
    o.keys().filter(|k| !known.contains(&k.as_str()) && !k.starts_with('_')).cloned().collect()
}

pub fn load_specs(path: &Path) -> Result<Vec<Spec>> {
    let bytes = std::fs::read(path).with_context(|| format!("read the shots file {}", path.display()))?;
    let v: Value = serde_json::from_slice(&bytes).with_context(|| format!("{} is not JSON", path.display()))?;
    parse_specs(&v).with_context(|| format!("shots file {}", path.display()))
}

pub fn parse_specs(v: &Value) -> Result<Vec<Spec>> {
    let arr = v.as_array().ok_or_else(|| anyhow!("a shots file is a JSON array of shots"))?;
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for (i, e) in arr.iter().enumerate() {
        let o = e.as_object().ok_or_else(|| anyhow!("shot {i} is not an object"))?;
        let name = o.get("name").and_then(Value::as_str).ok_or_else(|| anyhow!("shot {i} has no \"name\""))?.to_string();
        if name.is_empty() || name.starts_with('.') || !name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) {
            bail!("shot {i}: the name \"{name}\" names files: letters, digits, '-', '_' and '.' only");
        }
        if !seen.insert(name.clone()) {
            bail!("the shot name \"{name}\" is used twice");
        }
        let bad = unknown_keys(o, SHOT_KEYS);
        if !bad.is_empty() {
            bail!("shot \"{name}\": unknown keys {bad:?} (known: {SHOT_KEYS:?}; a key starting with '_' is a comment)");
        }
        super::clip::still_walker(o).with_context(|| format!("shot \"{name}\""))?;
        let num = |m: &Map<String, Value>, k: &str| -> Result<Option<f64>> {
            match m.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(x) => x.as_f64().filter(|v| v.is_finite()).map(Some).ok_or_else(|| anyhow!("shot \"{name}\": \"{k}\" is not a number")),
            }
        };
        let need = |m: &Map<String, Value>, k: &str| -> Result<f64> { num(m, k)?.ok_or_else(|| anyhow!("shot \"{name}\": no \"{k}\"")) };
        let vec3 = |k: &str| -> Result<Option<DVec3>> {
            match o.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Array(a)) if a.len() == 3 && a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite)) => Ok(Some(DVec3::new(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()))),
                Some(_) => Err(anyhow!("shot \"{name}\": \"{k}\" is not [x, y, z]")),
            }
        };
        let geo = match o.get("geo") {
            Some(Value::Object(g)) => Some(g),
            Some(_) => bail!("shot \"{name}\": \"geo\" is not an object"),
            None if o.contains_key("lat") || o.contains_key("lon") => Some(o),
            None => None,
        };
        let geo_eye = match o.get("geo_eye") {
            Some(Value::Object(g)) => Some(g),
            Some(_) => bail!("shot \"{name}\": \"geo_eye\" is not an object"),
            None => None,
        };
        if geo_eye.is_some() && (geo.is_some() || o.contains_key("eye")) {
            bail!("shot \"{name}\": give one pose (\"geo_eye\", \"geo\" or \"eye\")");
        }
        let (pose, geo_fov) = if let Some(g) = geo_eye {
            let bad = unknown_keys(g, GEO_EYE_KEYS);
            if !bad.is_empty() {
                bail!("shot \"{name}\": unknown \"geo_eye\" keys {bad:?} (known: {GEO_EYE_KEYS:?})");
            }
            let (lat, lon, height_m) = (need(g, "lat")?, need(g, "lon")?, need(g, "height_m")?);
            if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
                bail!("shot \"{name}\": lat {lat}, lon {lon} out of range");
            }
            if !(0.0..=500.0).contains(&height_m) {
                bail!("shot \"{name}\": height_m {height_m} is not 0 to 500 m above the drawn surface");
            }
            (Pose::GeoEye { lat, lon, height_m, heading: need(g, "heading")?, pitch: num(g, "pitch")?.unwrap_or(0.0) }, num(g, "fov")?)
        } else if let Some(g) = geo {
            if !std::ptr::eq(g, o) {
                let bad = unknown_keys(g, GEO_KEYS);
                if !bad.is_empty() {
                    bail!("shot \"{name}\": unknown \"geo\" keys {bad:?} (known: {GEO_KEYS:?})");
                }
            }
            let (lat, lon, range, tilt) = (need(g, "lat")?, need(g, "lon")?, need(g, "range")?, need(g, "tilt")?);
            if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
                bail!("shot \"{name}\": lat {lat}, lon {lon} out of range");
            }
            if range < 0.0 {
                bail!("shot \"{name}\": range {range} is negative");
            }
            if !(0.0..=180.0).contains(&tilt) {
                bail!("shot \"{name}\": tilt {tilt} is not 0 (straight down) to 180 (straight up)");
            }
            (Pose::Geo { lat, lon, alt: need(g, "alt")?, range, heading: need(g, "heading")?, tilt }, num(g, "fov")?)
        } else if let Some(eye) = vec3("eye")? {
            if let Some(at) = vec3("look_at")? {
                if at.distance(eye) < 1e-6 {
                    bail!("shot \"{name}\": look_at is the eye");
                }
                (Pose::LookAt { eye, at }, None)
            } else {
                (Pose::YawPitch { eye, yaw: need(o, "yaw")?, pitch: need(o, "pitch")? }, None)
            }
        } else {
            bail!("shot \"{name}\": give \"geo\" (lat, lon, alt, range, heading, tilt), or \"eye\" with \"yaw\" and \"pitch\" or with \"look_at\"");
        };
        let fov = num(o, "fov")?.or(geo_fov).unwrap_or(GAME_FOV_Y_DEG as f64);
        if !(1.0..=170.0).contains(&fov) {
            bail!("shot \"{name}\": fov {fov} is not 1 to 170 degrees");
        }
        let hour = num(o, "time_of_day")?;
        if hour.is_some_and(|h| !(0.0..=24.0).contains(&h)) {
            bail!("shot \"{name}\": time_of_day {hour:?} is not 0 to 24");
        }
        let (day, sky) = day_and_sky(o, &format!("shot \"{name}\""))?;
        let game_day = num(o, "game_day")?;
        if game_day.is_some_and(|d| !(0.0..1.0e6).contains(&d) || d.fract() != 0.0) {
            bail!("shot \"{name}\": game_day {game_day:?} is not a whole number 0 to 1e6");
        }
        let game_day = game_day.map(|d| d as u32);
        let sky_oktas = num(o, "sky_oktas")?;
        if sky_oktas.is_some_and(|k| !(0.0..=8.0).contains(&k)) {
            bail!("shot \"{name}\": sky_oktas {sky_oktas:?} is not 0 to 8 eighths");
        }
        let world_time = num(o, "world_time_s")?;
        if world_time.is_some_and(|t| !(0.0..=1.0e9).contains(&t)) {
            bail!("shot \"{name}\": world_time_s {world_time:?} is not 0 to 1e9 s");
        }
        let live_calendar = match o.get("calendar") {
            None | Some(Value::Null) => false,
            Some(Value::String(c)) if c == "live" => true,
            Some(_) => bail!("shot \"{name}\": calendar is not \"live\""),
        };
        if live_calendar && day.is_some() {
            bail!("shot \"{name}\": give day_of_year or \"calendar\": \"live\", not both");
        }
        let weather = match o.get("weather") {
            None | Some(Value::Null) => None,
            Some(Value::String(w)) => Some(Kind::parse(w).ok_or_else(|| anyhow!("shot \"{name}\": weather \"{w}\" is not clear, marine, overcast, fog, drizzle, light-rain, sun-rain, rain, heavy-rain, storm or damp"))?),
            Some(_) => bail!("shot \"{name}\": weather is not a string"),
        };
        let far = num(o, "far")?.map(|f| f as f32);
        if far.is_some_and(|f| f <= GAME_NEAR_M * 2.0) {
            bail!("shot \"{name}\": far {far:?} is too near");
        }
        let near = near_m(o, &format!("shot \"{name}\""))?;
        let what = o.get("what").and_then(Value::as_str).map(String::from);
        if let Some(speed) = num(o, "bay_wind_mps")? {
            if !(0.5..=17.0).contains(&speed) {
                bail!("shot {name}: bay_wind_mps must be between 0.5 and 17 m/s");
            }
        }
        let agent_steps = o.get("agent_steps").map(|value| {
            value.as_u64()
                .filter(|n| (1..=MAX_AGENT_STEPS).contains(n))
                .map(|n| n as usize)
                .ok_or_else(|| anyhow!("shot {name}: agent_steps must be an integer from 1 to {MAX_AGENT_STEPS}"))
        }).transpose()?;
        if walker_limits(o, &format!("shot {name}"))?.is_some() {
            anyhow::ensure!(agent_steps.is_some(), "shot {name}: walker_cap requires agent_steps");
            for field in ["frame", "walker", "agent_sim_time_s", "subject", "person", "vehicles"] {
                anyhow::ensure!(!o.contains_key(field), "shot {name}: walker_cap conflicts with {field}");
            }
        }
        let water_clock = num(o, "water_clock")?;
        if water_clock.is_some_and(|c| !(0.0..=1.0e6).contains(&c)) {
            bail!("shot \"{name}\": water_clock {water_clock:?} is not 0 to 1e6 s");
        }
        let photo = o.get("photo").map(|v| parse_photo(&name, v)).transpose()?;
        let subject = o.get("subject").map(|v| parse_subject(&name, v)).transpose()?;
        if photo.as_ref().is_some_and(|p| matches!(p.focus, FocusSpec::Subject)) && subject.is_none() {
            bail!("shot \"{name}\": photo focus \"subject\" needs a \"subject\"");
        }
        // `"person": {"feet": [x, y, z], "heading": degrees}`: the player's body standing there.
        let person = match o.get("person") {
            None | Some(Value::Null) => None,
            Some(Value::Object(p)) => {
                let feet = p.get("feet").and_then(Value::as_array).filter(|a| a.len() == 3 && a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite))).map(|a| DVec3::new(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()));
                let Some(feet) = feet else { bail!("shot \"{name}\": \"person\" needs \"feet\": [x, y, z]") };
                Some((feet, num(p, "heading")?.unwrap_or(0.0)))
            }
            Some(_) => bail!("shot \"{name}\": \"person\" is not an object"),
        };
        let vehicles = o.get("vehicles").map(|v| parse_vehicles(&name, v)).transpose()?.unwrap_or_default();
        let transport = match o.get("transport_only") {
            None => Default::default(),
            Some(value) => value.as_str().and_then(eo_render::transport::Selection::only)
                .ok_or_else(|| anyhow!("shot {name}: unknown transport_only option {value}"))?,
        };
        out.push(Spec { name, agent_steps, pose, fov, far, near, hour, day, sky, game_day, sky_oktas, world_time, live_calendar, weather, what, water_clock, photo, subject, person, vehicles, transport, input: e.clone() });
    }
    if out.is_empty() {
        bail!("no shots");
    }
    Ok(out)
}

/// The optional `day_of_year` (1-365) and clear-day `sky` of a shot or a
/// clip (`what` names it in errors); clip.rs reads its clips with this too.
pub fn day_and_sky(o: &Map<String, Value>, what: &str) -> Result<(Option<f64>, Option<eo_sky::clouds::SkyState>)> {
    let day = match o.get("day_of_year") {
        None | Some(Value::Null) => None,
        Some(x) => Some(x.as_f64().filter(|v| v.is_finite()).ok_or_else(|| anyhow!("{what}: \"day_of_year\" is not a number"))?),
    };
    if day.is_some_and(|d| !(1.0..=365.0).contains(&d)) {
        bail!("{what}: day_of_year {day:?} is not 1 to 365");
    }
    let sky = match o.get("sky") {
        None | Some(Value::Null) => None,
        Some(Value::String(k)) => Some(eo_sky::clouds::SkyState::parse(k).ok_or_else(|| anyhow!("{what}: sky \"{k}\" is not cloudless, cirrus or fair_cumulus"))?),
        Some(_) => bail!("{what}: sky is not a string"),
    };
    Ok((day, sky))
}

// ---------------------------------------------------------------------------
// Poses.
// ---------------------------------------------------------------------------

/// Yaw (0 north (-z), positive toward east (+x)) and pitch (up positive), radians, from `eye` toward `at`.
pub fn aim(eye: DVec3, at: DVec3, fallback_yaw: f64) -> (f64, f64) {
    let d = at - eye;
    let h = d.x.hypot(d.z);
    let yaw = if h > 1e-9 { d.x.atan2(-d.z) } else { fallback_yaw };
    let lim = MAX_PITCH_DEG.to_radians();
    (yaw, d.y.atan2(h).clamp(-lim, lim))
}

/// The `near` key: the near plane, 0.01 m to the game's own.
pub fn near_m(o: &Map<String, Value>, whose: &str) -> Result<Option<f32>> {
    match o.get("near") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64().map(|n| n as f32) {
            Some(n) if (0.01..=GAME_NEAR_M).contains(&n) => Ok(Some(n)),
            _ => bail!("{whose}: near {v} is not 0.01 to {GAME_NEAR_M} m"),
        },
    }
}

pub fn camera(eye: DVec3, yaw: f64, pitch: f64, fov: f64, far: f32, aspect: f32) -> Camera {
    Camera { eye: eye.as_vec3(), yaw: yaw as f32, pitch: pitch as f32, fov_y_deg: fov as f32, near: GAME_NEAR_M, far, aspect, jitter: [0.0; 2], roll: 0.0 }
}

fn compass(rad: f64) -> f64 {
    rad.to_degrees().rem_euclid(360.0)
}

fn geodetic_json(gf: &GeoFrame, world: &World, p: DVec3) -> Value {
    let (lat, lon, alt) = gf.from_game(p.to_array(), Some(&world.elevation));
    let g = world.elevation.sample(p.x, p.z);
    json!({ "lat": lat, "lon": lon, "alt_msl_m": alt, "drawn_ground_y": g, "above_drawn_ground_m": g.map(|g| p.y - g) })
}

/// A shot ready to take.
pub struct Shot {
    pub name: String,
    pub agent_steps: Option<usize>,
    pub cam: Camera,
    pub hour: f64,
    pub weather: WeatherMode,
    /// The traffic's focus (x, z, view yaw atan2(dx, dz)): the look-at target, else the eye.
    pub focus: [f64; 3],
    /// The input, the resolved pose and anything else the manifest carries for this shot.
    pub info: Map<String, Value>,
    /// Extra instances drawn with the agents (a scene card's character).
    pub extras: Vec<GpuAgent>,
    pub notes: Vec<String>,
    /// photo mode's settings for this shot (None: the frame as before photo mode).
    pub photo: Option<eo_render::photo_mode::PhotoParams>,
    /// The subject's ground centre, body yaw and input.
    pub subject: Option<([f64; 3], f64, SubjectSpec)>,
}

/// The resolved pose's manifest entries: eye, orientation (radians and
/// degrees, compass heading and tilt from straight down), lens and the eye's geodetic position.
pub fn pose_json(gf: &GeoFrame, world: &World, cam: &Camera, look_at: Option<DVec3>) -> Value {
    let f = cam.forward();
    let eye = cam.eye.as_dvec3();
    json!({
        "eye": [cam.eye.x, cam.eye.y, cam.eye.z],
        "yaw_rad": cam.yaw, "pitch_rad": cam.pitch,
        "yaw_deg": (cam.yaw as f64).to_degrees(), "pitch_deg": (cam.pitch as f64).to_degrees(),
        "heading_deg": compass(cam.yaw as f64), "tilt_deg": 90.0 + (cam.pitch as f64).to_degrees(),
        "forward": [f.x, f.y, f.z],
        "fov_y_deg": cam.fov_y_deg, "near": cam.near, "far": cam.far, "aspect": cam.aspect,
        "look_at": look_at.map(|p| [p.x, p.y, p.z]),
        "distance_to_look_at_m": look_at.map(|p| p.distance(eye)),
        "eye_geodetic": geodetic_json(gf, world, eye),
        "look_at_geodetic": look_at.map(|p| geodetic_json(gf, world, p)),
        "axes": "x east, y up, z south, metres; yaw 0 looks north (-z), positive toward east (+x); pitch up positive",
    })
}

/// The frame's conversion, for the manifest.
pub fn frame_json(gf: &GeoFrame) -> Value {
    json!({
        "projection": "sf-city.json meta: x = (lon - center.lon) * metersPerDegreeLon * ground_plan_scale, z = (center.lat - lat) * metersPerDegreeLat * ground_plan_scale",
        "center_lat": gf.plan.center_lat, "center_lon": gf.plan.center_lon,
        "meters_per_degree_lat": gf.plan.m_per_deg_lat, "meters_per_degree_lon": gf.plan.m_per_deg_lon,
        "ground_plan_scale": gf.scale, "height_scale": gf.height_scale,
        "vertical": format!("game y = alt_msl + ({:.2}) (mean sea level in game y; the elevation grid is NAVD88, mean sea level {:.3} m above NAVD88) + the drawn ground's lift over the surveyed ground there (heights above mean sea level x {}): a height above the surveyed ground is kept over the drawn ground", eo_data::SEA_LEVEL_Y, eo_data::SEA_LEVEL_Y - eo_data::NAVD88_TO_GAME_Y, gf.height_scale),
        "look_at": "camera = target - range * forward on the WGS84 ellipsoid, forward = (sin tilt sin heading east, sin tilt cos heading north, -cos tilt up); both points converted, the game camera looks at the target",
    })
}

/// A file shot resolved: the camera and what the manifest records of the pose.
pub fn resolve(spec: &Spec, world: &World, gf: &GeoFrame, args: &Args, aspect: f32, default_far: f32) -> Shot {
    let grid = Some(&world.elevation);
    let far = spec.far.unwrap_or(default_far);
    let mut info = Map::new();
    info.insert("input".into(), spec.input.clone());
    // photo mode's lens sets the field of view (kept with `--no-photo-mode`: the same framing).
    let spec = &Spec { fov: spec.photo.as_ref().and_then(|p| p.focal_mm).map(|f| eo_render::photo_mode::fov_y_deg(f, aspect as f64)).unwrap_or(spec.fov), ..spec.clone() };
    let (cam, look_at) = match spec.pose {
        Pose::Geo { lat, lon, alt, range, heading, tilt } => {
            let (clat, clon, calt) = look_at_camera(lat, lon, alt, range, heading, tilt);
            let t = gf.to_game(lat, lon, alt, grid);
            let c = gf.to_game(clat, clon, calt, grid);
            let (eye, at) = (DVec3::from(c.p), DVec3::from(t.p));
            let (yaw, pitch) = aim(eye, at, heading.to_radians());
            let cam = camera(eye, yaw, pitch, spec.fov, far, aspect);
            let point = |lat: f64, lon: f64, alt: f64, g: &eo_data::geo::GamePoint| json!({ "lat": lat, "lon": lon, "alt_msl_m": alt, "game": g.p, "surveyed_ground_msl_m": g.ground_msl, "drawn_ground_y": g.ground_y });
            let h = (at - eye).x.hypot((at - eye).z);
            info.insert(
                "geo".into(),
                json!({
                    "target": point(lat, lon, alt, &t),
                    "camera": point(clat, clon, calt, &c),
                    "input": { "range_m": range, "heading_deg": heading, "tilt_deg": tilt, "fov_deg": spec.fov },
                    "in_game": { "range_m": eye.distance(at), "horizontal_m": h, "heading_deg": compass(yaw), "tilt_deg": 90.0 + pitch.to_degrees() },
                    "frame": frame_json(gf),
                }),
            );
            (cam, Some(at))
        }
        Pose::YawPitch { eye, yaw, pitch } => {
            let lim = MAX_PITCH_DEG;
            (camera(eye, yaw.to_radians(), pitch.clamp(-lim, lim).to_radians(), spec.fov, far, aspect), None)
        }
        Pose::LookAt { eye, at } => {
            let (yaw, pitch) = aim(eye, at, 0.0);
            (camera(eye, yaw, pitch, spec.fov, far, aspect), Some(at))
        }
        Pose::GeoEye { lat, lon, height_m, heading, pitch } => {
            let g = gf.to_game(lat, lon, 0.0, grid);
            let (x, z) = (g.p[0], g.p[2]);
            let surface = shot_ground_y(world, x, z);
            let eye = DVec3::new(x, surface + height_m * eo_data::groundscale::people(), z);
            let lim = MAX_PITCH_DEG;
            info.insert(
                "geo_eye".into(),
                json!({ "lat": lat, "lon": lon, "height_m": height_m, "people_scale": eo_data::groundscale::people(), "drawn_surface_y": surface, "heading_deg": heading, "pitch_deg": pitch, "fov_deg": spec.fov, "frame": frame_json(gf) }),
            );
            (camera(eye, heading.to_radians(), pitch.clamp(-lim, lim).to_radians(), spec.fov, far, aspect), None)
        }
    };
    let mut cam = cam;
    cam.near = spec.near.unwrap_or(cam.near);
    crate::ocean_habitat::dive_lens(world, &mut cam);
    let subject = spec.subject.as_ref().map(|s| {
        let (feet, yaw) = subject_place(world, s, cam.eye.as_dvec3());
        (feet, yaw, *s)
    });
    let photo = match (&spec.photo, crate::photo::enabled()) {
        (Some(p), true) => {
            cam.roll = (p.roll_deg as f32).to_radians();
            let fwd = cam.forward().as_dvec3();
            let along = |q: DVec3| (q - cam.eye.as_dvec3()).dot(fwd).max(0.05);
            let focus_m = match p.focus {
                FocusSpec::Metres(m) => m,
                FocusSpec::LookAt => look_at.map(along).unwrap_or(1000.0),
                FocusSpec::Subject => subject.map(|s| along(DVec3::from(s.0) + DVec3::Y * crate::photo::SUBJECT_EYE_M * eo_data::groundscale::people())).unwrap_or(1000.0),
            };
            let params = eo_render::photo_mode::PhotoParams {
                dof: p.f_number.map(|n| eo_render::photo_mode::Dof { f_number: n, focus_m, aperture: p.aperture }),
                exposure_ev: p.ev,
                grade: p.grade,
                strength: p.strength,
                filter: p.filter,
                fade: p.fade,
                frame_offset: p.frame_offset,
                peaking: p.peaking,
                vignette: p.vignette,
                grain: p.grain.unwrap_or(p.grade.look().grain),
                letterbox: p.letterbox,
                accumulate: eo_render::photo_mode::SHOT_FRAMES,
                animate_grain: false,
            };
            info.insert(
                "photo".into(),
                json!({
                    "focal_mm_35mm_equivalent": eo_render::photo_mode::focal_mm(cam.fov_y_deg as f64, aspect as f64), "fov_y_deg": cam.fov_y_deg,
                    "f_number": p.f_number, "focus_m": focus_m, "focus": format!("{:?}", p.focus),
                    "coc_at_infinity_mm": p.f_number.map(|n| eo_render::photo_mode::coc_inf_mm(eo_render::photo_mode::focal_mm(cam.fov_y_deg as f64, aspect as f64), n, focus_m)),
                    "grade": p.grade.name(), "strength": p.strength, "filter": (p.grade == eo_render::photo_mode::Grade::Monochrome).then(|| p.filter.name()),
                    "fade": p.fade, "exposure_ev": p.ev, "vignette": p.vignette, "grain": params.grain, "letterbox": p.letterbox, "frame_offset": p.frame_offset, "roll_deg": p.roll_deg,
                    "fov_x_deg": eo_render::photo_mode::fov_x_deg(eo_render::photo_mode::focal_mm(cam.fov_y_deg as f64, aspect as f64)),
                    "iris": { "blades": p.aperture.blades, "rounded": p.aperture.rounded, "cat_eye": p.aperture.cat_eye }, "peaking": p.peaking,
                    "sharp_m": p.f_number.map(|n| { let (a, b) = eo_render::photo_mode::dof_limits_m(eo_render::photo_mode::focal_mm(cam.fov_y_deg as f64, aspect as f64), n, focus_m, eo_render::photo_mode::COC_LIMIT_MM); json!([a, b]) }),
                    "dof": crate::photo::dof_enabled(),
                }),
            );
            Some(params)
        }
        (Some(_), false) => {
            info.insert("photo".into(), json!({ "off": "--no-photo-mode: the lens's field of view only" }));
            None
        }
        _ => None,
    };
    if let Some((feet, yaw, s)) = subject {
        info.insert("subject".into(), json!({ "feet": feet, "yaw_rad": yaw, "model": s.model, "walking": s.walking }));
    }
    info.insert("resolved".into(), pose_json(gf, world, &cam, look_at));
    if let Some(w) = &spec.what {
        info.insert("what".into(), json!(w));
    }
    info.insert("water_clock_s".into(), json!(spec.water_clock.unwrap_or(WATER_CLOCK_S)));
    if let Some(d) = spec.day {
        info.insert("day_of_year".into(), json!(d));
    }
    if let Some(k) = spec.sky {
        info.insert("sky_state_input".into(), json!(k.name()));
    }
    if let Some(d) = spec.game_day {
        info.insert("game_day".into(), json!(d));
    }
    if let Some(k) = spec.sky_oktas {
        info.insert("sky_oktas".into(), json!(k));
    }
    if let Some(t) = spec.world_time {
        info.insert("world_time_s".into(), json!(t));
    }
    if spec.live_calendar {
        info.insert("calendar".into(), json!("live"));
    }
    let f = cam.forward();
    let focus = match look_at {
        Some(p) => [p.x, p.z, (f.x as f64).atan2(f.z as f64)],
        None => AgentRuntime::focus_of(cam.eye, cam.forward()),
    };
    Shot {
        name: spec.name.clone(),
        agent_steps: spec.agent_steps,
        cam,
        hour: spec.hour.unwrap_or(args.time_of_day),
        weather: spec.weather.map(WeatherMode::Preset).unwrap_or(args.look.sky.weather),
        focus,
        info,
        extras: vec![],
        notes: vec![],
        photo,
        subject,
    }
}

/// `--far` on the command line, else the larger of the game's and `SHOTS_FAR_M`.
fn file_far(args: &Args) -> f32 {
    if std::env::args().any(|a| a == "--far") { args.far } else { args.far.max(SHOTS_FAR_M) }
}

/// `EO_BENCH_POSES` given a shots file (the critic cards): each shot's camera,
/// by name, so a card's still and its timing stand at one pose (the shot's
/// hour and weather are not applied: the bench runs at `--time-of-day`). None
/// when the file is not a shots file (the `EO_CAPTURE_POSES` format, whose
/// `fov_y_deg`, `near` and `aspect` keys a shot refuses).
pub fn bench_cameras(world: &World, args: &Args, aspect: f32, path: &Path) -> Result<Option<Vec<(String, Camera)>>> {
    let v: Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("read the pose file {}", path.display()))?)?;
    let Ok(specs) = parse_specs(&v) else { return Ok(None) };
    let gf = GeoFrame::of_city(&world.city.meta);
    Ok(Some(specs.iter().map(|s| (s.name.clone(), resolve(s, world, &gf, args, aspect, file_far(args)).cam)).collect()))
}

/// The camera the bench streams in at before the first shot.
pub fn first_camera(world: &World, args: &Args, aspect: f32) -> Result<Option<Camera>> {
    match requested() {
        Some(Mode::File(p)) => {
            let specs = load_specs(&p)?;
            let gf = GeoFrame::of_city(&world.city.meta);
            Ok(specs.iter().find(|s| wanted(&s.name)).map(|s| resolve(s, world, &gf, args, aspect, file_far(args)).cam))
        }
        Some(Mode::SceneCards) => Ok(super::scene_cards::first_camera(world, args, aspect)),
        Some(Mode::Clip(p)) => super::clip::first_camera(world, &p, args.far.max(SHOTS_FAR_M), aspect),
        Some(Mode::ScaleCard) => super::scale_card::first_camera(world, args, aspect).map(Some),
        None => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Taking a shot.
// ---------------------------------------------------------------------------

/// What a shot draws with.
/// A clip is being made: its traffic takes every step posted (so 12, 30 and 60 written frames a
/// second are one same run).
pub(super) static CLIP_SYNC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub struct Io<'a> {
    pub ctx: &'a GpuContext,
    pub renderer: &'a Renderer,
    pub world: &'a World,
    pub models: &'a mut ModelRuntime,
    pub props: &'a mut PropsRuntime,
    pub agents: &'a mut AgentRuntime,
    pub args: &'a Args,
    pub color: &'a wgpu::Texture,
    pub attach: &'a wgpu::TextureView,
    pub resolve: Option<&'a wgpu::TextureView>,
    pub targets: &'a Targets,
}

/// Where the people within 90 m of the eye stand: under the street (a station:
/// more than 4 m below the eye), in the camera's view, or out of it; and the
/// nearest few in view as [metres, degrees right of straight ahead, height
/// over the eye].
fn people_near_eye(people: &[[f32; 3]], cam: &Camera) -> Value {
    let vp = cam.view_proj();
    let ahead = cam.forward();
    let (mut under, mut seen, mut out_of_view) = (0, vec![], 0);
    for &p in people {
        let at = glam::Vec3::from(p);
        let d = at - cam.eye;
        let flat = d.x.hypot(d.z);
        if flat >= 90.0 {
            continue;
        }
        if d.y < -4.0 {
            under += 1;
            continue;
        }
        let clip = vp * (at + glam::Vec3::Y * 0.9).extend(1.0);
        if clip.w > 0.0 && clip.x.abs() <= clip.w && clip.y.abs() <= clip.w {
            let turn = (d.x * -ahead.z + d.z * ahead.x).atan2(d.x * ahead.x + d.z * ahead.z).to_degrees();
            seen.push([flat, turn, d.y]);
        } else {
            out_of_view += 1;
        }
    }
    seen.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let by_band = [0.0, 15.0, 30.0, 60.0].map(|lo| {
        let hi = if lo == 0.0 { 15.0 } else if lo == 15.0 { 30.0 } else if lo == 30.0 { 60.0 } else { 90.0 };
        seen.iter().filter(|s| s[0] >= lo && s[0] < hi).count()
    });
    json!({
        "in_view": seen.len(), "in_view_by_0_15_30_60_90_m": by_band, "out_of_view": out_of_view, "under_street": under,
        "nearest_in_view": seen.iter().take(12).map(|s| [s[0].round(), s[1].round(), s[2].round()]).collect::<Vec<_>>(),
    })
}

/// The person instances in the camera's opaque draw commands, read back from
/// the last cull (None without agents or on a failed read).
fn people_submitted(io: &Io) -> Option<u64> {
    let gpu = io.renderer.agents.get()?;
    let lib = io.agents.lib.clone()?;
    let commands = gpu.commands_readback(io.ctx).ok()?;
    // camera opaque is the first of the five lists, a command a mesh.
    let meshes = commands.len() / 5;
    let people: std::collections::HashSet<u32> = lib.models.iter().filter(|m| m.class == eo_agents::CLASS_PERSON).flat_map(|m| m.meshes).collect();
    Some(commands[..meshes].iter().enumerate().filter(|(k, _)| people.contains(&(*k as u32))).map(|(_, c)| u64::from(c[1])).sum())
}

/// A moving crowd also waits for each published tick. Only a portrait
/// explicitly asks the camera to pick who plays the named roles.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Subject {
    Street,
    Portrait,
    MovingCrowd,
}

impl Io<'_> {
    pub fn aspect(&self) -> f32 {
        self.color.width() as f32 / self.color.height() as f32
    }

    /// The shot's hour and weather; the cloud clock pinned and held still.
    pub fn set_look(&self, hour: f64, weather: WeatherMode) {
        let base = self.args.look.sky;
        self.renderer.look.set_time_of_day(hour);
        if base != SkyOptions::off() {
            self.renderer.look.set_sky_options(SkyOptions { weather, ..base });
        }
        set_world_clock(self.renderer, base.world_time_s, 0.0);
        // (`--ferry-architecture`) Synchronize live 4-face Ferry Building clock hands to the shot's hour.
        if let Some(clock) = self.world.ferry_clock.as_ref()
            && let Ok(mut clock) = clock.lock()
            && let Some((at, v)) = clock.update(hour)
        {
            self.renderer.write_vertices(&self.ctx.queue, at, &v);
        }
    }

    /// The traffic and people rebuilt round `focus` from the simulation's
    /// seeded warm-up (nothing posted while it loads), stepped `AGENT_STEPS`
    /// frames, then held until the instance list stops changing.
    pub fn place_agents(&mut self, focus: [f64; 3], cam: &Camera) -> Value {
        self.agents.shot_crowd = None; // a still: the path is the one camera
        self.place_agents_after(focus, cam, AGENT_STEPS, None, Subject::Street, None)
    }

    pub(super) fn place_agents_after(
        &mut self, focus: [f64; 3], cam: &Camera, steps: usize, deadline: Option<Instant>, subject: Subject,
        walker_pool: Option<usize>,
    ) -> Value {
        if !self.agents.opts.on {
            return json!({ "on": false });
        }
        let t = Instant::now();
        if self.agents.opts.npc.any_sim() {
            self.agents.set_life_hour(self.renderer.look.time_of_day()); // (`--npc-life`) the residents' day at the shot's hour
            let rain = (self.renderer.look.sky.weather().rain_mm_h / 10.0).clamp(0.0, 1.0) as f32;
            self.agents.set_life_rain(rain);
        }
        self.agents.set_start_hour(self.renderer.look.time_of_day());
        self.agents.restart_with_walker_pool(self.world, focus, self.agents.opts.density, walker_pool, subject == Subject::Portrait);
        while !self.agents.ready() && t.elapsed().as_secs_f64() < 300.0 {
            if deadline.is_some_and(|d| self.agents.startup_failed() || Instant::now() >= d) {
                break;
            }
            self.agents.pump_for_view(self.ctx, self.renderer, focus, 0.0, Some(cam));
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if !self.agents.ready() {
            return json!({ "on": true, "ready": false, "errors": self.agents.errors });
        }
        // (an A/B job's two sides start from one traffic: every step waited for)
        let sync = CLIP_SYNC.load(std::sync::atomic::Ordering::Relaxed)
            || crate::last_switch("sync-capture").unwrap_or_else(|| subject != Subject::Street || super::lab::Host::requested());
        if let Some(sim) = &mut self.agents.sim {
            sim.set_sync_capture(sync);
        }
        // (`--capture-lock`) the feed builds every step. It builds only the newest frame posted,
        // and it starts each walker's stride at the first frame it built of them (eo-agents
        // motion `walk_step`), so steps it skipped on a busy machine left another gait pose.
        // A coalesced feed can first see the actor on the held frame, leaving a
        // spawn fade frozen there. Wait for the feed without flushing city packs.
        let lock = subject != Subject::Street || capture_lock();
        let mut feed_late = 0;
        for _ in 0..steps {
            if deadline.is_some_and(|d| Instant::now() >= d || feed_late != 0) {
                return json!({"ready":false,"feed_late_steps":feed_late,"error":"isolated shots feed timeout"});
            }
            self.agents.pump_for_view(self.ctx, self.renderer, focus, FRAME_S, Some(cam));
            if lock && !self.feed_step(focus, cam) {
                feed_late += 1;
            }
        }
        self.hold_agents(focus, cam);
        let snap = self.agents.snapshot();
        let lib = self.agents.lib.clone();
        let class = |a: &GpuAgent| lib.as_ref().and_then(|l| l.models.get(a.model as usize)).map(|m| m.class);
        let people = snap.iter().filter(|a| class(a) == Some(eo_agents::CLASS_PERSON)).count();
        let vehicles = snap.iter().filter(|a| class(a) == Some(eo_agents::CLASS_VEHICLE)).count();
        // (record only) of those, the long roads' layer's (`--bridge-flow`).
        let corridor_vehicles = snap.iter().filter(|a| class(a) == Some(eo_agents::CLASS_VEHICLE) && a.flags & eo_agents::AGENT_CORRIDOR != 0).count();
        // (`--people-depth-contact`) the people the depth contact can reach: within the capsules'
        // reach (people_capsules.wgsl `PK_REACH_M`, 90 m) of the focus (x, z), every one drawn.
        let depth_reach = snap
            .iter()
            .filter(|a| class(a) == Some(eo_agents::CLASS_PERSON))
            .filter(|a| (a.pos[0] as f64 - focus[0]).hypot(a.pos[2] as f64 - focus[1]) < 90.0)
            .count();
        // (record only) the people near the eye, by whether the camera could see them.
        let persons: Vec<[f32; 3]> = snap.iter().filter(|a| class(a) == Some(eo_agents::CLASS_PERSON)).map(|a| a.pos).collect();
        let near_eye = people_near_eye(&persons, cam);
        let mut out = json!({
            "on": true, "ready": true, "density": self.agents.opts.density,
            "people_near_eye": near_eye,
            "focus": focus, "steps": steps, "sim_time_s": self.agents.sim_time, "sync_capture": sync,
            "instances": snap.len(), "vehicles": vehicles, "corridor_vehicles": corridor_vehicles, "people": people,
            "people_drawable": self.people_drawable(),
            "people_source": lib.as_ref().map(|l| l.meta.people_source.clone()),
            "people_fallback": lib.as_ref().and_then(|l| l.meta.people_fallback.clone()),
            "people_depth_contact": { "on": eo_render::agents::people_depth_contact(), "people_within_90m_of_focus": depth_reach, "frames_drawn": eo_render::agents::people_depth_frames().0, "frames_unread_depth": eo_render::agents::people_depth_frames().1, "in_pass_quad": eo_render::agents::people_ground_pass() && !eo_render::agents::people_depth_contact() },
            "rebuild_ms": t.elapsed().as_secs_f64() * 1e3,
        });
        if lock {
            // every instance's place, turn, clip and stride: two runs' people are in one pose or they are not.
            out["pose_digest"] = json!(digest(bytemuck::cast_slice::<GpuAgent, u8>(&snap)));
            out["feed_late_steps"] = json!(feed_late);
        }
        out
    }

    /// (`--capture-lock`) Pump with dt 0 until the feed has built the step just posted and its
    /// build is taken. False when it has not within `LOCK_FEED_WAIT_S`.
    pub(super) fn feed_step(&mut self, focus: [f64; 3], cam: &Camera) -> bool {
        let t = Instant::now();
        while !self.agents.feed_caught_up() {
            if t.elapsed().as_secs_f64() > LOCK_FEED_WAIT_S {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
            self.agents.pump_for_view(self.ctx, self.renderer, focus, 0.0, Some(cam));
        }
        true
    }

    /// (`--capture-lock`) The resident packs and the deferred counts, as the sidecar lists them.
    fn pack_state(&self) -> PackState {
        (
            self.models.kit.as_ref().map(|k| k.capture_packs()),
            self.models.street.as_ref().map(|s| s.capture_packs()),
            self.models.kit.as_ref().map(|k| k.deferred_count()),
            self.models.street.as_ref().map(|s| s.deferred_count()),
        )
    }

    /// (`--capture-lock`) No kit or street pack asked for, cooking or uploading.
    fn packs_idle(&self) -> bool {
        self.models.kit.as_ref().is_none_or(|k| k.settled()) && self.models.street.as_ref().is_none_or(|s| s.settled())
    }

    /// (`--capture-lock`) Empty the pack arenas and forget the last shot's view: pump the
    /// streaming from far outside every load radius until no pack is resident, then step the
    /// view clock past the view hold and show the tracker this shot's camera. The pumps spent,
    /// and whether the arenas emptied.
    fn flush_packs(&mut self, cam: &Camera) -> Result<(usize, bool)> {
        let away = cam.eye + Vec3::new(0.0, 0.0, LOCK_FLUSH_AWAY_M);
        self.models.set_camera(away);
        let mut pumps = 0;
        let mut flushed = packs_flushed(&self.pack_state(), self.packs_idle());
        while !flushed && pumps < LOCK_FLUSH_PUMPS_MAX {
            let _ = self.models.pump_at(self.ctx, self.renderer, self.world, away)?;
            std::thread::sleep(std::time::Duration::from_millis(1));
            pumps += 1;
            flushed = packs_flushed(&self.pack_state(), self.packs_idle());
        }
        self.renderer.observe_view(cam, Some(super::view_bench::advance(LOCK_VIEW_GAP_S)));
        Ok((pumps, flushed))
    }

    /// Pump with dt 0 until the instance list stops changing (the feed caught up).
    pub(crate) fn hold_agents(&mut self, focus: [f64; 3], cam: &Camera) {
        let mut last: Vec<GpuAgent> = vec![];
        let mut same = 0;
        for _ in 0..400 {
            self.agents.pump_for_view(self.ctx, self.renderer, focus, 0.0, Some(cam));
            std::thread::sleep(std::time::Duration::from_millis(10));
            let now = self.agents.snapshot();
            if !now.is_empty() && now == last {
                same += 1;
                if same >= 4 {
                    return;
                }
            } else {
                same = 0;
            }
            last = now;
        }
    }

    /// The agent library has people models (the optional people assets are present).
    pub fn people_drawable(&self) -> bool {
        self.agents.lib.as_ref().is_some_and(|l| l.meta.resident_count() > 0)
    }

    /// Stream until the view is resident (the upload queue empty, every
    /// tile the view wants in), the parked cars in, and again.
    pub fn settle(&mut self, cam: &Camera, timeout_s: f64) -> Result<Value> {
        self.settle_until(cam, timeout_s, None)
    }

    fn settle_until(&mut self, cam: &Camera, timeout_s: f64, deadline: Option<Instant>) -> Result<Value> {
        // Each pass gets at most the remaining job budget. Keep the
        // requested timeout in the receipt, as for ordinary held shots.
        let budget = || -> Result<f64> {
            let Some(end) = deadline else { return Ok(timeout_s) };
            let left = end.saturating_duration_since(Instant::now());
            anyhow::ensure!(!left.is_zero(), "shot_agents: live settle deadline");
            Ok(timeout_s.min(left.as_secs_f64()))
        };
        // (`--capture-lock`) Only the fixed pose after a successful flush gets
        // ordered admission. Moving clips and live play keep normal streaming.
        let decal_busy = self.models.street.as_ref().map(|s| s.stats.decal_slot_busy);
        let flush = if capture_lock() { Some(self.flush_packs(cam)?) } else { None };
        if matches!(flush, Some((_, true))) {
            // A fully flushed, fixed pose also starts with a fresh view
            // history. Other poses in this job use a different camera.
            super::lab::ViewHolds::default().exchange(self.models);
        }
        let _kit_admission = self.models.kit.as_mut()
            .filter(|_| matches!(flush, Some((_, true))))
            .map(|kit| kit.lock_capture_admission());
        let mut a = settle_p(self.ctx, self.renderer, self.world, self.models, Some(&mut *self.props), cam, budget()?)?;
        // what an earlier shot's camera left resident (kit packs and models
        // no longer wanted here, evicted a few a pump) goes before the frame
        // converges, so a shot draws what this camera alone streams in, not
        // what the shot before it happened to leave (the convergence draws do not pump).
        let mut pumps = 0;
        while self.models.stale() > 0 && pumps < STALE_PUMPS_MAX {
            a += settle_p(self.ctx, self.renderer, self.world, self.models, Some(&mut *self.props), cam, budget()?)?;
            pumps += 1;
        }
        crate::props::sync_parked(self.ctx, self.renderer, self.props, self.agents, cam);
        let (b, mut ready) = super::settle_p_mode(self.ctx, self.renderer, self.world, self.models, Some(&mut *self.props), cam, budget()?, true)?;
        // (`--capture-lock`) "settled" counts a pack deferred for space as done, and an eviction
        // can free room that a deferred pack is then asked into: the list must have stopped moving.
        let mut held = None;
        if let Some((flush_pumps, flushed)) = flush {
            let mut state = self.pack_state();
            let (mut same, mut rounds, mut changes) = (0, 0, 0);
            while ready && same < LOCK_STABLE_ROUNDS && rounds < LOCK_ROUNDS_MAX {
                let (ms, complete) = super::settle_p_mode(self.ctx, self.renderer, self.world, self.models, Some(&mut *self.props), cam, budget()?, true)?;
                a += ms;
                ready = complete;
                let now = self.pack_state();
                let unchanged = now == state;
                same = stable_rounds(same, unchanged, ready, self.models.stale());
                if !unchanged {
                    changes += 1;
                    state = now;
                }
                rounds += 1;
            }
            let decal_busy_now = self.models.street.as_ref().map(|s| s.stats.decal_slot_busy);
            held = Some(json!({
                "locked": flushed && same >= LOCK_STABLE_ROUNDS,
                "flushed": flushed, "flush_pumps": flush_pumps, "view_gap_s": LOCK_VIEW_GAP_S,
                "stable_rounds": same, "stable_rounds_needed": LOCK_STABLE_ROUNDS, "rounds": rounds, "changes": changes,
                // street tiles that arrived while another tile owned their decal slot (drawn without decals; `street_packs` names them).
                "decal_slot_busy": decal_busy_now.zip(decal_busy).map(|(now, before)| now - before),
                "pack_digest": digest(format!("{state:?}").as_bytes()),
            }));
        }
        let settled = ready && self.models.settled() && self.props.settled();
        let mut out = json!({
            "ms": a + b, "timeout_s": timeout_s, "settled": settled, "stale_pumps": pumps, "stale_left": self.models.stale(),
            "unsettled": (!settled).then(|| self.models.unsettled()),
            "uploads_pending": self.models.uploads.pending(),
            "kit_workers": self.args.kit_threads,
            "kit_packs": self.models.kit.as_ref().map(|k| k.capture_packs()),
            "street_packs": self.models.street.as_ref().map(|s| s.capture_packs()),
            "kit_deferred": self.models.kit.as_ref().map(|k| k.deferred_count()),
            "street_deferred": self.models.street.as_ref().map(|s| s.deferred_count()),
            "decal_slot_busy_total": self.models.street.as_ref().map(|s| s.stats.decal_slot_busy),
        });
        if let Some(lock) = held {
            out["lock"] = lock;
        }
        Ok(out)
    }

    /// Draw until the temporal resolve has converged under the static camera, then write the PNG.
    fn converge_and_write(
        &self, cam: &Camera, png: &Path, capture_fig: bool, crowd: bool, face_depth: bool, deadline: Option<Instant>,
        rt_before: &mut [[u64; 3]; 4],
    ) -> Result<(Value, Option<Value>, Option<Value>)> {
        // the frames start at one fixed frame phase (the TAA jitter, the frame-seeded
        // noise), as bench.rs's captures do: the settle before them draws as many
        // frames as loading took, and a phase carried from it made two builds' (or two
        // runs') captures of one shot differ by a sub-pixel shift along every edge.
        self.renderer.look.align_frame_phase(super::CAPTURE_PHASE_PERIOD);
        // (`--one-camera`, CA1) a still waits for the meter to reach its reading as well
        // (`eo_render::one_camera::SETTLED_EV`), within `ONE_CAMERA_MAX_FRAMES`.
        let one_camera = eo_render::one_camera::enabled();
        // (`EO_SHOT_FRAMES=<n>`) the two sides of a matched pair must draw the same number of
        // frames: the frame-seeded grain and the history follow the count, and a switch that
        // changes what is left every frame can end the rule a step earlier on one side. With it
        // set the loop draws exactly n frames (rounded to the step, within the limits) and the
        // rule only reports whether the last comparison held.
        let pt = self.renderer.rt_path_trace();
        let requested_frames = std::env::var("EO_SHOT_FRAMES").ok().and_then(|v| v.parse::<usize>().ok());
        let fixed = requested_frames.map(|n| fixed_shot_frames(n, pt.is_some()));
        let frame_limit = fixed.unwrap_or(if one_camera { ONE_CAMERA_MAX_FRAMES } else { TAA_MAX_FRAMES });
        let reference_requested = self.args.look.lighting.pt_reference;
        let observe_path = eo_render::scene_light::enabled()
            && (pt.is_some() || self.args.look.lighting.path_trace || reference_requested);
        let mut path_receipt = None;
        let cold_requested = cold_camera_banks_requested();
        if cold_requested {
            anyhow::ensure!(capture_lock() && fixed.is_some()
                && eo_render::lab::toggle("shot_recut").as_deref() == Some("1")
                && self.renderer.planet_scene().is_none(),
                "shot_cold_camera_banks requires a fixed, locked, recut city still");
        }
        let mut crowd_gpu = None;
        let mut samples = (crowd && self.ctx.timestamps).then(|| CrowdSamples::new(self.ctx));
        let mut cold_reset = None;
        let mut cold_fences = Vec::new();
        let mut cold_reset_ms = 0.;
        let mut cold_fence_ms = 0.;
        // Shared GPU lease only around the shot's GPU render/convergence frames (zero lock
        // during CPU world load and streaming settle; multiple captures still run in parallel).
        eo_render::gpu_turn::take_shared()?;
        let pages = self.renderer.look.options.virtual_shadow_maps;
        let mut page_start = pages.then(|| self.renderer.virtual_shadow_stats()["totals"].take());
        let clusters = self.renderer.cluster_draw.as_ref();
        let city = if pages || clusters.is_some() { shot_city_counts(self.renderer) } else { None };
        let mut missed = clusters.map(|c| c.stats().missed_copies);
        let grass = self.renderer.planet_scene().is_none()
            && eo_render::rigid_vegetation::foliage_enabled()
            && self.renderer.groundcover.has_grass_feedback();
        let mut feedback = ShotFeedback::new(pages, clusters.is_some(), grass);
        let mut city_bin_draw = Value::Null;
        let mut water_gi = None;
        let mut water_ppr = None;
        let mut terrain_receivers = None;
        let mut water_mask = None;
        let mut forward_feed = None;
        let observe_lumen = eo_render::rt_scene::lumen_evidence::enabled();
        let mut lumen_receipt = None;
        let mut di_receipt = None;
        let observe_atlas = self.renderer.light_samples.get().is_some() || eo_render::scene_light::enabled();
        let mut atlas_receipt = None;
        let probe = Renderer::city_coverage_requested();
        let car_probe = self.renderer.agents.get().filter(|_| {
            std::env::var_os("EO_METAL_FRAME_TIMES").as_deref() == Some(std::ffi::OsStr::new("1"))
        });
        let sample_skin = sample_skin_on_candidate(
            car_probe.is_some(), eo_render::scene_light::enabled(), eo_render::devlog::enabled(),
        );
        let mut car_receipt = None;
        let mut people_receipt = None;
        let mut skin_receipt = None;
        let mut sample = None;
        if face_depth {
            self.renderer.set_keep_depth(true);
        }
        let res = (|| -> Result<(crate::display::Frame, usize, Option<&'static str>, (f64, f64), Vec<(usize, f64, f64)>, Option<f64>, Value)> {
            let prepare_draw = |feedback: &mut ShotFeedback, index: usize| -> Result<()> {
                if feedback.before_draw() {
                    self.ctx.device.poll(wgpu::PollType::wait_indefinitely())
                        .map_err(|e| anyhow!("retire shot feedback before frame {}: {e}", index))?;
                }
                self.renderer.cc0.pump_virtual(&self.ctx.queue, self.args.upload_budget);
                // Settling pumps the streamer before this camera has
                // drawn. Keep consuming its completed culls in play
                // order while the packs remain fixed for convergence.
                if let Some(cluster) = clusters.filter(|_| self.renderer.planet_scene().is_none()) {
                    cluster.discover_city(&self.world.scene.objects, self.world.landmarks.as_deref(), &cam);
                }
                Ok(())
            };
            // A settled pack can still publish ray geometry on its first draws.
            // Prepare one complete jitter cycle on both fixed path modes before
            // resetting temporal history. Every subsequent reset stays visible.
            let mut prepared = 0;
            let mut preparation_resets = Vec::new();
            let _reference_pose = pt.filter(|_| fixed.is_some())
                .and_then(|tracer| tracer.fixed_reference_scene(self.renderer.view_rt_scene()));
            if let Some(tracer) = pt.filter(|_| fixed.is_some() && observe_path && !cold_requested) {
                for step in 1..=TAA_STEP {
                    prepare_draw(&mut feedback, step)?;
                    draw(self.ctx, self.renderer, self.attach, self.resolve, &self.targets.depth, cam);
                    if let Some(reason) = tracer.stats().reference_reset {
                        preparation_resets.push((step, reason));
                    }
                    prepared += 1;
                }
                *rt_before = rt_frame_counts(self.renderer);
                page_start = pages.then(|| self.renderer.virtual_shadow_stats()["totals"].take());
                missed = clusters.map(|c| c.stats().missed_copies);
            }
            let mut cold_previous = None;
            if cold_requested {
                anyhow::ensure!(deadline.is_none_or(|end| Instant::now() < end),
                    "cold camera bank shot exceeded its deadline before reset");
                let start = Instant::now();
                // Settle has already finished. Do not admit camera banks
                // during variable pack-loading or CPU settle iterations.
                let reset = clusters.context("cold camera bank shot requires Nanite")?
                    .lab_cold_camera_banks(&self.ctx.queue)
                    .context("cold camera bank reset unavailable")?;
                anyhow::ensure!(reset["active_banks"] == 0
                    && reset["static_resident_before"] == reset["static_resident_after"]
                    && reset["retired_through"] == reset["submitted_serial"],
                    "camera bank reset incomplete: {reset}");
                cold_previous = Some(reset["submitted_serial"].as_u64()
                    .context("cold camera bank reset omitted the serial")?);
                cold_reset = Some(reset);
                cold_reset_ms = start.elapsed().as_secs_f64() * 1000.;
            }
            let mut frames = 0;
            let mut prev: Option<Vec<u8>> = None;
            let mut last = (f64::NAN, f64::NAN);
            let mut trace = vec![];
            let mut converged = None;
            let mut meter_gap: Option<f64> = None;
            let smoke = (self.args.shader_lab && self.args.lab_smoke).then(||
                eo_render::lab_smoke::Smoke::new(&self.ctx.device, self.color.format(), &self.targets.depth, self.args.msaa));
            let mut car_slots = 0;
            let mut people_paths = [0; 2];
            let mut skin_sample = None;
            let mut lumen_sample = None;
            let mut path_before = None;
            if let Some(tracer) = pt.filter(|_| fixed.is_some()) {
                tracer.begin_fixed_shot();
            }
            let di = eo_render::restir_di::evidence::Shot::begin(self.renderer, fixed)?;
            let mut atlas_sample = None;
            let img = loop {
                for _ in 0..TAA_STEP {
                    prepare_draw(&mut feedback, frames + 1)?;
                    let candidate = shot_candidate(frames + 1, fixed);
                    let ppr_candidate = if candidate {
                        self.renderer.water.get().map(|w| w.begin_ppr_candidate(frames + 1))
                    } else {
                        None
                    };
                    if candidate {
                        self.renderer.arm_terrain_receivers(
                            [self.color.width(), self.color.height()], frames + 1,
                        );
                        self.renderer.prepare_light_field_candidate();
                        self.renderer.prepare_clustered_light_candidate(
                            self.ctx, [self.color.width(), self.color.height()],
                        );
                        if observe_path {
                            path_before = pt.map(|p| p.stats().traced_frames);
                        }
                        if observe_atlas {
                            atlas_sample = Some(eo_render::light_shadow::AtlasCandidate::begin(self.renderer, frames + 1));
                        }
                    }
                    let mut render = || {
                        let mut scene = || {
                            let mut submit = || {
                                if let (Some(recorder), Some(index)) = (&mut samples, CrowdSamples::slot(frames)) {
                                    recorder.draw(self, cam, index);
                                } else {
                                    draw(self.ctx, self.renderer, self.attach, self.resolve, &self.targets.depth, cam);
                                }
                            };
                            if observe_lumen && candidate {
                                self.renderer.arm_haze_receivers(frames + 1);
                                lumen_sample = Some(eo_render::rt_scene::lumen_evidence::Candidate::sample(
                                    self.renderer, frames + 1, submit,
                                ));
                            } else {
                                submit();
                            }
                        };
                        let receivers = || {
                            if let Some(a) = car_probe.filter(|_| candidate) {
                                people_paths = a.sampled_people_paths(|| {
                                    car_slots = a.sample_car_receiver(scene);
                                });
                            } else {
                                scene();
                            }
                        };
                        if candidate && sample_skin {
                            let portrait = self.renderer.agents.get().and_then(|a| a.hero().zip(a.portrait()));
                            skin_sample = match portrait {
                                Some((hero, p)) => hero.sample_portrait_skin(p.model, p.base_vertex, receivers).1,
                                None => { receivers(); None }
                            };
                        } else {
                            receivers();
                        }
                    };
                    if candidate {
                        city_bin_draw = eo_render::city_bins::capture_camera(|| {
                            if probe {
                                sample = Some(self.renderer.sample_shot_city((frames + 1) as u64, render));
                            } else {
                                render();
                            }
                        });
                    } else {
                        render();
                    }
                    if let Some(previous) = cold_previous {
                        let start = Instant::now();
                        let fence = clusters.expect("checked at cold reset")
                            .lab_cold_camera_feedback(self.ctx, previous)
                            .context("cold camera bank feedback unavailable")?;
                        cold_fence_ms += start.elapsed().as_secs_f64() * 1000.;
                        anyhow::ensure!(fence["valid"] == true, "invalid cold bank frame {}: {fence}", frames + 1);
                        cold_previous = Some(fence["submitted"].as_u64()
                            .context("cold camera bank feedback omitted the serial")?);
                        cold_fences.push(fence);
                        anyhow::ensure!(deadline.is_none_or(|end| Instant::now() < end),
                            "cold camera bank shot exceeded its deadline after frame {}", frames + 1);
                    }
                    if candidate {
                        let requested = self.renderer.look.options.water_features & eo_render::water::FEAT_PPR != 0;
                        let (mut report, replay) = match (self.renderer.water.get(), ppr_candidate) {
                            (Some(w), Some(token)) => w.finish_ppr_candidate(token)?,
                            (None, None) => (json!({
                                "attached": false, "active": false,
                                "dispatch_encoded": false, "receiver_encoded": false,
                                "shot_frame": frames + 1, "scene_frame": null,
                                "reason": "no-water-resource",
                            }), None),
                            _ => bail!("PPR water resource changed during shot frame"),
                        };
                        report["requested"] = json!(requested);
                        water_ppr = Some(report);
                        water_mask = replay;
                    }
                    frames += 1;
                }
                if frames < TAA_MIN_FRAMES {
                    continue;
                }
                if let Some(smoke) = &smoke {
                    let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                    smoke.encode(self.ctx, &mut enc, self.resolve.unwrap_or(self.attach), cam,
                        &self.renderer.look.frame(), crate::shader_lab::center(), 0., 1.2, None);
                    self.ctx.queue.submit([enc.finish()]);
                }
                let img = crate::display::Frame::read(self.ctx, self.color)?;
                feedback.pending = 0; // The image read also completed all queued copies.
                if let Some(p) = &prev {
                    last = difference(p, &img.rgba);
                    trace.push((frames, last.0, last.1));
                    converged = None;
                    let mut pix = None;
                    if last.0 <= TAA_RMS {
                        pix = Some("under the RMS");
                    } else if let [.., a, b, c] = trace.as_slice() {
                        let spread = |x: [f64; 3]| (x.iter().fold(f64::MIN, |m, v| m.max(*v)) - x.iter().fold(f64::MAX, |m, v| m.min(*v)), (x[0] + x[1] + x[2]) / 3.0);
                        let (rs, rm) = spread([a.1, b.1, c.1]);
                        let (ss, sm) = spread([a.2, b.2, c.2]);
                        if rs <= TAA_STATIONARY * rm && ss <= 0.5 * sm.max(1e-5) {
                            pix = Some("stationary: what is left changes every frame");
                        }
                    }
                    let meter_ok = !one_camera || {
                        meter_gap = eo_render::one_camera::meter_gap_ev(self.ctx, self.renderer)?;
                        meter_gap.is_none_or(|g| g.abs() <= eo_render::one_camera::SETTLED_EV)
                    };
                    if let Some(by) = pix.filter(|_| meter_ok) {
                        converged = Some(by);
                        if fixed.is_none() {
                            break img;
                        }
                    }
                }
                if frames >= frame_limit {
                    break img;
                }
                sample = None; // This candidate did not produce the saved image.
                city_bin_draw = Value::Null;
                lumen_sample = None;
                atlas_sample = None;
                prev = Some(img.rgba);
            };
            // Read only after the saved image drained the queue, under
            // the same GPU lease and before any other camera can cull.
            if crowd {
                let mut commands = crowd_commands(self, None, None)?;
                commands["timing"] = match samples.take() {
                    Some(samples) => samples.read(self.ctx)?,
                    None => json!({"unavailable":"device has no timestamps"}),
                };
                crowd_gpu = Some(commands);
            }
            if observe_atlas {
                let atlas = atlas_sample.ok_or_else(|| anyhow!("no local atlas candidate for frame {frames}"))?;
                atlas_receipt = Some(atlas.read(self.ctx, frames)?);
            }
            if observe_lumen {
                let candidate = lumen_sample.ok_or_else(|| anyhow!("no Lumen candidate for frame {frames}"))?;
                let mut evidence = candidate.read(self.ctx, frames)?;
                if let Some(haze) = self.renderer.read_haze_receivers(self.ctx, frames)? {
                    evidence["haze_receivers"] = haze;
                }
                lumen_receipt = Some(evidence);
            }
            if let Some(a) = car_probe {
                let commands = if car_slots == 0 { Vec::new() } else { a.commands_readback(self.ctx)? };
                car_receipt = Some(car_receiver_receipt(car_slots, &commands)?);
                people_receipt = Some(people_receiver_receipt(
                    car_slots, a.mesh_count, people_paths, a.people_receiver_ranges(), &commands,
                )?);
            }
            skin_receipt = skin_sample.map(|sample| sample.read(self.ctx)).transpose()?;
            // (`--scene-light-capture`, CA0; nothing when off) the frame's scene light beside it.
            // Read the current field for the winning candidate while we still
            // hold the device. Its valid tiles are not visible pixel counts.
            if self.renderer.look.options.water_features & eo_render::water::FEAT_WATER_GI != 0 {
                if let Some(water) = self.renderer.water.get() {
                    water_gi = Some(water.water_gi_report(self.ctx)?);
                }
            }
            // The feed drawn here becomes available to the next frame.
            let uv = self.renderer.light_samples.get().map_or(&[][..], |s| s.sample_coordinates());
            forward_feed = self.renderer.light_field_evidence(self.ctx, uv)?;
            let mut scene_light = super::write_scene_light(self.ctx, self.renderer, png)?;
            if observe_path {
                let history = match (pt, path_before) {
                    (Some(tracer), Some(before)) => tracer.shot_history(self.ctx, before)?,
                    _ => None,
                };
                let status = eo_render::rt_path_trace::reference_status(pt, &self.renderer.look);
                let reason = if pt.is_none() {
                    Some("requires path tracing, ray queries and a live traced view")
                } else if history.is_none() {
                    Some("no path dispatch for the saved draw")
                } else if reference_requested && status["active"] != true {
                    Some("reference tracer inactive for the saved draw")
                } else if history.as_ref().is_some_and(|h| h["diffuse"]["receivers"] == 0) {
                    Some("no diffuse receivers in the saved draw")
                } else if !scene_light["frames_noted"].is_u64() {
                    Some("no matching linear-light frame")
                } else {
                    None
                };
                path_receipt = Some(json!({
                    "shot_frame":frames, "scene_frame":scene_light["frames_noted"],
                    "requested_frames":requested_frames, "reference_requested":reference_requested,
                    "sequence_reset":fixed.is_some() && pt.is_some(),
                    "preparation_frames":prepared, "preparation_resets":preparation_resets,
                    "state":if reason.is_none() { "recorded" } else { "unavailable" },
                    "reason":reason, "reference":status, "history":history
                }));
            }
            if let Some(di) = di {
                let (mut meta, bytes) = di.read(self.ctx, frames, scene_light["frames_noted"].as_u64())?;
                let path = png.with_extension("restir.bin");
                meta["file"] = json!(path.file_name().and_then(|f| f.to_str()).ok_or_else(|| anyhow!("invalid DI filename"))?);
                meta["sha256"] = json!(eo_assets::glb::sha256_hex(&bytes));
                std::fs::write(path, bytes)?;
                di_receipt = Some(meta);
            }
            let ppr = water_ppr.as_ref().ok_or_else(|| anyhow!("missing PPR shot candidate"))?;
            if ppr["shot_frame"].as_u64() != Some(frames as u64) {
                bail!("PPR candidate is not the saved shot");
            }
            if ppr["attached"] == json!(true) && !scene_light.is_null()
                && ppr["scene_frame"] != scene_light["frames_noted"] {
                bail!("PPR candidate is not the saved linear-light frame");
            }
            if let Some(mask) = water_mask.take() {
                let rec = mask.write(self.ctx, png, ppr, &scene_light)?;
                scene_light["water_mask"] = rec;
                std::fs::write(png.with_extension("scene.json"), serde_json::to_string_pretty(&scene_light)?)?;
            }
            if cold_requested {
                anyhow::ensure!(fixed == Some(frames) && cold_fences.len() == frames,
                    "cold camera bank frame count does not match the fixed shot");
            }
            terrain_receivers = self.renderer.read_terrain_receivers(self.ctx, frames)?;
            Ok((img, frames, converged, last, trace, meter_gap, scene_light))
        })();
        // Keep the final counter and candidate copies on the same GPU turn as the shot.
        let fig = (res.is_ok() && capture_fig).then(|| fig_shot_json(self));
        let lens_depth = (res.is_ok() && face_depth).then(|| {
            match super::depth_probe::read(self.ctx, self.renderer, &self.targets.depth, cam) {
                Ok(depth) => centre_depth(&depth),
                Err(e) => json!({"unavailable":e.to_string()}),
            }
        });
        if face_depth {
            self.renderer.set_keep_depth(false);
        }
        let rel = eo_render::gpu_turn::release_shared(&self.ctx.device);
        let (img, frames, converged, last, trace, meter_gap, scene_light) = res?;
        rel?;
        img.write(png)?;
        let mut receipt = json!({
            "scene_light": scene_light,
            "city_bin_draw": city_bin_draw,
            "virtual_texturing": self.renderer.cc0.virtual_report(),
            "meter_gap_ev": meter_gap,
            "frames": frames, "fixed_frames": fixed, "converged": converged.is_some(), "by": converged, "rms_8bit": last.0, "share_over_8_levels": last.1,
            "trace_frame_rms_share": trace.iter().map(|t| json!([t.0, (t.1 * 1e3).round() / 1e3, (t.2 * 1e6).round() / 1e6])).collect::<Vec<_>>(),
            "rule": format!("two frames {TAA_STEP} apart (one jitter cycle) under {TAA_RMS} RMS (8-bit), or the last three such differences within {} % of their mean RMS and half of their mean share of channels more than 8 levels apart; at least {TAA_MIN_FRAMES} and at most {frame_limit} frames, the camera still", TAA_STATIONARY * 100.0),
        });
        if let Some(history) = path_receipt {
            receipt["path_trace"] = history;
        }
        if let Some(depth) = lens_depth {
            receipt["face_centre_depth"] = depth;
        }
        if let Some(field) = water_gi {
            receipt["water_gi"] = field;
        }
        if let Some(terrain) = terrain_receivers {
            receipt["terrain_receivers"] = terrain;
        }
        if let Some(ppr) = water_ppr {
            receipt["water_ppr"] = ppr;
        }
        if let Some(car) = car_receipt {
            receipt["car_receiver"] = car;
        }
        if let Some(people) = people_receipt {
            receipt["people_receiver"] = people;
        }
        if let Some(skin) = skin_receipt {
            receipt["portrait_skin"] = skin;
        }
        if let Some(reset) = cold_reset {
            receipt["camera_bank_cold_start"] = json!({
                "schema": "shot-camera-bank-cold-v1",
                "reset": reset,
                "frames": frames,
                "feedback": cold_fences,
                "reset_ms": cold_reset_ms,
                "feedback_wait_ms": cold_fence_ms,
            });
        }
        if let Some(gpu) = crowd_gpu {
            receipt["crowd_gpu"] = gpu;
        }
        if let Some(atlas) = atlas_receipt {
            receipt["local_shadow_atlas"] = atlas;
        }
        if let Some(di) = di_receipt {
            receipt["restir_inputs"] = di;
        }
        if let Some(lumen) = lumen_receipt {
            receipt["lumen_evidence"] = lumen;
        }
        if let Some(feed) = forward_feed {
            receipt["forward_feed_for_next_frame"] = feed;
        }
        // Replan only the requested SF sources once, after the winning draw.
        // Give that same mapping to the CPU decoder and the shot sidecar.
        let sources = probe.then(|| {
            crate::cluster_scene::coverage::city_building_probe(self.world, self.models)
        }).flatten();
        if let Some(sample) = sample {
            receipt["city_probe"] = match sources.as_ref() {
                Some(rows) => sample.report_for_kit(cam, frames as u64, rows),
                None => sample.report(),
            };
        }
        if pages || clusters.is_some() || grass {
            let bounds = city.zip(shot_city_counts(self.renderer))
                .and_then(|(start, end)| shot_city_receipt(&start, &end));
            receipt["feedback"] = json!({
                "batch_limit": feedback.limit, "waits_before_draw": feedback.waits,
                "grass_feedback": grass,
                "cluster_missed_copies": clusters.zip(missed).map(|(c, start)| c.stats().missed_copies - start),
                "city_bound_sums": bounds,
            });
        }
        let mut shadows = self.renderer.virtual_shadow_stats();
        shadows["shot"] = page_start.as_ref().and_then(|start| shot_shadow_changes(start, &shadows["totals"]))
            .unwrap_or(Value::Null);
        receipt["feedback"]["virtual_shadow_maps"] = shadows;
        Ok((receipt, fig, sources))
    }
}

/// RMS difference of two RGBA8 images over RGB (8-bit levels), and the share of channels more than 8 levels apart.
fn difference(a: &[u8], b: &[u8]) -> (f64, f64) {
    let (mut sum, mut over, mut n) = (0f64, 0usize, 0usize);
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for k in 0..3 {
            let d = pa[k] as f64 - pb[k] as f64;
            sum += d * d;
            over += (d.abs() > 8.0) as usize;
            n += 1;
        }
    }
    ((sum / n.max(1) as f64).sqrt(), over as f64 / n.max(1) as f64)
}

/// The building whose footprint holds `eye` below its top, if any (a pose
/// that stands inside a building sees its back faces).
pub fn inside_building(world: &World, eye: Vec3) -> Option<Value> {
    for b in &world.city.buildings {
        let Some(first) = b.ring.first() else { continue };
        let (mut mn, mut mx) = (*first, *first);
        for p in &b.ring {
            mn = [mn[0].min(p[0]), mn[1].min(p[1])];
            mx = [mx[0].max(p[0]), mx[1].max(p[1])];
        }
        if eye.x < mn[0] || eye.x > mx[0] || eye.z < mn[1] || eye.z > mx[1] {
            continue;
        }
        let mut inside = false;
        let n = b.ring.len();
        for i in 0..n {
            let (p, q) = (b.ring[i], b.ring[(i + n - 1) % n]);
            if (p[1] > eye.z) != (q[1] > eye.z) && eye.x < (q[0] - p[0]) * (eye.z - p[1]) / (q[1] - p[1]) + p[0] {
                inside = !inside;
            }
        }
        if !inside {
            continue;
        }
        let base = world.elevation.ground(((mn[0] + mx[0]) * 0.5) as f64, ((mn[1] + mx[1]) * 0.5) as f64) as f32;
        if eye.y < base + b.height + 0.5 {
            return Some(json!({ "building": b.id, "height_m": b.height, "top_y": base + b.height }));
        }
    }
    None
}

/// SHA-256 of the file at this process's executable path, read once per process (the binary is
/// some 110 MB) at the first manifest; None where it cannot be read. It is the file at that
/// path then: a rebuild over the path while this process runs is what it names, so pairs are
/// taken from a pinned copy.
fn exe_sha256() -> Option<&'static str> {
    static HASH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    HASH.get_or_init(|| {
        let bytes = std::fs::read(std::env::current_exe().ok()?).ok()?;
        Some(eo_assets::glb::sha256_hex(&bytes))
    })
    .as_deref()
}

/// The build, read once: the commit it was built from, the checkout's state now, and every
/// data table read at run time with its digest and the copy it came from (eo-data `tables`:
/// "checkout", or "built-in" with `--no-live-data` or outside the build folder;
/// `builtin_sha256` only where the checkout's file differs from the binary's copy).
/// `exe_sha256` tells two builds of one changed checkout apart, which `commit` cannot.
pub fn build_json(repo: &Path) -> Value {
    let git = |a: &[&str]| -> Option<String> {
        let o = std::process::Command::new("git").arg("-C").arg(repo).args(a).output().ok()?;
        o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    json!({
        "commit": env!("EO_BUILD_COMMIT"),
        "exe_sha256": exe_sha256(),
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "checkout_commit": git(&["rev-parse", "HEAD"]),
        "checkout_changed_tracked_files": git(&["status", "--porcelain", "--untracked-files=no"]).map(|s| s.lines().filter(|l| !l.trim().is_empty()).count()),
        "tables": eo_data::tables::report().iter().map(|r| json!({ "path": r.path, "copy": r.origin.name(), "sha256": r.sha256, "builtin_sha256": r.builtin_sha256 })).collect::<Vec<_>>(),
    })
}

/// Every switch: the resolved arguments, the ground-plan factors, the far
/// layer's options and the environment switches (`EO_*`).
pub fn switches_json(args: &Args) -> Value {
    use eo_data::groundscale as gs;
    let env: std::collections::BTreeMap<String, String> = std::env::vars().filter(|(k, _)| k.starts_with("EO_")).collect();
    json!({
        "ground_plan_scale": gs::scale(), "ground_plan_scale_source": gs::source(),
        "height_scale": gs::height_scale(), "height_scale_source": gs::height_source(),
        "low_camera": gs::low_camera(), "people_scale": gs::people(), "vehicle_scale": gs::vehicles(),
        "models": args.models, "kit": args.kit, "streets": args.streets, "terrain_lod": args.terrain_lod,
        "props": args.props, "agents": args.agents, "water_life": args.water_life, "beach_life": args.beach_life, "agent_density": args.agent_density, "people_motions": args.people_motions,
        "landmarks": args.landmarks, "landmarks2": args.landmarks2, "msaa": args.msaa, "far_m": args.far,
        "play_look": args.play_globals.is_some(),
        "look_digest": look_digest(args),
        "npc_behavior": args.npc.behavior,
        "npc_llm_mind": args.npc.llm_mind,
        "npc_live_motion": args.npc.live_motion,
        "npc_voice": args.npc.voice,
        "npc_realism": args.npc.realism,
        "npc_stories": args.npc.stories,
        "npc_raw_dialogue": args.npc.raw_dialogue,
        "npc_living": args.npc.behavior && args.npc.live_motion && args.npc.voice && args.npc.realism && args.npc.stories,
        "adaptive_glass": args.look.glass_rt && eo_render::rt_reflect::adaptive_glass_from_args(),
        "glass_reproject": args.look.glass_rt && eo_render::rt_reflect::glass_reproject_from_args(),
        "look": format!("{:?}", args.look),
        "props2": format!("{:?}", args.props2),
        "perf": format!("{:?}", args.perf),
        "far_layer": format!("{:?}", eo_render::hlod::HlodOptions::from_env()),
        "args": format!("{args:?}"),
        "environment": env,
    })
}

/// SHA-256 of everything in `args` that decides what is drawn: the look, the
/// world and kill switches, the tier and the play look's statics, with the
/// run's own size, output, timing, hour, far plane and thread counts left out
/// (each shot gives its own hour and far plane). Two captures with equal
/// digests were drawn with the same switch set, so the critic tools can refuse
/// a frame that was not (native/tools/critic).
pub fn look_digest(args: &Args) -> String {
    let mut a = args.clone();
    a.bench = false;
    a.capture = false;
    a.check_budget = false;
    a.vsync = false;
    a.no_cache = false;
    a.frames = 0;
    a.warmup = 0;
    a.drive_frames = 0;
    a.width = 0;
    a.height = 0;
    a.far = 0.0;
    a.time_of_day = 0.0;
    a.budget_ms = None;
    a.out_dir = None;
    a.label = None;
    a.cache_dir = None;
    a.segments = None;
    a.stream_threads = 0;
    a.kit_threads = 0;
    a.split_finish = false; // (`--split-finish`) the frame's CPU finish, not its look
    // These shader switches are read by eo-render, outside Args. Keep the
    // original digest when both are off, even on a build with no glass RT.
    let mut input = format!("{a:?}");
    if a.look.glass_rt && eo_render::rt_reflect::adaptive_glass_from_args() {
        input.push_str(" --adaptive-glass");
    }
    if a.look.glass_rt && eo_render::rt_reflect::glass_reproject_from_args() {
        input.push_str(" --glass-reproject");
    }
    eo_assets::glb::sha256_hex(input.as_bytes())
}

/// What every manifest of a run shares.
pub fn common_json(io: &Io, mode: &str) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("mode".into(), json!(mode));
    m.insert("build".into(), build_json(&io.world.paths.repo_root));
    m.insert("look_debug".into(), json!(std::env::var("EO_LOOK_DEBUG").or_else(|_| std::env::var("EO_AO_DEBUG")).ok()));
    m.insert("command_line".into(), json!(std::env::args().collect::<Vec<_>>()));
    m.insert("width".into(), json!(io.color.width()));
    m.insert("height".into(), json!(io.color.height()));
    // Runtime state for the near city shader. Does not attest a particular pixel.
    m.insert("wall_materials".into(), json!({
        "kit_wall_datum": eo_render::pbr_pipeline::kit_wall_datum(),
        "trim_sheets": eo_render::pbr_pipeline::trim_sheets(),
        "decals_by_cause": eo_render::pbr_pipeline::decals_by_cause(),
        "age_model": eo_render::pbr_pipeline::age_model(),
        "facade_patina": io.renderer.look.compiled_features().facade_patina,
        "detail_layer": eo_render::pbr_pipeline::detail_layer(),
        "cc0_run_bits": io.renderer.cc0.run_bits(),
    }));
    m.insert("switches".into(), switches_json(io.args));
    // Which water and wet-ground paths this run asked for, so a capture can show they were on.
    m.insert("water".into(), json!({
        "features": io.renderer.look.options.water_features,
        "parts_off": io.renderer.look.options.water_parts_off,
        "transport": eo_water::transport::enabled(),
        "real_tide": eo_water::tide::on(),
        "tide_frames": eo_water::tide::frames(),
        "sea_clarity": eo_render::water::uw_fx_on(eo_render::water::UW_FX_SEA_CLARITY),
        "quay_fill": crate::quay_fill(),
        "standing_water": eo_render::pbr_pipeline::standing_water(),
        "clean_puddles": eo_render::pbr_pipeline::clean_puddles(),
        "puddle_shore": eo_render::pbr_pipeline::puddle_shore(),
        "wet_optics": eo_render::pbr_pipeline::wet_optics(),
        "still_water": eo_render::still_water::on(),
        "lit_rain": eo_render::lit_rain::on(),
        "long_reflections": eo_render::long_reflections::on(),
        "rain_beads": eo_render::rain_beads::on(),
        "water_line": eo_render::water_line::on(),
    }));
    // (`--camera-colour`) whether the camera's colour rendering drew this run, and its values.
    m.insert("camera_colour".into(), eo_render::camera_colour::record());
    // (`--camera-curve`) whether the display tone curve drew this run, and its values.
    m.insert("camera_curve".into(), eo_render::camera_curve::record());
    m.insert("optics".into(), super::optics_json(&io.args.look, io.renderer.rt_reflect().is_some(), None));
    if mode != "shots" {
        capture_stats(io, &mut m);
    }
    m
}

// The batch header is written before the first camera settles. Only read draw
// counters after the captured frame has finished and its feedback has arrived.
fn capture_stats(io: &Io, m: &mut Map<String, Value>) {
    // Query the same installed paths as the live inspector, after this
    // camera has drawn. These describe residency, not per-pixel coverage.
    let r = io.renderer;
    m.insert("terrain_visibility".into(), r.ambient.terrain_status(r));
    m.insert("software_vehicles".into(), r.ambient.software_status(r));
    m.insert("lumen_denoiser".into(), r.reflection_filter_status());
    let rows = io.renderer.cluster_draw.as_ref().and_then(|draw| draw.capture_materials(io.ctx));
    if let Some(mut c) = crate::cluster_scene::stats(io.renderer) {
        if let Some(rows) = rows {
            rows.attach(&mut c);
        }
        m.insert("cluster_geometry".into(), c);
    }
    if let Some(c) = io.renderer.city_clusters_status() {
        m.insert("city_clusters".into(), c); // (`--city-clusters`) what it drew, not only that it was asked for
    }
    if let Some(c) = io.renderer.radiance_cache() {
        m.insert("radiance_cache".into(), c.stats().json(c.target_bytes()));
    }
    if let Some(p) = io.renderer.rt_path_trace() {
        m.insert("rt_path_trace".into(), p.stats().json());
    }
    if let Some(sh) = io.renderer.rt_sharc() {
        m.insert("rt_sharc".into(), sh.stats().json());
    }
    if let Some(di) = io.renderer.rt_restir_di() {
        m.insert("rt_restir_di".into(), di.stats().json());
    }
}

/// Compare the posed registration to the six published raster producers. Only a
/// verified GPU receipt can attest to the owner, even when CPU pose stamps agree.
fn fig_rt_receipt(s: eo_render::rt_scene::PosedFigStats, n: &Value, brick: &Value) -> Value {
    let same_pose_stamp = s.frame_serial != 0 && s.deformation_key != 0
        && n["frame"] == s.frame_serial && n["pose"] == s.deformation_key;
    let same_objects = n["objects"].as_array().is_some_and(|objects| {
        objects.len() == s.scene_ids.len() && objects.iter().enumerate().all(|(i, o)| {
            let id = s.scene_ids[i];
            id != u32::MAX && !s.scene_ids[..i].contains(&id)
                && o[0] == i as u32 && o[1] == id && o[2] == s.materials[i]
        })
    });
    // The GPU marker stores slot + 1 in the low 31 bits. Bit 31 requests refinement.
    let owner = brick["owner"].as_u64().and_then(|v| u32::try_from(v).ok())
        .and_then(|v| (v & 0x7fff_ffff).checked_sub(1));
    let same_owner = owner.is_some() && owner == s.owner;
    let matches = s.active && s.pending == 0 && same_pose_stamp && same_owner && same_objects
        && brick["error"] == 0 && brick["frame"] == s.frame_serial && brick["pose"] == s.deformation_key;
    json!({
        "active": s.active, "generation": s.generation, "pending": s.pending, "owner": s.owner,
        "groups": s.groups, "triangles": s.triangles, "frame_serial": s.frame_serial,
        "deformation_key": s.deformation_key, "materials": s.materials, "scene_ids": s.scene_ids, "faces": s.faces,
        "same_pose_stamp": same_pose_stamp, "same_owner": same_owner, "same_objects": same_objects,
        "matches_raster_frame": matches,
    })
}

/// File-based stills only, after the final frame. A brick command counts
/// issued work. Neither its points nor TLAS membership measures visible pixels.
fn fig_shot_json(io: &Io) -> Value {
    let mut out = json!({
        "requested": true, "trace_requested": io.args.props2.fig_trace,
        "visible_normals_requested": io.args.props2.fig_visible_normals,
        "scope": "Final still frame. Points are candidates. Indirect counts report issued point instances. Depth and visibility were not measured."
    });
    fig_brick_receipt(io, &mut out);
    if let Some(s) = io.renderer.rt_scene().and_then(|scene| scene.posed_fig_stats()) {
        out["posed_rt"] = fig_rt_receipt(s, &out["diagnostics"]["nanite"], &out["brick"]);
    }
    out
}

fn fig_brick_receipt(io: &Io, out: &mut Value) {
    let Some(props) = io.renderer.props.get() else {
        out["diagnostics"] = json!({"admitted": false});
        out["brick_skipped"] = json!("props unavailable");
        return;
    };
    out["diagnostics"] = props.fig_diagnostics();
    if out["diagnostics"]["admitted"] != true {
        out["brick_skipped"] = json!("fig assembly not admitted");
        return;
    }
    let n = &out["diagnostics"]["nanite"];
    let (frame, pose) = (n["frame"].as_u64(), n["pose"].as_u64());
    let current = props.enabled() && props.high_water() > 0
        && frame.is_some_and(|f| f > 0) && pose.is_some_and(|k| k > 0)
        && n["published_runs"].as_u64().is_some_and(|r| r > 0)
        && n["views"].as_array().is_some_and(|v| v.len() == 2);
    if !current {
        out["brick_skipped"] = json!("no current published brick views");
        return;
    }
    // File captures copy the 16 counters and 12 indirect trailer words
    // together with the frame stamp, even for an oversized pair. Only the
    // 32-word candidate records count toward the one MiB payload cap.
    match props.fig_brick_capture(io.ctx, 8192) {
        Ok(capture) => record_fig_capture(out, capture, frame, pose),
        Err(e) => out["brick_error"] = json!(format!("commands: {e:#}")),
    }
}

fn record_fig_capture(
    out: &mut Value,
    capture: eo_render::props::FigBrickCapture,
    frame: Option<u64>,
    pose: Option<u64>,
) {
    let v = capture.counters;
    if v["frame"].as_u64() != frame || v["pose"].as_u64() != pose {
        out["brick_error"] = json!("brick commands disagree with final frame");
        return;
    }
    // Preserve the distinction between an indirect command and verified
    // sample identities. Only the full receipt can establish a trace match.
    if v["error"] != 0 {
        out["brick_error"] = json!(format!("GPU error {}", v["error"]));
    } else {
        match capture.payload {
            Some(Err(e)) => out["brick_error"] = json!(format!("{e:#}")),
            _ if v["owner"] == 0 => out["brick_skipped"] = json!("no selected resident owner"),
            None => out["brick_skipped"] = json!("candidate readback exceeds 1 MiB"),
            Some(Ok(b)) if ["frame", "pose", "owner", "error", "points", "cuts", "indirect"]
                .iter().all(|&key| b[key] == v[key]) => out["brick"] = b,
            Some(Ok(_)) => out["brick_error"] = json!("brick receipt disagrees with final frame"),
        }
    }
    out["brick_counters"] = v;
}

/// Each traced pass's frame counters now: the frames it encoded, the frames it traced and, for
/// the reflections, the frames their glass pass traced (in order the reflections, the diffuse
/// light, the sun shadows, the path tracer; zeros for a pass the renderer did not make).
fn rt_frame_counts(r: &Renderer) -> [[u64; 3]; 4] {
    [
        r.rt_reflect().map_or([0; 3], |p| {
            let s = p.stats();
            [s.frames, s.traced_frames, s.glass_frames]
        }),
        r.rt_gi().map_or([0; 3], |p| {
            let s = p.stats();
            [s.frames, s.traced_frames, 0]
        }),
        r.rt_shadow().map_or([0; 3], |p| {
            let s = p.stats();
            [s.frames, s.traced_frames, 0]
        }),
        r.rt_path_trace().map_or([0; 3], |p| {
            let s = p.stats();
            [s.frames, s.traced_frames, 0]
        }),
    ]
}

/// The traced passes in a shot's sidecar: the run's totals as the bench reports them
/// (`quality::rt_json`) and, under `shot`, what each pass did in this shot's own frames (since
/// `before`, read just before them). `optics.rt_reflect.live` only says the pass was made: one
/// that idles (a multisampled depth, a traced scene not yet live) encodes its frames and
/// traces none of them.
fn rt_shot_json(io: &Io, before: [[u64; 3]; 4]) -> Value {
    let now = rt_frame_counts(io.renderer);
    let pass = |i: usize| json!({ "frames": now[i][0].saturating_sub(before[i][0]), "traced_frames": now[i][1].saturating_sub(before[i][1]) });
    let mut reflect = pass(0);
    reflect["glass_frames"] = json!(now[0][2].saturating_sub(before[0][2]));
    // the glass pass offers its target only while the last frame traced it (rt_reflect.rs `glass_view`)
    reflect["glass_traced_last_frame"] = json!(io.renderer.rt_reflect().is_some_and(|p| p.glass_view().is_some()));
    let mut v = crate::quality::rt_json(io.args, io.renderer);
    v["shot"] = json!({ "reflect": reflect, "gi": pass(1), "shadows": pass(2), "path_trace": pass(3) });
    v
}

pub(super) fn weather_name(w: WeatherMode) -> String {
    match w {
        WeatherMode::Preset(k) => k.name().to_string(),
        WeatherMode::Schedule => "schedule".to_string(),
    }
}

/// The world clock for the sky and the live calendar together (eo-look
/// `sun::set_calendar_clock`; in live play the renderer's weather tells the
/// calendar, eo-render sky.rs `weather_of`).
fn set_world_clock(renderer: &eo_render::Renderer, world_s: f64, dt: f64) {
    renderer.look.sky.set_clock(world_s, dt);
    eo_look::sun::set_calendar_clock(world_s);
}

/// Place the sun on the shot's `day_of_year` (the game's date without it, or
/// with `--no-photo-date`; the live calendar's at the shot's clock with
/// `"calendar": "live"`), hold its clear-day `sky` and `sky_oktas` (drawn from
/// the day without them) and its `game_day`. True when what the look frame's
/// sky depends on changed (the date, the clear sky in force, its mix and
/// amount, eo-sky `clouds::sky_key`): the look frame (and the decks with it)
/// is then stale even at an unchanged hour (eo-render look.rs rebuilds on an
/// hour or weather change only).
fn set_day_and_sky(shot: &Shot, renderer: &eo_render::Renderer) -> bool {
    let key = |w: &eo_sky::WeatherState| (eo_sky::clouds::sky_state_for(w), eo_sky::clouds::game_day_of(w), eo_sky::clouds::sky_key(w));
    let before = key(&renderer.look.sky.weather());
    if shot.info.get("calendar").and_then(Value::as_str) == Some("live") {
        eo_look::sun::release_day();
    } else {
        let day = shot.info.get("day_of_year").and_then(Value::as_f64).filter(|_| eo_look::features::daylight().photo_date);
        eo_look::sun::set_day_of_year(day.unwrap_or(eo_look::sun::DAY_OF_YEAR));
    }
    eo_sky::clouds::set_sky_state(shot.info.get("sky_state_input").and_then(Value::as_str).and_then(eo_sky::clouds::SkyState::parse));
    eo_sky::clouds::set_sky_oktas(shot.info.get("sky_oktas").and_then(Value::as_f64));
    eo_sky::clouds::set_game_day(shot.info.get("game_day").and_then(Value::as_u64).map(|d| d as u32));
    before != key(&renderer.look.sky.weather())
}

/// `set_day_and_sky` from the values themselves (a clip's, clip.rs): the sun
/// on `day` (the game's date without it, or with `--no-photo-date`), the
/// clear-day `sky` and `game_day` held. True when the sun's date or the clear
/// sky in force changed (the caller makes the look frame again).
pub fn apply_day_and_sky(day: Option<f64>, sky: Option<eo_sky::clouds::SkyState>, game_day: Option<u32>, w: &eo_sky::WeatherState) -> bool {
    let before = (eo_look::sun::day_of_year(), eo_sky::clouds::sky_state_for(w), eo_sky::clouds::game_day_of(w));
    let day = day.filter(|_| eo_look::features::daylight().photo_date);
    eo_look::sun::set_day_of_year(day.unwrap_or(eo_look::sun::DAY_OF_YEAR));
    eo_sky::clouds::set_sky_state(sky);
    eo_sky::clouds::set_game_day(game_day);
    before != (eo_look::sun::day_of_year(), eo_sky::clouds::sky_state_for(w), eo_sky::clouds::game_day_of(w))
}

/// The shot's sun, its clear-day sky and the daylight's light on the four
/// compass faces, the top and the underside, by source (look units, before
/// shadow, occlusion and the material; eo-look `phys::Daylight::face_split`):
/// the sun's beam, the sky's and the ground's diffuse light. The specular and
/// the scene's bounce are drawn on the GPU and not split here.
/// (plan LI0, LI1) the light-truth switches, the ledger's coverage and the sun drawn, beside
/// the old series's sun at the same day and hour (what `--real-sun` moved).
fn light_truth_json(hour: f64) -> Value {
    let t = eo_look::light_truth::light_truth();
    let (gated, open) = eo_look::light_truth::true_dark_coverage();
    let day = eo_look::sun::day_of_year();
    let s = eo_look::sun::sun_direction(hour);
    let site = eo_look::ephemeris::site();
    let o = eo_look::sun::real_sun_at(t.sun_year, day, hour);
    // (`--one-lux-scale`) the emitters' units per lux at the drawn sun, over the daylight's
    let nk = eo_sky::night_photometry::lamp_units_per_lux(s.altitude_deg);
    let ek = if t.one_lux_scale { eo_sky::night_photometry::emitter_units_per_lux(nk, eo_sky::night::lamps_on(s.altitude_deg)) } else { nk };
    let emitter_over_day = ek * eo_sky::photometry::lux_per_unit();
    json!({
        "true_dark": t.true_dark,
        "luminance_view": t.luminance_view,
        "one_lux_scale": t.one_lux_scale,
        "canopy_shade": t.canopy_shade,
        "palm_leaf_light": t.palm_leaf_light,
        "canopy_crown_opacity": eo_render::canopy::crown_opacity(),
        "canopy_palms": crate::props::canopy_feed::palm_count(),
        // (`--canopy-shade`) the park survey's crowns kept and its palms left out; the crowns
        // in the map's last raster by source (tree props, corridor palms, park survey)
        "canopy_park": crate::props::canopy_feed::park_count(),
        "canopy_in_map": crate::props::canopy_feed::in_map(),
        "lamp_units_per_lux_night_over_day": eo_sky::night::lamp_units_per_lux() * eo_sky::photometry::lux_per_unit(),
        "emitter_units_per_lux_over_day": emitter_over_day,
        "ledger_open_rows": open,
        "ledger_rows_gated": gated,
        "real_sun": t.real_sun,
        "sun_year": t.sun_year,
        "day_of_year": day,
        "sun_drawn": { "azimuth_deg": s.azimuth_deg, "altitude_deg": s.altitude_deg },
        "sun_ephemeris": { "azimuth_deg": o.azimuth_deg, "altitude_deg": o.altitude_deg, "utc_offset_h": site.utc_offset_h(t.sun_year, day, hour) },
    })
}

fn daylight_json(hour: f64, eye: Vec3, renderer: &eo_render::Renderer) -> Value {
    let sun = eo_look::sun::sun_direction(hour);
    let w = renderer.look.sky.weather();
    let mut v = json!({
        "day_of_year": eo_look::sun::day_of_year(),
        "sun_altitude_deg": sun.altitude_deg,
        "sun_azimuth_deg": sun.azimuth_deg,
        "game_day": eo_sky::clouds::game_day_of(&w),
        "clear_sky_state": eo_sky::clouds::sky_state_for(&w).name(),
        "clear_weight": eo_sky::clouds::clear_weight(w.profile.overcast),
        "world_clock_s": w.clock_s,
        "season_dryness": eo_look::season::current(),
        "sky_mix": format!("{:?}", eo_sky::clouds::sky_mix(&w)),
        "sky_date_features": format!("{:?}", eo_look::season::features()),
        "features": format!("{:?}", eo_look::features::daylight()),
    });
    if let Some(t) = renderer.look.sky_terms() {
        let d = t.decks;
        v["decks"] = json!({ "low_coverage": d.coverage, "high_alt_m": d.high_alt_m, "high_opacity": d.high_opacity, "cirrus_alt_m": d.cirrus().alt_m, "cirrus_amount": d.cirrus().opacity });
    }
    if let Some(d) = eo_look::phys::last_daylight() {
        let r = |c: [f64; 3]| [c[0], c[1], c[2]].map(|x| (x * 1e5).round() / 1e5);
        let faces = [("north", [0.0, 0.0, -1.0]), ("east", [1.0, 0.0, 0.0]), ("south", [0.0, 0.0, 1.0]), ("west", [-1.0, 0.0, 0.0]), ("up", [0.0, 1.0, 0.0]), ("down", [0.0, -1.0, 0.0])];
        let mut split = Map::new();
        for (name, n) in faces {
            let f = d.face_split(n);
            let y = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            split.insert(name.into(), json!({ "sun": r(f.sun), "sky": r(f.sky), "ground": r(f.ground), "luminance": { "sun": y(f.sun), "sky": y(f.sky), "ground": y(f.ground) } }));
        }
        v["ground_albedo"] = json!(r(d.ground));
        v["ground_albedo_at_eye"] = json!(r(eo_look::phys::ground_albedo_at([eye.x as f64, eye.y as f64, eye.z as f64])));
        // (`--sky-ground-light`) the ground under the air its tables were made with ([0; 3] without it)
        v["air_ground_albedo"] = json!(r(d.ground_light()));
        v["weight"] = json!(d.weight);
        v["face_light"] = Value::Object(split);
        v["face_light_note"] = json!("the last physical daylight the renderer made (look units, irradiance on the face before shadow, occlusion and material); the specular and the scene's bounce are drawn on the GPU and not split here");
    }
    v
}

/// Sample the final scene depth at the camera aim. The nearest surface may
/// belong to a prop, a vehicle or another walker. Depth alone gives no ID.
fn centre_depth(depth: &super::depth_probe::Depth) -> Value {
    let x = i64::from(depth.w / 2);
    let y = i64::from(depth.h / 2);
    let metres = depth.view_z(x, y).filter(|z| z.is_finite());
    json!({"pixel":[x,y],"size":[depth.w,depth.h],"surface_view_z_m":metres})
}

/// Only the installed model's current walker can be the portrait subject.
/// An extra instance of the model without a simulation owner is ineligible.
fn portrait_walker(
    model: Option<u32>,
    people: &mut Vec<(usize, &GpuAgent, Option<crate::agents::CaptureNpcMeta>)>,
    slots: &[eo_agents::feed::WalkerSlot],
    within: f32,
) -> Result<u64> {
    let model = model.context("portrait framing requires an installed actor")?;
    people.retain(|(index, a, _)| a.model == model && slots.iter().any(|s| s.index == *index));
    anyhow::ensure!(!people.is_empty(), "no outdoor portrait walker within {within} m");
    anyhow::ensure!(people.len() == 1, "multiple walkers use the installed portrait model");
    let mut owners = slots.iter().filter(|s| s.index == people[0].0);
    let owner = owners.next().context("missing portrait walker slot")?;
    anyhow::ensure!(owners.next().is_none(), "ambiguous portrait walker slot");
    Ok(owner.id)
}

/// Match the simulation key, including the region. An instance index can
/// change on the camera repost and several walkers may wear the same mesh.
fn street_walker_index(slots: &[eo_agents::feed::WalkerSlot], key: u64) -> Result<usize> {
    let mut matches = slots.iter().filter(|s| s.id == key);
    let index = matches.next().with_context(|| format!("missing street walker {key}"))?.index;
    anyhow::ensure!(matches.next().is_none() && slots.iter().filter(|s| s.index == index).count() == 1,
        "ambiguous street walker {key}");
    Ok(index)
}

fn follows_portrait_eyes(spec: &Value) -> Result<bool> {
    let Some(v) = spec.get("follow_eyes") else { return Ok(false) };
    let follow = v.as_bool().context("follow_eyes must be a boolean")?;
    anyhow::ensure!(!follow || (spec["npc"] == "portrait" && spec.get("aim_height_m").is_none()),
        "follow_eyes requires a portrait without an explicit aim_height_m");
    Ok(follow)
}

/// The initial shot promotes the framed person to a nearby live slot.
/// Use the uploaded skin transforms after that change. Keep the camera
/// at the unobstructed position selected in the world.
fn framed_eyes(io: &Io, framed: &Value) -> Result<(Vec3, Vec3)> {
    let key = framed["walker_id"].as_u64().context("missing portrait subject")?;
    let model = u32::try_from(framed["model"].as_u64().context("missing fitted model")?)?;
    let index = street_walker_index(io.agents.capture_walker_slots(), key)?;
    let lib = io.agents.lib.as_deref().context("missing agent library")?;
    let base = lib.meta.hero_models.iter().find(|h| h.model == model).context("missing live model")?.base_vertex;
    let bind = lib.meta.metahuman_actor.as_ref().and_then(|c| c.actor_bind(model)).context("missing actor bind")?;
    io.renderer.agents.get().and_then(|people| people.hero())
        .and_then(|hero| hero.uploaded_face_frame(model, base, index, bind))
        .with_context(|| format!("missing live face for walker {key}, model {model}"))
}

fn portrait_aim_height(spec: &Value, default: f32, crown_m: f32) -> Result<f32> {
    let Some(aim) = spec.get("aim_height_m") else { return Ok(default) };
    let metres = aim.as_f64().filter(|m| m.is_finite()).context("portrait aim_height_m must be finite")?;
    Ok(metres.clamp(0.0, f64::from(crown_m)) as f32)
}

/// Test the finite, eye-to-face segment in the local frame of a nearby
/// obstacle. A ray can start inside a body or run parallel to a box face.
fn face_segment_hits(eye: Vec3, aim: Vec3, lo: Vec3, hi: Vec3) -> bool {
    let mut enter = 0.0f32;
    let mut leave = 1.0f32;
    for axis in 0..3 {
        let delta = aim[axis] - eye[axis];
        if delta.abs() < f32::EPSILON {
            if eye[axis] < lo[axis] || eye[axis] > hi[axis] {
                return false;
            }
            continue;
        }
        let a = (lo[axis] - eye[axis]) / delta;
        let b = (hi[axis] - eye[axis]) / delta;
        enter = enter.max(a.min(b));
        leave = leave.min(a.max(b));
    }
    enter <= leave
}

/// An explicit face shot keeps its walker and tries the next camera angle
/// when another body fills the lens. Keep every instance in the simulation.
fn face_path_clear(
    lib: &eo_agents::library::Library,
    others: impl Iterator<Item = GpuAgent>,
    eye: Vec3,
    aim: Vec3,
    chassis: &mut std::collections::HashMap<u32, Option<(Vec3, Vec3)>>,
) -> bool {
    let reach = eye.distance(aim);
    for a in others {
        let Some(model) = lib.models.get(a.model as usize) else { continue };
        if a.scale <= 0.0 {
            continue;
        }
        let origin = Vec3::from(a.pos);
        let inverse = glam::Quat::from_array(a.rot).conjugate();
        let local = inverse * (eye - origin) / a.scale;
        if local.distance(Vec3::from(model.center)) > model.radius + reach / a.scale {
            continue;
        }
        let target = inverse * (aim - origin) / a.scale;
        let (lo, hi) = match model.class {
            eo_agents::CLASS_PERSON => {
                let radius = eo_agents::feed::BODY_RADIUS_M as f32;
                let top = eo_agents::rig::head(lib, &a)
                    .map_or(2.0 * model.center[1], |head| (head.crown.y - origin.y) / a.scale);
                (Vec3::new(-radius, 0.0, -radius), Vec3::new(radius, top, radius))
            }
            eo_agents::CLASS_VEHICLE => {
                let Some(bounds) = *chassis.entry(a.model)
                    .or_insert_with(|| lib.vehicle_chassis_bounds(a.model)) else { continue };
                bounds
            }
            _ => continue,
        };
        if face_segment_hits(local, target, lo, hi) {
            return false;
        }
    }
    true
}

fn portrait_slot(spec: &Value, mode: &str) -> Result<Option<usize>> {
    let Some(value) = spec.get("portrait_slot") else { return Ok(None) };
    anyhow::ensure!(mode == "portrait", "portrait_slot requires npc portrait");
    let n = value.as_u64().and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n < eo_agents::library::metahuman::MAX_NAMED_ACTORS)
        .context("portrait_slot must be a zero-based named cast index")?;
    Ok(Some(n))
}

/// Frame a simulated pedestrian or pair after placement. A portrait follows
/// a registered named role, defaulting to the first. A face can name the walker ID from a crowd capture.
/// Both accept an aim height independent of the camera's own height.
fn frame_npc(io: &mut Io, spec: &Value, cam: &mut Camera) -> Result<Value> {
    use eo_sim::output::SocialState;
    let mode = spec.get("npc").and_then(Value::as_str).unwrap_or("face");
    let requested = spec.get("walker_id").map(|v| v.as_u64().context("walker_id must be unsigned")).transpose()?;
    anyhow::ensure!(requested.is_none() || mode == "face", "walker_id requires npc face");
    let selected = portrait_slot(spec, mode)?;
    let Some(lib) = io.agents.lib.clone() else {
        anyhow::ensure!(mode != "portrait" && requested.is_none(), "portrait framing requires an agent library");
        return Ok(json!({ "found": false, "why": "no agent library" }));
    };
    let num = |k: &str, d: f32| spec.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32);
    let within = num("within_m", 60.0);
    let snap = io.agents.snapshot();
    let slots = io.agents.capture_walker_slots().to_vec();
    let meta = io.agents.capture_npc_meta().clone();
    let flat = |p: Vec3| Vec3::new(p.x, 0.0, p.z);
    let away = |p: Vec3| flat(p).distance(flat(cam.eye));

    // Build index -> CaptureNpcMeta lookup from walker_slots.
    let mut by_index: std::collections::HashMap<usize, crate::agents::CaptureNpcMeta> = std::collections::HashMap::new();
    for s in &slots {
        if let Some(&m) = meta.get(&s.id) {
            by_index.insert(s.index, m);
        }
    }

    let is_person = |a: &GpuAgent| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON);
    let is_chat = |st: SocialState| matches!(
        st,
        SocialState::ChatTalk
            | SocialState::ChatListen
            | SocialState::Greeting
            | SocialState::Laugh
            | SocialState::ArgueTalk
            | SocialState::ArgueListen
    );

    let mut people: Vec<(usize, &GpuAgent, Option<crate::agents::CaptureNpcMeta>)> = snap
        .iter()
        .enumerate()
        .filter(|(_, a)| is_person(a) && a.scale > 0.1 && away(Vec3::from(a.pos)) <= within)
        .filter(|(idx, _)| !by_index.get(idx).is_some_and(|m| m.interior))
        .map(|(idx, a)| (idx, a, by_index.get(&idx).copied()))
        .collect();

    let portrait_id = if mode == "portrait" {
        let model = lib.meta.metahuman_actor.as_ref()
            .and_then(|cast| cast.models.get(selected.unwrap_or(0)).copied());
        Some(portrait_walker(model, &mut people, &slots, within)?)
    } else if let Some(key) = requested {
        let index = street_walker_index(&slots, key)?;
        people.retain(|(i, _, _)| *i == index);
        anyhow::ensure!(people.len() == 1, "walker {key} is not an outdoor subject within {within} m");
        Some(key)
    } else {
        None
    };
    if people.is_empty() {
        return Ok(json!({ "npc": mode, "found": false, "why": format!("no outdoor pedestrian within {within} m") }));
    }

    let turns = [0.0f32, 20.0, -20.0, 45.0, -45.0, 75.0, -75.0, 110.0, -110.0, 150.0, -150.0, 180.0];

    if mode == "conversation" {
        let dist = num("distance_m", 2.9);
        let height = num("height_m", 1.55);
        let side = num("side_deg", 35.0).to_radians();

        // Rank candidate pairs: active social conversation pairs first, then close outdoor sidewalk pairs.
        let mut pairs: Vec<(u8, f32, Vec3, Vec3, Vec3)> = Vec::new();
        for i in 0..people.len() {
            let (_, a, ma) = people[i];
            let pa = Vec3::from(a.pos);
            for j in (i + 1)..people.len() {
                let (_, b, mb) = people[j];
                let pb = Vec3::from(b.pos);
                let sep = flat(pa).distance(flat(pb));
                if !(0.65..=4.2).contains(&sep) || (pa.y - pb.y).abs() > 0.6 {
                    continue;
                }
                let linked = ma.zip(mb).is_some_and(|(x, y)| {
                    (x.social_partner != eo_sim::output::ID_NONE && x.social_partner == y.citizen_id)
                        || (y.social_partner != eo_sim::output::ID_NONE && y.social_partner == x.citizen_id)
                });
                let social = ma.is_some_and(|m| is_chat(m.social_state) || m.is_speaking)
                    || mb.is_some_and(|m| is_chat(m.social_state) || m.is_speaking);
                let tier = if linked { 0 } else if social && sep <= 2.8 { 1 } else if sep <= 2.4 { 2 } else { 3 };
                let mid = (pa + pb) * 0.5;
                let axis = flat(pb - pa).normalize_or(Vec3::X);
                let perp = Vec3::new(-axis.z, 0.0, axis.x);
                pairs.push((tier, away(mid), mid, perp, pa));
            }
        }
        pairs.sort_by(|u, v| u.0.cmp(&v.0).then(u.1.total_cmp(&v.1)));
        if let Some((tier, _, mid, perp, _)) = pairs.first().copied() {
            let mut pick = None;
            let mut tried = 0;
            'pairs: for &(p_tier, _, p_mid, p_perp, _) in pairs.iter().take(12) {
                for &k in &[1.0f32, 1.35] {
                    for &t in &turns {
                        tried += 1;
                        let sd = side + t.to_radians();
                        let dir = glam::Quat::from_rotation_y(sd) * p_perp;
                        let eye = p_mid + dir * (dist * k) + Vec3::Y * height;
                        if crate::bench::eye_inside_building(eye).is_none() && crate::bench::ground_line_clear(eye, p_mid + Vec3::Y * 0.5) {
                            pick = Some((p_tier, p_mid, eye, sd, dist * k));
                            break 'pairs;
                        }
                    }
                }
            }
            let clear = pick.is_some();
            let (chosen_tier, target, eye, sd, ds) = pick.unwrap_or_else(|| {
                let eye = mid + glam::Quat::from_rotation_y(side) * perp * dist + Vec3::Y * height;
                (tier, mid, eye, side, dist)
            });
            let aim = target + Vec3::Y * 1.38;
            let d = (aim - eye).normalize();
            cam.eye = eye;
            cam.yaw = d.x.atan2(-d.z);
            cam.pitch = d.y.clamp(-1.0, 1.0).asin();
            return Ok(json!({
                "npc": "conversation", "found": true, "pair_tier": chosen_tier,
                "target": [target.x, target.y, target.z], "distance_m": ds, "height_m": height,
                "side_deg": sd.to_degrees(), "clear_view": clear, "tried": tried, "candidates": pairs.len()
            }));
        }
    }

    // `"face"` (or fallback when no pair exists): frame nearest speaking/chatting/outdoor pedestrian face at 3/4 portrait angle.
    let dist = num("distance_m", 1.25);
    let height = num("height_m", 1.56);
    let side = num("side_deg", 22.0).to_radians();
    let mut ranked: Vec<(u8, f32, &GpuAgent)> = people
        .iter()
        .map(|(_, a, m)| {
            let tier = if m.is_some_and(|x| x.is_speaking) {
                0
            } else if m.is_some_and(|x| is_chat(x.social_state)) {
                1
            } else {
                2
            };
            (tier, away(Vec3::from(a.pos)), *a)
        })
        .collect();
    ranked.sort_by(|u, v| u.0.cmp(&v.0).then(u.1.total_cmp(&v.1)));

    // Mesh IDs include vehicles and props. Height tables use person pool indices.
    let stature = |a: &GpuAgent| lib.meta.people_models.iter().position(|&model| model == a.model)
        .and_then(|i| lib.meta.family_heights.get(i)).map_or(1.75, |h| *h * a.scale);
    let head_height = |a: &GpuAgent| {
        let centre = eo_agents::rig::head(&lib, a).map(|h| h.centre.y - a.pos[1]);
        centre.filter(|h| h.is_finite() && *h > 0.).unwrap_or_else(|| stature(a) * 0.90)
    };
    let mut chassis = std::collections::HashMap::new();
    let mut pick = None;
    let mut tried = 0;
    'people: for (rank, &(tier, _, a)) in ranked.iter().take(16).enumerate() {
        let feet = Vec3::from(a.pos);
        let nose = glam::Quat::from_array(a.rot) * Vec3::Z;
        let nose = Vec3::new(nose.x, 0.0, nose.z).normalize_or(Vec3::Z);
        let head_h = head_height(a);
        for &k in &[1.0f32, 1.35] {
            for &t in &turns {
                tried += 1;
                let sd = side + t.to_radians();
                let eye = feet + glam::Quat::from_rotation_y(sd) * nose * (dist * k) + Vec3::Y * height.min(head_h + 0.08);
                if crate::bench::eye_inside_building(eye).is_some() || !crate::bench::ground_line_clear(eye, feet + Vec3::Y * 0.5) {
                    continue;
                }
                if portrait_id.is_some() {
                    if inside_building(io.world, eye).is_some() {
                        continue;
                    }
                    let aim = eo_agents::rig::head(&lib, a)
                        .map_or(feet + Vec3::Y * (head_h - 0.05), |head| head.centre);
                    let parked = io.props.parked_agents(Some(&lib), eye);
                    let others = snap.iter().filter(|other| !std::ptr::eq(*other, a))
                        .chain(parked.iter().filter(|car| !io.agents.hide_parked.iter()
                            .any(|p| Vec3::from(car.pos).distance(Vec3::from(*p)) < 0.05)));
                    if !face_path_clear(&lib, others.copied(), eye, aim, &mut chassis) {
                        continue;
                    }
                }
                pick = Some((rank, tier, feet, head_h, eye, sd, dist * k, a.model));
                break 'people;
            }
        }
    }
    let clear = pick.is_some();
    let (rank, tier, feet, head_h, eye, sd, ds, model) = pick.unwrap_or_else(|| {
        let (tier, _, a) = ranked[0];
        let feet = Vec3::from(a.pos);
        let nose = glam::Quat::from_array(a.rot) * Vec3::Z;
        let nose = Vec3::new(nose.x, 0.0, nose.z).normalize_or(Vec3::Z);
        let head_h = head_height(a);
        let eye = feet + glam::Quat::from_rotation_y(side) * nose * dist + Vec3::Y * height.min(head_h + 0.08);
        (0, tier, feet, head_h, eye, side, dist, a.model)
    });
    let mut aim_height = head_h - 0.05;
    if portrait_id.is_some() {
        let a = people[0].1;
        let head = eo_agents::rig::head(&lib, a);
        if let Some(h) = &head {
            aim_height = h.centre.y - feet.y;
        }
        let crown = head
            .map(|head| head.crown.y - feet.y)
            .filter(|height| height.is_finite() && *height > 0.0)
            .or_else(|| lib.meta.metahuman_actor.as_ref()?.stature_for(a.model).map(|h| h * a.scale))
            .unwrap_or_else(|| stature(a));
        aim_height = portrait_aim_height(spec, aim_height, crown)?;
    }
    let aim = feet + Vec3::Y * aim_height;
    let d = (aim - eye).normalize();
    cam.eye = eye;
    cam.yaw = d.x.atan2(-d.z);
    cam.pitch = d.y.clamp(-1.0, 1.0).asin();
    let mut framed = json!({
        "npc": mode, "found": true, "speaker_tier": tier, "model": model,
        "target": [feet.x, feet.y + head_h, feet.z], "distance_m": ds, "height_m": eye.y - feet.y,
        "side_deg": sd.to_degrees(), "clear_view": clear, "tried": tried, "nearest_rank": rank,
        "candidates": ranked.len()
    });
    if let Some(slot) = selected {
        framed["portrait_slot"] = json!(slot);
    }
    if let Some(id) = portrait_id {
        framed["walker_id"] = json!(id);
        framed["aim_height_m"] = json!(aim_height);
        framed["target"] = json!(aim.to_array());
    }
    Ok(framed)
}

/// `"frame": {"creature": "bulldog" | "pigeon" | "crow" | "crow-closed" | "crow-open",
/// "distance_m", "height_m", "side_deg", "within_m"}`: once the simulation has placed its agents, the
/// camera stands `distance_m` (default 2.4) from the creature nearest the
/// shot's eye (within `within_m`: 200 for pigeons, any drawn dog for the
/// bulldog), `height_m` (default 0.7) above its feet and `side_deg` (default
/// 50) round from its nose toward its left, looking at it; for pigeons, at the
/// middle of the birds within 6 m of the nearest. Where that eye would stand
/// in a building or look through one, it turns round the animal (30 degrees
/// at a time, both ways) and then steps 1.6 times further back, taking the
/// first clear eye; with none round the nearest animal, the next nearest
/// (`clear_view`, `tried`, `nearest_rank` in the manifest). The shot keeps its
/// lens, and (`--crowd`) the street just placed: no cut round the moved camera.
/// Nothing found: the pose as given.
fn frame_creature(io: &Io, spec: &Value, cam: &mut Camera) -> Value {
    let Some(lib) = io.agents.lib.clone() else { return json!({ "found": false, "why": "no agent library" }) };
    let which = spec.get("creature").and_then(Value::as_str).unwrap_or("bulldog");
    let names: &[&str] = match which {
        "pigeon" => &[eo_agents::creatures::PIGEON_CLOSED.name, eo_agents::creatures::PIGEON_OPEN.name],
        "crow" => &[eo_agents::creatures::CROW_CLOSED.name, eo_agents::creatures::CROW_OPEN.name],
        "crow-closed" => &[eo_agents::creatures::CROW_CLOSED.name],
        "crow-open" => &[eo_agents::creatures::CROW_OPEN.name],
        _ => &[eo_agents::creatures::BULLDOG.name],
    };
    let is_bird = matches!(which, "pigeon" | "crow" | "crow-closed" | "crow-open");
    let is_crow = matches!(which, "crow" | "crow-closed" | "crow-open");
    let models: Vec<u32> = names.iter().filter_map(|n| lib.creature(n)).map(|c| c.model).collect();
    let num = |k: &str, d: f32| spec.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32);
    // a dog anywhere the simulation drew one (few are out at a time); a flock near the eye.
    let within = num("within_m", if is_bird { 200.0 } else { f32::INFINITY });
    let max_alt = spec.get("max_height_above_eye_m").and_then(Value::as_f64).map(|v| v as f32);
    let min_alt = spec.get("min_height_above_eye_m").and_then(Value::as_f64).map(|v| v as f32);
    let (dist, height, side) = (num("distance_m", 2.4), num("height_m", 0.7), num("side_deg", 50.0).to_radians());
    let snap = io.agents.snapshot();
    let flat = |p: Vec3| Vec3::new(p.x, 0.0, p.z);
    let away = |a: &GpuAgent| flat(Vec3::from(a.pos)).distance(flat(cam.eye));
    let alt_ok = |a: &GpuAgent| {
        let dy = a.pos[1] - cam.eye.y;
        max_alt.is_none_or(|m| dy <= m) && min_alt.is_none_or(|m| dy >= m)
    };
    let mut near: Vec<&GpuAgent> = snap.iter().filter(|a| models.contains(&a.model) && away(a) <= within && alt_ok(a)).collect();
    near.sort_by(|a, b| away(a).total_cmp(&away(b)));
    let count = snap.iter().filter(|a| models.contains(&a.model)).count();
    if near.is_empty() {
        return json!({ "creature": which, "found": false, "drawn": count, "why": format!("no {which} within {within} m of the eye") });
    }
    // where it stands, where the camera looks and which way its nose points.
    let place = |a: &GpuAgent| {
        let mut target = Vec3::from(a.pos);
        let mut flock = 1;
        if is_bird {
            let birds: Vec<Vec3> = snap
                .iter()
                .filter(|b| models.contains(&b.model) && Vec3::from(b.pos).distance(target) < 6.0 && (b.pos[1] - target.y).abs() < 2.0)
                .map(|b| Vec3::from(b.pos))
                .collect();
            flock = birds.len();
            target = birds.iter().copied().sum::<Vec3>() / birds.len().max(1) as f32;
        }
        let nose = glam::Quat::from_array(a.rot) * Vec3::Z;
        let nose = Vec3::new(nose.x, 0.0, nose.z).normalize_or(Vec3::Z);
        (target, flock, nose, Vec3::new(target.x, a.pos[1], target.z))
    };
    // the asked side first, then round both ways, then a step further back: the first
    // eye that stands outside every building with no footprint between it and the animal;
    // the nearest animal first, then the next (at most `CANDIDATES`) when none of its eyes is clear.
    const CANDIDATES: usize = 12;
    let turns = [0.0f32, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0];
    let mut tried = 0;
    let mut pick = None;
    'animals: for (rank, a) in near.iter().take(CANDIDATES).enumerate() {
        let (target, flock, nose, feet) = place(a);
        for (sd, ds) in [1.0f32, 1.6].iter().flat_map(|&k| turns.iter().map(move |&t| (side + t.to_radians(), dist * k))) {
            tried += 1;
            let eye = feet + glam::Quat::from_rotation_y(sd) * nose * ds + Vec3::Y * height;
            if crate::bench::eye_inside_building(eye).is_none() && crate::bench::ground_line_clear(eye, feet) {
                pick = Some((rank, target, flock, eye, sd, ds));
                break 'animals;
            }
        }
    }
    let clear = pick.is_some();
    let (rank, target, flock, eye, sd, ds) = pick.unwrap_or_else(|| {
        let (target, flock, nose, feet) = place(near[0]);
        (0, target, flock, feet + glam::Quat::from_rotation_y(side) * nose * dist + Vec3::Y * height, side, dist)
    });
    let aim = target + Vec3::Y * if is_crow { 0.16 } else if which == "pigeon" { 0.12 } else { 0.28 };
    let d = (aim - eye).normalize();
    cam.eye = eye;
    cam.yaw = d.x.atan2(-d.z);
    cam.pitch = d.y.clamp(-1.0, 1.0).asin();
    // what the simulation drew within 4 m of the animal (the model's class, flags, transform and clip), so a
    // shot that frames an empty spot says what should have been there.
    let near_list: Vec<Value> = snap
        .iter()
        .filter(|b| flat(Vec3::from(b.pos)).distance(flat(target)) < 4.0)
        .map(|b| {
            let m = lib.models.get(b.model as usize);
            json!({ "model": b.model, "class": m.map(|m| m.class), "flags": format!("{:#x}", b.flags), "pos": b.pos, "rot": b.rot,
                    "scale": b.scale, "clip": b.clip, "clip_phase": b.clip_phase, "anim": b.anim, "steer": b.steer, "speed": b.speed })
        })
        .collect();
    json!({ "creature": which, "found": true, "drawn": count, "flock": flock, "near": near_list, "target": [target.x, target.y, target.z], "distance_m": ds, "height_m": height, "side_deg": sd.to_degrees(), "clear_view": clear, "tried": tried, "nearest_rank": rank, "candidates": near.len().min(CANDIDATES) })
}

/// Accept the same population limits for stills and moving cameras.
pub(super) fn walker_limits(
    fields: &serde_json::Map<String, Value>, label: &str,
) -> Result<Option<(usize, Option<usize>)>> {
    let max = u64::from(eo_render::agents::AGENT_CAPACITY);
    let Some(value) = fields.get("walker_cap") else {
        anyhow::ensure!(!fields.contains_key("walker_pool"), "{label}: walker_pool requires walker_cap");
        return Ok(None);
    };
    let cap = value.as_u64().filter(|&n| n <= max)
        .with_context(|| format!("{label}: walker_cap must be an integer from 0 to {max}"))?;
    let pool = fields.get("walker_pool").map(|p| {
        p.as_u64().filter(|&n| (cap.max(1)..=max).contains(&n)).map(|n| n as usize)
            .with_context(|| format!("{label}: walker_pool must be a positive integer from walker_cap to {max}"))
    }).transpose()?;
    Ok(Some((cap as usize, pool)))
}

pub(super) use crate::agents::cap_walkers;

/// Frame rows in one resolved timestamp set, shared with the swim capture.
pub(crate) const TIMESTAMP_BATCH_FRAMES: usize = super::TS_FRAMES;

// Compare the same 32 settled frames in every held population shot.
// Do not run extra frames, step simulation, or change the convergence rule.
const CROWD_SAMPLES: usize = 32;
const _: () = assert!(CROWD_SAMPLES <= TIMESTAMP_BATCH_FRAMES && CROWD_SAMPLES < TAA_MIN_FRAMES);

pub(super) struct CrowdSamples {
    set: wgpu::QuerySet,
    cpu: [f64; CROWD_SAMPLES],
}

impl CrowdSamples {
    pub(super) fn new(ctx: &GpuContext) -> Self {
        let set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("held walker capture"),
            ty: wgpu::QueryType::Timestamp,
            count: eo_render::QUERIES_PER_FRAME * CROWD_SAMPLES as u32,
        });
        Self { set, cpu: [0.; CROWD_SAMPLES] }
    }

    // The live logger recycles its query slots before the clip finishes.
    // Resolve each measured row on the same encoder, before the slot is reused.
    const ROW_BYTES: u64 = (eo_render::QUERIES_PER_FRAME as u64 * 8).div_ceil(256) * 256;

    pub(super) fn live_target(ctx: &GpuContext) -> wgpu::Buffer {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("moving walker timestamps"),
            size: TIMESTAMP_BATCH_FRAMES as u64 * Self::ROW_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    pub(super) fn copy_live(enc: &mut wgpu::CommandEncoder, target: &wgpu::Buffer, index: usize, mark: (&wgpu::QuerySet, u32)) {
        let (set, first) = mark;
        enc.resolve_query_set(set, first..first + eo_render::QUERIES_PER_FRAME, target, index as u64 * Self::ROW_BYTES);
    }

    fn live_rows(batch: &[u64]) -> Vec<u64> {
        batch.chunks_exact(Self::ROW_BYTES as usize / 8).take(CROWD_SAMPLES)
            .flat_map(|row| row[..eo_render::QUERIES_PER_FRAME as usize].iter().copied()).collect()
    }

    pub(super) fn read_live(self, ctx: &GpuContext, target: &wgpu::Buffer) -> Result<Value> {
        // The common bench reader maps one full batch at once. Here each
        // frame also has alignment padding after its final timestamp.
        let words = (Self::ROW_BYTES / 8) as u32;
        let batch = super::read_resolved(ctx, target, 1, words, super::ts_chunk_stride(words))?;
        let times = Self::live_rows(&batch);
        Self::receipt(&self.cpu, &times, f64::from(ctx.queue.get_timestamp_period()) / 1e6)
    }

    pub(super) fn complete(count: usize) -> bool {
        count >= TAA_MIN_FRAMES
    }

    pub(super) fn slot(frame: usize) -> Option<usize> {
        let warm = TAA_MIN_FRAMES - CROWD_SAMPLES;
        frame.checked_sub(warm).filter(|&i| i < CROWD_SAMPLES)
    }

    pub(super) fn mark(&self, index: usize) -> (&wgpu::QuerySet, u32) {
        (&self.set, index as u32 * eo_render::QUERIES_PER_FRAME)
    }

    pub(super) fn submitted(&mut self, index: usize, start: Instant) {
        self.cpu[index] = start.elapsed().as_secs_f64() * 1e3;
    }

    fn draw(&mut self, io: &Io, cam: &Camera, index: usize) {
        // The same offscreen frame as bench::draw, with the usual query set.
        // The CPU interval includes update through submit, excluding readback.
        let start = Instant::now();
        io.renderer.update(&io.ctx.queue, cam);
        let mut enc = io.ctx.device.create_command_encoder(&Default::default());
        io.renderer.arm_split_finish();
        let mark = self.mark(index);
        io.renderer.encode(&mut enc, io.attach, io.resolve, &io.targets.depth, Some(mark));
        eo_render::pace::submit(&io.ctx.queue, io.renderer.finish_frame(enc));
        self.submitted(index, start);
    }

    pub(super) fn read(self, ctx: &GpuContext) -> Result<Value> {
        let stride = super::ts_chunk_stride(eo_render::QUERIES_PER_FRAME);
        let target = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("held walker timestamps"),
            size: stride,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let n = CROWD_SAMPLES as u32 * eo_render::QUERIES_PER_FRAME;
        enc.resolve_query_set(&self.set, 0..n, &target, 0);
        eo_render::pace::submit(&ctx.queue, [enc.finish()]);
        let times = super::read_resolved(ctx, &target, 1, eo_render::QUERIES_PER_FRAME, stride)?;
        Self::receipt(&self.cpu, &times[..n as usize], f64::from(ctx.queue.get_timestamp_period()) / 1e6)
    }

    fn receipt(cpu: &[f64; CROWD_SAMPLES], times: &[u64], tick_ms: f64) -> Result<Value> {
        let mut gpu = Vec::new();
        let mut shares = Vec::new();
        for ts in times.chunks_exact(eo_render::QUERIES_PER_FRAME as usize) {
            let begin = ts[0];
            let end = ts[eo_render::look::Q_POST as usize + 1];
            anyhow::ensure!(begin != 0 && end > begin, "missing held frame timestamps");
            gpu.push((end - begin) as f64 * tick_ms);
            let mut previous = begin;
            let row = super::SERIAL.map(|(_, q)| {
                let finish = ts[q as usize + 1];
                let value = finish.saturating_sub(previous) as f64 * tick_ms;
                previous = previous.max(finish);
                value
            });
            shares.push(row);
        }
        anyhow::ensure!(gpu.len() == CROWD_SAMPLES, "incomplete held frame sample");
        Ok(json!({
            "mode":"fixed camera and held simulation during temporal convergence",
            "warmup":TAA_MIN_FRAMES-CROWD_SAMPLES, "samples":gpu.len(),
            "cpu_update_to_submit_ms":cpu, "gpu_ms":gpu,
            "cpu_update_to_submit_summary_ms":super::summary(cpu),
            "gpu_summary_ms":super::summary(&gpu),
            "pass_names":super::SERIAL.map(|(name,_)| name), "gpu_serial_ms":shares,
        }))
    }
}

/// Join the two nonempty camera command lists and the indexed hero colour
/// draws to this feed's walker keys. The scatter contains stale entries
/// outside those ranges. A car occupant or player is not a walker, and a
/// submitted walker can still lose every pixel to depth or clipping.
fn camera_walker_submissions(
    walkers: impl Iterator<Item = (u64, usize)>,
    agents: &[GpuAgent],
    models: &[eo_agents::GpuModel],
    opaque: &[[u32; 5]],
    transparent: &[[u32; 5]],
    scatter: &[u32],
    hero_indices: &[usize],
) -> Result<Value> {
    use std::collections::{BTreeSet, HashMap};
    // Parked vehicles, trains and other ambient actors can be appended after
    // the feed. Only the feed's walker slots carry a simulation identity.
    let mut by_index = HashMap::new();
    for (id, index) in walkers {
        anyhow::ensure!(by_index.insert(index, id).is_none(), "multiple walkers share an agent slot");
    }
    let mut crowd_keys = BTreeSet::new();
    for commands in [opaque, transparent] {
        for (mesh, cmd) in commands.iter().enumerate() {
            if cmd[0] == 0 || cmd[1] == 0 { continue; }
            let end = cmd[4].checked_add(cmd[1]).context("camera command range overflow")?;
            let entries = scatter.get(cmd[4] as usize..end as usize).context("camera command outside scatter")?;
            for &entry in entries {
                // agents_cull.wgsl scatter writes agent | lod << 28.
                let index = (entry & 0x0fff_ffff) as usize;
                let Some(&id) = by_index.get(&index) else { continue };
                let agent = agents.get(index).context("walker outside uploaded feed")?;
                let model = models.get(agent.model as usize).context("camera scatter model missing")?;
                anyhow::ensure!(model.meshes.get((entry >> 28) as usize) == Some(&(mesh as u32)),
                    "camera scatter mesh does not match upload");
                if model.class == eo_agents::CLASS_PERSON {
                    crowd_keys.insert(id);
                }
            }
        }
    }
    let hero_keys: BTreeSet<_> = hero_indices.iter().filter_map(|i| by_index.get(i).copied()).collect();
    let keys: Vec<_> = crowd_keys.union(&hero_keys).copied().collect();
    Ok(json!({
        "indirect_walker_keys":crowd_keys,
        "hero_walker_keys":hero_keys,
        "walker_keys":keys,
        "unique_walkers":keys.len(),
        "pixel_visible_walkers":Value::Null,
    }))
}

pub(super) fn crowd_commands(
    io: &Io, hero_draw_calls: Option<eo_render::people_hero::HeroCameraDrawCalls>,
    measured_camera: Option<&Camera>,
) -> Result<Value> {
    let gpu = io.renderer.agents.get().context("missing agent renderer")?;
    let lib = io.agents.lib.as_ref().context("missing agent library")?;
    let stats = gpu.stats_readback(io.ctx)?;
    let commands = gpu.commands_readback(io.ctx)?;
    let mesh_count = gpu.mesh_count as usize;
    let (opaque, transparent) = (
        commands.get(..mesh_count).context("missing opaque camera commands")?,
        commands.get(mesh_count..mesh_count * 2).context("missing transparent camera commands")?,
    );
    let mut tiers = vec![0u8; gpu.mesh_count as usize];
    for model in lib
        .models
        .iter()
        .filter(|m| m.class == eo_agents::CLASS_PERSON)
    {
        for (tier, mesh) in model.meshes.iter().enumerate() {
            if let Some(mask) = tiers.get_mut(*mesh as usize) {
                *mask |= 1 << tier;
            }
        }
    }
    let mut people = [0u32; eo_agents::LODS];
    let mut shared = 0;
    let mut people_draws = [0; 2];
    let mut camera_people = 0;
    for ((mask, opq), blend) in tiers.into_iter().zip(opaque).zip(transparent) {
        if mask == 0 {
            continue;
        }
        // Both lists refer to the same camera-cull instance range for a mesh.
        let opaque_instances = if opq[0] > 0 { opq[1] } else { 0 };
        let transparent_instances = if blend[0] > 0 { blend[1] } else { 0 };
        let visible = opaque_instances.max(transparent_instances);
        camera_people += visible;
        if mask.is_power_of_two() {
            people[mask.trailing_zeros() as usize] += opq[1];
        } else {
            shared += opq[1];
        }
        people_draws[0] += (opaque_instances > 0) as usize;
        people_draws[1] += (transparent_instances > 0) as usize;
    }
    let nonempty_draws = |list: &[[u32; 5]]| list.iter().filter(|c| c[0] > 0 && c[1] > 0).count();
    let hero_count = gpu.hero().map_or(0, |h|h.active_count());
    let color_geometry_draws = hero_draw_calls.map(|calls| {
        people_draws.iter().sum::<usize>() + (calls.forward_indexed + calls.post_indexed) as usize
    });
    let mut submissions = Value::Null;
    if let Some(calls) = hero_draw_calls
        && let Some(scatter) = gpu.camera_scatter_readback(io.ctx)?
    {
        let snap = io.agents.snapshot();
        let uploaded = &snap[..snap.len().min(gpu.count() as usize)];
        let walkers = io.agents.capture_walker_slots().iter().filter_map(|slot| {
            let agent = uploaded.get(slot.index)?;
            (agent.scale > 0.0 && lib.models.get(agent.model as usize)?.class == eo_agents::CLASS_PERSON)
                .then_some((slot.id, slot.index))
        });
        let walkers = walkers.collect::<Vec<_>>();
        let hero = gpu.hero().map_or_else(Vec::new, |h| h.color_agent_indices(calls));
        submissions = camera_walker_submissions(walkers.iter().copied(), uploaded, &lib.models, opaque, transparent, &scatter, &hero)?;
        if let Some(camera) = measured_camera {
            let evidence = io.renderer.opaque_walker_coverage(
                io.ctx, camera, &io.targets.depth, &walkers, opaque, &scatter, calls,
            )?;
            if let Some(tested) = evidence["tested_walker_keys"].as_array() {
                let submitted = submissions["walker_keys"].as_array().context("missing camera walker keys")?;
                anyhow::ensure!(tested.iter().all(|key| submitted.contains(key)), "opaque coverage outside camera submissions");
            }
            submissions["opaque_depth_visibility"] = evidence;
        }
    }
    Ok(json!({
        "camera_instances_all_classes":stats.first(), "camera_triangles_all_classes":stats.get(1),
        "opaque_person_mesh_instances_by_tier":people, "shared_tier_instances":shared,
        "hero_instances":hero_count,
        "camera_cull_people_instances":camera_people,
        "camera_cull_people_plus_hero_uploads":camera_people + hero_count,
        "camera_walker_submissions":submissions,
        "camera_nonempty_agent_indirect_draws": {
            "opaque":nonempty_draws(opaque), "transparent":nonempty_draws(transparent),
            "people_opaque":people_draws[0], "people_transparent":people_draws[1],
        },
        "hero_camera_direct_draw_calls":hero_draw_calls.map(|calls| json!({
            "forward_indexed":calls.forward_indexed, "post_indexed":calls.post_indexed,
            "subsurface_mask_indexed":calls.subsurface_mask_indexed,
            "subsurface_resolve":calls.subsurface_resolve, "velocity_indexed":calls.velocity_indexed,
        })),
        "people_camera_color_geometry_draws_excluding_strands":color_geometry_draws,
        "strand_color_draw_calls":hero_draw_calls.map(|calls| json!({
            "core":calls.strands.core, "fringe":calls.strands.fringe,
            "resolved":calls.strands.resolved, "stacks":calls.strands.stacks,
        })),
    }))
}

pub(super) fn crowd_receipt(io: &Io, cam: &Camera, cap: usize, available: usize) -> Result<Value> {
    let gpu = io
        .renderer
        .agents
        .get()
        .context("walker_cap requires the agent renderer")?;
    let lib = io
        .agents
        .lib
        .as_ref()
        .context("walker_cap requires the agent library")?;
    let snap = io.agents.snapshot();
    let slots = io.agents.capture_walker_slots();
    let uploaded = gpu.count() as usize;
    let mut active = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut source_heads = std::collections::HashSet::new();
    let mut fitted_heads = std::collections::HashSet::new();
    let mut appearance_variants = std::collections::HashSet::new();
    let mut without_source = 0;
    let casts = [lib.meta.metahuman_actor.as_ref(), lib.meta.metahuman_crowd.as_ref()];
    for slot in slots {
        anyhow::ensure!(seen.insert(slot.id), "duplicate walker ID in the held feed");
        let a = snap
            .get(slot.index)
            .context("walker slot outside the held feed")?;
        if slot.index < uploaded
            && a.scale > 0.0
            && lib
                .models
                .get(a.model as usize)
                .is_some_and(|m| m.class == eo_agents::CLASS_PERSON)
        {
            appearance_variants.insert((a.model, a.color & 0x00ff_ffff));
            let source = casts.into_iter().flatten().find_map(|cast| {
                let slot = cast.models.iter().position(|&model| model == a.model)?;
                Some((cast.source_head(slot), cast.fitted_head(slot)))
            });
            if let Some((Some(head), fitted)) = source {
                source_heads.insert(head);
                fitted_heads.extend(fitted);
            } else {
                without_source += 1;
            }
            active.push(json!({
                "id":slot.id, "model":a.model, "distance_m":cam.eye.distance(Vec3::from(a.pos)),
                "position_m":a.pos, "scale":a.scale, "color":a.color, "clip":a.clip, "phase":a.anim,
            }));
        }
    }
    let tiers = gpu.tiers();
    Ok(json!({
        "requested":cap, "available":available, "selected":available.min(cap),
        "truncated":available.saturating_sub(cap), "walker_slots":slots.len(),
        "active":active.len(), "shortfall":cap.saturating_sub(active.len()), "exact":active.len()==cap,
        "identity_counts": {
            "uploaded_walker_keys":active.len(),
            "verified_source_heads":source_heads.len(),
            "fitted_heads":fitted_heads.len(),
            "model_and_palette_variants":appearance_variants.len(),
            "walkers_without_source_receipt":without_source,
        },
        "walkers":active, "feed_instances":snap.len(), "uploaded_instances":uploaded,
        "pedestrian_radii_m":tiers.ped_radius, "pedestrian_caps":tiers.ped_cap,
        "pose_digest":digest(bytemuck::cast_slice::<GpuAgent,u8>(&snap))
    }))
}

fn still_steps(request: Option<usize>, sync: bool, lock: bool) -> Result<usize> {
    if request.is_some() && !(sync && lock) {
        bail!("agent_steps requires --sync-capture and --capture-lock");
    }
    Ok(request.unwrap_or(AGENT_STEPS))
}

fn check_still_step(
    steps: usize, agents: &Value, published: Option<(u64, f64)>, drawn_time: f64,
    caught_up: bool, settle: &Value,
) -> Result<()> {
    let expected = (crate::agents::WARMUP_STEPS + steps) as u64;
    let at_step = |t: f64| (t - expected as f64 * FRAME_S).abs() <= 1e-6;
    if agents["ready"] != true || agents["sync_capture"] != true || agents["feed_late_steps"] != 0
        || !caught_up || !agents["sim_time_s"].as_f64().is_some_and(at_step) || !at_step(drawn_time)
        || !published.is_some_and(|(n, t)| n == expected && at_step(t))
    {
        bail!("agent_steps {steps}: expected simulation step {expected}, got {published:?} and view time {drawn_time}, feed late steps {}", agents["feed_late_steps"]);
    }
    if settle["settled"] != true || settle["stale_left"] != 0
        || settle["lock"]["locked"] != true || settle["lock"]["flushed"] != true
    {
        bail!("agent_steps {steps}: the scene did not settle with capture lock");
    }
    Ok(())
}

// Do not let a previous timetable override affect seeded placement. Restore
// the caller's timetable even if settling, rendering or writing fails.
fn with_still_rail<T, R>(
    state: &mut T,
    replace: fn(&mut T, Option<f64>) -> Option<f64>,
    capture: impl FnOnce(&mut T) -> Result<R>,
) -> Result<R> {
    let saved = replace(state, None);
    let result = capture(state);
    replace(state, saved);
    result
}

fn replace_rail(io: &mut Io, time: Option<f64>) -> Option<f64> {
    let old = std::mem::replace(&mut io.agents.rail_view_time, time);
    if old.is_some() || time.is_some() {
        crate::subway_life::sync_capture_faregates(
            &io.ctx.queue, io.renderer, &io.world.hero_faregate_leaves,
            &io.world.hero_faregate_beacons, time, io.agents.daily_walkers(),
            None,
        );
    }
    old
}

/// Join only the final upload to the held feed. The original target may
/// have left the frustum or lost its live slot since the warm-up.
fn shot_rendering_receipt(
    actor_requested: bool,
    diagnostics: bool,
    status: impl FnOnce() -> Value,
    mut walker_id: impl FnMut(u32, usize, [f32; 4]) -> Option<u64>,
) -> Option<Value> {
    let mut status = (actor_requested || diagnostics).then(status)?;
    let mut bind = |actor: &mut Value| {
        if let Some(model) = actor["model"].as_u64().and_then(|x| u32::try_from(x).ok())
            && let Some(index) = actor["uploaded"]["agent_index"].as_u64().and_then(|x| usize::try_from(x).ok())
            && let Ok(placement) = serde_json::from_value(actor["uploaded"]["position_scale"].clone())
        {
            actor["uploaded"]["walker_id"] = json!(walker_id(model, index, placement));
        }
    };
    if let Some(actor) = status.pointer_mut("/agents/metahuman_actor") {
        bind(actor);
        if let Some(members) = actor.get_mut("members").and_then(Value::as_array_mut) {
            for member in members {
                bind(member);
            }
        }
    }
    Some(status)
}

/// Framing selects a simulated walker. Only the final hero upload can
/// confirm that the renderer accepted that walker for this still.
fn check_portrait_upload(framed: &Value, rendering: Option<&Value>) -> Result<()> {
    let cast = rendering.and_then(|s| s.pointer("/agents/metahuman_actor"));
    let actor = match portrait_slot(framed, "portrait")? {
        Some(slot) => cast.and_then(|a| a["members"].get(slot)),
        None => cast,
    };
    let walker = framed["walker_id"].as_u64().context("missing framed portrait walker")?;
    let model = framed["model"].as_u64().context("missing framed portrait model")?;
    anyhow::ensure!(actor.is_some_and(|a| {
        a["model"] == model && a["uploaded"]["walker_id"] == walker
    }), "portrait model {model}, walker {walker} missing from the final hero upload");
    Ok(())
}

/// Take one still: look, traffic, settle, converge, PNG and manifest.
pub fn shoot(io: &mut Io, common: &Map<String, Value>, shot: &Shot, dir: &Path, timeout_s: f64) -> Result<Value> {
    shoot_until(io, common, shot, dir, timeout_s, None)
}

fn shoot_until(io: &mut Io, common: &Map<String, Value>, shot: &Shot, dir: &Path, timeout_s: f64, deadline: Option<Instant>) -> Result<Value> {
    let steps = still_steps(shot.agent_steps, crate::last_switch("sync-capture") == Some(true), capture_lock())?;
    let mut walker = match shot.info.get("input").and_then(Value::as_object).map(super::clip::still_walker).transpose()?.flatten() {
        Some((eye_m, open)) => Some((super::clip::Walker::new(io.world, shot.cam.eye.as_dvec3(), eye_m), open)),
        None => None,
    };
    let result = with_still_rail(io, replace_rail, |io| shoot_held(io, common, shot, dir, timeout_s, steps, deadline, walker.as_mut()));
    if let Some((w, open)) = &mut walker {
        w.leave(io, &shot.cam, open)?;
    }
    if shot.info.get("input").and_then(|i| i.get("lift_pose")).is_some() {
        if let Some(Ok(mut cars)) = io.world.lift_cars.as_ref().map(|c| c.lock()) {
            for (at, v) in cars.update(None, 10.0) {
                io.renderer.write_vertices(&io.ctx.queue, at, &v);
            }
        }
    }
    io.agents.extras.clear();
    result
}

fn shoot_held(io: &mut Io, common: &Map<String, Value>, shot: &Shot, dir: &Path, timeout_s: f64, steps: usize, deadline: Option<Instant>, walker: Option<&mut (super::clip::Walker, Vec<super::clip::PartMove>)>) -> Result<Value> {
    let t0 = Instant::now();
    let mut cam = shot.cam;
    eprintln!("shots: {}: eye ({:.1}, {:.1}, {:.1}), heading {:.1}, pitch {:.1}, {} h, {}", shot.name, cam.eye.x, cam.eye.y, cam.eye.z, compass(cam.yaw as f64), (cam.pitch as f64).to_degrees(), shot.hour, weather_name(shot.weather));
    if let Some(w) = crate::bench::capture_street_world() {
        eprintln!("shots: {}: street caches: {}", shot.name, w.tile_caches_line());
    }
    // the shot's world clock first (its weather, game day and live date follow it)
    if let Some(t) = shot.info.get("world_time_s").and_then(Value::as_f64) {
        set_world_clock(io.renderer, t, 0.0);
    }
    if set_day_and_sky(shot, io.renderer) {
        if eo_look::season::features().photo_season {
            // a new date or sky at the same hour: make the look frame again
            io.renderer.look.invalidate();
        } else {
            // round 2: nudge the hour (`set_look` sets it back)
            io.renderer.look.set_time_of_day(shot.hour + 1e-9);
        }
    }
    io.set_look(shot.hour, shot.weather);
    if let Some(t) = shot.info.get("world_time_s").and_then(Value::as_f64) {
        set_world_clock(io.renderer, t, 0.0);
    }
    // the shot's own water clock (a clip's frames), else the stills' (the foam re-warms on a jump, so each still is a function of its clock)
    if let Some(w) = io.renderer.water.get() {
        // Hold direction, offshore swell and lighting fixed for wind comparisons.
        if let Some(speed) = shot.info.get("input").and_then(|i| i["bay_wind_mps"].as_f64()) {
            let mut state = eo_water::waves::sea_state(shot.hour, [0.0; 2], 0.0);
            state.bay.u10 = speed;
            state.bay.dir = eo_water::waves::BAY_DIR;
            w.set_sea(Some(eo_render::water::SeaInput::Fixed(state)));
        }
        w.set_time(shot.info.get("water_clock_s").and_then(Value::as_f64).unwrap_or(WATER_CLOCK_S));
    }
    // each shot meters afresh (its clock is stopped: an exposure carried from the last shot never adapts).
    io.renderer.look.sky.snap_adaptation();
    if deadline.is_some() {
        // The live player's eye can be kilometres away from this still.
        io.agents.driver_eye = Some(cam.eye);
    }
    let frame = shot.info.get("input").and_then(|i| i.get("frame"));
    let follow_eyes = frame.map(follows_portrait_eyes).transpose()?.unwrap_or(false);
    let portrait = frame.is_some_and(|spec| spec["npc"] == "portrait" ||
        (spec["npc"] == "face" && spec.get("walker_id").is_some()));
    let pool = shot.info.get("input").and_then(|i| i["walker_pool"].as_u64()).map(|n| n as usize);
    let subject = if portrait { Subject::Portrait } else { Subject::Street };
    let mut agents = io.place_agents_after(shot.focus, &cam, steps, deadline, subject, pool);
    if let Some(end) = deadline {
        anyhow::ensure!(agents["ready"] == true && Instant::now() < end,
            "shot_agents: failed to place agents in time: {agents}");
    }
    let custom_sim_time = shot.info.get("input").and_then(|i| i.get("agent_sim_time_s")).and_then(Value::as_f64);
    io.agents.rail_view_time = custom_sim_time;
    if let Some(t_s) = custom_sim_time {
        io.agents.sim_time = t_s;
        io.agents.pump_for_view(io.ctx, io.renderer, shot.focus, 0.0, Some(&cam));
        crate::subway_life::sync_capture_faregates(
            &io.ctx.queue,
            io.renderer,
            &io.world.hero_faregate_leaves,
            &io.world.hero_faregate_beacons,
            Some(t_s),
            io.agents.daily_walkers(),
            None,
        );
    }
    let custom_lift = shot.info.get("input").and_then(|i| i.get("lift_pose")).cloned();
    if let Some(lp) = &custom_lift {
        if let (Some(id), Some(cars_mtx)) = (lp.get("id").and_then(Value::as_str), io.world.lift_cars.as_ref()) {
            if let Some((li, def)) = io.world.lift_defs.iter().enumerate().find(|(_, d)| d.id == id) {
                let at_top = lp.get("at_top").and_then(Value::as_bool).unwrap_or(true);
                let doors = lp.get("doors").and_then(Value::as_f64).unwrap_or(0.92).clamp(0.0, 1.0);
                let car = eo_player::lift::CarState {
                    centre: eo_player::lift::car_at(def, at_top),
                    yaw: if at_top { def.top_yaw } else { def.bottom_yaw },
                    doors,
                    speed: 0.0,
                };
                if let Ok(mut cars) = cars_mtx.lock() {
                    for (at, v) in cars.update(Some((li, car)), 0.0) {
                        io.renderer.write_vertices(&io.ctx.queue, at, &v);
                    }
                }
            }
        }
    }
    io.agents.extras = shot.extras.clone();
    // (`"frame"`) the camera turned on the nearest creature or pedestrian the simulation placed.
    let mut framed = frame.map(|spec| {
        if spec.get("npc").is_some() {
            frame_npc(io, spec, &mut cam)
        } else {
            Ok(frame_creature(io, spec, &mut cam))
        }
    }).transpose().with_context(|| format!("shot \"{}\"", shot.name))?;
    if framed.as_ref().is_some_and(|f| f["found"] == json!(true)) {
        // the street just placed is the one the framed subject is in: a `--crowd` cut round the
        // moved camera would build another population, and the framed subject would not be in it.
        let new_focus = crate::agents::AgentRuntime::focus_of(cam.eye, cam.forward());
        io.agents.keep_focus(new_focus, io.renderer.look.time_of_day());
        if framed.as_ref().is_some_and(|f| f.get("npc").is_some()) {
            // Re-evaluate hero selection around the newly framed camera so the portrait/pair gets full HD hero slots.
            io.agents.repost_feed_for_camera(io.ctx, io.renderer, new_focus, &cam, |_| {});
            if follow_eyes {
                let f = framed.as_mut().context("lost portrait subject")?;
                let (eyes, _) = framed_eyes(io, f)?;
                let aim = eyes - Vec3::Y * 0.021;
                let d = (aim - cam.eye).try_normalize().context("camera at eye target")?;
                cam.yaw = d.x.atan2(-d.z);
                cam.pitch = d.y.clamp(-1., 1.).asin();
                f["target"] = json!(aim.to_array());
                f["follow_eyes"] = json!(true);
                f["framing_eye_midpoint_m"] = json!(eyes.to_array());
                f["aim_height_m"] = json!(f64::from(aim.y) - (f64::from(cam.eye.y)
                    - f["height_m"].as_f64().context("missing frame height")?));
                // Refresh visibility, gaze and the camera used by portrait shading.
                let new_focus = crate::agents::AgentRuntime::focus_of(cam.eye, cam.forward());
                io.agents.keep_focus(new_focus, io.renderer.look.time_of_day());
                io.agents.repost_feed_for_camera(io.ctx, io.renderer, new_focus, &cam, |_| {});
            }
        }
    }
    let settle = io.settle_until(&cam, timeout_s, deadline)?;
    if let Some((w, open)) = walker {
        let shops = io.agents.shops_open();
        w.stand(io, &cam, open, timeout_s.min(120.0))?;
        // (`--walk-in-shops`) the residents were placed before the shop round this eye was planned
        if io.agents.shops_open() > shops {
            agents = io.place_agents_after(shot.focus, &cam, steps, deadline, subject, pool);
        }
        settle_p(io.ctx, io.renderer, io.world, io.models, Some(&mut *io.props), &cam, timeout_s)?;
    }
    if portrait {
        anyhow::ensure!(agents["ready"] == true && agents["sync_capture"] == true
            && agents["feed_late_steps"] == 0 && io.agents.feed_caught_up(),
            "shot \"{}\": portrait requires a synchronized agent feed: {agents}", shot.name);
    }
    if cold_camera_banks_requested() {
        anyhow::ensure!(settle["settled"] == true && settle["stale_left"] == 0
            && settle["lock"]["locked"] == true && settle["lock"]["flushed"] == true,
            "cold camera bank capture requires a fully settled locked pack state: {settle}");
    }
    let cap = shot.info.get("input").and_then(|i| i["walker_cap"].as_u64()).map(|n| n as usize);
    if let Some(limit) = cap {
        let mut available = None;
        anyhow::ensure!(agents["ready"] == true && io.people_drawable() && !io.agents.cut_pending()
            && io.agents.feed_caught_up(), "shot {}: walker_cap needs a settled people feed", shot.name);
        io.agents.repost_feed_for_camera(io.ctx, io.renderer, shot.focus, &cam, |fr| {
            available = Some(cap_walkers(fr, cam.eye, limit));
        });
        anyhow::ensure!(io.agents.feed_caught_up() && !io.agents.cut_pending(),
            "shot {}: capped feed did not publish", shot.name);
        agents["crowd"] = crowd_receipt(io, &cam, limit, available.context("missing held simulation")?)?;
        agents["crowd"]["walker_pool"] = json!(pool);
    }
    let mut traffic = None;
    if shot.agent_steps.is_some() || deadline.is_some() {
        if let Some(end) = deadline {
            anyhow::ensure!(!io.agents.cut_pending() && Instant::now() < end, "shot_agents: unsettled crowd or deadline");
        }
        let record = shot.agent_steps.is_some() && io.args.look.lighting.headlight_shadows > 0
            && (io.renderer.light_samples.get().is_some() || eo_render::scene_light::enabled());
        let publication = record.then(|| io.agents.headlamp_publication()).flatten();
        let published = io.agents.sim.as_mut().map(|sim| {
            let frame = sim.latest();
            if record {
                traffic = publication.and_then(|(seq, feed)| {
                    crate::agents::headlamps::Held::from_frame(frame, Some(seq)).map(|held| (held, feed))
                });
            }
            (frame.steps, frame.time)
        });
        check_still_step(steps, &agents, published, io.agents.sim_time, io.agents.feed_caught_up(), &settle)?;
    }
    // the look frame, and the daylight's ground albedo with it, is made on an hour or weather
    // change from the camera drawn last (the shot before's): once this shot's camera has
    // been drawn, make it again so the ground is this eye's (eo-look `phys::ground_albedo_at`).
    if eo_look::features::daylight().ground_albedo {
        io.renderer.look.set_time_of_day(shot.hour + 1e-9);
        io.renderer.look.set_time_of_day(shot.hour);
    }
    // (`--walk-chroma`, SU1) what the measured walk colour reached as this shot is taken: the
    // resident street tiles' walk concrete (kerb faces, kerb tops, ramps, walks along a kerb
    // line) out of all their triangles; nothing is read or written with the switch off.
    let walk_chroma = eo_render::weathering::walk_chroma().then(|| {
        let st = io.models.street.as_ref().map(|r| &r.stats);
        let (walk, all, tiles) = st.map_or((0, 0, 0), |s| (s.resident_walk_triangles, s.resident_triangles, s.resident));
        eprintln!(
            "shots: {}: walk-chroma: {walk} of {all} resident street triangles in {tiles} tiles are walk concrete and take the measured tint{}",
            shot.name,
            if io.args.look.photo_tonemap { "" } else { " (inert: no --photo-tonemap)" }
        );
        json!({ "walk_triangles": walk, "street_triangles": all, "street_tiles": tiles, "photo_tonemap": io.args.look.photo_tonemap })
    });
    // (`--brick-tone`, SU1) what the measured brick tone reached as this shot is taken: the
    // resident street tiles' brick paver triangles; nothing is read or written with the switch off.
    let brick_tone = eo_render::street_pbr::brick_tone().then(|| {
        let st = io.models.street.as_ref().map(|r| &r.stats);
        let (brick, all, tiles) = st.map_or((0, 0, 0), |s| (s.resident_brick_triangles, s.resident_triangles, s.resident));
        eprintln!("shots: {}: brick-tone: {brick} of {all} resident street triangles in {tiles} tiles are brick pavers and take the measured tone", shot.name);
        json!({ "brick_triangles": brick, "street_triangles": all, "street_tiles": tiles, "albedo": eo_render::street_pbr::brick_tone_albedo(), "fix": eo_render::street_pbr::brick_tone_fix() })
    });
    let mut notes = shot.notes.clone();
    if settle["settled"] != json!(true) {
        notes.push(format!("streaming did not settle within {timeout_s} s: {}", settle["unsettled"]));
    }
    let blocked = blocked_view(&cam, CAPTURE_WALL_WARN_M);
    if let Some(b) = &blocked {
        notes.push(format!("blocked view: {b}"));
    }
    let inside = inside_building(io.world, cam.eye);
    if let Some(b) = &inside {
        notes.push(format!("the eye is inside building {} (below its top, y {})", b["building"], b["top_y"]));
    }
    let ground = io.world.marine_floor.as_ref()
        .and_then(|sample| sample(glam::Vec2::new(cam.eye.x, cam.eye.z)))
        .filter(|site| site.shore > 0.0)
        .map_or_else(|| io.world.elevation.ground(cam.eye.x as f64, cam.eye.z as f64), |site| f64::from(site.floor));
    if (cam.eye.y as f64) < ground {
        notes.push(format!("the eye is {:.1} m under the drawn ground", ground - cam.eye.y as f64));
    }
    let png = dir.join(format!("{}.png", shot.name));
    io.renderer.photo_mode.set(shot.photo); // photo mode's pipeline (None: as before)
    let mut rt_before = rt_frame_counts(io.renderer); // the traced passes' counters before the shot's own frames
    let capture_fig = io.args.props2.fig_assembly && shot.info.contains_key("shots_file");
    let face_depth = framed.as_ref().is_some_and(|f| f["npc"] == "face" && f["walker_id"].is_u64());
    let result = io.converge_and_write(&cam, &png, capture_fig, cap.is_some(), face_depth, deadline, &mut rt_before);
    io.renderer.photo_mode.set(None);
    let (mut taa, fig, kit_sources) = result?;
    let winning_frame = taa["frames"].as_u64();
    if let Some(atlas) = taa.get_mut("local_shadow_atlas").filter(|v| v["status"] == "measured")
        && shot.agent_steps.is_some() && io.args.look.lighting.headlight_shadows > 0
    {
        if let Some((held, feed)) = traffic {
            io.agents.link_headlamps(atlas, winning_frame, steps, &held, &feed);
        } else {
            atlas["traffic"] = json!({"current":false,"heads":[],"rejection":"unavailable_or_over_budget"});
        }
    }
    if let Some(atlas) = taa.get_mut("local_shadow_atlas") {
        crate::agents::headlamps::finish_report(atlas);
    }
    // Read the same pass/actor counters as play before restoring the scene.
    // This records attachment and uploads, not pixel visibility or frame time.
    let rendering = shot_rendering_receipt(
        io.args.metahuman_actor.is_some() || framed.as_ref().is_some_and(|f| f["npc"] == "portrait"),
        std::env::var_os("EO_METAL_FRAME_TIMES").as_deref() == Some(std::ffi::OsStr::new("1")),
        || crate::flags::rendering_status(io.renderer),
        |model, index, placement| io.agents.capture_walker_id(model, index, placement),
    );
    if let Some(face) = framed.as_mut().filter(|f| f["npc"] == "face")
        && let Some(id) = face["walker_id"].as_u64()
    {
        let index = street_walker_index(io.agents.capture_walker_slots(), id)?;
        let gpu = io.renderer.agents.get().context("walker framing requires the agent renderer")?;
        let feed = io.agents.snapshot();
        let person = feed.get(index).context("walker outside final feed")?;
        anyhow::ensure!(index < gpu.count() as usize && face["model"] == person.model
            && person.scale > 0.0, "walker {id} missing or changed after camera selection");
        face["agent_index"] = json!(index);
        face["scale"] = json!(person.scale);
        face["outfit"] = json!(person.color);
        face["live_pose"] = json!(gpu.hero().is_some_and(|hero| hero.claimed_agent_indices().contains(&(index as u32))));
    }
    if let Some(subject) = framed.as_ref().filter(|f| f["npc"] == "portrait") {
        check_portrait_upload(subject, rendering.as_ref()).with_context(|| format!("shot \"{}\"", shot.name))?;
    }
    if follow_eyes {
        let f = framed.as_mut().context("missing final framed subject")?;
        let (eyes, front) = framed_eyes(io, f)?;
        let aim = eyes - Vec3::Y * 0.021;
        let offset = aim - cam.eye;
        anyhow::ensure!(offset.dot(cam.forward()) > 0., "portrait behind the camera");
        f["eye_midpoint_m"] = json!(eyes.to_array());
        f["head_forward"] = json!(front.to_array());
        f["aim_error_mm"] = json!(offset.cross(cam.forward()).length() * 1000.);
    }
    if taa["converged"] != json!(true) {
        notes.push(format!("the temporal resolve did not converge in {} frames (RMS {})", taa["frames"], taa["rms_8bit"]));
    }
    let mut m = common.clone();
    if let Some(draw) = taa.as_object_mut().and_then(|row| row.remove("city_bin_draw")) {
        m.insert("city_bin_draw".into(), draw);
    }
    // Read again for this picture: a first start finishes its scans after the run has begun.
    if let Some(w) = m.get_mut("wall_materials") {
        w["cc0_run_bits"] = json!(io.renderer.cc0.run_bits());
    }
    capture_stats(io, &mut m);
    // Regional draws skip the city foliage update. The last city camera may
    // still have stamped copies pending, even after the regional image read.
    if io.renderer.planet_scene().is_none() && eo_render::rigid_vegetation::foliage_enabled() {
        m.insert("nanite_foliage".into(), serde_json::json!({
            "props": io.renderer.props.get().and_then(|p| p.foliage_diagnostics()),
            "grass": io.renderer.groundcover.foliage_diagnostics(&io.renderer.look)
        }));
    }
    if let Some(fig) = fig {
        m.insert("fig_assembly".into(), fig);
    }
    m.insert("rt".into(), rt_shot_json(io, rt_before)); // whether the traced passes ran in this shot's frames
    if let Some(samples) = io.renderer.light_samples.get() {
        let light_samples = samples.read(io.ctx)?;
        m.insert("lighting_state".into(), io.renderer.look.sky.lighting_state());
        m.insert("light_sources".into(), super::light_sources(&io.renderer.look));
        // A gathered light can be off camera, out of range, or in shadow.
        // Keep the lists separate from per-pixel energy. Read them only for still probes.
        let sky = &io.renderer.look.sky;
        let (lights, clusters, attempted) = sky.lights_readback_with_count(io.ctx)?;
        let mut gathered = std::collections::BTreeMap::<u32, usize>::new();
        let mut clustered = std::collections::BTreeMap::<u32, usize>::new();
        let mut inactive = 0;
        let mut shadow_slots = 0;
        let mut mapped_road_lights = 0;
        let mut linked = vec![false; lights.len()];
        for &index in clusters.iter().flatten() {
            anyhow::ensure!((index as usize) < linked.len(), "cluster refers to absent light {index}");
            linked[index as usize] = true;
        }
        let direct = io.renderer.captured_direct_lighting(&lights, attempted, &linked, &light_samples)?;
        m.insert("direct_lighting".into(), direct);
        m.insert("light_samples".into(), light_samples);
        for (light, linked) in lights.iter().zip(linked) {
            *gathered.entry(light.kind).or_default() += 1;
            if linked {
                *clustered.entry(light.kind).or_default() += 1;
            }
            if light.kind == eo_render::garage_lights::DECK_KIND {
                continue; // Encodes a volume, not a lamp.
            }
            if !(light.intensity > 0.0 && light.range > 0.0 && light.color.iter().any(|&x| x > 0.0)) {
                inactive += 1;
            }
            if linked && matches!(light.kind, 0 | 3) && light.pad.rem_euclid(1.0) == 0.25 {
                mapped_road_lights += 1;
            }
            if linked && light.pad >= 1.0 {
                shadow_slots += 1;
            }
        }
        m.insert("light_lists".into(), json!({
            "enabled": sky.options().lights,
            "shop_inputs": sky.shop_light_count(),
            "gathered_by_kind": gathered,
            "clustered_by_kind": clustered,
            "inactive_gathered_sources": inactive,
            "clustered_with_shadow_slot": shadow_slots,
            "clustered_road_pool_candidates": mapped_road_lights,
            "nonempty_clusters": clusters.iter().filter(|c| !c.is_empty()).count(),
            "full_clusters": clusters.iter().filter(|c| c.len() == eo_render::sky::CLUSTER_CAP as usize).count(),
            "max_cluster_len": clusters.iter().map(Vec::len).max().unwrap_or(0),
        }));
    }
    if let Some(photo) = shot.photo {
        let dof = photo.dof.is_some() && io.renderer.photo_mode.options.dof;
        m.insert("optics".into(), super::optics_json(&io.args.look, io.renderer.rt_reflect().is_some(), Some(dof)));
    }
    if let Some(life) = &io.agents.water_life {
        m.insert("water_visitors".into(), json!(life.visitors()));
    }
    m.insert("name".into(), json!(shot.name));
    m.insert("file".into(), json!(png.file_name().map(|f| f.to_string_lossy().to_string())));
    for (k, v) in &shot.info {
        m.insert(k.clone(), v.clone());
    }
    m.insert("time_of_day".into(), json!(shot.hour));
    m.insert("weather".into(), json!(weather_name(shot.weather)));
    m.insert("sky".into(), super::sky_shots::describe(io.renderer));
    m.insert("daylight".into(), daylight_json(shot.hour, cam.eye, io.renderer));
    m.insert("light_truth".into(), light_truth_json(shot.hour));
    m.insert("water_clock_s".into(), shot.info.get("water_clock_s").cloned().unwrap_or(json!(WATER_CLOCK_S)));
    m.insert("cloud_clock_s".into(), json!(io.renderer.look.sky.world_time()));
    let mut agents = agents;
    if let Some(n) = people_submitted(io) {
        // (record only) after the still: the person instances the camera's cull
        // handed to the draw (after LOD, streaming and occlusion; the hero's
        // own claimed people are drawn apart and not in it).
        agents["people_submitted_to_draw"] = json!(n);
    }
    m.insert("agents".into(), agents);
    if let Some(f) = framed {
        m.insert("framed".into(), f);
        m.insert("resolved_framed".into(), json!({ "eye": [cam.eye.x, cam.eye.y, cam.eye.z], "yaw_rad": cam.yaw, "pitch_rad": cam.pitch }));
    }
    m.insert("settle".into(), settle);
    m.insert("taa".into(), taa);
    if let Some(rows) = kit_sources {
        m.insert("kit_sources".into(), rows);
    }
    if let Some(status) = rendering {
        m.insert("rendering_at_shot_end".into(), status);
    }
    m.insert("blocked_view".into(), json!(blocked));
    m.insert("eye_inside_building".into(), json!(inside));
    if let Some(c) = io.renderer.ocean_life.get().and_then(|o| o.fish_census()) {
        // (`--fish-life`) the fish window and the fish drawn for this shot, by species, and the nearest.
        let total: usize = c.drawn.iter().map(|(_, n)| n).sum();
        let nearest: Vec<Value> = c.nearest.iter().map(|(s, p)| json!({ "species": s, "at": p })).collect();
        m.insert("fish".into(), json!({ "window": c.window, "drawn": total, "species": c.drawn.into_iter().collect::<std::collections::BTreeMap<_, _>>(), "nearest": nearest }));
    }
    if eo_props::inventory::capture_inventory() {
        // (`--prop-inventory`, PR1) the resident props by model: what draws them, where their positions come from.
        let resident = io.props.resident_counts();
        m.insert("prop_inventory".into(), eo_props::inventory::resident_json(resident.iter()));
        m.insert("plant_models".into(), json!(io.props.stats.plant_models));
        m.insert("boat_inventory".into(), json!(io.props.boat_inventory()));
    }
    m.insert("notes".into(), json!(notes));
    if let Some(w) = walk_chroma {
        m.insert("walk_chroma".into(), w);
    }
    if let Some(b) = brick_tone {
        m.insert("brick_tone".into(), b);
    }
    if let Some(w) = io.renderer.water.get() {
        if let Some(plan) = w.plan() {
            m.insert("bay_wind_mps".into(), json!(plan.state.bay.u10));
        }
        if shot.info.get("input").is_some_and(|i| i["bay_wind_mps"].is_number()) {
            w.set_sea(None);
        }
    }
    m.insert("shot_s".into(), json!(t0.elapsed().as_secs_f64()));
    // the process's memory as this shot is written (bench `process_memory`: zeros where unread).
    let (resident, peak_resident, footprint) = super::process_memory();
    m.insert("process_memory_bytes".into(), json!({ "resident": resident, "peak_resident": peak_resident, "footprint": footprint }));
    let mp = dir.join(format!("{}.json", shot.name));
    std::fs::write(&mp, serde_json::to_string_pretty(&Value::Object(m.clone()))?)?;
    println!("wrote {} and {} ({:.1} s){}", png.display(), mp.display(), t0.elapsed().as_secs_f64(), if notes.is_empty() { String::new() } else { format!("; notes: {}", notes.join("; ")) });
    Ok(Value::Object(m))
}

/// (`--player-stance`) A shot's stance number: a hash of its name, so a shot
/// keeps its stance from run to run and neighbouring shots differ.
fn stance_n(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// (`--player-stance`) The standing loop a drawn subject stands in, for the shot's manifest:
/// the switch, the slot, loop and its role (`idle-a` with the switch off), out of how many.
fn stance_json(lib: Option<&eo_agents::library::Library>, a: &GpuAgent) -> serde_json::Value {
    let Some(mo) = lib.map(|l| &l.meta.motion) else { return json!(null) };
    let slot = a.clip as usize;
    let role = mo.loops.get(slot).and_then(|ls| {
        let total = mo.slot_frames[slot].max(1) as f32;
        let f = a.clip_phase * total;
        ls.iter().find(|l| f >= l.first as f32 && f < (l.first + l.frames + 1) as f32).map(|l| l.role.clone())
    });
    json!({ "on": eo_agents::motion::player_stance(), "slot": slot, "role": role, "repertoire": eo_agents::motion::stance_loops(mo).len(), "walking": a.speed > 0.0 })
}

/// The shot's `"vehicles"`: each body standing on the drawn street, as a
/// stopped traffic vehicle (no player flag), the simulated agents within its
/// length hidden; the manifest says which were drawn.
fn place_vehicles(io: &mut Io, gf: &GeoFrame, spec: &Spec, shot: &mut Shot) {
    let mut drawn = Vec::new();
    for v in &spec.vehicles {
        let g = gf.to_game(v.lat, v.lon, 0.0, Some(&io.world.elevation));
        let (x, z) = (g.p[0], g.p[2]);
        let y = shot_ground_y(io.world, x, z);
        let h = v.heading_deg.to_radians();
        // eo-agents: a body's nose is its +z, turned by yaw to (sin yaw, cos yaw) in (x, z); compass north is -z.
        let q = glam::DQuat::from_rotation_y(h.sin().atan2(-h.cos()));
        let a = io.agents.lib.as_deref().and_then(|l| eo_agents::feed::player_car(l, &v.body, [x, y, z], q.to_array(), 0.0, 0.0, 0.0, false, &v.paint));
        let ok = a.is_some();
        if let Some(mut a) = a {
            a.flags = 0;
            // the body's own bounding radius clear of every simulated agent's
            let r = io.agents.lib.as_deref().and_then(|l| l.models.get(a.model as usize)).map_or(3.0, |m| m.radius * a.scale.max(1.0));
            io.agents.hide_near.push(([x as f32, y as f32, z as f32], r));
            shot.extras.push(a);
        } else {
            shot.notes.push(format!("vehicle {}: not in the library", v.body));
        }
        drawn.push(json!({ "body": v.body, "lat": v.lat, "lon": v.lon, "datum": [x, y, z], "heading_deg": v.heading_deg, "paint": v.paint, "drawn": ok }));
    }
    if !drawn.is_empty() {
        shot.info.insert("vehicles".into(), Value::Array(drawn));
    }
}

/// Place the row across the direction the subjects face. Each pair of feet
/// samples its own ground height so a sloping street doesn't lift anyone.
fn stage_subject(io: &mut Io, spec_name: &str, shot: &mut Shot) {
    let Some((centre, yaw, s)) = shot.subject else { return };
    // (`--player-stance`) each shot's subject draws its stance by the shot's name.
    if eo_agents::motion::player_stance() {
        eo_agents::motion::set_player_stance_n(stance_n(spec_name));
    }
    let (speed, phase) = if s.walking { (eo_player::tuning::speed::WALK_MPS, 0.3) } else { (0.0, 0.0) };
    let spacing = 0.85 * eo_data::groundscale::people();
    let mut staged = std::collections::HashSet::new();
    for i in 0..s.lineup {
        let offset = (i as f64 - (s.lineup - 1) as f64 * 0.5) * spacing;
        let feet = if offset == 0.0 {
            centre
        } else {
            let x = centre[0] + yaw.cos() * offset;
            let z = centre[2] - yaw.sin() * offset;
            [x, shot_ground_y(io.world, x, z), z]
        };
        io.agents.hide_near.push((feet.map(|v| v as f32), 0.9));
        let Some(lib) = io.agents.lib.as_deref() else { break };
        let Some(mut a) = eo_agents::feed::player_body(lib, feet, yaw, speed, phase, 0.0) else { break };
        let pool = if i == 0 {
            s.model
        } else {
            a.flags &= !eo_agents::AGENT_PLAYER;
            let Some(pool) = lib.meta.resident_pool(i - 1) else { break };
            Some(pool)
        };
        if let Some(pool) = pool {
            let Some(&model) = lib.meta.people_models.get(pool) else { continue };
            a.model = model;
            a.scale = lib.meta.model_scale(model) as f32;
        }
        if !staged.insert(a.model) { continue; }
        if i == 0 {
            shot.info.insert("subject_stance".into(), stance_json(Some(lib), &a));
            if std::env::var("EO_RT_PLAYER_WITNESS").is_ok_and(|s| s == "1") {
                // The pool index is optional. Record the actual body chosen
                // by player_body after any override, before upload and culling.
                shot.info.insert("subject_staged".into(), json!({
                    "scope":"staged input only", "pool_index":s.model, "model":a.model,
                    "position":a.pos, "scale":a.scale, "flags":a.flags, "clip":a.clip,
                    "has_player_flag":a.flags & eo_agents::AGENT_PLAYER != 0,
                }));
            }
        }
        shot.extras.push(a);
    }
    if shot.extras.is_empty() {
        shot.notes.push("no subject: the optional people assets are absent".into());
    } else if s.lineup > 1 {
        let row: Vec<_> = shot.extras.iter().map(|a| json!({ "feet": a.pos, "model": a.model, "color": a.color })).collect();
        shot.info.insert("lineup".into(), Value::Array(row));
    }
}

pub fn run(io: &mut Io, mode: Mode, dir: &Path) -> Result<()> {
    run_inner(io, mode, dir, None)
}

pub(super) struct AgentShots {
    specs: Vec<Spec>,
    deadline: Instant,
}

impl AgentShots {
    pub(super) fn load(path: &Path, deadline: Instant) -> Result<Self> {
        let mut specs = load_specs(path)?;
        specs.retain(|s| wanted(&s.name));
        Self::checked(specs, deadline, crate::last_switch("sync-capture") == Some(true), capture_lock())
    }

    fn checked(specs: Vec<Spec>, deadline: Instant, sync: bool, lock: bool) -> Result<Self> {
        anyhow::ensure!(sync && lock && !specs.is_empty(), "shot_agents needs selected stills with --sync-capture --capture-lock");
        for s in &specs {
            anyhow::ensure!(s.photo.is_none(), "shot_agents: {} has unsupported photo mode", s.name);
            // Shared lift, faregate, fixed sea and transport overrides
            // have no live snapshot here. A reframed camera would select
            // vehicle occupants from the wrong eye at placement.
            for field in ["walker", "lift_pose", "agent_sim_time_s", "bay_wind_mps", "transport_only", "frame"] {
                anyhow::ensure!(s.input.get(field).is_none(), "shot_agents: {} has unsupported {field}", s.name);
            }
        }
        Ok(Self { specs, deadline })
    }
}

pub(super) fn run_agent_shots(io: &mut Io, mode: Mode, dir: &Path, cards: &AgentShots) -> Result<()> {
    anyhow::ensure!(matches!(&mode, Mode::File(_)), "shot_agents requires a stills file");
    struct Restore(u64);
    impl Drop for Restore {
        fn drop(&mut self) {
            eo_agents::motion::set_player_stance_n(self.0);
            // Play republishes the live deck body before the next draw.
            eo_render::deck_rooms::set_player(None);
        }
    }
    let _restore = Restore(eo_agents::motion::player_stance_n());
    eo_render::deck_rooms::set_player(None);
    run_inner(io, mode, dir, Some(cards))
}

fn run_inner(io: &mut Io, mode: Mode, dir: &Path, cards: Option<&AgentShots>) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let timeout = arg_f64("--settle-timeout")?.unwrap_or(600.0);
    // A still must not depend on how long anything ran: the water's clock is fixed, its FFT runs every frame.
    if let Some(w) = io.renderer.water.get() {
        w.set_time(WATER_CLOCK_S);
        w.set_always(true);
    }
    // Keep worker ordering through a moving clip as well as its
    // initial settle. The live host gets its order back on every exit.
    let _kit_order = io.models.kit.as_ref()
        .filter(|_| crate::last_switch("sync-capture").unwrap_or(false))
        .map(|kit| kit.sort_capture_keys());
    let result = run_mode(io, mode, dir, timeout, cards);
    let base = io.args.look.sky;
    // back to the live calendar (the game's date at the start, `--no-live-calendar` always)
    eo_look::sun::release_day();
    eo_sky::clouds::set_sky_state(None);
    eo_sky::clouds::set_sky_oktas(None);
    eo_sky::clouds::set_game_day(None);
    io.renderer.look.set_time_of_day(io.args.time_of_day);
    io.renderer.look.set_sky_options(base);
    set_world_clock(io.renderer, io.renderer.look.sky.world_time(), FRAME_S);
    result
}

fn run_mode(io: &mut Io, mode: Mode, dir: &Path, timeout: f64, cards: Option<&AgentShots>) -> Result<()> {
    match mode {
        Mode::File(path) => {
            let loaded;
            let specs = match cards {
                Some(c) => &c.specs,
                None => {
                    loaded = load_specs(&path)?;
                    &loaded
                }
            };
            let gf = GeoFrame::of_city(&io.world.city.meta);
            let common = common_json(io, "shots");
            let (aspect, far) = (io.aspect(), file_far(io.args));
            let mut n = 0;
            for spec in specs.iter().filter(|s| cards.is_some() || wanted(&s.name)) {
                if let Some(c) = cards {
                    anyhow::ensure!(Instant::now() < c.deadline, "shot_agents: job deadline exceeded");
                }
                let mut shot = resolve(spec, io.world, &gf, io.args, aspect, far);
                shot.info.insert("shots_file".into(), json!(path.display().to_string()));
                stage_subject(io, &spec.name, &mut shot);
                if let Some((feet, heading)) = spec.person {
                    // The player's body (the first pool person), standing; the simulated people near it hidden.
                    let h = heading.to_radians();
                    let body = io.agents.lib.as_deref().and_then(|l| eo_agents::feed::player_body(l, feet.to_array(), h.sin().atan2(-h.cos()), 0.0, 0.0, 0.0));
                    shot.info.insert("person".into(), json!({ "feet": feet.to_array(), "heading_deg": heading, "drawn": body.is_some() }));
                    if body.is_none() {
                        shot.notes.push("no person: the agent library has no people (the optional people assets are absent)".into());
                    }
                    // the body on a landmark deck: its contact occlusion and the room's light (eo-render deck_rooms.rs).
                    let height = io.agents.lib.as_deref().map_or(1.75, |l| l.meta.drawn_height(0));
                    eo_render::deck_rooms::set_player(body.is_some().then_some((feet.to_array(), height)));
                    shot.extras.extend(body);
                    io.agents.hide_near.push((feet.as_vec3().to_array(), 0.8));
                }
                place_vehicles(io, &gf, spec, &mut shot);
                io.renderer.look.set_transport_selection(spec.transport);
                shot.info.insert("light_transport".into(), json!(spec.transport.names().collect::<Vec<_>>()));
                shot.info.insert("transport_fast".into(), json!(eo_render::transport::fast()));
                let result = shoot_until(io, &common, &shot, dir, timeout, cards.map(|c| c.deadline));
                io.renderer.look.set_transport_selection(Default::default());
                eo_render::deck_rooms::set_player(None);
                io.agents.hide_near.clear();
                result?;
                n += 1;
            }
            println!("shots: {n} shots in {}", dir.display());
            Ok(())
        }
        Mode::SceneCards => super::scene_cards::run(io, dir, timeout),
        Mode::Clip(path) => super::clip::run(io, &path, dir, timeout),
        Mode::ScaleCard => super::scale_card::run(io, dir, timeout),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::groundscale;
    use eo_data::roof_colours::PlanFrame;
    use eo_landmarks::data::LandmarksJs;

    #[test]
    fn shot_portrait_skin_probe_preserves_normal_capture_without_timings() {
        for scene in [false, true] {
            for logs in [false, true] {
                assert!(sample_skin_on_candidate(true, scene, logs));
                assert_eq!(sample_skin_on_candidate(false, scene, logs), scene && logs);
            }
        }
    }

    #[test]
    fn shot_portrait_selects_only_the_installed_walkers_slot() {
        let ordinary = GpuAgent { model: 5, scale: 1.0, ..Default::default() };
        let actor = GpuAgent { model: 42, scale: 1.0, ..Default::default() };
        let candidates = vec![(0, &ordinary, None), (1, &actor, None), (2, &actor, None)];
        let slot = |index, id| eo_agents::feed::WalkerSlot {
            index, id, held: None, action: None, feet: [0.0; 3], style: 0, phase: 0.0, stride_m: 0.0,
        };
        let slots = [slot(0, 71), slot(2, 99)];
        let mut people = candidates.clone();
        assert_eq!(portrait_walker(Some(42), &mut people, &slots, 60.0).unwrap(), 99);
        assert_eq!(people.len(), 1);
        assert_eq!(people[0].0, 2);

        assert!(portrait_walker(None, &mut candidates.clone(), &slots, 60.0).unwrap_err().to_string().contains("installed actor"));
        assert!(portrait_walker(Some(42), &mut candidates.clone(), &slots[..1], 60.0).unwrap_err().to_string().contains("no outdoor portrait walker"));
        assert!(portrait_walker(Some(42), &mut candidates.clone(), &[slot(1, 8), slot(2, 9)], 60.0).is_err());
        assert!(portrait_walker(Some(42), &mut candidates.clone(), &[slot(2, 8), slot(2, 9)], 60.0).is_err());
    }

    #[test]
    fn shot_portrait_follows_the_region_and_walker_after_reposting() {
        let slot = |index, id| eo_agents::feed::WalkerSlot {
            index, id, held: None, action: None, feet: [0.0; 3], style: 0, phase: 0.0, stride_m: 0.0,
        };
        let key = (3u64 << 32) | 7;
        assert_eq!(street_walker_index(&[slot(4, 7), slot(5, key)], key).unwrap(), 5);
        assert_eq!(street_walker_index(&[slot(1, key), slot(7, 7)], key).unwrap(), 1);
        assert!(street_walker_index(&[slot(1, 7)], key).is_err());
        assert!(street_walker_index(&[slot(1, key), slot(1, 7)], key).is_err());
        assert!(street_walker_index(&[slot(1, key), slot(2, key)], key).is_err());
    }

    #[test]
    fn shot_face_rejects_a_body_at_the_lens_and_a_vehicle_between_eye_and_face() {
        let eye = Vec3::new(0.0, 1.56, 1.42);
        let aim = Vec3::new(0.0, 1.5, 0.0);
        let radius = eo_agents::feed::BODY_RADIUS_M as f32;
        let lo = Vec3::new(-radius, 0.0, -radius);
        let hi = Vec3::new(radius, 1.75, radius);
        assert!(face_segment_hits(eye - eye, aim - eye, lo, hi));
        assert!(!face_segment_hits(eye + Vec3::X, aim + Vec3::X, lo, hi));
        assert!(face_segment_hits(eye, aim, Vec3::new(-1.0, 0.2, 0.6), Vec3::new(1.0, 1.7, 1.2)));
        assert!(!face_segment_hits(eye, aim, Vec3::new(-1.0, 0.2, -2.0), Vec3::new(1.0, 1.7, -0.5)));
        assert!(!face_segment_hits(eye, aim, Vec3::new(-1.0, 0.2, 0.6), Vec3::new(1.0, 1.2, 1.2)));
    }

    #[test]
    fn shot_face_depth_reports_the_surface_on_the_aim_axis() {
        let cam = camera(DVec3::ZERO, 0., 0., 26., 20000., 1.);
        let mut d = vec![0.; 9];
        d[4] = 1.;
        let depth = super::super::depth_probe::Depth::new(3, 3, d, cam);
        let centre = centre_depth(&depth);
        assert_eq!(centre["pixel"], json!([1, 1]));
        assert!((centre["surface_view_z_m"].as_f64().unwrap() - f64::from(cam.near)).abs() < 1e-5);
        let sky = super::super::depth_probe::Depth::new(3, 3, vec![0.; 9], cam);
        assert!(centre_depth(&sky)["surface_view_z_m"].is_null());
    }

    #[test]
    fn shot_portrait_eye_camera_requires_a_single_target() {
        assert!(!follows_portrait_eyes(&json!({"npc":"portrait"})).unwrap());
        assert!(follows_portrait_eyes(&json!({"npc":"portrait","follow_eyes":true})).unwrap());
        for bad in [
            json!({"npc":"portrait","follow_eyes":1}),
            json!({"npc":"pair","follow_eyes":true}),
            json!({"npc":"portrait","follow_eyes":true,"aim_height_m":1.56}),
        ] {
            assert!(follows_portrait_eyes(&bad).is_err());
        }
    }

    #[test]
    fn shot_portrait_aim_defaults_to_the_face_and_clamps_to_the_crown() {
        let aim = |spec| portrait_aim_height(&spec, 1.52, 1.83);
        assert_eq!(aim(json!({})).unwrap(), 1.52);
        assert_eq!(aim(json!({"aim_height_m":0.88})).unwrap(), 0.88);
        assert_eq!(aim(json!({"aim_height_m":-0.3})).unwrap(), 0.0);
        assert_eq!(aim(json!({"aim_height_m":1e100})).unwrap(), 1.83);
        assert!(aim(json!({"aim_height_m":"NaN"})).is_err());
    }

    #[test]
    fn shot_portrait_requires_the_framed_walker_in_the_final_upload() {
        let framed = json!({"npc":"portrait","model":42,"walker_id":99});
        let receipt = |model, upload: Value| json!({"agents":{"metahuman_actor":{"model":model,"uploaded":upload}}});
        let matching = json!({"walker_id":99});
        assert!(check_portrait_upload(&framed, Some(&receipt(42, matching.clone()))).is_ok());
        assert!(check_portrait_upload(&framed, None).is_err());
        assert!(check_portrait_upload(&framed, Some(&receipt(42, Value::Null))).is_err());
        assert!(check_portrait_upload(&framed, Some(&receipt(42, json!({"walker_id":null})))).is_err());
        assert!(check_portrait_upload(&framed, Some(&receipt(42, json!({"walker_id":98})))).is_err());
        assert!(check_portrait_upload(&framed, Some(&receipt(43, matching))).is_err());
    }

    #[test]
    fn shot_portrait_slot_requires_the_selected_cast_member_and_its_walker() {
        let spec = json!({"npc":"portrait", "portrait_slot":1, "model":43, "walker_id":99});
        assert_eq!(portrait_slot(&spec, "portrait").unwrap(), Some(1));
        assert!(portrait_slot(&spec, "face").is_err());
        for value in [json!(-1), json!(0.5), json!(8), json!("0"), Value::Null] {
            assert!(portrait_slot(&json!({"portrait_slot":value}), "portrait").is_err());
        }
        let status = || json!({"agents":{"metahuman_actor":{"model":42,"members":[
            {"model":42,"uploaded":{"agent_index":2,"position_scale":[1.,2.,3.,1.]}},
            {"model":43,"uploaded":{"agent_index":4,"position_scale":[5.,6.,7.,1.]}}
        ]}}});
        let actual = shot_rendering_receipt(true, false, status, |m, i, p| {
            (m == 43 && i == 4 && p == [5.,6.,7.,1.]).then_some(99)
        });
        check_portrait_upload(&spec, actual.as_ref()).unwrap();
        let mut wrong = spec.clone();
        for slot in [0, 2] {
            wrong["portrait_slot"] = json!(slot);
            assert!(check_portrait_upload(&wrong, actual.as_ref()).is_err());
        }
        let missing = shot_rendering_receipt(true, false, status, |_,_,_| None);
        assert!(check_portrait_upload(&spec, missing.as_ref()).is_err());
    }

    #[test]
    fn shot_portrait_receipt_uses_only_the_final_upload() {
        let status = || json!({"agents":{"metahuman_actor":{"model":42,"uploaded":{
            "agent_index":2,"position_scale":[1.0, 2.0, 3.0, 1.0]
        }}}});
        let walker = |model, index, placement| {
            assert_eq!((model, index, placement), (42, 2, [1.0, 2.0, 3.0, 1.0]));
            Some(99)
        };
        let path = "/agents/metahuman_actor/uploaded/walker_id";
        for (actor, diagnostics) in [(true, false), (false, true)] {
            let report = shot_rendering_receipt(actor, diagnostics, status, walker).unwrap();
            assert_eq!(report.pointer(path), Some(&json!(99)));
        }
        assert!(shot_rendering_receipt(false, false, || panic!(), walker).is_none());
        let stale = shot_rendering_receipt(true, false, status, |_, _, _| None).unwrap();
        assert_eq!(stale.pointer(path), Some(&Value::Null));
        let missing = shot_rendering_receipt(true, false, || json!({"agents":{"metahuman_actor":{"model":42,"uploaded":null}}}), |_, _, _| panic!()).unwrap();
        assert_eq!(missing.pointer("/agents/metahuman_actor/uploaded"), Some(&Value::Null));
    }

    #[test]
    fn people_receiver_receipt_tracks_original_commands_and_rejects_bad_partitions() {
        let commands = [
            [6, 9, 0, 1, 0], [3, 0, 1, 0, 1], [3, 2, 0, 1, 2], [6, 1, 3, 3, 4],
            [9, 1, 0, 0, 5], [9, 1, 0, 0, 6], // other command lists
        ];
        let sample = people_receiver_receipt(1, 4, [2, 1], &[1..2, 3..4], &commands).unwrap();
        assert_eq!(sample["submitted"], json!([{"mesh":3, "command":[6,1,3,3,4]}]));
        assert_eq!(people_receiver_receipt(1, 4, [0, 3], &[1..2, 3..4], &commands).unwrap()["nonempty_draws"], 0);
        assert!(people_receiver_receipt(1, 4, [2, 1], &[1..2, 1..2], &commands).is_err());
        assert!(people_receiver_receipt(1, 4, [2, 1], &[1..2, 3..5], &commands).is_err());
        assert!(people_receiver_receipt(1, 4, [2, 1], &[1..2], &commands).is_err());
        for (prefix, counts, run) in [
            (1, [2, 1], 4..6), // glass or shadow
            (1, [2, 1], 0..2), // overlaps a vehicle
            (1, [0, 4], 1..3), // forward-only replay duplicates slots
            (1, [0, 2], 1..3), // forward-only replay omits slots
            (1, [2, 2], 1..3), // suffix duplicated
            (1, [2, 0], 1..3), // suffix missing
            (0, [2, 2], 1..3), // missing prefix
            (1, [u32::MAX, 4], 1..3),
        ] {
            assert!(people_receiver_receipt(prefix, 4, counts, &[run], &commands).is_err());
        }
        assert!(people_receiver_receipt(1, 4, [2, 1], &[1..3], &commands[..3]).is_err());
        assert_eq!(people_receiver_receipt(0, 4, [0, 0], &[], &[]).unwrap()["nonempty_draws"], 0);
    }

    #[test]
    fn path_reference_fixed_shots_reach_native_limit_only_for_the_path_tracer() {
        let limit = eo_render::rt_path_trace::REFERENCE_FRAMES;
        assert_eq!(fixed_shot_frames(limit, false), TAA_MAX_FRAMES);
        assert_eq!(fixed_shot_frames(limit, true), 1024);
        assert_eq!(fixed_shot_frames(usize::MAX, true), limit);
        assert_eq!(fixed_shot_frames(limit - 1, true), limit - TAA_STEP);
        for path in [false, true] {
            assert_eq!(fixed_shot_frames(0, path), 72);
            assert_eq!(fixed_shot_frames(72, path), 72);
        }
        assert!(!shot_candidate(TAA_MAX_FRAMES, Some(limit)));
        assert!(shot_candidate(limit, Some(limit)));
    }

    #[test]
    fn car_receiver_receipt_counts_only_submitted_opaque_draws() {
        let commands = [[9, 2, 0, 0, 0], [0, 5, 0, 0, 0], [6, 0, 0, 0, 0], [12, 3, 0, 0, 0]];
        let car = car_receiver_receipt(3, &commands).unwrap();
        assert_eq!(car["mesh_ids"], json!([0]));
        assert_eq!(car["mesh_instances"], 2);
        assert_eq!(car["indexed_triangles"], 6);
        assert_eq!(car_receiver_receipt(0, &commands).unwrap()["nonempty_draws"], 0);
        assert!(car_receiver_receipt(5, &commands).is_err());
    }

    #[test]
    fn shot_capture_covers_all_possible_final_images() {
        for end in [TAA_MAX_FRAMES, ONE_CAMERA_MAX_FRAMES] {
            let candidates: Vec<_> = (1..=end).filter(|&n| shot_candidate(n, None)).collect();
            assert_eq!(candidates, (TAA_MIN_FRAMES..=end).step_by(TAA_STEP).skip(1).collect::<Vec<_>>());
            for fixed in candidates {
                let copies = (1..=end).filter(|&n| shot_candidate(n, Some(fixed))).collect::<Vec<_>>();
                assert_eq!(copies, [fixed]);
            }
        }
    }

    #[test]
    fn shot_shadow_changes_exclude_previous_poses_and_allow_residency_to_fall() {
        let prior = json!({
            "plans":70, "requested":700, "mapped":560, "unmapped":140,
            "allocations":220, "invalidated":210, "evicted":2, "held":8,
            "static_redraws":240, "static_reuse":320, "posed_redraws":560, "receipts":68,
            "depth_samples":{"stride":8, "candidates":3500, "mapped":3200, "misses":300,
                "overflow":12, "clipmap_address_reads":5200, "clipmap_repeated_reads":0}
        });
        let mut end = json!({
            "plans":72, "requested":711, "mapped":570, "unmapped":141,
            "allocations":221, "invalidated":214, "evicted":2, "held":5,
            "static_redraws":242, "static_reuse":328, "posed_redraws":570, "receipts":69,
            "depth_samples":{"stride":8, "candidates":3507, "mapped":3204, "misses":303,
                "overflow":12, "clipmap_address_reads":5213, "clipmap_repeated_reads":0}
        });
        let shot = shot_shadow_changes(&prior, &end).unwrap();
        assert_eq!(shot["plans"], 2);
        assert_eq!(shot["receipts"], 1);
        assert_eq!(shot["allocations"], 1);
        assert_eq!(shot["invalidated"], 4);
        assert_eq!(shot["evicted"], 0);
        assert_eq!(shot["held_before"], 8);
        assert_eq!(shot["held_after"], 5);
        assert_eq!(shot["depth_samples"]["misses"], 3);
        assert_eq!(shot["depth_samples"]["clipmap_address_reads"], 13);
        assert!(shot_shadow_changes(&end, &prior).is_none());
        assert!(shot_shadow_changes(&Value::Null, &end).is_none());
        end["depth_samples"]["stride"] = 16.into();
        assert!(shot_shadow_changes(&prior, &end).is_none());
        end["depth_samples"]["stride"] = 8.into();
        end["depth_samples"]["mapped"] = 3205.into();
        assert!(shot_shadow_changes(&prior, &end).is_none());
    }

    #[test]
    fn shot_bounds_preserve_zero_and_reject_missing_or_reset_counts() {
        assert_eq!(shot_bound_sums(&[12, 8, 4], &[16, 8, 7]), Some(vec![4, 0, 3]));
        assert_eq!(shot_bound_sums(&[12, 8], &[16]), None);
        assert_eq!(shot_bound_sums(&[12, 8], &[16, 2]), None);
    }

    #[test]
    fn shot_feedback_reaches_each_image_before_tickets_expire() {
        // Worst case: a callback only runs at an explicit wait or an image read.
        for (pages, clusters, grass) in [
            (true, true, false), (true, false, false), (false, true, false), (false, false, false),
            (true, true, true), (true, false, true), (false, true, true), (false, false, true),
        ] {
            let mut feedback = ShotFeedback::new(pages, clusters, grass);
            let mut complete = 0;
            for frame in 1..=ONE_CAMERA_MAX_FRAMES {
                if feedback.before_draw() {
                    complete = frame - 1;
                }
                if clusters {
                    assert!(frame - complete <= eo_render::cluster_draw::FEEDBACK_SLOTS);
                }
                if grass {
                    assert!(frame - complete <= eo_render::bounds::FEEDBACK_SLOTS);
                }
                if frame >= TAA_MIN_FRAMES && frame % TAA_STEP == 0 {
                    if pages || grass {
                        assert!(complete > 0 && frame - complete <= eo_render::bounds::FEEDBACK_SLOTS);
                    }
                    complete = frame;
                    feedback.pending = 0;
                }
            }
            if !pages && !clusters && !grass {
                assert_eq!(feedback.waits, 0);
            } else if grass && !clusters {
                assert_eq!(feedback.limit, eo_render::bounds::FEEDBACK_SLOTS);
            }
        }
    }

    #[test]
    fn fig_receipt_keeps_capped_commands_separate_from_checked_points() {
        let capture = || eo_render::props::FigBrickCapture {
            counters: json!({"frame":41, "pose":99, "owner":8, "error":0,
                "cuts":[2,2], "indirect":[5000,4000], "points":[5000,4000],
                "commands_valid":true, "projected_c0_issued":true}),
            payload: None,
        };
        let mut out = json!({});
        record_fig_capture(&mut out, capture(), Some(41), Some(99));
        assert_eq!(out["brick_counters"]["indirect"], json!([5000, 4000]));
        assert_eq!(out["brick_counters"]["projected_c0_issued"], true);
        assert!(out.get("brick_skipped").is_some() && out.get("brick").is_none());
        let mut stale = json!({});
        record_fig_capture(&mut stale, capture(), Some(42), Some(99));
        assert!(stale.get("brick_error").is_some() && stale.get("brick_counters").is_none());
    }

    #[test]
    fn fig_receipt_requires_live_owner_pose_and_materials() {
        use eo_render::rt_scene::PosedFigStats;
        let s = PosedFigStats {
            active: true, frame_serial: 41, deformation_key: 99, owner: Some(7),
            scene_ids: [3, 5, 10, 17, 19, 20], materials: [9, 8, 7, 6, 5, 4],
            ..Default::default()
        };
        let roles: Vec<_> = (0..6).map(|i| [i as u32, s.scene_ids[i], s.materials[i]]).collect();
        let mut raster = json!({"frame":41, "pose":99, "objects":roles});
        let mut gpu = json!({"frame":41, "pose":99, "owner":8, "error":0});
        let matched = |s, n: &Value, b: &Value| fig_rt_receipt(s, n, b)["matches_raster_frame"] == true;
        assert!(matched(s, &raster, &gpu));
        gpu["owner"] = json!(0x8000_0008u32);
        assert!(matched(s, &raster, &gpu));
        assert!(!matched(s, &raster, &Value::Null));
        for stale in [
            PosedFigStats { active: false, ..s },
            PosedFigStats { pending: 1, ..s },
            PosedFigStats { owner: Some(8), ..s },
            PosedFigStats { frame_serial: 40, ..s },
            PosedFigStats { deformation_key: 100, ..s },
        ] {
            assert!(!matched(stale, &raster, &gpu), "{stale:?}");
        }
        for field in ["frame", "pose", "error", "owner"] {
            let mut bad = gpu.clone();
            bad[field] = json!(1);
            assert!(!matched(s, &raster, &bad), "{field}");
        }
        for col in 0..3 {
            let mut bad = raster.clone();
            bad["objects"][5][col] = json!(0);
            assert!(!matched(s, &bad, &gpu), "role, ID or material mismatch at column {col}");
        }
        raster["pose"] = json!(100);
        assert!(!matched(s, &raster, &gpu));
    }

    /// (`--capture-lock`) Off unless asked for: the test binary's arguments carry no such switch.
    #[test]
    fn capture_lock_is_off_unless_asked_for() {
        assert!(!capture_lock());
    }

    #[test]
    fn capture_lock_flush_waits_for_workers_and_deferred_packs() {
        let mut packs: PackState = (Some(vec![]), Some(vec![]), Some(0), Some(0));
        assert!(!packs_flushed(&packs, false), "empty arenas can still have work in flight");
        assert!(packs_flushed(&packs, true));
        packs.2 = Some(1);
        assert!(!packs_flushed(&packs, true));
        packs.2 = Some(0);
        packs.1 = Some(vec![(1, 4, true)]);
        assert!(!packs_flushed(&packs, true));
        assert!(packs_flushed(&(None, None, None, None), true));
    }

    #[test]
    fn capture_lock_needs_consecutive_ready_rounds() {
        let mut same = 0;
        for _ in 1..LOCK_STABLE_ROUNDS {
            same = stable_rounds(same, true, true, 0);
        }
        assert_eq!(stable_rounds(same, true, false, 0), 0, "timeout before the final round");
        assert_eq!(stable_rounds(same, true, true, 1), 0, "eviction pending");
        assert_eq!(stable_rounds(same, false, true, 0), 0, "packs changed");
        assert_eq!(stable_rounds(same, true, true, 0), LOCK_STABLE_ROUNDS);
    }

    /// (`--capture-lock`) The sidecar's fingerprints are FNV-1a 64 (the algorithm's published test vectors).
    #[test]
    fn capture_lock_digest_is_fnv1a_64() {
        assert_eq!(digest(b""), "cbf29ce484222325");
        assert_eq!(digest(b"a"), "af63dc4c8601ec8c");
        assert_eq!(digest(b"foobar"), "85944171f73967e8");
    }

    /// (`--capture-lock`) A street tile that lost its decal slot (B37 02-stockton-approach,
    /// tile 5323) is another pack state, and another fingerprint.
    #[test]
    fn capture_lock_pack_states_that_differ_have_different_digests() {
        let a: PackState = (Some(vec![(4949, 0, 54)]), Some(vec![(5323, 3, true)]), Some(22), Some(0));
        let mut b = a.clone();
        assert_eq!(digest(format!("{a:?}").as_bytes()), digest(format!("{b:?}").as_bytes()));
        b.1 = Some(vec![(5323, 3, false)]);
        assert!(a != b);
        assert_ne!(digest(format!("{a:?}").as_bytes()), digest(format!("{b:?}").as_bytes()));
    }

    fn frame() -> GeoFrame {
        let f = eo_data::Frame::sf(); // the city's projection (eo-data's geo test checks it against sf-city.json)
        GeoFrame::new(PlanFrame { center_lat: f.center_lat, center_lon: f.center_lon, m_per_deg_lat: f.m_per_deg_lat, m_per_deg_lon: f.m_per_deg_lon }, groundscale::scale(), groundscale::height_scale())
    }

    /// The landmark buildings are built at their surveyed site and moved
    /// whole onto the scaled plan (`eo_landmarks::set::ground_scale_shift`):
    /// the site's latitude and longitude (the existing unprojection of the
    /// surveyed site) must convert to where the game draws it.
    #[test]
    fn landmark_sites_land_where_their_data_puts_them() {
        let js = LandmarksJs::get();
        let gf = frame();
        let s = gf.scale;
        for id in ["transamerica-pyramid", "coit-tower", "salesforce-tower"] {
            let a = &js.registry[id].anchor;
            let anchor = [a["x"].as_f64().unwrap(), a["z"].as_f64().unwrap()];
            let site = &js.buildings[id];
            // The generator's own centre: Transamerica's frame, Coit's centre, Salesforce's record centroid.
            let centre = if let Some(f) = site.get("frame") {
                [f["cx"].as_f64().unwrap(), f["cz"].as_f64().unwrap()]
            } else if let Some(c) = site.get("centre").and_then(Value::as_array) {
                [c[0].as_f64().unwrap(), c[1].as_f64().unwrap()]
            } else {
                let p: Vec<f64> = site["record"]["points"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                let n = (p.len() / 2) as f64;
                [p.iter().step_by(2).sum::<f64>() / n, p.iter().skip(1).step_by(2).sum::<f64>() / n]
            };
            assert!((centre[0] - anchor[0]).hypot(centre[1] - anchor[1]) < 1e-6, "{id}: the generator's centre {centre:?} is the registry anchor {anchor:?}");
            let d = eo_landmarks::set::ground_scale_shift(js, id);
            let drawn = [anchor[0] + d[0], anchor[1] + d[1]];
            let (lon, lat) = gf.plan.to_lonlat(anchor[0], anchor[1]);
            let g = gf.plan_xz(lat, lon);
            let err = (g[0] - drawn[0]).hypot(g[1] - drawn[1]);
            eprintln!("landmark {id}: surveyed site ({:.2}, {:.2}) = lat {lat:.6}, lon {lon:.6}; converted to game ({:.2}, {:.2}); drawn at ({:.2}, {:.2}); error {err:.2e} m (scale {s})", anchor[0], anchor[1], g[0], g[1], drawn[0], drawn[1]);
            assert!(err < 1e-6, "{id}: lat/lon converts {err} m from where the game draws the landmark");
            // The footprint is real size about the anchor, so a corner of the
            // record converts (s - 1) x its distance from the anchor away from where it is drawn.
            let p: Vec<f64> = site["record"]["points"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let mut worst = 0f64;
            for c in p.chunks_exact(2) {
                let (lon, lat) = gf.plan.to_lonlat(c[0], c[1]);
                let g = gf.plan_xz(lat, lon);
                let drawn = [c[0] + d[0], c[1] + d[1]];
                let off = (g[0] - drawn[0]).hypot(g[1] - drawn[1]);
                let r = (c[0] - anchor[0]).hypot(c[1] - anchor[1]);
                assert!((off - (s - 1.0) * r).abs() < 1e-6, "{id}: corner {c:?} {off} m off, expected {}", (s - 1.0) * r);
                worst = worst.max(off);
            }
            eprintln!("landmark {id}: footprint corners at most {worst:.2} m from their converted position (the building is real size on the {s} x plan)");
        }
    }

    #[test]
    fn a_shot_stands_vehicles_by_body_place_and_heading() {
        let v: Value = serde_json::from_str(r#"[{"name": "a", "eye": [0, 2, 0], "yaw": 0, "pitch": 0, "vehicles": [{"body": "cityBus", "lat": 37.79, "lon": -122.39, "heading": 45}]}, {"name": "b", "eye": [0, 2, 0], "yaw": 0, "pitch": 0}]"#).unwrap();
        let s = parse_specs(&v).unwrap();
        assert_eq!(s[0].vehicles.len(), 1);
        let b = &s[0].vehicles[0];
        assert_eq!((b.body.as_str(), b.lat, b.lon, b.heading_deg, b.paint.as_str()), ("cityBus", 37.79, -122.39, 45.0, "#ffffff"));
        assert!(s[1].vehicles.is_empty(), "no vehicles unless given");
        for bad in [r#"[{"name": "a", "eye": [0, 2, 0], "yaw": 0, "pitch": 0, "vehicles": {"body": "x"}}]"#, r#"[{"name": "a", "eye": [0, 2, 0], "yaw": 0, "pitch": 0, "vehicles": [{"body": "x", "lat": 1}]}]"#, r#"[{"name": "a", "eye": [0, 2, 0], "yaw": 0, "pitch": 0, "vehicles": [{"body": "x", "lat": 1, "lon": 2, "colour": "red"}]}]"#] {
            assert!(parse_specs(&serde_json::from_str(bad).unwrap()).is_err(), "{bad}");
        }
    }

    #[test]
    fn subject_lineup_counts_the_player_and_rejects_invalid_sizes() {
        let solo = parse_subject("one", &json!({"at": [2, 3]})).unwrap();
        assert_eq!(solo.lineup, 1);
        for count in [1, 6, 12] {
            let row = parse_subject("row", &json!({"at": [2, 3], "lineup": count, "model": 4, "walking": true})).unwrap();
            assert_eq!((row.lineup, row.model, row.walking), (count, Some(4), true));
        }
        for bad in [json!(0), json!(13), json!(-1), json!(2.5), json!("6"), Value::Null] {
            assert!(parse_subject("row", &json!({"at": [2, 3], "lineup": bad})).is_err());
        }
    }

    #[test]
    fn light_transport_shot_selection_is_local_and_checked() {
        let mut input = json!([{"name":"a","eye":[0,2,0],"yaw":0,"pitch":0,"transport_only":"gi-stability"},
                               {"name":"b","eye":[0,2,0],"yaw":0,"pitch":0}]);
        let shots = parse_specs(&input).unwrap();
        assert_eq!(shots[0].transport, eo_render::transport::Selection::only("gi-stability").unwrap());
        assert_eq!(shots[1].transport, Default::default());
        input[0]["transport_only"] = json!("unknown");
        assert!(parse_specs(&input).is_err());
    }

    #[test]
    fn a_shot_names_its_day_and_its_sky() {
        let v: Value = serde_json::from_str(r#"[{"name": "a", "eye": [0, 2, 0], "yaw": 0, "pitch": 0, "day_of_year": 103, "sky": "cirrus", "game_day": 2}, {"name": "b", "eye": [0, 2, 0], "yaw": 0, "pitch": 0}]"#).unwrap();
        let s = parse_specs(&v).unwrap();
        assert_eq!(s[0].day, Some(103.0));
        assert_eq!(s[0].sky, Some(eo_sky::clouds::SkyState::Cirrus));
        assert_eq!(s[0].game_day, Some(2));
        assert_eq!((s[1].day, s[1].sky, s[1].game_day), (None, None, None));
        for bad in [r#"[{"name": "a", "eye": [0, 2, 0], "yaw": 0, "pitch": 0, "day_of_year": 0}]"#, r#"[{"name": "a", "eye": [0, 2, 0], "yaw": 0, "pitch": 0, "sky": "storm"}]"#, r#"[{"name": "a", "eye": [0, 2, 0], "yaw": 0, "pitch": 0, "game_day": 1.5}]"#] {
            assert!(parse_specs(&serde_json::from_str(bad).unwrap()).is_err(), "{bad}");
        }
    }

    #[test]
    fn shot_files_parse_both_geo_forms_and_local_poses() {
        let v: Value = serde_json::from_str(
            r#"[
                {"name": "a", "geo": {"lat": 37.7952, "lon": -122.4028, "alt": 110, "range": 800, "fov": 35, "heading": 30, "tilt": 75}, "time_of_day": 13, "weather": "clear"},
                {"name": "b", "lat": 37.7952, "lon": -122.4028, "alt": 110, "range": 800, "fov": 35, "heading": 30, "tilt": 75},
                {"name": "c", "eye": [1, 2, 3], "yaw": 90, "pitch": -10, "fov": 50, "weather": "marine"},
                {"name": "d", "eye": [1, 2, 3], "look_at": [11, 2, 3], "_comment": "x"}
            ]"#,
        )
        .unwrap();
        let s = parse_specs(&v).unwrap();
        assert!(matches!(s[0].pose, Pose::Geo { tilt, .. } if tilt == 75.0) && s[0].fov == 35.0 && s[0].hour == Some(13.0) && s[0].weather == Some(Kind::Clear));
        assert!(matches!(s[1].pose, Pose::Geo { heading, .. } if heading == 30.0) && s[1].fov == 35.0);
        assert!(matches!(s[2].pose, Pose::YawPitch { yaw, pitch, .. } if yaw == 90.0 && pitch == -10.0) && s[2].weather == Some(Kind::Marine));
        assert!(matches!(s[3].pose, Pose::LookAt { .. }) && s[3].fov == GAME_FOV_Y_DEG as f64);
        // look_at due east: yaw 90 degrees, level.
        let (yaw, pitch) = aim(DVec3::new(1.0, 2.0, 3.0), DVec3::new(11.0, 2.0, 3.0), 0.0);
        assert!((yaw.to_degrees() - 90.0).abs() < 1e-9 && pitch.abs() < 1e-12);
        // north is -z.
        let (yaw, _) = aim(DVec3::ZERO, DVec3::new(0.0, 0.0, -5.0), 1.0);
        assert!(yaw.abs() < 1e-12);
        for bad in [r#"[{"name": "x", "eye": [1, 2, 3]}]"#, r#"[{"name": "x", "geo": {"lat": 1, "lon": 2}}]"#, r#"[{"name": "x/y", "eye": [1, 2, 3], "yaw": 0, "pitch": 0}]"#, r#"[{"name": "x", "eye": [1, 2, 3], "yaw": 0, "pitch": 0, "tlit": 3}]"#, r#"[{"name": "x", "eye": [0, 0, 0], "yaw": 0, "pitch": 0}, {"name": "x", "eye": [0, 0, 0], "yaw": 0, "pitch": 0}]"#] {
            assert!(parse_specs(&serde_json::from_str(bad).unwrap()).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_still_names_the_doors_that_stand_open() {
        let shot = |more: &str| parse_specs(&serde_json::from_str(&format!(r#"[{{"name":"hall","eye":[0,3,0],"yaw":0,"pitch":0{more}}}]"#)).unwrap());
        let ok = shot(r#","walker":1.59,"open":["front_door"]"#).unwrap();
        let (eye, open) = crate::bench::clip::still_walker(ok[0].input.as_object().unwrap()).unwrap().unwrap();
        assert_eq!((eye, open.len()), (1.59, 1));
        for bad in [r#","open":["front_door"]"#, r#","walker":9"#, r#","walker":true,"open":"front_door""#] {
            assert!(shot(bad).is_err(), "{bad}");
        }
        assert!(crate::bench::clip::still_walker(shot("").unwrap()[0].input.as_object().unwrap()).unwrap().is_none());
    }

    #[test]
    fn shot_agents_requires_selected_locked_stills_without_shared_world_overrides() {
        let end = Instant::now() + std::time::Duration::from_secs(1);
        let shot = || parse_specs(&json!([{"name":"near","eye":[0,3,0],"yaw":0,"pitch":0}])).unwrap();
        assert!(AgentShots::checked(shot(), end, true, true).is_ok());
        let portrait = parse_specs(&json!([{"name":"photo","eye":[0,3,0],"yaw":0,"pitch":0,
            "photo":{"focal_mm":50}}])).unwrap();
        assert!(AgentShots::checked(portrait, end, true, true).is_err());
        assert!(AgentShots::checked(vec![], end, true, true).is_err());
        assert!(AgentShots::checked(shot(), end, false, true).is_err());
        assert!(AgentShots::checked(shot(), end, true, false).is_err());
        for key in ["walker", "lift_pose", "agent_sim_time_s", "bay_wind_mps", "frame", "transport_only"] {
            let mut input = shot();
            input[0].input[key] = json!(1);
            assert!(AgentShots::checked(input, end, true, true).is_err(), "{key}");
        }
    }

    #[test]
    fn explicit_shot_agent_steps_require_both_capture_controls_and_an_accepted_frame() {
        for (sync, lock) in [(false, false), (true, false), (false, true)] {
            assert!(still_steps(Some(120), sync, lock).is_err());
            assert_eq!(still_steps(None, sync, lock).unwrap(), 120);
        }
        assert_eq!(still_steps(Some(119), true, true).unwrap(), 119);
        let agents = json!({"ready":true,"sync_capture":true,"feed_late_steps":0,"sim_time_s":12.0});
        let settle = json!({"settled":true,"stale_left":0,"lock":{"locked":true,"flushed":true}});
        let frame = Some((720, 12.0));
        assert!(check_still_step(120, &agents, frame, 12., true, &settle).is_ok());
        for wrong in [None, Some((719, 12.)), Some((720, 11.99))] {
            assert!(check_still_step(120, &agents, wrong, 12., true, &settle).is_err());
        }
        assert!(check_still_step(120, &agents, frame, 11.99, true, &settle).is_err());
        assert!(check_still_step(120, &agents, frame, 12., false, &settle).is_err());
        for key in ["ready", "sync_capture", "feed_late_steps", "sim_time_s"] {
            let mut missing = agents.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert!(check_still_step(120, &missing, frame, 12., true, &settle).is_err());
        }
        let mut stale = settle.clone();
        stale["stale_left"] = json!(1);
        assert!(check_still_step(120, &agents, frame, 12., true, &stale).is_err());
        stale.as_object_mut().unwrap().remove("stale_left");
        assert!(check_still_step(120, &agents, frame, 12., true, &stale).is_err());
        for key in ["/settled", "/lock/locked", "/lock/flushed"] {
            let mut failed = settle.clone();
            *failed.pointer_mut(key).unwrap() = json!(false);
            assert!(check_still_step(120, &agents, frame, 12., true, &failed).is_err());
        }
    }

    #[test]
    fn shot_agent_steps_never_inherit_an_override_and_restore_the_callers_rail_time() {
        for saved in [None, Some(48.0)] {
            let mut rail = saved;
            for fail in [true, false] {
                let result = with_still_rail(&mut rail, std::mem::replace, |time| {
                    assert_eq!(*time, None);
                    *time = Some(3.0);
                    if fail { bail!("interrupted capture"); }
                    Ok(())
                });
                assert_eq!(result.is_err(), fail);
                assert_eq!(rail, saved);
            }
        }
    }

    #[test]
    fn shot_agent_steps_are_independent_of_neighbors_and_rail_time() {
        let shots = parse_specs(&json!([
            {"name":"start","eye":[0,3,0],"yaw":0,"pitch":0,"agent_steps":1},
            {"name":"default","eye":[0,3,0],"yaw":0,"pitch":0,"agent_sim_time_s":3},
            {"name":"end","eye":[0,3,0],"yaw":0,"pitch":0,"agent_steps":600},
            {"name":"again","eye":[0,3,0],"yaw":0,"pitch":0}
        ])).unwrap();
        assert_eq!(shots.iter().map(|s| s.agent_steps).collect::<Vec<_>>(), [Some(1), None, Some(600), None]);
    }

    #[test]
    fn camera_walker_submissions_join_only_live_camera_ranges_and_deduplicate() {
        let person = eo_agents::GpuModel {
            class: eo_agents::CLASS_PERSON, meshes: [0, 1, 2, 3], ..Default::default()
        };
        let feed = [GpuAgent { scale: 1., ..Default::default() }; 5];
        let walkers = [(101, 0), (202, 1), (303, 2), (404, 3), (505, 4)];
        let opaque = [[3, 2, 0, 0, 0], [0, 1, 0, 0, 2]];
        let transparent = [[3, 2, 0, 0, 0], [3, 1, 0, 0, 2]];
        // Index 5 is an appended occupant. The last entry is stale.
        let scatter = [0, 5, 1 << 28 | 1, 4];
        let read = |scatter: &[u32]| camera_walker_submissions(
            walkers.into_iter(), &feed, &[person], &opaque, &transparent, scatter, &[1, 2, 2, 5],
        );
        let receipt = read(&scatter).unwrap();
        assert_eq!(receipt["indirect_walker_keys"], json!([101, 202]));
        assert_eq!(receipt["hero_walker_keys"], json!([202, 303]));
        assert_eq!(receipt["walker_keys"], json!([101, 202, 303]));
        assert_eq!(receipt["unique_walkers"], 3);
        assert!(receipt["pixel_visible_walkers"].is_null());
        assert!(read(&scatter[..2]).is_err());
        assert!(read(&[0, 5, 1, 4]).is_err());
    }

    #[test]
    fn shot_walker_cap_ignores_padding_between_logged_frames() {
        let stride = CrowdSamples::ROW_BYTES as usize / 8;
        let width = eo_render::QUERIES_PER_FRAME as usize;
        let expected: Vec<_> = (1..=CROWD_SAMPLES as u64 * width as u64).collect();
        let mut batch = vec![u64::MAX; stride * super::super::TS_FRAMES];
        for (row, ticks) in batch.chunks_exact_mut(stride).zip(expected.chunks_exact(width)) {
            row[..width].copy_from_slice(ticks);
        }
        assert_eq!(CrowdSamples::live_rows(&batch), expected);
    }

    #[test]
    fn shot_walker_cap_times_one_window_and_rejects_missing_frames() {
        let slots: Vec<_> = (0..TAA_MAX_FRAMES).filter_map(CrowdSamples::slot).collect();
        assert_eq!(slots, (0..CROWD_SAMPLES).collect::<Vec<_>>());
        let mut frame = vec![0; eo_render::QUERIES_PER_FRAME as usize];
        frame[0] = 100;
        frame[1] = 102;
        frame[eo_render::Q_LATE_DRAW as usize + 1] = 107;
        frame[eo_render::look::Q_POST as usize + 1] = 110;
        let cpu = [1.; CROWD_SAMPLES];
        let mut data = frame.repeat(CROWD_SAMPLES);
        let result = CrowdSamples::receipt(&cpu, &data, 0.5).unwrap();
        assert_eq!(result["gpu_ms"][0], 5.);
        let serial = result["gpu_serial_ms"][0].as_array().unwrap();
        assert_eq!(serial.iter().map(|v| v.as_f64().unwrap()).sum::<f64>(), 5.);
        data[0] = 0;
        assert!(CrowdSamples::receipt(&cpu, &data, 0.5).is_err());
        assert!(CrowdSamples::receipt(&cpu, &frame, 0.5).is_err());
    }

    #[test]
    fn shot_walker_cap_requires_a_fixed_step_and_a_fixed_camera() {
        let mut input = json!([{"name":"eye", "eye":[0,3,0], "yaw":0, "pitch":0, "walker_cap":0}]);
        assert!(parse_specs(&input).is_err());
        input[0]["agent_steps"] = json!(120);
        for cap in [0, 10, 50, 100, 500] {
            input[0]["walker_cap"] = json!(cap);
            assert!(parse_specs(&input).is_ok());
        }
        for invalid in [
            json!(null),
            json!(false),
            json!(-1),
            json!(1.5),
            json!("10"),
            json!(u64::MAX),
        ] {
            input[0]["walker_cap"] = invalid;
            assert!(parse_specs(&input).is_err());
        }
        input[0]["walker_cap"] = json!(10);
        input[0]["frame"] = json!({"npc":"portrait"});
        assert!(parse_specs(&input).is_err());
    }

    #[test]
    fn shot_walker_pool_bounds_the_requested_count_and_is_local_to_one_view() {
        let mut input = json!([{"name":"eye","eye":[0,3,0],"yaw":0,"pitch":0,"agent_steps":120,
            "walker_pool":640},{"name":"next","eye":[1,3,0],"yaw":0,"pitch":0}]);
        assert!(parse_specs(&input).is_err());
        input[0]["walker_cap"] = json!(500);
        let shots = parse_specs(&input).unwrap();
        assert_eq!(shots[0].input["walker_pool"], 640);
        assert!(shots[1].input.get("walker_pool").is_none());
        for n in [json!(499), json!(0), json!(-1), json!(500.1), json!(u64::MAX)] {
            input[0]["walker_pool"] = n;
            assert!(parse_specs(&input).is_err());
        }
    }

    #[test]
    fn shot_walker_cap_reserves_human_slots_and_keeps_their_birth_keys() {
        use eo_sim::output::{AgentBuffer, AgentInstance, NpcBodyKind, NpcRichState, WalkerLook};
        let mut frame = eo_sim::world::Frame::default();
        frame.regions.push(AgentBuffer {
            walkers: [9, 5, 7].map(|id| AgentInstance {
                id, pos: [id as f32, 0., 0.], ..Default::default()
            }).to_vec(),
            walker_looks: [9, 5, 7].map(|id| WalkerLook {
                id, birth: id + 40, cast_page: true,
            }).to_vec(),
            npc_rich: vec![NpcRichState {
                walker_id: 5, body_kind: NpcBodyKind::CompanionDog, ..Default::default()
            }],
            ..Default::default()
        });
        assert_eq!(cap_walkers(&mut frame, Vec3::ZERO, 1), 2);
        let row = &frame.regions[0];
        assert_eq!(row.walkers.len(), 1);
        assert_eq!(row.walkers[0].id, 7);
        assert_eq!(row.walker_looks, [WalkerLook { id: 7, birth: 47, cast_page: true }]);
    }

    #[test]
    fn shot_walker_cap_preserves_order_and_traffic_across_origins_and_ties() {
        use eo_sim::output::{AgentBuffer, AgentInstance, CorridorInstance, KIND_WALKER_BASE};
        let walker = |id, x| AgentInstance {
            id,
            pos: [x, 0., 0.],
            kind: KIND_WALKER_BASE,
            ..Default::default()
        };
        let mut frame = eo_sim::world::Frame::default();
        frame.regions.push(AgentBuffer {
            origin: [100., 0.],
            walkers: vec![walker(8, 3.), walker(4, 1.), walker(3, -1.)],
            vehicles: vec![AgentInstance::default()],
            ..Default::default()
        });
        frame.corridor.push(CorridorInstance::default());
        frame.corridor.push(CorridorInstance {
            pos: [100., 0., 0.],
            kind: KIND_WALKER_BASE,
            ..Default::default()
        });
        let eye = Vec3::new(100., 2., 0.);
        let mut two = frame.clone();
        assert_eq!(cap_walkers(&mut two, eye, 2), 4);
        assert_eq!(two.regions[0].walkers, [walker(3, -1.)]);
        assert_eq!(two.corridor.len(), 2);
        let mut three = frame.clone();
        assert_eq!(cap_walkers(&mut three, eye, 3), 4);
        assert_eq!(three.regions[0].walkers, [walker(4, 1.), walker(3, -1.)]);
        assert_eq!(cap_walkers(&mut frame, eye, 0), 4);
        assert!(frame.regions[0].walkers.is_empty());
        assert_eq!(frame.regions[0].vehicles.len(), 1);
        assert_eq!(frame.corridor.len(), 1);
    }

    #[test]
    fn shot_agent_steps_reject_invalid_counts_and_unknown_keys() {
        let mut input = json!([{"name":"eye","eye":[0,3,0],"yaw":0,"pitch":0}]);
        input[0]["agent_step"] = json!(119);
        assert!(parse_specs(&input).is_err());
        input[0].as_object_mut().unwrap().remove("agent_step");
        for value in [json!(null), json!(false), json!("119"), json!([]), json!({}),
                      json!(-1), json!(0), json!(1.5), json!(601), json!(u64::MAX), json!(1e100)] {
            input[0]["agent_steps"] = value;
            assert!(parse_specs(&input).is_err(), "{input}");
        }
    }

    #[test]
    fn bay_wind_shots_reject_out_of_range_speeds() {
        let shot = |u: f64| parse_specs(&json!([{"name":"bay", "eye":[0,3,0], "yaw":0, "pitch":0, "bay_wind_mps":u}]));
        for speed in [0.5, 1.0, 5.0, 10.0, 17.0] {
            assert_eq!(shot(speed).unwrap()[0].input["bay_wind_mps"], speed);
        }
        assert!(shot(0.0).is_err() && shot(17.1).is_err());
    }

    #[test]
    fn shot_files_parse_a_geo_eye_pose() {
        let v: Value = serde_json::from_str(
            r#"[
                {"name": "plane", "geo_eye": {"lat": 37.795, "lon": -122.397, "height_m": 1.6, "heading": 250, "pitch": 4, "fov": 46}, "time_of_day": 12.5, "day_of_year": 150},
                {"name": "level", "geo_eye": {"lat": 37.787, "lon": -122.407, "height_m": 1.6, "heading": 10}}
            ]"#,
        )
        .unwrap();
        let s = parse_specs(&v).unwrap();
        assert!(matches!(s[0].pose, Pose::GeoEye { height_m, heading, pitch, .. } if height_m == 1.6 && heading == 250.0 && pitch == 4.0));
        assert!(s[0].fov == 46.0 && s[0].hour == Some(12.5) && s[0].day == Some(150.0));
        assert!(matches!(s[1].pose, Pose::GeoEye { pitch, .. } if pitch == 0.0) && s[1].fov == GAME_FOV_Y_DEG as f64);
        for bad in [
            r#"[{"name": "x", "geo_eye": {"lat": 37.8, "lon": -122.4, "heading": 0}}]"#,
            r#"[{"name": "x", "geo_eye": {"lat": 37.8, "lon": -122.4, "height_m": 1.6, "heading": 0, "tilt": 80}}]"#,
            r#"[{"name": "x", "geo_eye": {"lat": 37.8, "lon": -122.4, "height_m": -1, "heading": 0}}]"#,
            r#"[{"name": "x", "geo_eye": {"lat": 37.8, "lon": -122.4, "height_m": 1.6, "heading": 0}, "eye": [0, 0, 0], "yaw": 0, "pitch": 0}]"#,
            r#"[{"name": "x", "geo_eye": [37.8, -122.4]}]"#,
            // the `EO_CAPTURE_POSES` format is not a shots file (`bench_cameras` falls back to it)
            r#"[{"name": "x", "eye": [1, 2, 3], "yaw": 0.5, "pitch": -0.1, "fov_y_deg": 52, "near": 0.1, "far": 4200, "aspect": 1.78}]"#,
        ] {
            assert!(parse_specs(&serde_json::from_str(bad).unwrap()).is_err(), "{bad}");
        }
    }

    /// A geo pose in the game looks at its target, with the bearing kept.
    #[test]
    fn a_geo_pose_keeps_its_bearing_and_looks_at_its_target() {
        let gf = frame();
        for (heading, tilt) in [(30.0, 75.0), (320.0, 86.0), (160.0, 85.0), (281.0, 85.0)] {
            let (lat, lon, alt) = (37.7952, -122.4028, 110.0);
            let (clat, clon, calt) = look_at_camera(lat, lon, alt, 800.0, heading, tilt);
            let t = DVec3::from(gf.to_game(lat, lon, alt, None).p);
            let c = DVec3::from(gf.to_game(clat, clon, calt, None).p);
            let (yaw, pitch) = aim(c, t, 0.0);
            // The survey frame's metres per degree differ from the ellipsoid's by
            // 0.1 % (east) and 0.4 % (north), so the bearing moves by under 0.15 degrees.
            let dh = (compass(yaw) - heading + 540.0).rem_euclid(360.0) - 180.0;
            assert!(dh.abs() < 0.15, "heading {heading}: {}", compass(yaw));
            assert!(pitch < 0.0 && (90.0 + pitch.to_degrees()) > tilt - 0.5, "tilt {tilt}: {}", 90.0 + pitch.to_degrees());
            let cam = camera(c, yaw, pitch, 35.0, 20000.0, 16.0 / 9.0);
            let to = (t - c).normalize().as_vec3();
            assert!(cam.forward().dot(to) > 0.999_999, "the camera looks at its target");
        }
    }
}
