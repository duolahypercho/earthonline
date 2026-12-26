//! Resident controls use the same revision, preview and undo path as other
//! scene fields. Only persistent settings participate in snapshots.
use super::*;
use crate::agents::residents as runtime;
use eo_player::world::{CollisionWorld, layer};
use glam::DVec3;

pub(super) const KEY: &str = "residents";
const ACTIONS: [&str; 4] = ["interrupt", "stock", "balance", "wave"];

pub(super) fn features() -> Value {
    let mut value = runtime::features();
    value["observe"] = json!({
        "type":"building record ID or null to return", "default":null,
        "description":"Observe a building entrance independently of the player. Following a person takes precedence.",
        "placed":eo_kit::house_plans::all().iter().filter_map(|p|p.needs.as_ref().filter(|n|!n.records.is_empty()).map(|n|json!({"plan":p.id,"records":n.records}))).collect::<Vec<_>>()
    });
    value["clean_view"] = json!({"type":"boolean","default":false,"description":"Hide the map, prompts and log overlay while the resident spectator camera is active. Menus and the player view are unchanged."});
    value["distance_m"] = json!({"min":1.2,"max":6.0,"default":DISTANCE_M,"unit":"m","description":"Spectator distance before clipping against walls."});
    value["yaw_deg"] = json!({"min":-180.,"max":180.,"default":null,"description":"Optional spectator view azimuth, clockwise from north."});
    value["follow_camera"] = json!({
        "type": "boolean", "default": false,
        "requires": "follow: resident ID",
        "scope": "shared live view",
        "description": "Track the selected resident from 2.65 m away, subject to walls. Local controls and temporary views take priority. Set false to return to the player."
    });
    value
}

pub(super) fn controls() -> Value {
    let mut value = runtime::status()["controls"].clone();
    value["follow_camera"] = json!(false);
    value["observe"] = Value::Null;
    value["yaw_deg"] = Value::Null;
    value
}

pub(super) fn merge(current: Option<&Value>, edit: &Value) -> Result<Value> {
    let fields = edit.as_object().context("residents needs an object")?;
    ensure!(!fields.is_empty(), "provide a resident control or action");
    // Shared-engine restore compares each saved field for exact equality.
    // A full checkpoint from before the framing controls must also clear
    // any optional framing overrides set since the checkpoint.
    let full = [
        "follow",
        "follow_camera",
        "observe",
        "yaw_deg",
        "enabled",
        "voice",
        "motion",
        "llm",
        "diagnostics",
    ]
    .iter()
    .all(|k| fields.contains_key(*k));
    let mut merged = if full {
        edit.clone()
    } else {
        current.cloned().unwrap_or_else(controls)
    };
    let values = merged
        .as_object_mut()
        .context("resident controls unavailable")?;
    for (key, value) in fields {
        values.insert(key.clone(), value.clone());
    }
    if fields.get("follow").is_some_and(Value::is_null) && !fields.contains_key("follow_camera") {
        values.insert("follow_camera".into(), json!(false));
    }
    Ok(merged)
}

fn delegate(value: &Value) -> Result<Value> {
    let mut fields = value
        .as_object()
        .context("residents needs an object")?
        .clone();
    if let Some(id) = fields.remove("observe").filter(|v| !v.is_null()) {
        ensure!(
            id.as_str().is_some_and(|s| !s.is_empty()
                && s.len() <= 128
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_:.".contains(c))),
            "residents.observe requires a building record id"
        );
    }
    if let Some(clean) = fields.remove("clean_view") {
        ensure!(
            clean.is_boolean(),
            "residents.clean_view requires a boolean"
        );
    }
    if let Some(distance) = fields.remove("distance_m") {
        ensure!(
            distance.as_f64().is_some_and(|d| (1.2..=6.).contains(&d)),
            "residents.distance_m must be between 1.2 and 6 m"
        );
    }
    if let Some(yaw) = fields.remove("yaw_deg").filter(|v| !v.is_null()) {
        ensure!(
            yaw.as_f64().is_some_and(|y| (-180.0..=180.0).contains(&y)),
            "residents.yaw_deg must be in -180..180"
        );
    }
    if let Some(camera) = fields.remove("follow_camera") {
        let enabled = camera
            .as_bool()
            .context("residents.follow_camera needs a boolean")?;
        ensure!(
            !enabled || fields.get("follow").and_then(Value::as_u64).is_some(),
            "residents.follow_camera requires a resident ID in follow"
        );
    }
    Ok(Value::Object(fields))
}

pub(super) fn validate(value: &Value) -> Result<()> {
    runtime::validate(&delegate(value)?).map_err(anyhow::Error::msg)
}

pub(super) fn apply(value: &Value) -> Result<()> {
    runtime::apply(&delegate(value)?).map_err(anyhow::Error::msg)
}

pub(super) fn persistent(value: &Value) -> Value {
    let mut copy = value.clone();
    if let Some(fields) = copy.as_object_mut() {
        for key in ACTIONS {
            fields.remove(key);
        }
        if fields.get("clean_view").and_then(Value::as_bool) == Some(false) {
            fields.remove("clean_view");
        }
        if fields.get("distance_m").and_then(Value::as_f64) == Some(DISTANCE_M) {
            fields.remove("distance_m");
        }
    }
    copy
}

fn target(value: &Value) -> Option<u32> {
    if value["follow_camera"] != true {
        return None;
    }
    value["follow"].as_u64().and_then(|n| u32::try_from(n).ok())
}

/// Only the rendered camera moves. The player's body, input angles and
/// saved pose remain with the player. A lost target releases the camera.
/// Resolve one location at a time. Searching the city record index runs off
/// the render thread. KitDoors retains ownership of planning and collision.
pub(super) struct Observation {
    id: String,
    pending: Option<std::sync::mpsc::Receiver<Option<u32>>>,
    building: Option<u32>,
    entry: Option<Entrance>,
}

#[derive(Clone, Copy)]
struct Entrance {
    leaf: DVec3,
    outside: DVec3,
    yaw: f32,
}

impl Entrance {
    fn new(leaf: DVec3, mouth: [f64; 2], normal: [f64; 2]) -> Self {
        let outward = DVec3::new(normal[0], 0., normal[1]).normalize_or_zero();
        // Starting a shape cast inside a closed door reports a hit at zero
        // in every direction. Stand clear of the entire recess instead.
        let at = DVec3::new(mouth[0], leaf.y, mouth[1]);
        let clearance = crate::photo::BALL_M + 0.3;
        Self {
            leaf,
            outside: at + outward * (clearance + (leaf - at).dot(outward).max(0.)),
            yaw: (-outward.x).atan2(outward.z) as f32,
        }
    }
}
impl Session {
    pub(in crate::play) fn resident_stream(
        &mut self,
        doors: &mut crate::kit_doors::KitDoors,
        kit: &eo_render::kit::KitRuntime,
    ) -> Option<DVec3> {
        let controls = self.scene.values.get(KEY)?;
        let building = controls["observe"].as_str();
        if self.observation.as_ref().map(|o| o.id.as_str()) != building {
            self.observation = None;
            if let Some(id) = building
                && let Some(kc) = kit.kit_city()
            {
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                let requested = id.to_string();
                std::thread::Builder::new()
                    .name("eo-find-entry".into())
                    .spawn(move || {
                        let index = kc
                            .records
                            .iter()
                            .position(|r| r.id == requested)
                            .and_then(|i| u32::try_from(i).ok());
                        let _ = tx.send(index);
                    })
                    .ok()?;
                self.observation = Some(Observation {
                    id: id.into(),
                    pending: Some(rx),
                    building: None,
                    entry: None,
                });
            }
        }
        if let Some(o) = &mut self.observation
            && let Some(rx) = &o.pending
        {
            match rx.try_recv() {
                Ok(index) => {
                    o.pending = None;
                    o.building = index;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(_) => {
                    o.pending = None;
                }
            }
        }
        // Streets can arrive after the city record. Do not consume the
        // resolved ID until the entry cook can distinguish a missing door.
        if let Some(o) = &mut self.observation
            && let Some(index) = o.building
            && kit.set.streets.is_some()
            && kit.kit_city().is_some()
        {
            o.building = None;
            o.entry = doors.observer_entry(kit, index).map(|e| {
                Entrance::new(
                    DVec3::new(e.leaf_mid[0], e.sill, e.leaf_mid[1]),
                    e.mouth,
                    e.normal,
                )
            });
        }
        self.follow
            .as_ref()
            .map(|p| p.feet)
            .or_else(|| self.observation.as_ref()?.entry.map(|v| v.leaf))
    }
}

pub(super) struct Follow {
    id: u32,
    // The room follows the resident even while the camera smooths or holds.
    feet: DVec3,
    aim: DVec3,
    last: Instant,
    held_since: Option<Instant>,
    eye: DVec3,
    yaw: f32,
}

impl Follow {
    fn camera_state(&mut self, requested: Option<u32>, pending: bool, obstructed: bool) -> &'static str {
        if requested.is_some_and(|cid| cid != self.id) {
            return "waiting_for_resident";
        }
        if !pending && !obstructed {
            self.held_since = None;
            return "engaged";
        }
        // Allow a short-lived obstruction or worker handoff to clear, but
        // never renew the grace period just because the fallback still fits.
        let since = *self.held_since.get_or_insert(self.last);
        let expired = self.last.duration_since(since).as_secs_f64() >= 0.4;
        match (obstructed, expired) {
            (true, false) => "obstructed",
            (true, true) => "blocked",
            (false, false) => "pending",
            (false, true) => "stalled",
        }
    }
}

// A focus change also streams a new road network. During a handoff keep
// the current location until the worker has had a chance to answer.
fn subject(
    request: Option<(u32, runtime::FollowPoint)>,
    entry: Option<Entrance>,
    previous: Option<&Follow>,
    yaw: f32,
) -> Option<(u32, [f64; 3], f32)> {
    match request {
        Some((id, runtime::FollowPoint::Ready(p))) => return Some((id, p, yaw)),
        Some((_, runtime::FollowPoint::Pending)) if previous.is_some() => {
            let f = previous?;
            return Some((f.id, f.feet.to_array(), f.yaw));
        }
        _ => {}
    }
    entry.map(|e| (u32::MAX, e.outside.to_array(), e.yaw))
}

fn aim_at(feet: [f64; 3], previous: Option<DVec3>, dt: f64) -> Option<DVec3> {
    let point = DVec3::from_array(feet) + DVec3::Y * 1.12;
    if !point.is_finite() {
        return None;
    }
    let Some(old) = previous.filter(|p| p.distance_squared(point) < 9.0) else {
        return Some(point);
    };
    Some(old.lerp(point, 1.0 - (-12.0 * dt.clamp(0.0, 0.125)).exp()))
}

pub(super) const DISTANCE_M: f64 = 2.65;

fn frame_target(
    camera: &mut Camera,
    aim: DVec3,
    distance_m: f64,
    clear: impl Fn(DVec3) -> f64,
) -> bool {
    let mut view = *camera;
    // A collision-shortened orbit can be closer than the street near plane.
    view.near = eo_render::camera::INDOOR_NEAR_M;
    view.pitch = -0.18;
    view.roll = 0.0;
    let back = -view.forward().as_dvec3();
    let distance = clear(back).min(distance_m);
    if !distance.is_finite() || distance < 0.45 {
        return false;
    }
    view.eye = (aim + back * distance).as_vec3();
    if !view.eye.is_finite() {
        return false;
    }
    *camera = view;
    true
}

/// Keep the face in frame when a wall pushes the lens close to the
/// resident. Tilt the view at the already collision-checked eye, leaving
/// its field of view, near plane and world position unchanged.
fn keep_headroom(view: &mut Camera, aim: DVec3) {
    let subject = aim - view.eye.as_dvec3();
    let horizontal = subject.x.hypot(subject.z);
    let crown = (subject.y + 0.78).atan2(horizontal);
    let upper = 0.45 * f64::from(view.fov_y_deg).to_radians();
    view.pitch = view.pitch.max((crown - upper) as f32);
}

impl Session {
    pub(super) fn observation_status(observation: Option<&Observation>) -> Value {
        observation.map_or(Value::Null, |o| {
            json!({
                "record": o.id,
                "pending": o.pending.is_some() || o.building.is_some(),
                "entrance": o.entry.map(|e|e.leaf.to_array()),
                "outside": o.entry.map(|e|e.outside.to_array())
            })
        })
    }
    pub(in crate::play) fn clean_resident_view(&self) -> bool {
        self.follow.is_some() && self.scene.values[KEY]["clean_view"] == true
    }
    pub(super) fn following_resident(&self) -> bool {
        self.follow.is_some()
    }
    pub(super) fn recorded_resident(&self) -> Option<u32> {
        let requested = target(self.scene.values.get(KEY)?)?;
        self.follow
            .as_ref()
            .filter(|p| p.id == requested)
            .map(|p| p.id)
    }

    pub(in crate::play) fn resident_feet(&self) -> Option<DVec3> {
        self.follow.as_ref().map(|p| p.feet)
    }

    pub(super) fn tick_follow(
        &mut self,
        camera: &mut Camera,
        cw: &CollisionWorld,
        player: &eo_player::Player,
        allowed: bool,
    ) {
        let previous = self.follow.take();
        self.resident_camera_state = "off";
        let Some(controls) = self.scene.values.get(KEY) else {
            return;
        };
        if target(controls).is_none() && controls["observe"].as_str().is_none() {
            return;
        }
        self.resident_camera_state = "player_controls";
        if !allowed
            || self.walk_busy()
            || self.control.is_some()
            || self.drawer.page(&self.scene).is_some()
        {
            return;
        }
        self.resident_camera_state = "waiting_for_resident";
        let requested = target(controls);
        let request = requested.map(|id| (id, runtime::follow_point(id)));
        let pending = matches!(request, Some((_, runtime::FollowPoint::Pending)));
        let entry = self
            .observation
            .as_ref()
            .filter(|o| controls["observe"].as_str() == Some(&o.id))
            .and_then(|o| o.entry);
        let Some((id, feet, yaw)) = subject(
            request,
            entry,
            previous.as_ref(),
            camera.yaw,
        ) else {
            if requested.is_some() {
                if !pending {
                    self.resident_camera_state = "missing_resident";
                }
                return;
            }
            self.resident_camera_state = if self
                .observation
                .as_ref()
                .is_some_and(|o| o.pending.is_none() && o.building.is_none())
            {
                "no_entry"
            } else {
                "loading_entry"
            };
            return;
        };
        self.resident_camera_state = "player_position";
        if player.in_lift_cab(cw) || player.is_swimming(cw) {
            return;
        }

        let now = Instant::now();
        let prior = previous.as_ref().filter(|s| s.id == id);
        let dt = prior
            .as_ref()
            .map_or(0.0, |s| now.duration_since(s.last).as_secs_f64());
        let Some(aim) = aim_at(feet, prior.as_ref().map(|s| s.aim), dt) else {
            return;
        };
        self.resident_camera_state = "blocked";
        let distance_m = controls["distance_m"].as_f64().unwrap_or(DISTANCE_M);
        let yaw = controls["yaw_deg"]
            .as_f64()
            .map_or(yaw, |d| (d as f32).to_radians());
        let clear = |at, direction, distance| {
            cw.sphere_cast(
                at,
                direction,
                distance,
                crate::photo::BALL_M,
                layer::WORLD | layer::STREET | layer::VEHICLE,
                None,
            )
            .map_or(distance, |(hit, _)| hit - 0.03)
        };
        let frame = |at, angle, last: Option<&Follow>, step| {
            spectator_view(*camera, at, angle, distance_m, last, step, clear)
        };
        let point = DVec3::from_array(feet) + DVec3::Y * 1.12;
        // At a threshold the smoothed pivot may still be on the other
        // side of the leaf. Try the actual resident before holding the shot.
        let primary = frame(aim, yaw, prior, dt)
            .filter(|view| point == aim || clear_path(point, view.eye.as_dvec3(), clear))
            .map(|view| (aim, view))
            .or_else(|| {
                if point == aim {
                    return None;
                }
                frame(point, yaw, prior, dt).map(|view| (point, view))
            });
        if let Some((aim, mut view)) = primary {
            if id != u32::MAX {
                keep_headroom(&mut view, point);
            }
            *camera = view;
            let mut follow = Follow {
                id,
                feet: DVec3::from_array(feet),
                aim,
                yaw: view.yaw,
                eye: view.eye.as_dvec3(),
                last: now,
                held_since: prior.and_then(|p| p.held_since),
            };
            self.resident_camera_state = follow.camera_state(requested, pending, false);
            self.follow = Some(follow);
        } else if let Some((mut fallback, view)) =
            obstructed_view(previous.as_ref(), entry, (id, DVec3::from_array(feet)), now, frame)
        {
            *camera = view;
            self.resident_camera_state = fallback.camera_state(requested, pending, true);
            self.follow = Some(fallback);
        }
    }
}

// If a doorway or vehicle covers the orbit pivot, recheck the last clear
// position and then the active entrance. Jumping to the player's location
// would also discard the resident's streamed streets and room.
fn obstructed_view(
    previous: Option<&Follow>,
    entry: Option<Entrance>,
    subject: (u32, DVec3),
    now: Instant,
    frame: impl Fn(DVec3, f32, Option<&Follow>, f64) -> Option<Camera>,
) -> Option<(Follow, Camera)> {
    let try_at = |id, aim, yaw, prior: Option<&Follow>| {
        let view = frame(aim, yaw, prior, 0.)?;
        Some((
            Follow {
                id,
                feet: if id == subject.0 {
                    subject.1
                } else {
                    prior.map_or(aim - DVec3::Y * 1.12, |p| p.feet)
                },
                aim,
                yaw: view.yaw,
                eye: view.eye.as_dvec3(),
                last: now,
                held_since: prior.and_then(|p| p.held_since),
            },
            view,
        ))
    };
    if let Some(p) = previous
        && let Some(view) = try_at(p.id, p.aim, p.yaw, Some(p))
    {
        return Some(view);
    }
    let e = entry?;
    try_at(u32::MAX, aim_at(e.outside.to_array(), None, 0.)?, e.yaw, None)
}

// Use the requested side whenever there is room for a clear shot.
// During a turn, query the new ray again before moving the eye. An orbit
// between two unobstructed rays can otherwise cut through a partition.
fn clear_path(from: DVec3, to: DVec3, clear: impl Fn(DVec3, DVec3, f64) -> f64) -> bool {
    let delta = to - from;
    let length = delta.length();
    length == 0. || clear(from, delta / length, length) >= length
}

fn spectator_view(
    camera: Camera,
    aim: DVec3,
    yaw: f32,
    distance: f64,
    previous: Option<&Follow>,
    dt: f64,
    clear: impl Fn(DVec3, DVec3, f64) -> f64,
) -> Option<Camera> {
    let reach_from_aim = |back| clear(aim, back, distance);
    let mut best = None;
    let mut score = f64::NEG_INFINITY;
    for side in [0., 1., -1., 2., -2., 3., -3., 4.] {
        let mut view = camera;
        view.yaw = yaw + side * std::f32::consts::FRAC_PI_4;
        if !frame_target(&mut view, aim, distance, reach_from_aim) {
            continue;
        }
        let reach = view.eye.as_dvec3().distance(aim);
        let candidate = reach - f64::from(side.abs()) * 0.16;
        if candidate > score {
            score = candidate;
            best = Some(view);
            if reach >= distance - 0.03 {
                break;
            }
        }
    }
    let Some(old) = previous else {
        return best;
    };
    // A clear sightline alone says nothing about the path to the new eye.
    // Ease both radius and azimuth, trying the old bearing and the other
    // side of a jamb before giving up the subject.
    let dt = dt.clamp(0., 0.125);
    let radius = old.aim.distance(old.eye);
    let min_reach = radius - 4. * dt;
    // A live distance edit can request a shorter orbit than we can reach
    // this frame. Approach it at the same speed as a collision shortening.
    let max_reach = distance.clamp(min_reach, radius + 2.5 * dt);
    let reach_for_orbit = |back| clear(aim, back, max_reach);
    let raw = best.map_or(0., |view| view.yaw - old.yaw);
    let step = (2.6_f64.min(5. / radius) * dt) as f32;
    let turn = raw.sin().atan2(raw.cos()).clamp(-step, step);
    for offset in [turn, 0., -step.copysign(turn)] {
        let mut orbit = camera;
        orbit.yaw = old.yaw + offset;
        if !frame_target(&mut orbit, aim, max_reach, reach_for_orbit) {
            continue;
        }
        let eye = orbit.eye.as_dvec3();
        if eye.distance(aim) + 0.001 >= min_reach && clear_path(old.eye, eye, &clear) {
            return Some(orbit);
        }
    }
    // A narrow opening can block every stepped orbit while the resident
    // remains visible from the current eye. Reframe there so the subject
    // and room keep advancing, but never pan through a wall or cut to a
    // distant bearing when the resident has moved out of sight.
    let to = aim - old.eye;
    let reach = to.length();
    if reach < 0.45 || reach + 0.001 < min_reach || reach > radius + 2.5 * dt + 0.001 {
        return None;
    }
    let raw = to.x.atan2(-to.z) as f32 - old.yaw;
    let pan = raw.sin().atan2(raw.cos());
    let pitch = to.y.atan2(to.x.hypot(to.z));
    let before = old.aim - old.eye;
    let tilt = before.y.atan2(before.x.hypot(before.z));
    if pan.abs() > step
        || (pitch - tilt).abs() > f64::from(step)
        || !clear_path(aim, old.eye, clear)
    {
        return None;
    }
    let mut view = camera;
    view.near = eo_render::camera::INDOOR_NEAR_M;
    view.roll = 0.;
    view.eye = old.eye.as_vec3();
    view.yaw = old.yaw + pan;
    view.pitch = pitch as f32;
    Some(view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_merge_without_replaying_transient_actions() {
        let initial = json!({"enabled":true,"follow":17,"motion":false,"diagnostics":true,"follow_camera":true});
        let patch = merge(Some(&initial), &json!({"stock":{"venue":3,"item":"espresso","count":0},"interrupt":17,"balance":{"cid":17,"cents":20}})).unwrap();
        assert_eq!(persistent(&patch), initial);
        let wave = merge(Some(&initial), &json!({"wave":17})).unwrap();
        assert_eq!(persistent(&wave), initial);
        assert_eq!(target(&patch), Some(17));
        let stopped = merge(Some(&persistent(&patch)), &json!({"follow":null})).unwrap();
        assert_eq!(stopped["follow_camera"], false);
        assert_eq!(stopped["diagnostics"], true);
        assert_eq!(target(&stopped), None);
        assert!(delegate(&json!({"follow_camera":true,"follow":null})).is_err());
        assert!(delegate(&json!({"follow_camera":1})).is_err());
        assert!(merge(Some(&initial), &Value::Null).is_err());
        assert!(delegate(&initial).unwrap().get("follow_camera").is_none());
    }

    #[test]
    fn observers_are_restorable_and_never_sent_to_the_decision_worker() {
        let edit = json!({"observe":"building-12","yaw_deg":-80.,"distance_m":3.5,"clean_view":true,"diagnostics":true});
        assert!(validate(&edit).is_ok());
        assert_eq!(delegate(&edit).unwrap(), json!({"diagnostics":true}));
        assert_eq!(persistent(&edit), edit);
        for invalid in [
            json!({"observe":42}),
            json!({"clean_view":1}),
            json!({"distance_m":0.}),
            json!({"distance_m":7.}),
            json!({"yaw_deg":181}),
            json!({"observe":""}),
        ] {
            assert!(validate(&invalid).is_err());
        }
    }

    #[test]
    fn follow_aim_keeps_world_coordinates_and_clips_before_walls() {
        let aim = aim_at([1450.0, 10.0, -220.0], None, 0.0).unwrap();
        let mut camera = Camera::new(glam::Vec3::ZERO, 0.5, 0.3, 1.5);
        let original = camera;
        assert!(!frame_target(&mut camera, aim, DISTANCE_M, |_| 0.12));
        assert_eq!(camera.eye, original.eye);
        assert_eq!(camera.pitch, original.pitch);
        assert!(frame_target(&mut camera, aim, DISTANCE_M, |_| 1.0));
        assert!((camera.eye.as_dvec3().distance(aim) - 1.0).abs() < 0.001);
        assert!(
            camera
                .forward()
                .as_dvec3()
                .dot((aim - camera.eye.as_dvec3()).normalize())
                > 0.999
        );
        assert_eq!(camera.fov_y_deg, original.fov_y_deg);
        assert!(aim_at([f64::NAN, 0.0, 0.0], Some(aim), 0.01).is_none());
        let moved = aim_at([1460.0, 10.0, -220.0], Some(aim), 0.01).unwrap();
        assert_eq!(moved.x, 1460.0);
    }
    #[test]
    fn shared_scene_restores_earlier_camera_controls_exactly() {
        let original = json!({"follow":null,"follow_camera":false,"observe":null,"yaw_deg":null,
            "enabled":null,"voice":null,"motion":null,"llm":null,"diagnostics":false});
        let changed = merge(
            Some(&original),
            &json!({"clean_view":true,"distance_m":3.1}),
        )
        .unwrap();
        let switched = merge(Some(&changed), &json!({"observe":"building-3"})).unwrap();
        assert_eq!(switched["distance_m"], 3.1);
        assert_eq!(switched["clean_view"], true);
        let back = merge(Some(&switched), &original).unwrap();
        assert_eq!(persistent(&back), original);
        let reset = merge(
            Some(&changed),
            &json!({"clean_view":false,"distance_m":DISTANCE_M}),
        )
        .unwrap();
        assert_eq!(persistent(&reset), original);
    }
    fn flat_world() -> CollisionWorld {
        use eo_player::world::{BuildingSet, GroundProvider};
        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 {
                0.
            }
        }
        CollisionWorld::new(
            std::sync::Arc::new(Flat),
            std::sync::Arc::new(BuildingSet::empty()),
            1,
        )
    }

    #[test]
    fn closed_door_cannot_occlude_the_spectator_pivot() {
        use eo_player::world::MovableBox;
        let mut cw = flat_world();
        let e = Entrance::new(DVec3::ZERO, [0., 0.4], [0., 1.]);
        let _leaf = MovableBox::new(&mut cw, DVec3::new(0.65, 1.1, 0.04), DVec3::Y * 1.1, 0.);
        cw.step_physics();
        let camera = Camera::new(glam::Vec3::ZERO, e.yaw, 0.0, 16. / 9.);
        let at = |pivot: DVec3| {
            let aim = aim_at(pivot.to_array(), None, 0.).unwrap();
            spectator_view(camera, aim, e.yaw, 3.4, None, 0., |_, back, _| {
                cw.sphere_cast(aim, back, 3.4, crate::photo::BALL_M, layer::WORLD, None)
                    .map_or(3.4, |(d, _)| d - 0.03)
            })
        };
        assert!(at(e.leaf).is_none());
        let v = at(e.outside).unwrap();
        assert!(v.eye.z > 4. && v.forward().z < -0.95);
    }
    #[test]
    fn spectator_handoffs_keep_rooms_at_the_subject_and_release_on_request() {
        use runtime::FollowPoint::*;
        let leaf = DVec3::new(2192., 6., -264.);
        let door = Entrance::new(leaf, [2192., -263.], [0., 1.]);
        let guest = [2196., 6., -267.];
        let previous = Follow {
            id: 3,
            feet: DVec3::from_array(guest),
            aim: aim_at(guest, None, 0.).unwrap(),
            last: Instant::now(),
            held_since: None,
            eye: DVec3::from_array(guest) + DVec3::Y * 1.12 + DVec3::Z,
            yaw: 0.7,
        };
        let f = Some(&previous);
        let entrance = Some(door);
        assert_eq!(
            subject(Some((3, Pending)), entrance, f, 0.),
            Some((3, guest, 0.7))
        );
        assert_eq!(
            subject(Some((9, Pending)), None, f, 0.),
            Some((3, guest, 0.7))
        );
        for state in [Missing, Pending] {
            let at = subject(Some((9, state)), entrance, None, 0.).unwrap();
            assert_eq!(at.1, door.outside.to_array());
        }
        assert!(subject(Some((9, Missing)), None, f, 0.).is_none());
        assert_eq!(subject(None, None, f, 0.), None);
        let next = subject(Some((9, Ready(guest))), entrance, f, 1.).unwrap();
        assert_eq!(next, (9, guest, 1.));
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.5);
        let view = spectator_view(camera, previous.aim, 0., 3., None, 0., |_, _, _| 0.46).unwrap();
        assert!(view.near < 0.46 - crate::photo::BALL_M as f32);
    }

    #[test]
    fn obstructed_subject_rechecks_the_last_clear_position_then_the_entry() {
        let cam = Camera::new(glam::Vec3::ZERO, 0., 0., 1.5);
        let last = Instant::now();
        let old = Follow {
            id: 41,
            feet: DVec3::new(7., 0., -3.),
            aim: DVec3::new(7., 1.12, -3.),
            yaw: 0.25,
            eye: DVec3::new(7., 1.12, -1.),
            last,
            held_since: None,
        };
        let door = Entrance::new(DVec3::ZERO, [0., 0.4], [0., 1.]);
        let moved = old.feet + DVec3::X * 0.5;
        let pick = |open: f64| {
            obstructed_view(Some(&old), Some(door), (old.id, moved), last, |at, yaw, _, _| {
                spectator_view(cam, at, yaw, 2., None, 0., |_, _, _| {
                    if at.x < open { 2. } else { 0. }
                })
            })
        };
        let held = pick(8.).unwrap().0;
        assert_eq!(held.aim, old.aim);
        assert_eq!(held.feet, moved);
        let (at, view) = pick(3.).unwrap();
        assert_eq!(at.feet, door.outside);
        assert!(view.eye.z > 2.);
        assert!(pick(-1.).is_none());
    }

    #[test]
    fn close_follow_preserves_the_face_without_shifting_the_collision_probe() {
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 16. / 9.);
        let aim = DVec3::Y * 1.12;
        for distance in [1.0, 1.15, 1.5, 2.7] {
            let mut v = spectator_view(camera, aim, 0., 3., None, 0., |_, _, _| distance).unwrap();
            let old = v;
            keep_headroom(&mut v, aim);
            assert_eq!(v.eye, old.eye);
            assert_eq!(v.near, old.near);
            assert_eq!(v.fov_y_deg, old.fov_y_deg);
            if distance > 2.5 {
                assert_eq!(v.pitch, old.pitch);
            }
            for height in [1.12, 1.32, 1.9] {
                let to = glam::Vec3::Y * height - v.eye;
                let image_y = to.dot(v.up()) / (to.dot(v.forward()) * (0.5 * v.fov_y_deg.to_radians()).tan());
                assert!(image_y.abs() < 0.94, "{distance} m, {height} m landed at {image_y}");
            }
        }
    }

    #[test]
    fn spectator_transient_holds_expire_and_recover_independently_of_resident_identity() {
        use std::time::Duration;
        let mut follow = Follow {
            id: 12,
            feet: DVec3::ZERO,
            aim: DVec3::Y,
            last: Instant::now(),
            held_since: None,
            yaw: 0.,
            eye: DVec3::Z,
        };
        let target = Some(12);
        assert_eq!(follow.camera_state(target, true, false), "pending");
        follow.last += Duration::from_millis(125);
        assert_eq!(follow.camera_state(target, false, true), "obstructed");
        follow.last += Duration::from_millis(125);
        assert_eq!(follow.camera_state(target, false, false), "engaged");
        assert_eq!(follow.camera_state(target, true, false), "pending");
        follow.last += Duration::from_millis(401);
        assert_eq!(follow.camera_state(target, true, false), "stalled");
        assert_eq!(follow.camera_state(target, false, true), "blocked");
        assert_eq!(follow.camera_state(Some(13), false, false), "waiting_for_resident");
    }

    #[test]
    fn spectator_shortens_and_recovers_without_cutting_to_a_distant_bearing() {
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.5);
        let aim = DVec3::Y * 1.12;
        let initial = spectator_view(camera, aim, 0., 3., None, 0., |_, _, _| 1.2).unwrap();
        let last = Instant::now();
        let mut prior = Follow {
            id: 1,
            feet: aim - DVec3::Y * 1.12,
            aim,
            last,
            held_since: None,
            eye: initial.eye.as_dvec3(),
            yaw: initial.yaw,
        };
        let short = spectator_view(camera, aim, 0., 3., Some(&prior), 0.1, |_, back, d| {
            if back.z > 0.9 { 0.95 } else { d }
        }).unwrap();
        assert!((short.yaw - prior.yaw).abs() <= 0.261);
        assert!((short.eye.as_dvec3().distance(aim) - 0.95).abs() < 0.001);
        prior.eye = short.eye.as_dvec3();
        prior.yaw = short.yaw;
        let next = spectator_view(camera, aim, 0., 3., Some(&prior), 0.1, |_, _, d| d).unwrap();
        assert!((next.eye.as_dvec3().distance(aim) - 1.2).abs() < 0.001);
    }

    #[test]
    fn spectator_distance_edit_keeps_the_subject_in_view() {
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.5);
        let aim = DVec3::Y * 1.12;
        let open = |_: DVec3, _: DVec3, distance: f64| distance;
        let start = spectator_view(camera, aim, 0., DISTANCE_M, None, 0., open).unwrap();
        let mut prior = Follow {
            id: 1,
            feet: aim - DVec3::Y * 1.12,
            aim,
            last: Instant::now(),
            held_since: None,
            eye: start.eye.as_dvec3(),
            yaw: start.yaw,
        };
        let dt = 1. / 30.;
        for _ in 0..12 {
            let view = spectator_view(camera, aim, 0., 1.2, Some(&prior), dt, open).unwrap();
            let eye = view.eye.as_dvec3();
            assert!(eye.distance(prior.eye) <= 4. * dt + 0.001);
            assert!(eye.distance(aim) + 0.001 >= 1.2);
            assert!(view.forward().as_dvec3().dot((aim - eye).normalize()) > 0.999);
            prior.eye = eye;
            prior.yaw = view.yaw;
        }
        assert!((prior.eye.distance(aim) - 1.2).abs() < 0.001);
    }

    #[test]
    fn spectator_reframes_through_a_narrow_opening_while_the_resident_moves() {
        use eo_player::world::MovableBox;
        let mut cw = flat_world();
        let jambs = [-1., 1.].map(|side| {
            MovableBox::new(
                &mut cw,
                DVec3::new(0.5, 1.1, 0.04),
                DVec3::new(side * 0.765, 1.1, 2.5),
                0.,
            )
        });
        cw.step_physics();
        let clear = |at, direction, distance| {
            cw.sphere_cast(at, direction, distance, crate::photo::BALL_M, layer::WORLD, None)
                .map_or(distance, |(hit, _)| hit - 0.03)
        };
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.5);
        let aim = DVec3::Y * 1.12;
        let start = spectator_view(camera, aim, 0., DISTANCE_M, None, 0., clear).unwrap();
        let mut prior = Follow {
            id: 1,
            feet: aim - DVec3::Y * 1.12,
            aim,
            last: Instant::now(),
            held_since: None,
            eye: start.eye.as_dvec3(),
            yaw: start.yaw,
        };
        let moved = aim + DVec3::X * 0.08;
        let view = spectator_view(camera, moved, 0., DISTANCE_M, Some(&prior), 0.05, clear).unwrap();
        let eye = view.eye.as_dvec3();
        assert!(clear_path(prior.eye, eye, clear));
        assert!(clear_path(moved, eye, clear));
        assert!((view.yaw - prior.yaw).abs() <= 0.13);
        assert!(view.forward().as_dvec3().dot((moved - eye).normalize()) > 0.999);
        prior.aim = moved;
        prior.yaw = view.yaw;
        prior.eye = eye;
        let across = moved + DVec3::X * 0.08;
        let view = spectator_view(camera, across, 0., DISTANCE_M, Some(&prior), 0.05, clear).unwrap();
        assert!(clear_path(prior.eye, view.eye.as_dvec3(), clear));
        assert!(clear_path(across, view.eye.as_dvec3(), clear));
        drop(jambs);
    }

    #[test]
    fn spectator_sweeps_the_eye_between_clear_rays() {
        use eo_player::world::MovableBox;
        let mut cw = flat_world();
        let _partition = MovableBox::new(
            &mut cw,
            DVec3::new(0.02, 0.5, 0.02),
            DVec3::new(-0.27, 1.6, 2.59),
            0.,
        );
        cw.step_physics();
        let clear = |at, direction, distance| {
            cw.sphere_cast(at, direction, distance, crate::photo::BALL_M, layer::WORLD, None)
                .map_or(distance, |(hit, _)| hit - 0.03)
        };
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.5);
        let aim = DVec3::Y * 1.12;
        let start = spectator_view(camera, aim, 0., DISTANCE_M, None, 0., clear).unwrap();
        let last = Instant::now();
        let prior = Follow {
            id: 1,
            feet: aim - DVec3::Y * 1.12,
            aim,
            last,
            held_since: None,
            eye: start.eye.as_dvec3(),
            yaw: start.yaw,
        };
        let across = spectator_view(camera, aim, 0.2, DISTANCE_M, None, 0., clear).unwrap();
        assert!(!clear_path(prior.eye, across.eye.as_dvec3(), clear));
        let next = spectator_view(camera, aim, 0.2, DISTANCE_M, Some(&prior), 0.125, clear).unwrap();
        assert!(clear_path(prior.eye, next.eye.as_dvec3(), clear));
        assert!(clear_path(aim, next.eye.as_dvec3(), clear));
    }

    #[test]
    fn spectator_keeps_a_clear_view_through_a_doorway_at_variable_cadence() {
        use eo_player::world::MovableBox;
        let mut cw = flat_world();
        let jambs = [-1., 1.].map(|x| MovableBox::new(
            &mut cw,
            DVec3::new(0.5, 1.1, 0.04),
            DVec3::new(x, 1.1, 0.),
            0.,
        ));
        cw.step_physics();
        let clear = |at, direction, distance| {
            cw.sphere_cast(at, direction, distance, crate::photo::BALL_M, layer::WORLD, None)
                .map_or(distance, |(hit, _)| hit - 0.03)
        };
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.5);
        let mut aim = DVec3::new(0., 1.12, -1.4);
        let start = spectator_view(camera, aim, 0., DISTANCE_M, None, 0., clear).unwrap();
        let last = Instant::now();
        let mut prior = Follow {
            id: 1,
            feet: aim - DVec3::Y * 1.12,
            aim,
            last,
            held_since: None,
            eye: start.eye.as_dvec3(),
            yaw: start.yaw,
        };
        for dt in [0.0625, 0.1, 0.125].into_iter().cycle().take(28) {
            aim.z += dt * 1.25;
            let yaw = if aim.z > 0.25 { 1.1 } else { 0. };
            let view = spectator_view(camera, aim, yaw, DISTANCE_M, Some(&prior), dt, clear).unwrap();
            let eye = view.eye.as_dvec3();
            assert!(clear_path(prior.eye, eye, clear));
            assert!(clear_path(aim, eye, clear));
            assert!((view.yaw - prior.yaw).abs() <= 0.326);
            assert!(eye.distance(prior.eye) < 0.9);
            prior.aim = aim;
            prior.eye = eye;
            prior.yaw = view.yaw;
        }
        assert!(aim.z > 1. && prior.yaw > 1.);
        drop(jambs);
    }

    #[test]
    fn spectator_turns_clear_of_walls_without_losing_the_subject() {
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.5);
        let aim = DVec3::Y * 1.05;
        let v = spectator_view(camera, aim, 0., 3., None, 0., |_, back, _| {
            if back.z > 0.8 { 0.55 } else { 3. }
        })
        .unwrap();
        assert!(v.eye.as_dvec3().distance(aim) > 2.99);
        let last = Instant::now();
        let prior = Follow {
            id: 1,
            feet: aim - DVec3::Y * 1.12,
            aim,
            last,
            held_since: None,
            eye: v.eye.as_dvec3(),
            yaw: v.yaw,
        };
        let next = spectator_view(camera, aim, 0., 3., Some(&prior), 0.05, |_, _, d| d).unwrap();
        assert!((next.yaw - v.yaw).abs() <= 0.131 && next.yaw.abs() < v.yaw.abs());
        assert!(spectator_view(camera, aim, 0., 3., Some(&prior), 0.05, |_, _, _| 0.).is_none());
        assert!(
            next.forward()
                .as_dvec3()
                .dot((aim - next.eye.as_dvec3()).normalize())
                > 0.999
        );
    }
}
