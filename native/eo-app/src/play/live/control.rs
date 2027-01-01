//! Short-lived input for the existing player. Never synthesize OS events.
use super::*;
use crate::planet::live::View;
use eo_player::{
    CollisionWorld, Player,
    input::{Action, InputFrame},
};
use std::time::Duration;
use winit::keyboard::KeyCode;

#[derive(Clone, Copy, Deserialize, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
enum PlanetAction {
    Land,
    Walk,
    Forward,
    Back,
    Left,
    Right,
    Look,
    Fly,
    Sf,
    Player,
    City,
    Region1,
    Region2,
    Region3,
    Region4,
}

impl PlanetAction {
    fn stop(self) -> Option<usize> {
        match self {
            Self::Region1 => Some(0),
            Self::Region2 => Some(1),
            Self::Region3 => Some(2),
            Self::Region4 => Some(3),
            _ => None,
        }
    }

    fn available(self, view: View) -> bool {
        (self == Self::Look && matches!(view, View::Flight | View::Walking))
            || self.key(view).is_some()
    }

    fn key(self, view: View) -> Option<KeyCode> {
        use PlanetAction::*;
        match (self, view) {
            (Land, View::Flight) | (Fly, View::Walking | View::Ground) => Some(KeyCode::KeyT),
            (Walk, View::Walking) | (Forward, View::Flight) => Some(KeyCode::KeyW),
            (Back, View::Flight) => Some(KeyCode::KeyS),
            (Left, View::Flight) => Some(KeyCode::KeyA),
            (Right, View::Flight) => Some(KeyCode::KeyD),
            (Sf, View::Flight | View::Walking | View::Ground) => Some(KeyCode::Digit5),
            (Player, View::City) | (City, View::Player) => Some(crate::fly::TOGGLE),
            (action, View::Flight | View::Walking | View::Ground | View::City) => {
                [KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9]
                    .get(action.stop()?)
                    .copied()
            }
            _ => None,
        }
    }
}

// Player view alone does not mean on foot. Recheck the authoritative
// player when the tap is consumed, including a jump after admission.
pub(super) fn control_view(
    view: View,
    player: &Player,
    cw: &CollisionWorld,
    city_idle: bool,
) -> Option<View> {
    (view != View::Player
        || (city_idle
            && player.mode == eo_player::Mode::OnFoot
            && player.character.grounded
            && !player.has_pending_local_taps()
            && player.character.feet().is_finite()
            && player.yaw.is_finite()
            && player.pitch.is_finite()
            && player.lift.is_none()
            && !player.in_lift_cab(cw)
            && !player.is_swimming(cw)))
        .then_some(view)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::play) enum PlanetInput {
    Key(KeyCode),
    Look(PlanetLook),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::play) struct PlanetLook {
    radians_per_second: [f64; 2],
    elapsed: f64,
}

impl PlanetLook {
    pub(in crate::play) fn delta(self, dt: f64) -> [f64; 2] {
        // The command owns only the interval since its scheduling or previous redraw.
        self.radians_per_second.map(|rate| rate * dt.min(self.elapsed))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Motion {
    #[serde(default)]
    forward: f64,
    #[serde(default)]
    right: f64,
    #[serde(default)]
    turn: f64,
    #[serde(default)]
    pitch: f64,
    /// One press of the key that enters and leaves a car.
    #[serde(default)]
    vehicle: bool,
    #[serde(default)]
    handbrake: bool,
    /// The camera of F5: true the eye of the player or driver, false behind them.
    first_person: Option<bool>,
    duration_ms: u64,
    planet: Option<PlanetAction>,
}

pub(super) struct Control {
    owner: String,
    motion: Motion,
    until: Instant,
    sampled: Instant,
    look_version: Option<u64>,
}

// Status offers only a turn, tied to the clients who saw that exact frame.
// One batch holds at most 40 requests. A newer offer supersedes the last.
pub(super) struct LookFrame {
    actors: Vec<String>,
    frame: u64,
    at: Instant,
    revision: String,
    camera: Camera,
    player: Value,
}

impl LookFrame {
    fn fresh(&self, last: u64, now: Instant) -> bool {
        last.saturating_sub(self.frame) < 4 && now.duration_since(self.at) < Duration::from_secs(2)
    }

    fn unchanged(&self, camera: &Camera, player: &Value) -> bool {
        let c = &self.camera;
        self.player == *player
            && c.eye == camera.eye
            && c.yaw == camera.yaw
            && c.pitch == camera.pitch
            && c.roll == camera.roll
            && c.aspect == camera.aspect
            && c.fov_y_deg == camera.fov_y_deg
    }

    fn schedule(
        &self,
        slot: &mut Option<Control>,
        actor: &str,
        revision: &str,
        args: &Patch,
        scene: &Scene,
        now: Instant,
    ) -> Result<()> {
        ensure!(
            self.actors.iter().any(|a| a == actor)
                && args.get("look_frame").and_then(Value::as_u64) == Some(self.frame)
                && self.revision == revision
                && (revision == scene.revision() || previous_hour(scene, revision)),
            "stale scene revision"
        );
        ensure!(
            args.len() == 3
                && args.get("turn").and_then(Value::as_f64).is_some_and(|v| v != 0.)
                && args.get("duration_ms").and_then(Value::as_u64).is_some_and(|v| v > 0),
            "provide only look_frame, nonzero turn and positive duration_ms"
        );
        ensure!(slot.is_none(), "player already controlled");
        let mut turn = args.clone();
        turn.remove("look_frame");
        Control::schedule(slot, actor, &turn, None, 0, now)?;
        if let Some(c) = slot {
            c.look_version = Some(scene.version);
        }
        Ok(())
    }
}

impl Control {
    fn schedule(
        slot: &mut Option<Self>,
        actor: &str,
        args: &Patch,
        view: Option<View>,
        stops: usize,
        now: Instant,
    ) -> Result<()> {
        let motion: Motion = serde_json::from_value(json!(args))?;
        ensure!(
            motion.forward.abs() <= 1.
                && motion.right.abs() <= 1.
                && motion.turn.abs() <= 180.
                && motion.pitch.abs() <= 180.
                && motion.duration_ms <= 1000,
            "movement axes must be in [-1,1], turn and pitch within +/-180 degrees/s, duration 0-1000 ms"
        );
        ensure!(
            motion.planet == Some(PlanetAction::Look) || !args.contains_key("pitch"),
            "pitch requires planet look"
        );
        ensure!(
            !(motion.vehicle || motion.handbrake || motion.first_person.is_some()) || (motion.planet.is_none() && motion.duration_ms > 0),
            "vehicle, handbrake and first_person need a positive duration_ms and no planet action"
        );
        ensure!(
            slot.as_ref()
                .is_none_or(|c| c.owner == actor || c.until <= now),
            "player controlled by another session"
        );
        let mut lifetime_ms = motion.duration_ms;
        if let Some(action) = motion.planet {
            if action == PlanetAction::City {
                ensure!(
                    slot.as_ref().is_none_or(|c| c.until <= now),
                    "finish the active input before entering city flight"
                );
            }
            if action == PlanetAction::Look {
                ensure!(
                    !args.contains_key("forward")
                        && !args.contains_key("right")
                        && (args.contains_key("turn") || args.contains_key("pitch")),
                    "planet look takes turn and/or pitch and duration_ms"
                );
            } else {
                ensure!(args.len() == 2, "planet actions take only duration_ms");
            }
            ensure!(
                view.is_some_and(|v| action.available(v)),
                "planet action unavailable in this view"
            );
            // The launch route cannot change while a tap is pending.
            ensure!(
                action.stop().is_none_or(|i| i < stops),
                "regional stop is not mounted"
            );
            if matches!(action, PlanetAction::Walk | PlanetAction::Look | PlanetAction::Forward
                | PlanetAction::Back | PlanetAction::Left | PlanetAction::Right)
            {
                ensure!(lifetime_ms > 0, "movement and look require a positive duration");
            } else {
                ensure!(lifetime_ms == 0, "planet taps require duration_ms 0");
                // Drop late taps if a stalled redraw never consumed them.
                lifetime_ms = 1000;
            }
        }
        *slot = (lifetime_ms > 0).then(|| Control {
            owner: actor.to_owned(),
            until: now + Duration::from_millis(lifetime_ms),
            sampled: now,
            look_version: None,
            motion,
        });
        Ok(())
    }

    fn player_input(
        slot: &mut Option<Self>,
        offer: &mut Option<LookFrame>,
        mut frame: InputFrame,
        dt: f64,
        blocked: bool,
        now: Instant,
    ) -> InputFrame {
        let local = blocked
            || !frame.pressed.is_empty()
            || frame.move_magnitude > 0.
            || frame.look_yaw != 0.
            || frame.look_pitch != 0.
            || frame.throttle > 0.
            || frame.brake > 0.
            || frame.steer != 0.;
        let tap = !frame.just_pressed.is_empty();
        if local || tap {
            *offer = None;
        }
        if let Some(c) = slot {
            if c.motion.planet.is_some() {
                return frame; // consumed only by the planetary camera
            }
            let over = c.until <= now;
            // A press counts once, also when its time ran out between two slow frames; not long after.
            let late = c.motion.vehicle && now < c.until + Duration::from_secs(2);
            if local || (over && !late) || (tap && c.look_version.is_some()) {
                *slot = None;
            } else if c.look_version.is_some() {
                let elapsed = now.saturating_duration_since(c.sampled).as_secs_f64();
                c.sampled = now;
                frame.look_yaw = c.motion.turn.to_radians() * dt.min(elapsed);
            } else {
                if std::mem::take(&mut c.motion.vehicle) {
                    frame.just_pressed.insert(Action::VehicleToggle);
                    if over {
                        return frame; // the rest of it is over
                    }
                }
                let m = &c.motion;
                if m.handbrake {
                    frame.pressed.insert(Action::Handbrake);
                }
                let mag = m.right.hypot(m.forward);
                frame.move_magnitude = mag.min(1.);
                frame.move_x = m.right / mag.max(1.);
                frame.move_y = m.forward / mag.max(1.);
                frame.look_yaw = m.turn.to_radians() * dt;
                frame.throttle = m.forward.max(0.);
                frame.brake = (-m.forward).max(0.);
                frame.steer = -m.right;
            }
        }
        frame
    }

    fn planet_input(
        slot: &mut Option<Self>,
        view: Option<View>,
        now: Instant,
    ) -> Option<PlanetInput> {
        let c = slot.as_mut()?;
        let action = c.motion.planet?;
        let view = view.filter(|v| now < c.until && action.available(*v));
        if action == PlanetAction::Look && view.is_some() {
            let elapsed = now.saturating_duration_since(c.sampled).as_secs_f64();
            c.sampled = now;
            return Some(PlanetInput::Look(PlanetLook {
                // The protocol's positive turn is left; fly yaw is clockwise.
                radians_per_second: [-c.motion.turn.to_radians(), c.motion.pitch.to_radians()],
                elapsed,
            }));
        }
        let key = view.and_then(|v| action.key(v));
        // A held movement ends on timeout, loss of control, or a view change.
        if !matches!(key, Some(KeyCode::KeyW | KeyCode::KeyA | KeyCode::KeyS | KeyCode::KeyD)) {
            *slot = None;
        }
        key.map(PlanetInput::Key)
    }
}

// Play advances hour before handling each live request. A planet action may
// refer to the last presented scene immediately before that clock tick, and any input to a
// scene that nothing but the clock has changed since: at few frames a second a tick falls
// between every question and its answer, and no order would ever be in time.
// No editor operation uses this allowance.
fn current_input(scene: &Scene, revision: &str, args: &Patch) -> bool {
    if scene.revision() == revision || (!args.contains_key("look_frame") && only_hours_since(scene, revision)) {
        return true;
    }
    args.get("planet").is_some_and(Value::is_string) && previous_hour(scene, revision)
}

fn previous_hour(scene: &Scene, revision: &str) -> bool {
    scene.version > 0
        && revision == format!("{}-{}", scene.launch, scene.version - 1)
        && game_hour(scene)
}

/// Whether `revision` is of this launch and every change since is the game's own clock.
fn only_hours_since(scene: &Scene, revision: &str) -> bool {
    let Some(at) = revision.strip_prefix(&format!("{}-", scene.launch)).and_then(|v| v.parse::<u64>().ok()) else {
        return false;
    };
    let since: Vec<_> = scene.events.iter().filter(|e| e["id"].as_u64().is_some_and(|id| id > at)).collect();
    at <= scene.version && since.len() as u64 == scene.version - at
        && since.iter().all(|e| e["actor"] == "game" && e["kind"] == "external" && e["fields"] == json!(["hour"]))
}

fn game_hour(scene: &Scene) -> bool {
    scene.events.back().is_some_and(|last| {
        last["id"] == scene.version
            && last["actor"] == "game"
            && last["kind"] == "external"
            && last["fields"] == json!(["hour"])
    })
}

impl ResumePose {
    fn place(self, player: &mut Player, cw: &mut CollisionWorld, first_person: &mut bool) {
        let Self { feet, yaw, pitch, first_person: eye, .. } = self;
        *first_person = eye;
        crate::fly::teleport(player, cw, feet, yaw);
        if let Some(pitch) = pitch {
            player.pitch = pitch;
        }
        eprintln!("Earth live RESUMED feet {feet:.2} yaw {yaw:.3} pitch {:.3}", player.pitch);
    }
}

// Only consume the saved pose. Queued vehicle activations still belong to
// transfer() after the editor transaction.
pub(super) fn prefetch_pose(
    pending: &mut Option<ResumePose>,
    scene: &mut Scene,
    editable: bool,
    player: &mut Player,
    cw: &mut CollisionWorld,
    first_person: &mut bool,
) -> Result<()> {
    let Some(pose) = pending.as_ref() else {
        return Ok(());
    };
    let paused = pose.prefetch_pause()?;
    // fly::teleport intentionally keeps ticks, swim and shaft state. Only
    // a fresh player can use this path, even if a new start is added later.
    ensure!(
        player.mode == eo_player::Mode::OnFoot && player.ticks == 0
            && player.lift.is_none() && player.active_lift_shaft.is_none()
            && player.lift_shafts.is_empty() && player.swim == eo_player::swim::SwimState::default(),
        "prefetched resume needs a fresh on-foot player",
    );
    if let Some(pose) = pending.take() {
        pose.place(player, cw, first_person);
        scene.startup_pause = editable && paused;
    }
    Ok(())
}

impl editor::Object {
    pub(super) fn vehicle_body(&self) -> Option<&str> {
        self.asset.strip_prefix("vehicle/")
    }

    fn drivable_body(&self) -> Result<&str> {
        let body = self.vehicle_body().context("select a vehicle object")?;
        if let Err(e) = eo_player::vehicle::profiled::player_spec(body) {
            anyhow::bail!("this body is not one the player can drive: {e:#}");
        }
        ensure!(self.scale == 1., "restore 1x scale before activating a car");
        Ok(body)
    }
}

impl Session {
    pub(in crate::play) fn resume_for_prefetch(
        &mut self,
        player: &mut Player,
        cw: &mut CollisionWorld,
        first_person: &mut bool,
    ) -> Result<()> {
        prefetch_pose(&mut self.resume, &mut self.scene, self.enabled, player, cw, first_person)
    }

    pub(super) fn player_looking(&self) -> bool {
        self.control.as_ref().is_some_and(|c| c.look_version.is_some())
    }

    pub(in crate::play) fn cancel_player_look(&mut self) {
        self.look_frame = None;
        if self.player_looking() {
            self.control = None;
        }
    }

    fn look_allowed(&self) -> bool {
        self.offscreen
            && self.enabled
            && !self.paused()
            && self.resume.is_none()
            && !self.recording.has_pending()
            && self.drawer.page(&self.scene).is_none()
            && self.player["mode"] == "OnFoot"
            && self.player["temporary_view"] == false
            && self.player["in_lift"] == false
            && self.player["swimming"] == false
    }

    pub(super) fn present_player_look(&mut self, frame: u64, cam: &Camera, look: &LookGpu) {
        if self.look_frame.is_none() && !self.player_looking() && self.pending.is_empty() {
            return;
        }
        if !self.look_allowed() {
            self.cancel_player_look();
            return;
        }
        if let Some(version) = self.control.as_mut().and_then(|c| c.look_version.as_mut()) {
            if *version != self.scene.version {
                if *version + 1 != self.scene.version || !game_hour(&self.scene) {
                    self.cancel_player_look();
                    return;
                }
                *version = self.scene.version;
            }
        }
        let now = Instant::now();
        if self.look_frame.as_ref().is_some_and(|f| {
            !f.fresh(frame, now) || !f.unchanged(cam, &self.player)
        }) {
            self.look_frame = None;
        }
        if !self.pending.is_empty() {
            let revision = self.scene.revision();
            let mut actors = Vec::new();
            for p in &mut self.pending {
                if let Command::Status { actor, .. } = &p.request.command
                    && p.data["editable"] == true
                    && p.data["revision"].as_str() == Some(revision.as_str())
                {
                    // A lost reply can be reconciled without retrying a pulse.
                    // Any later write by any session supersedes this receipt.
                    if let Some((owner, id, _, reply)) = self.seen.back()
                        && owner == actor
                        && reply["change"].is_null()
                        && reply["applied"].get("look_frame").is_some()
                    {
                        p.data["last_look_request"] = json!(id);
                    }
                    if self.control.is_none() {
                        actors.push(actor.clone());
                        p.data["look_frame"] = json!(frame);
                    }
                }
            }
            if !actors.is_empty() {
                self.look_frame = Some(LookFrame {
                    actors,
                    frame,
                    at: now,
                    revision,
                    camera: *cam,
                    player: self.player.clone(),
                });
            }
        }
        if self.look_frame.is_some() || self.player_looking() {
            self.look_hour = Some(look.time_of_day());
        }
    }

    pub(super) fn turn_player(
        &mut self,
        actor: &str,
        revision: &str,
        args: &Patch,
        camera: &Camera,
        planet: Option<(View, usize)>,
    ) -> Result<()> {
        let now = Instant::now();
        let offer = self.look_frame.as_ref().context("stale scene revision")?;
        let mut camera = *camera;
        // The same editor lens override is applied after this command batch.
        if let Some(fov) = self.scene.values.get("fov").and_then(Value::as_f64) {
            camera.fov_y_deg = fov as f32;
        }
        ensure!(
            self.look_allowed()
                && planet.is_none_or(|(v, _)| v == View::Player)
                && offer.fresh(self.frame, now)
                && offer.unchanged(&camera, &self.player),
            "player view changed"
        );
        offer.schedule(&mut self.control, actor, revision, args, &self.scene, now)
    }

    pub(super) fn move_player(
        &mut self,
        actor: &str,
        revision: &str,
        args: &Patch,
        planet: Option<(View, usize)>,
    ) -> Result<()> {
        ensure!(
            current_input(&self.scene, revision, args),
            "stale scene revision"
        );
        let (view, stops) = planet
            .filter(|_| !self.recording.has_pending() && self.resume.is_none())
            .map_or((None, 0), |(view, n)| (Some(view), n));
        Control::schedule(&mut self.control, actor, args, view, stops, Instant::now())
    }

    pub(super) fn planet_input_active(&self) -> bool {
        self.control
            .as_ref()
            .is_some_and(|c| c.motion.planet.is_some())
    }

    pub(in crate::play) fn cancel_planet_input(&mut self) {
        if self.planet_input_active() {
            self.control = None;
        }
    }

    pub(in crate::play) fn planet_input(
        &mut self,
        view: Option<View>,
        player: &Player,
        cw: &CollisionWorld,
        city_idle: bool,
    ) -> Option<PlanetInput> {
        if !self.planet_input_active() {
            return None;
        }
        let view = view.filter(|_| {
            !self.paused()
                && !self.recording.has_pending()
                && self.resume.is_none()
                && self.drawer.page(&self.scene).is_none()
        });
        let view = view.and_then(|v| control_view(v, player, cw, self.enabled && city_idle));
        Control::planet_input(&mut self.control, view, Instant::now())
    }

    /// The camera a pulse asked for, once.
    pub(in crate::play) fn camera_asked(&mut self) -> Option<bool> {
        self.control.as_mut()?.motion.first_person.take()
    }

    pub(in crate::play) fn input(
        &mut self,
        frame: InputFrame,
        dt: f64,
        blocked: bool,
    ) -> InputFrame {
        if self.walk_busy() {
            return self.walk_input(frame, blocked);
        }
        if self.control.is_none() && self.look_frame.is_none() {
            return frame;
        }
        Control::player_input(
            &mut self.control,
            &mut self.look_frame,
            frame,
            dt,
            blocked,
            Instant::now(),
        )
    }

    pub(super) fn activate(&mut self, actor: &str, revision: &str, key: &str) -> Result<()> {
        ensure!(
            self.activated + self.vehicles.len() < 16,
            "session vehicle limit reached"
        );
        let patch = Patch::from([(key.to_owned(), Value::Null)]);
        self.scene.check(revision, &patch)?;
        let obj = self
            .scene
            .objects
            .get(key)
            .context("select a vehicle object")?;
        let body = obj.drivable_body()?;
        self.vehicles.push((body.to_owned(), obj.clone()));
        // A transfer to gameplay is permanent for this play session. Drop
        // overlapping undo records so redo can never duplicate a physics body.
        self.scene.transfer(actor, &patch);
        Ok(())
    }

    pub(in crate::play) fn transfer(
        &mut self,
        player: &mut Player,
        cw: &mut CollisionWorld,
        visual: &mut crate::agents::PlayerVisual,
        first_person: &mut bool,
    ) {
        // EO_LIVE_RESUME: put the player back where the previous process left it.
        if let Some(pose) = self.resume.take() {
            pose.place(player, cw, first_person);
        }
        self.cars.carry_out(cw);
        self.activated -= self.cars.take_out(player, cw, visual).min(self.activated);
        self.cars.move_player(player, cw);
        for (body, obj) in self.vehicles.drain(..) {
            let pos = glam::Vec3::from(obj.position).as_dvec3();
            let y = cw.surface_below(pos.x, pos.z, pos.y + 0.5);
            let datum = glam::DVec3::new(pos.x, y, pos.z);
            // (checked at activation; a profile that broke since leaves the object unplaced)
            let spec = match eo_player::vehicle::profiled::player_spec(&body) {
                Ok(spec) => spec,
                Err(e) => {
                    eprintln!("live: {body}: {e:#}");
                    continue;
                }
            };
            // made inside a car that is there, one of the two would be thrown
            if !cw.car_fits(&spec, datum, (obj.yaw as f64).to_radians()) {
                eprintln!("live: {body}: not placed, another car is there");
                continue;
            }
            player.vehicles.push(eo_player::vehicle::Vehicle::spawn(cw, spec, datum, (obj.yaw as f64).to_radians()));
            cw.physics.detect_collisions(&(), &());
            let id = player.vehicles.len() - 1;
            visual.set_vehicle_override(id, body, format!("#{}", obj.color));
            if let Some(p) = obj.paint() {
                visual.paint.put(id, p);
            }
            self.cars.place(id);
            self.activated += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fly::FlyMode;
    use crate::planet::{
        Flight, Options,
        tests::{grid, settle},
    };
    use eo_data::{Frame, geo::GeoFrame, planet::GeoPos};

    #[test]
    fn object_activation_still_refuses_nonvehicles_invalid_profiles_and_rescaling() {
        let mut obj: editor::Object = serde_json::from_value(json!({"asset":"person/sedan"})).unwrap();
        assert_eq!(obj.drivable_body().unwrap_err().to_string(), "select a vehicle object");
        obj.asset = "vehicle/no-such-test-profile".into();
        assert!(obj.drivable_body().unwrap_err().to_string().contains("not one the player can drive"));
        obj.asset = "vehicle/sedan".into();
        assert_eq!(obj.drivable_body().unwrap(), "sedan");
        obj.scale = 1.5;
        assert!(obj.drivable_body().unwrap_err().to_string().contains("restore 1x scale"));
    }

    fn input(action: &str, ms: u64) -> Patch {
        serde_json::from_value(json!({"planet": action, "duration_ms":ms})).unwrap()
    }

    fn planet_key(slot: &mut Option<Control>, view: Option<View>, now: Instant) -> Option<KeyCode> {
        Control::planet_input(slot, view, now).map(|input| match input {
            PlanetInput::Key(key) => key,
            PlanetInput::Look(_) => panic!("expected a planet key"),
        })
    }

    fn look(turn: f64, pitch: f64, ms: u64) -> Patch {
        serde_json::from_value(json!({
            "planet": "look", "turn": turn, "pitch": pitch, "duration_ms": ms
        }))
        .unwrap()
    }

    #[test]
    fn a_pulse_presses_the_car_key_once_and_holds_the_handbrake() {
        let now = Instant::now();
        let mut slot = None;
        let pulse: Patch =
            serde_json::from_value(json!({"vehicle": true, "handbrake": true, "right": 0.5, "duration_ms": 200})).unwrap();
        Control::schedule(&mut slot, "driver", &pulse, None, 0, now).unwrap();
        let mut at = |ms| {
            let now = now + Duration::from_millis(ms);
            Control::player_input(&mut slot, &mut None, InputFrame::default(), 0.016, false, now)
        };
        let first = at(16);
        assert!(first.tapped(Action::VehicleToggle) && first.held(Action::Handbrake) && first.steer == -0.5);
        let next = at(32);
        assert!(!next.tapped(Action::VehicleToggle) && next.held(Action::Handbrake));
        assert!(!at(200).held(Action::Handbrake));

        for bad in [json!({"vehicle": true, "duration_ms": 0}), json!({"handbrake": true, "duration_ms": 0}), json!({"first_person": true, "duration_ms": 0}),
                    json!({"vehicle": true, "planet": "look", "turn": 1, "duration_ms": 100})] {
            let bad: Patch = serde_json::from_value(bad).unwrap();
            assert!(Control::schedule(&mut None, "driver", &bad, Some(View::Flight), 0, now).is_err());
        }
    }

    #[test]
    fn a_car_key_press_is_not_lost_between_two_slow_frames() {
        let start = Instant::now();
        let pulse: Patch = serde_json::from_value(json!({"vehicle": true, "handbrake": true, "duration_ms": 100})).unwrap();
        let mut slot = None;
        let mut at = |slot: &mut Option<Control>, ms| {
            Control::player_input(slot, &mut None, InputFrame::default(), 0.13, false, start + Duration::from_millis(ms))
        };
        Control::schedule(&mut slot, "driver", &pulse, None, 0, start).unwrap();
        // the first frame comes 130 ms later: the press counts, the handbrake's time is over
        let first = at(&mut slot, 130);
        assert!(first.tapped(Action::VehicleToggle) && !first.held(Action::Handbrake));
        assert!(!at(&mut slot, 260).tapped(Action::VehicleToggle) && slot.is_none());
        // after a long halt nobody means it any more
        Control::schedule(&mut slot, "driver", &pulse, None, 0, start).unwrap();
        assert!(!at(&mut slot, 5_000).tapped(Action::VehicleToggle) && slot.is_none());
    }

    #[test]
    fn planet_live_translation_uses_held_flight_keys_and_stops_at_a_cut() -> Result<()> {
        let now = Instant::now();
        let flight = Some(View::Flight);
        for (action, key) in [("left", KeyCode::KeyA), ("right", KeyCode::KeyD),
                              ("forward", KeyCode::KeyW), ("back", KeyCode::KeyS)] {
            let cmd = input(action, 900);
            let mut slot = None;
            for view in [View::City, View::Walking, View::Ground, View::Player, View::Streaming] {
                assert!(Control::schedule(&mut slot, "a", &cmd, Some(view), 0, now).is_err());
            }
            for length in [0, 1001] {
                assert!(Control::schedule(&mut slot, "a", &input(action, length), flight, 0, now).is_err());
            }
            for lost in [None, Some(View::Streaming), Some(View::Walking)] {
                Control::schedule(&mut slot, "a", &cmd, flight, 0, now)?;
                assert!(Control::schedule(&mut slot, "b", &cmd, flight, 0, now).is_err());
                for ms in [0, 500] {
                    assert_eq!(planet_key(&mut slot, flight, now + Duration::from_millis(ms)), Some(key));
                }
                assert!(planet_key(&mut slot, lost, now + Duration::from_millis(501)).is_none());
                assert!(slot.is_none());
            }
            Control::schedule(&mut slot, "a", &cmd, flight, 0, now)?;
            assert!(planet_key(&mut slot, flight, now + Duration::from_millis(900)).is_none());
            assert!(slot.is_none());
        }
        Ok(())
    }

    #[test]
    fn planet_live_look_is_bounded_and_uses_native_camera_rotation() -> Result<()> {
        let now = Instant::now();
        let held = std::collections::HashSet::new();
        for view in [View::Flight, View::Walking] {
            let mut slot = None;
            let mut fly = FlyMode {
                on: true,
                yaw: 0.2,
                pitch: -0.2,
                eye: glam::DVec3::new(3., 10., 5.),
                ..Default::default()
            };
            let eye = fly.eye;
            let view = Some(view);
            Control::schedule(&mut slot, "pilot", &look(60., 30., 500), view, 0, now)?;
            for i in 1..=20 {
                let time = now + Duration::from_millis(i * 20);
                let Some(PlanetInput::Look(look)) = Control::planet_input(&mut slot, view, time)
                else {
                    panic!("expected live camera look");
                };
                fly.step_with_look(&held, look.delta(0.02), 0.02);
            }
            let expected_yaw = (0.2 - 24_f64.to_radians()).rem_euclid(std::f64::consts::TAU);
            assert!((fly.yaw - expected_yaw).abs() < 1e-10);
            assert!((fly.pitch - (-0.2 + 12_f64.to_radians())).abs() < 1e-10);
            assert_eq!(fly.eye, eye);
            assert!(
                Control::planet_input(&mut slot, view, now + Duration::from_millis(500)).is_none()
            );
            assert!(slot.is_none());

            // A request just before a redraw receives only its own look time.
            Control::schedule(&mut slot, "pilot", &look(-180., -180., 10), view, 0, now)?;
            let Some(PlanetInput::Look(look)) =
                Control::planet_input(&mut slot, view, now + Duration::from_millis(1))
            else {
                panic!("expected live camera look");
            };
            let [yaw, pitch] = look.delta(0.1);
            assert!((yaw - 0.18_f64.to_radians()).abs() < 1e-10);
            assert!((pitch + 0.18_f64.to_radians()).abs() < 1e-10);
            assert!(
                Control::planet_input(&mut slot, view, now + Duration::from_millis(10)).is_none()
            );
        }
        Ok(())
    }

    #[test]
    fn planet_live_look_rejects_mixed_inputs_and_cancels_like_walk() -> Result<()> {
        let mut slot = None;
        let now = Instant::now();
        let view = Some(View::Flight);
        let mut mixed = look(30., 0., 500);
        mixed.insert("right".into(), json!(0.));
        let mut player = look(0., 30., 500);
        player.remove("planet");
        for (view, command) in [
            (None, look(30., 0., 500)),
            (Some(View::Ground), look(30., 0., 500)),
            (Some(View::Streaming), look(30., 0., 500)),
            (Some(View::Player), look(30., 0., 500)),
            (Some(View::City), look(30., 0., 500)),
            (view, look(180.1, 0., 500)),
            (view, look(0., -180.1, 500)),
            (view, look(30., 0., 0)),
            (view, look(30., 0., 1001)),
            (view, input("look", 500)),
            (view, mixed),
            (view, player),
        ] {
            assert!(Control::schedule(&mut slot, "pilot", &command, view, 0, now).is_err());
            assert!(slot.is_none());
        }
        let mut only_pitch = input("look", 500);
        only_pitch.insert("pitch".into(), json!(30.));
        Control::schedule(&mut slot, "pilot", &only_pitch, view, 0, now)?;
        assert!(Control::schedule(&mut slot, "other", &look(0., 30., 500), view, 0, now).is_err());
        assert!(Control::planet_input(&mut slot, None, now).is_none()); // local input
        assert!(slot.is_none());
        Control::schedule(&mut slot, "pilot", &look(0., 30., 500), view, 0, now)?;
        assert!(Control::planet_input(&mut slot, Some(View::Streaming), now).is_none());
        assert!(slot.is_none());
        Ok(())
    }

    #[test]
    fn player_live_look_binds_one_actor_frame_revision_and_unmoved_camera() -> Result<()> {
        let mut scene = Scene::new("host".into());
        scene.version = 2;
        let now = Instant::now();
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.);
        let player = json!({"yaw":0., "first_person":false});
        let f = LookFrame {
            frame: 12,
            actors: vec!["a".into()],
            at: now,
            revision: scene.revision(),
            camera,
            player: player.clone(),
        };
        assert!(f.fresh(15, now));
        assert!(!f.fresh(16, now));
        assert!(!f.fresh(12, now + Duration::from_secs(2)));
        assert!(f.unchanged(&camera, &player));
        assert!(!f.unchanged(&Camera { pitch: 0.1, ..camera }, &player));
        assert!(!f.unchanged(&camera, &json!({"yaw":0., "first_person":true})));

        let cmd: Patch = serde_json::from_value(json!({
            "look_frame":12, "turn":90, "duration_ms":500
        }))?;
        let mut slot = None;
        f.schedule(&mut slot, "a", "host-2", &cmd, &scene, now)?;
        assert_eq!(slot.take().unwrap().look_version, Some(2));
        scene.version = 3;
        scene.events.push_back(json!({"id":3,"actor":"game","kind":"external","fields":["hour"]}));
        assert!(!current_input(&scene, "host-2", &cmd));
        for (actor, rev) in [("b","host-2"), ("a","other-2"), ("a","host-3"), ("a","host-1")] {
            assert!(f.schedule(&mut slot, actor, rev, &cmd, &scene, now).is_err());
        }
        for (k, v) in [
            ("look_frame", json!(11)), ("look_frame", Value::Null),
            ("duration_ms", json!(0)), ("duration_ms", json!(1001)),
            ("turn", json!(0)), ("turn", json!(181)), ("pitch", json!(0)),
            ("planet", json!("look")), ("forward", json!(0)), ("right", json!(1)),
        ] {
            let mut invalid = cmd.clone();
            invalid.insert(k.into(), v);
            assert!(f.schedule(&mut slot, "a", "host-2", &invalid, &scene, now).is_err());
            assert!(slot.is_none());
        }
        f.schedule(&mut slot, "a", "host-2", &cmd, &scene, now)?;
        assert_eq!(slot.as_ref().unwrap().look_version, Some(3));
        assert!(Control::schedule(&mut slot, "b", &input("land", 0), Some(View::Flight), 0, now).is_err());
        assert!(f.schedule(&mut slot, "a", "host-2", &cmd, &scene, now).is_err());
        slot = None;
        for event in [
            json!({"id":3,"actor":"a","kind":"edit","fields":["hour"]}),
            json!({"id":3,"actor":"game","kind":"external","fields":["hour","weather"]}),
            json!({"id":2,"actor":"game","kind":"external","fields":["hour"]}),
        ] {
            *scene.events.back_mut().unwrap() = event;
            assert!(f.schedule(&mut slot, "a", "host-2", &cmd, &scene, now).is_err());
        }
        scene.version = 4;
        scene.events.push_back(json!({"id":4,"actor":"game","kind":"external","fields":["hour"]}));
        assert!(f.schedule(&mut slot, "a", "host-2", &cmd, &scene, now).is_err());
        Ok(())
    }

    #[test]
    fn player_live_look_consumes_only_its_time_and_cancels_on_taps() -> Result<()> {
        use eo_player::input::Action::WalkForward;

        let start = Instant::now();
        let scene = Scene::new("host".into());
        let offer = || LookFrame {
            frame: 12,
            actors: vec!["a".into()],
            at: start,
            revision: scene.revision(),
            camera: Camera::new(glam::Vec3::ZERO, 0., 0., 1.),
            player: json!({"yaw":0.}),
        };
        let command = serde_json::from_value(json!({
            "look_frame":12, "turn":90, "duration_ms":500
        }))?;
        let pulse = || -> Result<Option<Control>> {
            let mut slot = None;
            offer().schedule(&mut slot, "a", "host-0", &command, &scene, start)?;
            Ok(slot)
        };
        let sample = |slot: &mut Option<Control>, ms, frame| {
            Control::player_input(
                slot,
                &mut None,
                frame,
                0.1,
                false,
                start + Duration::from_millis(ms),
            )
        };
        let mut slot = pulse()?;
        let first = sample(&mut slot, 10, InputFrame::default());
        assert!((first.look_yaw.to_degrees() - 0.9).abs() < 1e-10);
        assert_eq!((first.look_pitch, first.move_magnitude, first.throttle), (0., 0., 0.));
        let late = sample(&mut slot, 260, InputFrame::default());
        assert!((late.look_yaw.to_degrees() - 9.).abs() < 1e-10);
        assert_eq!(sample(&mut slot, 500, InputFrame::default()).look_yaw, 0.);
        assert!(slot.is_none());
        let mut stalled = pulse()?;
        assert_eq!(sample(&mut stalled, 510, InputFrame::default()).look_yaw, 0.);
        assert!(stalled.is_none());

        let mut tap = InputFrame::default();
        tap.just_pressed.insert(WalkForward);
        let mut slot = pulse()?;
        let local = sample(&mut slot, 20, tap.clone());
        assert!(local.tapped(WalkForward) && slot.is_none());
        assert_eq!(local.look_yaw, 0.);
        let mut pending = Some(offer());
        Control::player_input(&mut None, &mut pending, tap.clone(), 0.1, false, start);
        assert!(pending.is_none());

        let mut slot = pulse()?;
        let mouse = InputFrame { look_yaw: -0.1, ..Default::default() };
        assert_eq!(sample(&mut slot, 20, mouse).look_yaw, -0.1);
        assert!(slot.is_none());
        let mut slot = pulse()?;
        Control::player_input(&mut slot, &mut None, InputFrame::default(), 0.1, true, start);
        assert!(slot.is_none());

        // Legacy movement still uses the full dt and preserves a latched tap.
        let regular = serde_json::from_value(json!({
            "turn":90, "forward":0.5, "duration_ms":500
        }))?;
        Control::schedule(&mut slot, "a", &regular, None, 0, start)?;
        let old = sample(&mut slot, 10, tap);
        assert!(slot.is_some() && old.tapped(WalkForward));
        assert_eq!((old.move_y, old.throttle), (0.5, 0.5));
        assert!((old.look_yaw.to_degrees() - 9.).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn planet_live_revision_rejects_edits_restarts_and_older_frames() {
        let mut scene = Scene::new("host".into());
        scene.version = 3;
        scene
            .events
            .push_back(json!({"id":3,"actor":"game","kind":"external","fields":["hour"]}));
        let tap = input("land", 0);
        assert!(current_input(&scene, "host-3", &tap));
        assert!(current_input(&scene, "host-2", &tap));
        assert!(!current_input(&scene, "host-1", &tap));
        assert!(!current_input(&scene, "other-2", &tap));
        let regular = Patch::from([("duration_ms".into(), json!(200))]);
        assert!(current_input(&scene, "host-2", &regular), "only the clock moved");
        assert!(!current_input(&scene, "host-1", &regular), "a change that is no longer known");
        assert!(!current_input(&scene, "host-4", &regular) && !current_input(&scene, "other-2", &regular));
        scene.events.back_mut().unwrap()["fields"] = json!(["hour", "fog"]);
        assert!(!current_input(&scene, "host-2", &tap) && !current_input(&scene, "host-2", &regular));
        scene.events.back_mut().unwrap()["fields"] = json!(["hour"]);
        scene.events.back_mut().unwrap()["actor"] = json!("editor");
        assert!(!current_input(&scene, "host-2", &tap));
    }

    #[test]
    fn planet_live_rejects_wrong_modes_and_cancels_expired_or_interrupted_input() -> Result<()> {
        let mut slot = None;
        let now = Instant::now();
        for (view, command) in [
            (None, input("land", 0)),
            (Some(View::Player), input("land", 0)),
            (Some(View::Flight), input("walk", 500)),
            (Some(View::Ground), input("walk", 500)),
            (Some(View::Streaming), input("sf", 0)),
            (Some(View::Flight), input("land", 10)),
            (Some(View::Flight), input("player", 0)),
            (Some(View::Walking), input("walk", 1001)),
            (Some(View::Walking), input("walk", 0)),
            (Some(View::Walking), input("arbitrary_key", 0)),
        ] {
            assert!(Control::schedule(&mut slot, "a", &command, view, 0, now).is_err());
            assert!(slot.is_none());
        }
        let view = Some(View::Walking);
        let mut mixed = input("walk", 500);
        mixed.insert("forward".into(), json!(1.));
        assert!(Control::schedule(&mut slot, "a", &mixed, view, 0, now).is_err());
        Control::schedule(&mut slot, "a", &input("walk", 500), view, 0, now)?;
        assert!(Control::schedule(&mut slot, "b", &input("sf", 0), view, 0, now).is_err());
        assert_eq!(
            planet_key(&mut slot, view, now),
            Some(KeyCode::KeyW)
        );
        assert_eq!(planet_key(&mut slot, None, now), None);
        assert!(slot.is_none());
        Control::schedule(&mut slot, "a", &input("land", 0), Some(View::Flight), 0, now)?;
        assert_eq!(
            planet_key(&mut slot, Some(View::Flight), now + Duration::from_secs(1)),
            None
        );
        let regular = Patch::from([
            ("forward".into(), json!(1.)),
            ("duration_ms".into(), json!(200)),
        ]);
        Control::schedule(&mut slot, "a", &regular, None, 0, now)?;
        assert_eq!(planet_key(&mut slot, None, now), None);
        assert_eq!(slot.unwrap().motion.forward, 1.);
        Ok(())
    }

    #[test]
    fn planet_live_visits_only_the_mounted_stops_from_flight() -> Result<()> {
        let mut slot = None;
        let now = Instant::now();
        for (n, key) in [KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9]
            .into_iter()
            .enumerate()
        {
            let tap = input(&format!("region{}", n + 1), 0);
            for (view, stops) in [
                (Some(View::Flight), n),
                (Some(View::Streaming), 4),
                (Some(View::Player), 4),
                (None, 4),
            ] {
                assert!(Control::schedule(&mut slot, "pilot", &tap, view, stops, now).is_err());
                assert!(slot.is_none());
            }
            for view in [View::Flight, View::City, View::Walking, View::Ground] {
                let view = Some(view);
                Control::schedule(&mut slot, "pilot", &tap, view, n + 1, now)?;
                assert_eq!(planet_key(&mut slot, view, now), Some(key));
                assert!(slot.is_none());
            }
            Control::schedule(&mut slot, "pilot", &tap, Some(View::City), 4, now)?;
            assert!(planet_key(&mut slot, Some(View::Player), now).is_none());
            assert!(slot.is_none());
        }
        Ok(())
    }

    #[test]
    fn planet_live_city_reenters_from_ground_and_returns_on_the_native_toggle() -> Result<()> {
        use glam::{DVec3, Vec3};
        use std::sync::Arc;
        struct Flat;
        impl eo_player::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 {
                0.
            }
        }
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(eo_player::BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, 40.);
        let mut player = Player::new(DVec3::ZERO, 0.);
        player.fixed_step(&mut cw, &eo_player::StepInput::default());
        let feet = player.position(&cw);
        assert!(player.character.grounded);

        // As on supervised restore, a valid remote cut exists before parking.
        let grid = grid();
        let mut fly = FlyMode::default();
        let mut p = Flight::start(
            &Options {
                on: true,
                no_cache: true,
                start: GeoPos::new(52.51994, 13.405, 100.),
                ..Default::default()
            },
            None,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        assert_eq!(p.live_view(&fly), View::Flight);
        assert!(p.view(&fly, 1.).is_some());
        crate::play::park_flight(&mut fly, Some(&mut p));
        assert!(p.take_camera_cut());
        assert_eq!(p.live_view(&fly), View::Player);
        let now = Instant::now();
        let mut slot = None;
        let camera = Camera::new(Vec3::new(0., 80., 0.), 0.4, -0.12, 1.);
        for _ in 0..2 {
            let view = control_view(p.live_view(&fly), &player, &cw, true);
            assert_eq!(view, Some(View::Player));
            // A known mounted index still cannot bypass player mode.
            assert!(Control::schedule(&mut slot, "pilot", &input("region1", 0), view, 1, now).is_err());
            Control::schedule(&mut slot, "pilot", &input("city", 0), view, 0, now)?;
            assert_eq!(planet_key(&mut slot, view, now), Some(crate::fly::TOGGLE));
            assert!(slot.is_none());
            fly.enter(&camera);
            assert_eq!(p.live_view(&fly), View::City);
            assert!(p.view(&fly, 1.).is_none());
            p.advance(fly.eye, &mut fly, &grid)?;
            assert_eq!(fly.eye, camera.eye.as_dvec3());
            assert_eq!(p.live_view(&fly), View::City);
            let city = control_view(p.live_view(&fly), &player, &cw, false);
            Control::schedule(&mut slot, "pilot", &input("player", 0), city, 0, now)?;
            assert_eq!(planet_key(&mut slot, city, now), Some(crate::fly::TOGGLE));
            crate::play::park_flight(&mut fly, Some(&mut p));
            assert!(!fly.on);
            assert_eq!(p.live_view(&fly), View::Player);
            assert_eq!(player.position(&cw), feet);
        }

        let mut driver = Player::new(DVec3::ZERO, 0.);
        let car = driver.spawn_vehicle(&mut cw, -6., 0., 0.);
        driver.enter_vehicle(car);
        assert_eq!(control_view(View::Player, &driver, &cw, true), None);

        let tap = input("city", 0);
        let view = control_view(View::Player, &player, &cw, true);
        Control::schedule(&mut slot, "pilot", &tap, view, 0, now)?;
        assert!(Control::schedule(&mut slot, "other", &tap, view, 0, now).is_err());
        assert!(Control::schedule(&mut slot, "pilot", &tap, view, 0, now).is_err());
        assert_eq!(control_view(View::Player, &player, &cw, false), None);
        // Press/release F has left the raw input yet physics still owns it.
        let enter = eo_player::StepInput { vehicle_toggle: true, ..Default::default() };
        assert_eq!(player.advance(&mut cw, &enter, 0.), 0);
        assert!(player.character.grounded && player.has_pending_local_taps());
        let blocked = control_view(View::Player, &player, &cw, true);
        assert_eq!(blocked, None);
        assert!(planet_key(&mut slot, blocked, now).is_none());
        assert!(slot.is_none() && player.has_pending_local_taps());
        player.clear_pending_taps();
        player.character.jump_assist = true;
        assert!(player.character.jump_step(true, 0.).is_none());
        assert!(!player.jump_latched() && player.character.grounded);
        assert_eq!(control_view(View::Player, &player, &cw, true), None);
        player.clear_pending_taps();
        let again = control_view(View::Player, &player, &cw, true);
        assert_eq!(again, Some(View::Player));
        Control::schedule(&mut slot, "pilot", &tap, again, 0, now)?;
        player.fixed_step(&mut cw, &eo_player::StepInput {
            jump: true,
            ..Default::default()
        });
        assert!(!player.character.grounded);
        let airborne = control_view(View::Player, &player, &cw, true);
        assert!(airborne.is_none());
        assert!(planet_key(&mut slot, airborne, now).is_none());
        assert!(slot.is_none());
        assert!(Control::schedule(&mut slot, "pilot", &tap, airborne, 0, now).is_err());
        Ok(())
    }

    #[test]
    fn planet_live_city_rejects_wrong_view_competing_motion_and_local_input() -> Result<()> {
        let mut slot = None;
        let now = Instant::now();
        let tap = input("city", 0);
        for v in [View::City, View::Flight, View::Ground, View::Walking, View::Streaming] {
            assert!(Control::schedule(&mut slot, "pilot", &tap, Some(v), 4, now).is_err());
        }
        let view = Some(View::Player);
        assert!(Control::schedule(&mut slot, "pilot", &tap, None, 4, now).is_err());
        assert!(Control::schedule(&mut slot, "pilot", &input("city", 1), view, 4, now).is_err());
        let mut mixed = tap.clone();
        mixed.insert("forward".into(), json!(0.));
        assert!(Control::schedule(&mut slot, "pilot", &mixed, view, 4, now).is_err());
        Control::schedule(&mut slot, "pilot", &tap, view, 4, now)?;
        assert!(planet_key(&mut slot, Some(View::City), now).is_none());
        assert!(slot.is_none());
        Control::schedule(&mut slot, "pilot", &tap, view, 4, now)?;
        assert!(planet_key(&mut slot, view, now + Duration::from_secs(1)).is_none());
        let mut raw = eo_player::input::RawInput::default();
        assert!(crate::play::city_controls_idle(&raw));
        raw.down_since.insert("KeyW".into());
        assert!(!crate::play::city_controls_idle(&raw));
        raw.down_since.clear();
        raw.mouse_dx = 0.01;
        assert!(!crate::play::city_controls_idle(&raw));
        raw.mouse_dx = 0.;
        let mut pad = eo_player::input::GamepadState {
            axes: [0.1, 0.1, -0.12, 0.], buttons: vec![0.; 8],
        };
        let rt = eo_player::input::gamepad::RT as usize;
        pad.buttons[rt] = eo_player::input::TRIGGER_THRESHOLD;
        raw.gamepad = Some(pad.clone());
        assert!(crate::play::city_controls_idle(&raw));
        for (axis, trigger, button) in [(0.15, 0., 0.), (0., 0.13, 0.), (0., 0., 1.)] {
            pad.axes[0] = axis;
            pad.axes[1] = axis;
            pad.buttons[rt] = trigger;
            pad.buttons[0] = button;
            raw.gamepad = Some(pad.clone());
            assert!(!crate::play::city_controls_idle(&raw));
        }
        Ok(())
    }

    #[test]
    fn planet_live_berlin_walk_and_sf_return() -> Result<()> {
        let grid = grid();
        let mut fly = FlyMode::default();
        let opts = Options {
            on: true,
            no_cache: true,
            start: GeoPos::new(52.51994, 13.405, 100.),
            package: std::env::var_os("EO_PLANET_BERLIN").map(Into::into),
            ..Default::default()
        };
        let mut p = Flight::start(
            &opts,
            None,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        let mut slot = None;
        let now = Instant::now();
        let tap = |p: &mut Flight, fly: &mut FlyMode, action: &str| -> Result<()> {
            let mut slot = None;
            let view = Some(p.live_view(fly));
            Control::schedule(&mut slot, "pilot", &input(action, 0), view, p.live_stops(), now)?;
            let key = planet_key(&mut slot, view, now).unwrap();
            assert!(planet_key(&mut slot, view, now).is_none());
            if key == crate::fly::TOGGLE {
                p.city_view();
                fly.leave();
            } else {
                assert!(p.key(&format!("{key:?}")));
                settle(p, fly, &grid);
            }
            Ok(())
        };
        let status = p.live_status(&fly);
        assert_eq!(status["view"], "flight");
        assert_eq!(
            status["objects"],
            if opts.package.is_some() { 3 } else { 0 }
        );
        tap(&mut p, &mut fly, "land")?;
        let feet = |p: &Flight, fly: &FlyMode| {
            let value = p.live_status(fly);
            assert_eq!(value["view"], "walking");
            let [lat, lon, h]: [f64; 3] =
                serde_json::from_value(value["feet_llh"].clone()).unwrap();
            GeoPos::new(lat, lon, h).unwrap().ecef()
        };
        let start = feet(&p, &fly);
        Control::schedule(
            &mut slot,
            "pilot",
            &input("walk", 1000),
            Some(p.live_view(&fly)),
            p.live_stops(),
            now,
        )?;
        for i in 0..60 {
            let time = now + Duration::from_millis(i * 1000 / 60);
            let key = planet_key(&mut slot, Some(p.live_view(&fly)), time).unwrap();
            let held = std::collections::HashSet::from([format!("{key:?}")]);
            let before = fly.eye;
            fly.step(&held, [0.; 2], 1. / 60., &Default::default());
            p.navigate(&mut fly, &held, 1);
            p.advance(before, &mut fly, &grid)?;
        }
        assert!(
            planet_key(
                &mut slot,
                Some(p.live_view(&fly)),
                now + Duration::from_secs(1)
            )
            .is_none()
        );
        let distance = feet(&p, &fly).distance(start);
        ensure!((1.5..1.7).contains(&distance), "unexpected walk {distance}");
        tap(&mut p, &mut fly, "fly")?;
        assert_eq!(p.live_view(&fly), View::Flight);
        tap(&mut p, &mut fly, "sf")?;
        assert_eq!(p.live_status(&fly), json!({"view":"city"}));
        assert!(fly.on && grid.sample(fly.eye.x, fly.eye.z).is_some());
        tap(&mut p, &mut fly, "player")?;
        assert!(!fly.on);
        assert_eq!(p.live_status(&fly), json!({"view":"player"}));
        eprintln!("planet live {status}, {distance:.4} m in 60 ticks, city then player");
        Ok(())
    }
}
