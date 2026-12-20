//! Short-lived input for the existing player. Never synthesize OS events.
use super::*;
use crate::planet::live::View;
use eo_player::{
    CollisionWorld, Player,
    input::InputFrame,
    vehicle::{VehicleConfig, VehicleModel},
};
use std::time::Duration;
use winit::keyboard::KeyCode;

#[derive(Clone, Copy, Deserialize, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
enum PlanetAction {
    Land,
    Walk,
    Look,
    Fly,
    Sf,
    Player,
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
            (Walk, View::Walking) => Some(KeyCode::KeyW),
            (Sf, View::Flight | View::Walking | View::Ground) => Some(KeyCode::Digit5),
            (Player, View::City) => Some(crate::fly::TOGGLE),
            (action, View::Flight | View::Walking | View::Ground | View::City) => {
                [KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9]
                    .get(action.stop()?)
                    .copied()
            }
            _ => None,
        }
    }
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
    duration_ms: u64,
    planet: Option<PlanetAction>,
}

pub(super) struct Control {
    owner: String,
    motion: Motion,
    until: Instant,
    sampled: Instant,
}

pub(super) fn driveable(body: &str) -> Option<VehicleModel> {
    use VehicleModel::*;
    [Sedan, Hatchback, DeliveryVan, EmeraldLuxe]
        .into_iter()
        .find(|m| m.body() == body)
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
            slot.as_ref()
                .is_none_or(|c| c.owner == actor || c.until <= now),
            "player controlled by another session"
        );
        let mut lifetime_ms = motion.duration_ms;
        if let Some(action) = motion.planet {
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
            if matches!(action, PlanetAction::Walk | PlanetAction::Look) {
                ensure!(lifetime_ms > 0, "walk and look require a positive duration");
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
            motion,
        });
        Ok(())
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
        // Only walking and looking may survive until another redraw.
        if key != Some(KeyCode::KeyW) {
            *slot = None;
        }
        key.map(PlanetInput::Key)
    }
}

// Play advances hour before handling each live request. A planet action may
// refer to the last presented scene immediately before that clock tick.
// No ordinary movement or editor operation uses this allowance.
fn current_input(scene: &Scene, revision: &str, args: &Patch) -> bool {
    if scene.revision() == revision {
        return true;
    }
    args.get("planet").is_some_and(Value::is_string)
        && scene.version > 0
        && revision == format!("{}-{}", scene.launch, scene.version - 1)
        && scene.events.back().is_some_and(|last| {
            last["id"] == scene.version
                && last["actor"] == "game"
                && last["kind"] == "external"
                && last["fields"] == json!(["hour"])
        })
}

impl Session {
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

    pub(in crate::play) fn planet_input(&mut self, view: Option<View>) -> Option<PlanetInput> {
        if !self.planet_input_active() {
            return None;
        }
        let view = view.filter(|_| {
            !self.paused()
                && !self.recording.has_pending()
                && self.resume.is_none()
                && self.drawer.page(&self.scene).is_none()
        });
        Control::planet_input(&mut self.control, view, Instant::now())
    }

    pub(in crate::play) fn input(
        &mut self,
        mut frame: InputFrame,
        dt: f64,
        blocked: bool,
    ) -> InputFrame {
        if let Some(c) = &self.control {
            if c.motion.planet.is_some() {
                return frame; // consumed only by the planetary camera
            }
            if blocked
                || c.until <= Instant::now()
                || !frame.pressed.is_empty()
                || frame.move_magnitude > 0.
                || frame.look_yaw != 0.
                || frame.look_pitch != 0.
                || frame.throttle > 0.
                || frame.brake > 0.
                || frame.steer != 0.
            {
                self.control = None;
            } else {
                let m = &c.motion;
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
        let model = obj
            .asset
            .strip_prefix("vehicle/")
            .and_then(driveable)
            .context("use sedan, compactHatch, deliveryVan or sedanLuxe for player physics")?;
        ensure!(obj.scale == 1., "restore 1x scale before activating a car");
        self.vehicles.push((model, obj.clone()));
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
            let ResumePose { feet, yaw, pitch, .. } = pose;
            *first_person = pose.first_person;
            crate::fly::teleport(player, cw, feet, yaw);
            if let Some(pitch) = pitch {
                player.pitch = pitch;
            }
            eprintln!("Earth live RESUMED feet {feet:.2} yaw {yaw:.3} pitch {:.3}", player.pitch);
        }
        for (model, obj) in self.vehicles.drain(..) {
            let pos = glam::Vec3::from(obj.position).as_dvec3();
            let y = cw.surface_below(pos.x, pos.z, pos.y + 0.5);
            let datum = glam::DVec3::new(pos.x, y, pos.z);
            let config = VehicleConfig {
                model,
                ..Default::default()
            };
            let id =
                player.spawn_vehicle_with_config(cw, config, datum, (obj.yaw as f64).to_radians());
            visual.set_vehicle_override(id, model.body().into(), format!("#{}", obj.color));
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
        assert!(!current_input(&scene, "host-2", &regular));
        scene.events.back_mut().unwrap()["fields"] = json!(["hour", "fog"]);
        assert!(!current_input(&scene, "host-2", &tap));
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
