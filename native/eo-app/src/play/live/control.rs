//! Short-lived input for the existing player. Never synthesize OS events.
use super::*;
use eo_player::{
    CollisionWorld, Player,
    input::InputFrame,
    vehicle::{VehicleConfig, VehicleModel},
};
use std::time::Duration;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Motion {
    #[serde(default)]
    forward: f64,
    #[serde(default)]
    right: f64,
    #[serde(default)]
    turn: f64,
    duration_ms: u64,
}

pub(super) struct Control {
    owner: String,
    motion: Motion,
    until: Instant,
}

pub(super) fn driveable(body: &str) -> Option<VehicleModel> {
    use VehicleModel::*;
    [Sedan, Hatchback, DeliveryVan, EmeraldLuxe]
        .into_iter()
        .find(|m| m.body() == body)
}

impl Session {
    pub(super) fn move_player(&mut self, actor: &str, revision: &str, args: &Patch) -> Result<()> {
        ensure!(self.scene.revision() == revision, "stale scene revision");
        let motion: Motion = serde_json::from_value(json!(args))?;
        ensure!(
            motion.forward.abs() <= 1.
                && motion.right.abs() <= 1.
                && motion.turn.abs() <= 180.
                && motion.duration_ms <= 1000,
            "movement axes must be in [-1,1], turn within +/-180 degrees/s, duration 0-1000 ms"
        );
        let now = Instant::now();
        ensure!(
            self.control
                .as_ref()
                .is_none_or(|c| c.owner == actor || c.until <= now),
            "player controlled by another session"
        );
        self.control = (motion.duration_ms > 0).then(|| Control {
            owner: actor.to_owned(),
            until: now + Duration::from_millis(motion.duration_ms),
            motion,
        });
        Ok(())
    }

    pub(in crate::play) fn input(
        &mut self,
        mut frame: InputFrame,
        dt: f64,
        blocked: bool,
    ) -> InputFrame {
        if let Some(c) = &self.control {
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
