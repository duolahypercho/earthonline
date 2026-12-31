//! One owner-authorized offscreen walk for matched native captures.
//! The edit queues input. Only the ordinary redraw advances gameplay.
//! No coordinates, filenames or replacement poses come from the client.
use super::{Action, Command, Patch, Session, frame};
use crate::agents::{OnFootAnimationAnchor, PlayerVisual};
use anyhow::{Context, Result, ensure};
use eo_player::{CollisionWorld, Mode, Player, input::InputFrame, player::OnFootAnchor};
use eo_render::{camera::Camera, wgpu};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::PathBuf,
    time::{Duration, Instant},
};

const STEPS: u64 = 3;
const FRAMES: usize = 16;
pub(in crate::play) const WALK_DT: f64 = STEPS as f64 * eo_player::tuning::FIXED_STEP_S;
const FORWARD: f64 = 0.6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Queued,
    Running,
    Restore,
    Confirm,
    Done,
}

pub(super) struct Trial {
    phase: Phase,
    owner: String,
    request: String,
    accepted: Option<u64>,
    version: u64,
    directory: PathBuf,
    start: Instant,
    anchor: Option<(OnFootAnchor, OnFootAnimationAnchor)>,
    initial: Option<glam::DVec3>,
    first_tick: u64,
    last_frame: Option<u64>,
    rows: Vec<Value>,
    pending: Option<Result<frame::Readback>>,
    submitted: bool,
    restored: bool,
    pause_pose: Option<String>,
    return_pose: Option<String>,
    failure: Option<String>,
}

fn input_matches(p: &Patch) -> bool {
    p.len() == 1 && p.get("walk_trial").and_then(Value::as_str) == Some("run")
}

fn owned_pause(reply: &Value, actor: &str, version: u64, rev: &str) -> bool {
    version != 0
        && reply["actor"] == actor
        && reply["revision"] == rev
        && reply["change"] == version
        && reply["applied"] == json!({"paused":true})
}

fn progression(start: u64, index: usize, now: u64, prior: Option<u64>, frame: u64) -> bool {
    index < FRAMES
        && start.checked_add((index as u64 + 1) * STEPS) == Some(now)
        && prior.map_or(index == 0, |p| index > 0 && p.checked_add(1) == Some(frame))
}

fn palette(rows: &[[f32; 4]]) -> Result<String> {
    ensure!(
        rows.len() == 55 * 3 && rows.iter().flatten().all(|f| f.is_finite()),
        "missing current 55-joint skin palette"
    );
    let bytes: Vec<_> = rows
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    Ok(eo_data::tables::sha256_hex(&bytes))
}

impl Session {
    pub(in crate::play) fn walk_busy(&self) -> bool {
        self.walk.as_ref().is_some_and(|w| w.phase != Phase::Done)
    }

    /// Called after idempotency checks on edit requests. Readers cannot
    /// schedule work or advance the slot. Reject edits before mutation.
    pub(super) fn walk_guard(&self, cmd: &Command) -> Result<()> {
        if !self.walk_busy() {
            return Ok(());
        }
        let w = self.walk.as_ref().unwrap();
        match cmd {
            Command::Status { actor, .. } if actor == &w.owner => Ok(()),
            Command::Memory {}
            | Command::Logs { .. }
            | Command::Events { .. }
            | Command::Features {} => Ok(()),
            // A rejected request never changes the owner or the running trial.
            _ => anyhow::bail!("offscreen walk in progress"),
        }
    }

    pub(super) fn queue_walk(
        &mut self,
        actor: &str,
        rev: &str,
        request: &str,
        input: &Patch,
    ) -> Result<()> {
        ensure!(
            self.enabled
                && self.offscreen
                && self.walk.is_none()
                && self.pending.is_empty()
                && self.scene.objects.is_empty() && self.scene.lights.is_empty()
                && self.look_frame.is_none()
                && input_matches(input)
                && self.scene.revision() == rev
                && self.paused()
                && self.seen.iter().any(|(_, _, _, r)| owned_pause(
                    r,
                    actor,
                    self.scene.version,
                    rev
                ))
                && self.actors.len() == 1
                && self.actors.contains_key(actor),
            "requires a fresh paused owner on this offscreen launch"
        );
        ensure!(
            std::env::var("EO_LIVE_FRAME_EDGE").as_deref() == Ok("1920")
                && std::env::var("EO_MOVING_GOLD_FRAMES").as_deref() == Ok("16")
                && [
                    "EO_MOVING_GOLD_TAPS",
                    "EO_PLAYER_MATERIAL_TAPS",
                    "EO_WALL_LIGHT_TAPS",
                    "EO_RT_PLAYER_WITNESS"
                ]
                .into_iter()
                .all(|key| std::env::var(key).as_deref() == Ok("1")),
            "launch did not enable native player samples"
        );
        let owner = std::env::var("EO_LIVE_WALK_OWNER_SHA256").ok();
        ensure!(
            owner.as_deref() == Some(eo_data::tables::sha256_hex(actor.as_bytes()).as_str()),
            "walk not authorized by this launch"
        );
        ensure!(
            self.walk_idle()
                && self.player["mode"] == "OnFoot"
                && self.player["temporary_view"] == false
                && self.player["first_person"] == false
                && self.player["swimming"] == false
                && self.player["in_lift"] == false,
            "walk requires idle on-foot play"
        );
        let root = PathBuf::from(std::env::var_os("EO_LIVE_WALK_DIR").context("no walk output")?);
        ensure!(
            root.is_absolute() && root.is_dir() && root.canonicalize()? == root,
            "walk output must be a dedicated absolute directory"
        );
        let directory = root.join(format!("walk-{:x}", self.launch_ns));
        fs::DirBuilder::new().mode(0o700).create(&directory)?;
        self.walk = Some(Box::new(Trial {
            phase: Phase::Queued,
            accepted: None,
            owner: actor.to_owned(),
            request: request.to_owned(),
            version: self.scene.version,
            directory,
            start: Instant::now(),
            initial: None,
            first_tick: 0,
            anchor: None,
            last_frame: None,
            rows: Vec::with_capacity(FRAMES),
            pending: None,
            submitted: false,
            restored: false,
            pause_pose: None,
            return_pose: None,
            failure: None,
        }));
        Ok(())
    }

    pub(in crate::play) fn walk_queued(&self) -> bool {
        self.walk.as_ref().is_some_and(|w| w.phase == Phase::Queued)
    }

    pub(in crate::play) fn walk_native_frame(&self) -> bool {
        self.walk.as_ref().is_some_and(|w| {
            w.submitted && w.failure.is_none() && matches!(w.rows.len(), 0 | 7 | 15)
        })
    }

    pub(super) fn walk_idle(&self) -> bool {
        self.resume.is_none()
            && self.control.is_none()
            && !self.recording.has_pending()
            && self.vehicles.is_empty()
            && self.activated == 0
            && self.drawer.page(&self.scene).is_none()
            && self.drawer.keys.is_empty()
            && self.previews.as_ref().is_none_or(|p| p.walk_idle())
    }

    pub(in crate::play) fn walk_step(
        &mut self,
        player: &mut Player,
        cw: &CollisionWorld,
        visual: &mut PlayerVisual,
        local_idle: bool,
    ) -> bool {
        if !self.walk_busy() {
            return false;
        }
        let ok = local_idle
            && self.walk_idle()
            && self.paused()
            && self.offscreen
            && player.mode == Mode::OnFoot
            && player.character.grounded
            && player.lift.is_none()
            && !player.in_lift_cab(cw)
            && !player.is_swimming(cw)
            && !player.has_pending_local_taps();
        let w = self.walk.as_mut().unwrap();
        if !ok
            || w.accepted.is_none()
            || self.scene.version != w.version
            || self.actors.len() != 1
            || !self.actors.contains_key(&w.owner)
        {
            w.reject("owner, revision, input or controller changed");
            player.cancel_on_foot_trial();
            w.anchor = None;
            w.pending = None;
            w.phase = Phase::Done;
            return false;
        }
        if w.start.elapsed() >= Duration::from_secs(90) {
            w.reject("motion deadline elapsed");
        }
        // A failed GPU sample ends the trial. Restore only with a fresh,
        // uncontested controller and a still-safe standing capsule.
        if w.failure.is_some() {
            if w.anchor.is_none() {
                w.phase = Phase::Done;
                return false;
            }
            w.phase = Phase::Restore;
        }
        if w.phase == Phase::Queued {
            let Some(anchor) = player.arm_on_foot_trial(cw) else {
                w.reject("no supported stationary player anchor");
                w.phase = Phase::Done;
                return false;
            };
            let Some(animation) = visual.arm_on_foot_animation_trial() else {
                w.restored = player.restore_on_foot_trial(cw, anchor);
                w.reject("unavailable animation anchor");
                w.phase = Phase::Done;
                return false;
            };
            w.initial = Some(player.character.feet());
            w.first_tick = player.ticks;
            w.anchor = Some((anchor, animation));
            w.phase = Phase::Running;
        }
        if w.phase == Phase::Restore {
            let (anchor, animation) = w.anchor.take().expect("active walk anchors");
            // Check the animation owner before committing the controller.
            // No draw or other writer can interleave these two assignments.
            if visual.can_restore_on_foot_animation_trial(&animation) {
                w.restored = player.restore_on_foot_trial(cw, anchor)
                    && visual.restore_on_foot_animation_trial(animation);
            } else {
                player.cancel_on_foot_trial();
            }
            if !w.restored {
                w.reject("occupied anchor or changed animation identity");
            }
            w.phase = Phase::Confirm;
            return false;
        }
        w.submitted = w.phase == Phase::Running;
        w.submitted
    }

    pub(super) fn walk_input(&mut self, mut input: InputFrame, blocked: bool) -> InputFrame {
        let Some(w) = self.walk.as_mut().filter(|w| w.submitted) else {
            return input;
        };
        if blocked || !super::super::moving_gold::idle_input(&input) {
            w.reject("interrupted by local input");
            w.accepted = None;
            return input;
        }
        input.move_magnitude = FORWARD;
        input.move_y = FORWARD;
        input.throttle = FORWARD;
        input
    }

    pub(super) fn copy_walk(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        surface: &wgpu::Texture,
    ) {
        if self.walk_native_frame()
            && let Some(w) = self.walk.as_mut()
        {
            w.pending = Some(frame::Readback::shared(
                device,
                enc,
                surface,
                true,
                self.offscreen,
                std::env::var("EO_LIVE_FRAME_EDGE").ok().as_deref(),
            ));
        }
    }

    // The offscreen submission and all ordinary readback callbacks have
    // completed. A failed sample cannot count toward the traversal.
    pub(in crate::play) fn walk_presented(
        &mut self,
        frame: u64,
        player: &Player,
        cam: &Camera,
        renderer: &eo_render::Renderer,
        rows: &[[f32; 4]],
        eligible: bool,
        sample: Option<u8>,
    ) {
        if !self.walk_busy() {
            return;
        }
        let valid = eligible && self.paused() && self.walk_idle() && !renderer.live_game_active();
        let w = self.walk.as_mut().unwrap();
        if !valid || self.scene.version != w.version {
            w.reject("presentation changed");
        }
        if w.phase == Phase::Queued {
            match palette(rows) {
                Ok(pose) => w.pause_pose = Some(pose),
                Err(_) => w.reject("initial live pose missing"),
            }
            return;
        }
        if w.phase == Phase::Confirm {
            w.return_pose = palette(rows).ok();
            if w.return_pose.is_none() {
                w.reject("no current palette on return");
            }
            if Some(player.character.feet()) != w.initial
                || !w.restored
                || w.last_frame.and_then(|f| f.checked_add(1)) != Some(frame)
                || player.ticks != w.first_tick.checked_add(STEPS * FRAMES as u64).unwrap_or(0)
            {
                w.reject("unconfirmed controller restoration");
            }
            w.phase = Phase::Done;
            return;
        }
        if !w.submitted {
            return;
        }
        w.submitted = false;
        if sample.map(usize::from) != Some(w.rows.len()) {
            w.reject("no current forward sample for this step");
        }
        if w.failure.is_none()
            && let Err(e) = w.record(frame, player, cam, renderer, rows)
        {
            w.reject(&e.to_string());
        }
    }
}

impl Trial {
    fn reject(&mut self, why: &str) {
        if self.failure.is_none() {
            self.pending = None;
            self.failure = Some(why.to_owned());
        }
    }

    // Confirmation of a timely channel handoff to the local worker.
    // The controller also checks the acknowledgement and live revision.
    pub(super) fn handoff(&mut self, command: &Command, frame: u64, arrived: bool) {
        if self.phase != Phase::Queued || self.accepted.is_some() {
            return;
        }
        if matches!(command, Command::Edit {actor, action:Action::Play, request, ..}
            if *actor == self.owner && *request == self.request)
        {
            if arrived && self.failure.is_none() {
                self.accepted = Some(frame);
            } else {
                self.reject("request handoff expired before the bridge could receive it");
            }
        }
    }

    pub(super) fn belongs_to(&self, actor: &str) -> bool {
        self.owner == actor
    }

    pub(super) fn status(&self, launch: u128) -> Value {
        let done = self.phase == Phase::Done;
        json!({"request":self.request, "accepted":self.accepted,
            "revision":format!("{launch:x}-{}",self.version),
            "state":if !done { "pending" } else if self.failure.is_some() { "aborted" } else { "complete" },
            "error":self.failure, "controller_and_animation_restored":self.restored,
            "paused_pose_sha256":self.pause_pose, "returned_pose_sha256":self.return_pose,
            "palette_matches":self.pause_pose.is_some() && self.pause_pose==self.return_pose,
            "steps_per_frame":STEPS, "dt":WALK_DT, "forward":FORWARD, "limit":FRAMES,
            "first_tick":self.first_tick, "start_feet":self.initial.map(|p|p.to_array()),
            "frames":self.rows.len(), "receipts":done.then_some(&self.rows)})
    }

    fn record(
        &mut self,
        frame: u64,
        player: &Player,
        cam: &Camera,
        renderer: &eo_render::Renderer,
        rows: &[[f32; 4]],
    ) -> Result<()> {
        let i = self.rows.len();
        ensure!(
            progression(self.first_tick, i, player.ticks, self.last_frame, frame)
                && self.accepted.and_then(|f| f.checked_add(i as u64 + 1)) == Some(frame),
            "skipped presentation or controller tick"
        );
        let feet = player.character.feet();
        ensure!(
            player.on_foot_trial_active() && feet == player.drawn_feet(),
            "unconfirmed trial pose"
        );
        let pose = palette(rows)?;
        let sample = renderer
            .agents
            .get()
            .and_then(|g| g.player_trace_sample())
            .context("player not traced")?;
        ensure!(
            sample["state"] == "current"
                && sample["subject_origin"] == "live_palette"
                && sample["current"] == sample["source"]
                && sample["source_age_frames"] == 0
                && sample["pose"] == "ag_pose_live_palette"
                && sample["joints"] == 55
                && sample["flagged_upload"]["people"] == 1
                && sample["camera"]["lod"] == 0
                && sample["camera"]["scatter_entry"] == sample["current_player"]["agent_index"]
                && sample["skin_admission"]["stamp"] == sample["current"]
                && sample["skin_admission"]["last_tlas_frame"] == sample["rt_scene_frame"]
                && sample["current_player"]["position"] == json!(feet.as_vec3().to_array()),
            "missing or stale player upload"
        );
        if let Some(previous) = self.rows.last() {
            let old = &previous["stamp"];
            let new = &sample["current"];
            ensure!(
                previous["player"]["model"] == sample["current_player"]["model"]
                    && old["epoch"] == new["epoch"]
                    && old["frame"].as_u64().and_then(|f| f.checked_add(1))
                        == new["frame"].as_u64()
                    && old["palette_upload"]
                        .as_u64()
                        .zip(new["palette_upload"].as_u64())
                        .is_some_and(|(a, b)| a < b),
                "unconfirmed pose publication"
            );
        }
        let photo = if let Some(readback) = self.pending.take() {
            let bytes = readback?.png()?;
            let path = self.directory.join(format!("step-{i:02}.png"));
            let mut dst = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)?;
            dst.write_all(&bytes)?;
            Some(eo_data::tables::sha256_hex(&bytes))
        } else {
            None
        };
        ensure!(
            photo.is_some() == matches!(i, 0 | 7 | 15),
            "missing scheduled native frame"
        );
        self.rows.push(json!({"step":i,"frame":frame,"tick":player.ticks,"feet":feet.to_array(),
            "camera":{"eye_m":cam.eye.to_array(),"forward":cam.forward().to_array(),"fov_y_deg":cam.fov_y_deg},
            "player":sample["current_player"],"stamp":sample["current"],"palette_sha256":pose,
            "png_sha256":photo}));
        self.last_frame = Some(frame);
        if self.rows.len() == FRAMES {
            self.phase = Phase::Restore;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_trial_only_accepts_a_single_authorized_paused_command() {
        let mut input = Patch::from([("walk_trial".to_owned(), json!("run"))]);
        assert!(input_matches(&input));
        input.insert("forward".to_owned(), json!(0.25));
        assert!(!input_matches(&input));
        assert!(!input_matches(&Patch::new()));
        input.remove("forward");
        input.insert("walk_trial".to_owned(), json!(true));
        assert!(!input_matches(&input));
        let mut ack = json!({"actor":"A","revision":"L-5","change":5,"applied":{"paused":true}});
        assert!(owned_pause(&ack, "A", 5, "L-5"));
        assert!(!owned_pause(&ack, "B", 5, "L-5"));
        assert!(!owned_pause(&ack, "A", 5, "L-6"));
        assert!(!owned_pause(&ack, "A", 6, "L-5"));
        ack["applied"]["paused"] = json!(false);
        assert!(!owned_pause(&ack, "A", 5, "L-5"));
    }

    #[test]
    fn walk_trial_counts_actual_controller_ticks_and_presentations() {
        for i in 0..FRAMES {
            let prior = (i > 0).then_some(120 + i as u64);
            let tick = 180 + (i as u64 + 1) * STEPS;
            let frame = 121 + i as u64;
            assert!(progression(180, i, tick, prior, frame));
            assert!(!progression(180, i, tick + 1, prior, frame));
            assert!(!progression(180, i, tick - 1, prior, frame));
            if i > 0 {
                assert!(!progression(180, i, tick, prior, frame + 1));
            }
        }
        assert!(!progression(180, 16, 231, Some(136), 137));
        assert!(!progression(u64::MAX, 0, 0, None, 0));
    }

    #[test]
    fn walk_trial_handoff_requires_its_owner_and_rejects_expired_replays() {
        let mut w = Trial {
            phase: Phase::Queued, owner: "owner".into(), request: "abc".into(),
            accepted: None, version: 2, directory: PathBuf::new(), start: Instant::now(),
            anchor: None, initial: None, first_tick: 0, last_frame: None, rows: Vec::new(),
            pending: None, submitted: false, restored: false, pause_pose: None,
            return_pose: None, failure: None,
        };
        assert!(w.belongs_to("owner"));
        assert!(!w.belongs_to("other"));
        assert_eq!(w.status(255)["revision"], "ff-2");
        let action = |name:&str| Command::Edit {
            actor:name.to_owned(), request:"abc".into(), action:Action::Play,
            revision:"ff-2".into(), changes:Some(Patch::from([("walk_trial".into(),json!("run"))])),
            id:None,
        };
        w.handoff(&action("other"), 7, true);
        assert!(w.accepted.is_none());
        w.handoff(&action("owner"), 8, false);
        assert!(w.failure.is_some());
        w.handoff(&action("owner"), 9, true);
        assert!(w.accepted.is_none(), "a replay revived an expired request");
    }

    #[test]
    fn walk_trial_palette_requires_the_complete_finite_pose() {
        let mut rows = [[0.; 4]; 165];
        let a = palette(&rows).unwrap();
        rows[164][3] = 1.;
        assert_ne!(palette(&rows).unwrap(), a);
        assert!(palette(&rows[1..]).is_err());
        rows[42][2] = f32::NAN;
        assert!(palette(&rows).is_err());
    }
}
