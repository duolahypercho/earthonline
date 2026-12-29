// SPDX-License-Identifier: Apache-2.0
//! One Player solver for individual takes and a moving member of a cast.
//! The cast database is built against that member's own bind. No change to
//! the library's default player, model list, Resident clocks or palette.
use super::{
    GpuAgent, HeroLocoInput, HeroLocomotionController, HeroManifest, Library, MotionRegime, Vec3,
    baked_source, core_pose_from_bip, sample_baked_slot,
};
use anyhow::{Context, Result};
use eo_agents::{
    cmu_retarget::{MotionDatabase, load_or_build},
    pose_pool::BipPose,
};
use serde_json::{Value, json};

pub(super) struct CastPlayer<'a> {
    pub db: MotionDatabase,
    pub bind: &'a [[f32; 3]],
    pub controller: HeroLocomotionController,
}

fn idle(lib: &Library, model: u32, bind: &[[f32; 3]], t: f64) -> (BipPose, f32) {
    let mesh = lib.meshes[lib.models[model as usize].meshes[0] as usize];
    let m = &lib.meta.motion;
    let clip = eo_agents::CLIP_IDLE as usize;
    let phase = m.clip_phase(clip, 0, t / f64::from(m.player_seconds[clip]));
    let rest = sample_baked_slot(
        lib,
        mesh.pad[0] as usize,
        mesh.pad[1] as usize,
        clip,
        phase,
        bind,
    );
    (rest, phase)
}

impl<'a> CastPlayer<'a> {
    pub fn for_model(lib: &'a Library, model: u32) -> Result<Self> {
        let bind = lib
            .meta
            .metahuman_actor
            .as_ref()
            .and_then(|cast| cast.actor_bind(model))
            .filter(|b| b.len() >= eo_agents::pose_pool::LIVE_POSE_JOINTS)
            .context("no fitted Player bind")?;
        let (rest, _) = idle(lib, model, bind, 0.);
        let (db, _) = load_or_build(bind, core_pose_from_bip(&rest), None)?
            .context("missing verified hero-motions")?;
        Ok(Self {
            db,
            bind,
            controller: Default::default(),
        })
    }
}

pub(super) struct Step {
    pub time: f64,
    pub heading: f64,
    pub speed: f64,
    pub accel: f64,
    pub ground_y: f64,
    pub fit_walk: bool,
    pub flat: bool,
    pub braking: bool,
}

impl Step {
    pub fn solve(
        self,
        lib: &Library,
        db: &MotionDatabase,
        bind: &[[f32; 3]],
        controller: &mut HeroLocomotionController,
        agent: &GpuAgent,
        ground: impl Fn(f64, f64) -> f64,
        sample: bool,
    ) -> Result<(BipPose, bool, Value)> {
        // The original solo API and all its inputs remain unchanged.
        let acceleration = [0., self.accel as f32];
        self.solve_xz(
            lib,
            db,
            bind,
            controller,
            agent,
            ground,
            sample,
            acceleration,
        )
    }

    pub(super) fn solve_xz(
        self,
        lib: &Library,
        db: &MotionDatabase,
        bind: &[[f32; 3]],
        controller: &mut HeroLocomotionController,
        agent: &GpuAgent,
        ground: impl Fn(f64, f64) -> f64,
        sample: bool,
        acceleration: [f32; 2],
    ) -> Result<(BipPose, bool, Value)> {
        let (rest, phase) = idle(lib, agent.model, bind, self.time);
        let heading = self.heading;
        let speed = self.speed;
        let input = HeroLocoInput {
            pos: Vec3::from(agent.pos),
            yaw: heading as f32,
            look_yaw: Some(heading as f32),
            vel_xz: Some([
                (speed * heading.sin()) as f32,
                (speed * heading.cos()) as f32,
            ]),
            accel_xz: Some(acceleration),
            speed: speed as f32,
            time: self.time,
            scale: agent.scale,
            idle_pose: Some(core_pose_from_bip(&rest)),
            ..Default::default()
        };
        let walking = self.fit_walk && !input.airborne && !input.crouching;
        let (pose, diag) = if walking && self.flat {
            controller.step_fitted_walk(db, bind, &input, |_, _| self.ground_y)
        } else {
            controller.step(db, bind, &input, |x, z| {
                if walking { self.ground_y } else { ground(x, z) }
            })
        };
        let fitted =
            walking && (self.braking || (diag.regime == MotionRegime::Walk && !diag.pivoting));
        let mut proof = Value::Null;
        if sample {
            proof = json!({"controller":"hero_locomotion", "regime":format!("{:?}", diag.regime),
                "idle_input":baked_source(lib,eo_agents::CLIP_IDLE as usize,phase)?});
            if diag.regime != MotionRegime::Idle {
                let span = db
                    .clips
                    .get(diag.clip_idx as usize)
                    .context("missing matched clip")?;
                let name = span.name.strip_suffix("_mirror").unwrap_or(&span.name);
                let manifest = HeroManifest::load()?;
                let source = manifest
                    .files
                    .iter()
                    .find(|f| f.clip.as_deref() == Some(name))
                    .context("unverified hero locomotion clip")?;
                proof["matched"] = json!({"clip":name,"mirrored":span.mirrored,"db_frame":diag.frame,
                    "path":source.path,"sha256":source.sha256,"revision":manifest.source.revision});
            }
        }
        Ok((pose, fitted, proof))
    }
}
