//! Runs ten deterministic street-life scenarios against the production simulation,
//! 55-joint pose solver and facial controller. The CPU audit writes JSON telemetry.
//!
//! From native/: cargo run --release -p eo-agents --example npc_sandbox -- --audit --out bench-out/npc-audit

#[path = "npc_sandbox/rig.rs"]
mod rig;
#[path = "npc_sandbox/scenarios.rs"]
mod scenarios;
#[path = "npc_sandbox/world.rs"]
mod world;

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use eo_agents::morphs::FacialOutput;
use eo_agents::pose_pool::{BipPose, LIVE_POSE_JOINTS};
use eo_sim::life::{CitizenId, LifeSim};
use eo_sim::output::{AgentInstance, NpcRichState};
use glam::Vec3;
use serde::Serialize;

use rig::{AgentRigState, AgentStepTelemetry};
use scenarios::{ScenarioMetrics, run_scenario, scenario_short_name};

// =========================================================================
// INTEGRATION SEAM HOOKS (sim-dev + anim-dev post-merge wiring points)
// =========================================================================

/// INTEGRATION HOOK (sim-dev):
/// Enable predictive NPC behavior, episodic memory, kinematic intent prediction,
/// Boltzmann utility reaction scoring, and dynamic routine replanning on `LifeSim`.
pub fn configure_life_sim_candidate(sim: &mut LifeSim, candidate: bool) {
    sim.enable_behavior = candidate;
}

/// INTEGRATION HOOK (Phase 2 — stories-dev + crime-dev + sim-integrator):
/// Enable the full real-earth street stories, crime escalation, carjacking, store
/// robbery, 911 police dispatch, and predictive behavior stack on `LifeSim`.
pub fn configure_life_sim_earth_candidate(sim: &mut LifeSim, candidate: bool) {
    sim.enable_behavior = candidate;
    sim.enable_stories = candidate;
}

/// INTEGRATION HOOK (sim-dev):
/// Feed continuous player position, velocity, and gaze yaw into `LifeSim` for
/// 1.5 s Time-to-Closest-Approach (TTCA), closing speed, stare, and tailing prediction.
pub fn update_player_kinematics_hook(
    sim: &mut LifeSim,
    candidate: bool,
    pos: [f64; 3],
    vel: [f64; 3],
    look_yaw: f64,
) {
    sim.player_pos = Some(pos);
    if candidate {
        sim.set_player_kinematics(pos, vel, look_yaw);
    }
}

/// INTEGRATION HOOK (sim-dev):
/// Trigger a friendly player wave/greeting toward a specific citizen (builds persistent
/// warmth/trust in `RelationshipGraph` & episodic memory when behavior is enabled).
pub fn player_wave_hook(
    sim: &mut LifeSim,
    candidate: bool,
    citizen_id: CitizenId,
    _walker_id: u32,
    player_pos: [f64; 3],
    time: f64,
) {
    if candidate {
        sim.player_wave_at(citizen_id, player_pos, time);
    } else {
        sim.social.greet(citizen_id, player_pos, time);
    }
}

/// INTEGRATION HOOK (anim-dev):
/// Step one character's 55-joint `BipPose` + 67-channel `FacialOutput` + biomechanical
/// telemetry for baseline (`candidate == false`) vs candidate (`candidate == true`).
///
/// When `candidate == true`, delegates directly to the production
/// `eo_agents::npc_live_motion::step_npc_pose(...)` solver and enabled
/// `eo_agents::morphs::FacialController` pipeline.
#[allow(clippy::too_many_arguments)]
pub fn step_agent_pose_candidate(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    agent: &AgentInstance,
    rich: Option<&NpcRichState>,
    origin: [f64; 2],
    time: f64,
    dt: f32,
    candidate: bool,
    ground_fn: &impl Fn(f64, f64) -> f64,
) -> (BipPose, FacialOutput, Vec3, Vec3, Vec3, AgentStepTelemetry) {
    eo_agents::npc_live_motion::set_enabled(candidate);
    if candidate {
        rig::step_pose_live_motion(state, bind, agent, rich, origin, time, dt, ground_fn)
    } else {
        rig::step_pose_baseline(state, bind, agent, rich, origin, time, dt, ground_fn)
    }
}

// =========================================================================
// CLI & EXECUTION MODES
// =========================================================================

fn parse_args() -> Result<PathBuf> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, out, dir] if mode == "--audit" && out == "--out" && !dir.is_empty() => {
            Ok(PathBuf::from(dir))
        }
        _ => bail!("usage: npc_sandbox --audit --out <dir>"),
    }
}

#[derive(Serialize)]
struct AuditScenarioPair {
    scenario_id: u8,
    title: String,
    baseline: ScenarioMetrics,
    candidate: ScenarioMetrics,
}

#[derive(Serialize)]
struct AuditSummary {
    elapsed_s: f64,
    scenarios: Vec<AuditScenarioPair>,
}

fn write_json_pretty(path: &Path, value: &impl Serialize) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let mut w = BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    serde_json::to_writer_pretty(&mut w, value)?;
    w.write_all(b"\n")?;
    w.flush()?;
    Ok(())
}

fn run_audit_mode(out_dir: &Path) -> Result<()> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;

    let mut pairs = Vec::with_capacity(10);
    println!(
        "{:<4} | {:<42} | {:>10} | {:>10} | {:>13} | {:>9} | {:>9}",
        "SCEN", "TITLE", "SLIDE(B/C)", "GERR(B/C)", "JVEL(B/C)", "BONE_MM", "HYPER_EXT"
    );
    println!("{}", "-".repeat(116));

    for sid in 1..=10u8 {
        let base = run_scenario(sid, false);
        let cand = run_scenario(sid, true);

        println!(
            "S{:<3} | {:<42} | {:>4.2}/{:<5.2} | {:>4.2}/{:<5.2} | {:>6.1}/{:<6.1} | {:>4.2}/{:<4.2} | {:>4}/{:<4}",
            sid,
            scenario_short_name(sid).chars().take(42).collect::<String>(),
            base.biomech.max_foot_slide_cm,
            cand.biomech.max_foot_slide_cm,
            base.biomech.max_ground_err_cm,
            cand.biomech.max_ground_err_cm,
            base.biomech.max_joint_vel_deg_s,
            cand.biomech.max_joint_vel_deg_s,
            base.biomech.max_bone_drift_mm,
            cand.biomech.max_bone_drift_mm,
            base.biomech.hyper_ext_count,
            cand.biomech.hyper_ext_count,
        );

        let pair = AuditScenarioPair {
            scenario_id: sid,
            title: scenario_short_name(sid).into(),
            baseline: base,
            candidate: cand,
        };
        write_json_pretty(&out_dir.join(format!("scenario_{sid}_audit.json")), &pair)?;
        pairs.push(pair);
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let summary = AuditSummary { elapsed_s, scenarios: pairs };
    write_json_pretty(&out_dir.join("audit_summary.json"), &summary)?;
    println!("Audit complete in {:.2} s -> {}", elapsed_s, out_dir.display());
    Ok(())
}

fn main() -> Result<()> {
    run_audit_mode(&parse_args()?)
}
