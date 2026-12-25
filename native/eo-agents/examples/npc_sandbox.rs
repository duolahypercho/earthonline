//! 100% CPU-only 3D NPC Simulation & Biomechanical Evaluation Sandbox.
//!
//! Runs 10 deterministic 60 Hz street-life scenarios (`S1..S10`) with real
//! `eo_sim::LifeSim`, real 55-joint `eo_agents::pose_pool::BipPose`, and real
//! 67-channel `eo_agents::morphs::FacialController` — strictly CPU-only with
//! pure-software 3D rendering and ZERO `external/` asset requirements.
//!
//! Modes:
//!   1. `--audit --out <dir>`
//!      Runs S1..S10 for both `baseline` and `candidate`, prints a comparison
//!      summary table, and writes PNG contact sheets + full JSON audit data.
//!   2. `--blind-pack <dir> --seed <u64>`
//!      Runs S1..S10 for both variants, deterministically randomizes `Alpha` vs
//!      `Beta` per scenario (balanced 5/5 split), writes ONLY anonymized PNGs,
//!      telemetry JSONs, and `README_BRIEF.txt` into `<dir>/blind_pack/`, and
//!      writes `<dir>/secret_key.json` OUTSIDE `blind_pack/`.

#[path = "npc_sandbox/font.rs"]
mod font;
#[path = "npc_sandbox/render.rs"]
mod render;
#[path = "npc_sandbox/rig.rs"]
mod rig;
#[path = "npc_sandbox/scenarios.rs"]
mod scenarios;
#[path = "npc_sandbox/world.rs"]
mod world;

use std::collections::BTreeMap;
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

enum Mode {
    Audit { out_dir: PathBuf },
    BlindPack { out_dir: PathBuf, seed: u64 },
}

fn parse_args() -> Result<Mode> {
    let usage = "usage:\n  npc_sandbox --audit --out <dir>\n  npc_sandbox --blind-pack <dir> --seed <u64>";
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        bail!("{usage}");
    }
    let mut is_audit = false;
    let mut blind_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut seed: u64 = 42;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--audit" => {
                is_audit = true;
                i += 1;
            }
            "--out" => {
                i += 1;
                let v = args.get(i).context("missing value for --out")?;
                out_dir = Some(PathBuf::from(v));
                i += 1;
            }
            "--blind-pack" => {
                i += 1;
                let v = args.get(i).context("missing value for --blind-pack")?;
                blind_dir = Some(PathBuf::from(v));
                i += 1;
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).context("missing value for --seed")?;
                seed = v.parse::<u64>().with_context(|| format!("invalid --seed value '{v}'"))?;
                i += 1;
            }
            other => bail!("unknown argument '{other}'\n{usage}"),
        }
    }

    if is_audit && blind_dir.is_some() {
        bail!("cannot combine --audit and --blind-pack\n{usage}");
    }
    if is_audit {
        let dir = out_dir.context("--audit requires --out <dir>")?;
        Ok(Mode::Audit { out_dir: dir })
    } else if let Some(dir) = blind_dir {
        Ok(Mode::BlindPack { out_dir: dir, seed })
    } else {
        bail!("{usage}");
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

#[derive(Serialize)]
struct BlindTelemetryPair {
    scenario_id: u8,
    title: String,
    alpha: ScenarioMetrics,
    beta: ScenarioMetrics,
}

#[derive(Serialize)]
struct SecretScenarioMap {
    alpha: &'static str,
    beta: &'static str,
}

#[derive(Serialize)]
struct SecretKeyFile {
    seed: u64,
    mapping: BTreeMap<String, SecretScenarioMap>,
}

/// Deterministic SplitMix64 mixing for blinded Alpha/Beta assignment per scenario.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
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
        let base_title = format!("{}  |  BASELINE", scenario_short_name(sid));
        let cand_title = format!("{}  |  CANDIDATE", scenario_short_name(sid));

        let base = run_scenario(sid, false, &base_title);
        let cand = run_scenario(sid, true, &cand_title);

        base.image.save_png(&out_dir.join(format!("scenario_{sid}_baseline.png")))?;
        cand.image.save_png(&out_dir.join(format!("scenario_{sid}_candidate.png")))?;

        println!(
            "S{:<3} | {:<42} | {:>4.2}/{:<5.2} | {:>4.2}/{:<5.2} | {:>6.1}/{:<6.1} | {:>4.2}/{:<4.2} | {:>4}/{:<4}",
            sid,
            scenario_short_name(sid).chars().take(42).collect::<String>(),
            base.telemetry.biomech.max_foot_slide_cm,
            cand.telemetry.biomech.max_foot_slide_cm,
            base.telemetry.biomech.max_ground_err_cm,
            cand.telemetry.biomech.max_ground_err_cm,
            base.telemetry.biomech.max_joint_vel_deg_s,
            cand.telemetry.biomech.max_joint_vel_deg_s,
            base.telemetry.biomech.max_bone_drift_mm,
            cand.telemetry.biomech.max_bone_drift_mm,
            base.telemetry.biomech.hyper_ext_count,
            cand.telemetry.biomech.hyper_ext_count,
        );

        let pair = AuditScenarioPair {
            scenario_id: sid,
            title: scenario_short_name(sid).into(),
            baseline: base.telemetry,
            candidate: cand.telemetry,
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

fn run_blind_pack_mode(out_dir: &Path, seed: u64) -> Result<()> {
    let t0 = Instant::now();
    let blind_dir = out_dir.join("blind_pack");
    fs::create_dir_all(&blind_dir)?;

    let mut key_map: BTreeMap<String, SecretScenarioMap> = BTreeMap::new();

    // Deterministic balanced Fisher-Yates shuffle guaranteeing an exact 50/50 (5 Alpha / 5 Beta)
    // randomized assignment across S1..S10 for every `--seed`.
    let mut assign = [true, true, true, true, true, false, false, false, false, false];
    for i in (1..assign.len()).rev() {
        let j = (splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))) as usize) % (i + 1);
        assign.swap(i, j);
    }

    for sid in 1..=10u8 {
        let alpha_is_candidate = assign[(sid - 1) as usize];

        let alpha_title = format!("{}  |  VARIANT ALPHA", scenario_short_name(sid));
        let beta_title = format!("{}  |  VARIANT BETA", scenario_short_name(sid));

        let alpha_run = run_scenario(sid, alpha_is_candidate, &alpha_title);
        let beta_run = run_scenario(sid, !alpha_is_candidate, &beta_title);

        alpha_run.image.save_png(&blind_dir.join(format!("scenario_{sid}_alpha.png")))?;
        beta_run.image.save_png(&blind_dir.join(format!("scenario_{sid}_beta.png")))?;

        let tel_pair = BlindTelemetryPair {
            scenario_id: sid,
            title: scenario_short_name(sid).into(),
            alpha: alpha_run.telemetry,
            beta: beta_run.telemetry,
        };
        let tel_json = serde_json::to_string_pretty(&tel_pair)?;
        // Self-check: ensure ZERO leaked internal labels in blinded telemetry
        let lower = tel_json.to_ascii_lowercase();
        for forbidden in [
            "baseline",
            "candidate",
            "enable_behavior",
            "npc_live_motion",
            "storydirector",
            "crimedirector",
            "actionchoreography",
            "npc_stories",
            "npc_raw_dialogue",
        ] {
            if lower.contains(forbidden) {
                bail!("anonymization leak detected in scenario_{sid}_telemetry.json: '{forbidden}'");
            }
        }
        fs::write(blind_dir.join(format!("scenario_{sid}_telemetry.json")), format!("{tel_json}\n"))?;

        key_map.insert(
            format!("scenario_{sid}"),
            SecretScenarioMap {
                alpha: if alpha_is_candidate { "candidate" } else { "baseline" },
                beta: if alpha_is_candidate { "baseline" } else { "candidate" },
            },
        );
    }

    // Write neutral independent-critic brief inside `blind_pack/`
    fs::write(blind_dir.join("README_BRIEF.txt"), BLIND_CRITIC_BRIEF)?;

    // Write secret unblinding key strictly OUTSIDE `blind_pack/`
    let secret = SecretKeyFile { seed, mapping: key_map };
    write_json_pretty(&out_dir.join("secret_key.json"), &secret)?;

    let elapsed_s = t0.elapsed().as_secs_f64();
    println!(
        "Blinded A/B pack generated in {:.2} s (seed={}):\n  pack: {}\n  key:  {}",
        elapsed_s,
        seed,
        blind_dir.display(),
        out_dir.join("secret_key.json").display()
    );
    Ok(())
}

const BLIND_CRITIC_BRIEF: &str = r#"INDEPENDENT BLIND EVALUATION BRIEF — URBAN PEDESTRIAN MOTION & BEHAVIOR
=======================================================================

PURPOSE
-------
This package contains paired anonymized visual filmstrips and biomechanical
telemetry for two motion/behavior variants labeled strictly ALPHA and BETA.
Note that ALPHA and BETA are independently randomized per scenario: do NOT
assume ALPHA represents the same implementation across different scenarios.

VISUAL OVERLAY LEGEND
---------------------
- Cyan arrow (eye height)     : Eye gaze direction
- Yellow arrow (head height)  : Head forward direction
- Gray arrow (chest height)   : Torso / shoulder forward direction
- Green ring (ground plane)   : Planted stance foot within <= 1.5 cm lock/ground error
- Orange ring (ground plane)  : Foot slide or ground height error > 1.5 cm
- Red actor ("SUBJ")          : Scripted moving subject / actor interacting with pedestrians
- Muted colored actors (P1..) : Individual tracked pedestrians with persistent identities

SCENARIOS
---------
1. S1 — Pre-Contact Sprint Anticipation (10 frames across 2.5 s, 0.25 s step)
   Subject sprints down a sidewalk toward 3 diverse pedestrians and brakes 0.8 m short.
   Evaluate: Does attention lead naturally (eyes -> head -> shoulders) BEFORE contact?
   Do pedestrians adjust posture, lateral clearance, and gaze organically?

2. S2 — 5-Bystander Street Incident (10 frames across 3.6 s, 0.40 s step)
   Subject shoves P1, sounds a horn, and takes a curbside car with 5 citizens in frame.
   Evaluate: Do bystanders diverge into believable, varied reactions (confront, flee,
   observe/film, hurry past, wary glare) rather than cloning identical responses?

3. S3 — Persistent Memory Return (2 Minutes Later, 10 frames across second encounter)
   At t = 1..2.5 s, Subject bumps P1 and waves warmly to P2, walks away for 120 seconds,
   then walks past both again.
   Evaluate: Does the second encounter visibly differentiate P1 (previously wronged)
   from P2 (previously greeted) in posture, gaze, expression, and clearance?

4. S4 — Rain Onset & Dynamic Shelter Replan (10 frames + Top-Down Detour Map)
   Weather transitions abruptly from clear sun to heavy rain at t = 1.0 s near an open
   cafe, supermarket, and exposed pocket park.
   Evaluate: Shelter replanning, umbrella/hunch posture adaptation, and walking pace.

5. S5 — Tailing Vigilance & Sharp 180-Deg Turn (Close-Up 10-frame filmstrip on 5.5% slope)
   Subject tails P1 closely for 10 seconds, then cuts across P1's path forcing a sharp
   turn on a sloped sidewalk with a 15 cm curb.
   Evaluate: Shoulder-check glances, turn footwork pivot, stance-foot ground contact
   (green vs orange rings), knee/limb naturalism, and smooth recovery.

6. S6 — 100-Citizen Causality & Cohort Lab (1600x1000 dashboard)
   Top-down 50-witness incident trajectories, reaction diversity entropy, and 4 causal
   ablation panels (volatility sweep, 120 s memory A/B, rain A/B, closing speed A/B).
   Evaluate: Causal monotonicity, anti-clone reaction entropy, and trajectory realism.

7. S7 — Close-Up Spoken Conversation, Lip-Sync & Barge-In (10 close-up frames across 4.5 s)
   Two citizens converse face-to-face outside the cafe in a close-up two-shot (Turn 1: P1 speaks,
   P2 listens & nods; Turn 2: P2 speaks, P1 listens; t = 3.58 s: SUBJ sprints past forcing a
   mid-sentence startled barge-in interruption).
   Evaluate: Co-articulated mouth visemes (bilabial closure, rounded O/U, labiodental F/V, open A),
   vocal-stress brow/cheek coupling, conversational hand beats, active listener head-nods, natural
   eye-contact rhythm, and crisp startled barge-in interruption.

8. S8 — Escalating Shove -> Brawl & Crowd Scatter (10 frames across 5.4 s)
   Subject pushes P1 three times in escalation: 1st bump recoil -> 2nd shove warning &
   physical push-back -> 3rd brawl boxing guard/windup/strike/flinch while 3 bystanders
   diverge heterogeneously into filming on phone, stepping back toward curb, and dialing 911.
   Evaluate: Escalation readability, grounded fight footwork (green rings, zero hyperextension),
   facial intensity, and 3-way bystander divergence.

9. S9 — Occupied Carjacking & Bay Market Robbery + 911 Response (10-frame split showcase)
   Frames 1-5: Occupied curb sedan carjacking with swinging driver door struggle, driver curb
   tumble, passenger bailing out opposite door, and sidewalk witness dialing 911.
   Frames 6-10: Bay Market checkout robbery with glowing cash register, cashier hands-up
   surrender -> duck silent alarm, shoppers diverging into crouch cover / exit bolt / covert 911,
   and police responder cruiser pulling up outside with red/blue lightbar.
   Evaluate: Multi-actor spatial choreography, door/counter/cart/cruiser prop clarity, fear vs
   anger facial cues, and end-to-end 911 response.

10. S10 — Street Stories, Corner Hangout, Unhoused Routine & 100-Citizen Causality Lab (1920x1080)
    Top row (5 3D scenes): 3-friend corner wall-lean & smoking hangout (inhale & exhale wisps),
    unhoused resident tending loaded shopping cart -> seeking rain awning shelter, and autonomous
    NPC-vs-NPC bump escalating into argument (zero player).
    Bottom row (5 causality charts): 100-citizen story diversity, shove-count escalation sweep
    (1->2->3), occupied carjacking 3-way outcome split, robbery compliance/alarm/cover/bolt split,
    and 911 dispatch latency.
    Evaluate: Lived-in autonomous street realism, zero smoke/prop clipping, and causal chart rigor.

EVALUATION RUBRIC (SCORE ALPHA vs BETA PER SCENARIO, 1-5)
---------------------------------------------------------
1. Anticipation & Gaze Timing (eyes -> head -> shoulders lead-in)
2. Behavioral Diversity & Memory Coherence (anti-clone, context-appropriate reactions)
3. Biomechanical Grounding (foot planting, zero skate/float, clean joints & posture)
4. Expressive Clarity (readable face/posture/props matching emotional state)
5. Overall Believability Verdict (pick ALPHA, BETA, or TIE per scenario with reasons)
"#;

fn main() -> Result<()> {
    match parse_args()? {
        Mode::Audit { out_dir } => run_audit_mode(&out_dir),
        Mode::BlindPack { out_dir, seed } => run_blind_pack_mode(&out_dir, seed),
    }
}
