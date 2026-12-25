//! Audio Proof & Blind-Listening Demo for the Real-Time Spatialized Neural NPC Voice Engine.
//!
//! Renders matched stereo 48 kHz `.wav` clips plus JSON telemetry & 60 Hz viseme timelines
//! for 8 rich San Francisco street scenarios (`V1..V8`) in BOTH:
//!   - **Baseline:** Current procedural `synth-npc-*` formants via `WorldCues` + `Bank::attach_procedural_cues()`.
//!   - **Candidate:** Real spoken spatialized NPC voices via `NpcVoiceRuntime` (with binaural ITD,
//!     inverse-distance rolloff, speaker head-orientation directional low-pass cone, 14 ms/27 ms
//!     stereo outdoor pavement/facade early reflections, per-utterance RMS leveling, lookahead
//!     & frequent-bark LRU cache, max-3 concurrency cap, and 40 ms smooth barge-in cuts).
//!
//! Scenarios:
//!   - `V1`: 2-NPC sidewalk cafe banter (4-turn A<->B) while listener walks 16 m -> 2 m -> 12 m
//!   - `V2`: Bump + heated argument + bystander witness gossip
//!   - `V3`: Sudden rain onset chatter & umbrella scramble (3 close wide L/C/R + 1 far testing concurrency cap)
//!   - `V4`: Mid-sentence barge-in interruption (calm speech cut cleanly in 40 ms by startled exclamation)
//!   - `V5`: Escalating shove -> street brawl + two distinct bystanders (12.0 s)
//!   - `V6`: Occupied carjacking + opposite-side passenger bail + peripheral witness 911 (12.5 s)
//!   - `V7`: Bay Market store robbery (trembling cashier + bolting shopper + covert hushed 911 whisper, 13.0 s)
//!   - `V8`: 3-person corner hangout & smoke break with warm laughs + passing neighbor walk-by sweep (14.5 s)
//!
//! Usage:
//!   cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
//!       --out /tmp/eo-npc-voice-demo --backend auto
//!
//! Blinded A/B evaluation pack mode:
//!   cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
//!       --out /tmp/blind_audio_r1 --backend neural --blind-pack --seed 777123

use anyhow::{Context, Result};
use eo_audio::bank::Bank;
use eo_audio::city::{CityInput, Director, Menu, Place, PlayerAudio, Weather};
use eo_audio::cues::{Cue, CueKind};
use eo_audio::npc_voice::{
    NpcVoiceConfig, NpcVoiceRuntime, SpeakerPose, SpeechVisemeFrame, SubmitOutcome,
    SynthesizedUtterance, VI_AA, VI_O, VI_PP, VI_SS, VISEME_COUNT, VOICE_FADE_S,
    VOICE_SAMPLE_RATE, VoiceBackendKind, VoiceRequest, VoiceSpec, VoiceSynthesizer,
};
use eo_audio::{Cmd, Engine, Listener};
use serde::Serialize;
use std::collections::BTreeMap;
use std::f32::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

const RATE: u32 = VOICE_SAMPLE_RATE;
const FPS: usize = 60;
const DT: f32 = 1.0 / FPS as f32;
const FRAMES_PER_TICK: usize = RATE as usize / FPS;

#[derive(Clone)]
struct ScriptLine {
    id: u64,
    citizen_id: u32,
    speak_at_s: f64,
    prebuffer_at_s: Option<f64>,
    text: &'static str,
    emotion: &'static str,
    arousal: f32,
    anger: f32,
    valence: f32,
    exertion: f32,
    priority: u8,
    interrupt: bool,
    baseline_cue: CueKind,
}

#[derive(Clone)]
struct ActorSpec {
    citizen_id: u32,
    voice: VoiceSpec,
    pos: [f32; 3],
    vel: [f32; 3],
    yaw: f32,
}

#[derive(Serialize)]
struct AudioMetrics {
    wav_path: String,
    duration_s: f32,
    rms_l: f32,
    rms_r: f32,
    peak_dbfs: f32,
    stereo_lr_diff_db: f32,
    hf_energy_ratio: f32,
    limited_frames: u64,
}

#[derive(Serialize)]
struct VisemeSampleRecord {
    t_s: f32,
    citizen_id: u32,
    utterance_id: u64,
    jaw_open: f32,
    lip_round: f32,
    vocal_energy: f32,
    stress_beat: f32,
    vi_pp: f32,
    vi_ss: f32,
    vi_aa: f32,
    vi_o: f32,
    visemes: [f32; 15],
}

#[derive(Serialize)]
struct ScenarioReport {
    scenario: String,
    title: String,
    backend_used: String,
    baseline: AudioMetrics,
    candidate: AudioMetrics,
    baseline_max_simultaneous_voices: usize,
    lines_synthesized: usize,
    avg_synth_ms: f64,
    avg_rtf: f64,
    cache_hits: u64,
    lookahead_hits: u64,
    bark_cache_hits: u64,
    barge_ins: u64,
    evicted_lower_priority: u64,
    max_simultaneous_voices: usize,
    viseme_classes_active: usize,
    viseme_frames_captured: usize,
    peak_jaw_open: f32,
    peak_stress_beat: f32,
    viseme_dump_path: String,
}

#[derive(Serialize)]
struct BlindSideTelemetry {
    wav_file: String,
    duration_s: f32,
    peak_dbfs: f32,
    rms_l: f32,
    rms_r: f32,
    stereo_lr_diff_db: f32,
    hf_energy_ratio: f32,
    limited_frames: u64,
    max_simultaneous_voices: usize,
    barge_in_cut_ms: Option<f32>,
    viseme_classes_active: usize,
    viseme_frames_captured: usize,
    peak_jaw_open: f32,
    peak_stress_beat: f32,
}

#[derive(Serialize)]
struct BlindScenarioTelemetry {
    scenario: String,
    title: String,
    duration_s: f32,
    alpha: BlindSideTelemetry,
    beta: BlindSideTelemetry,
}

#[derive(Serialize)]
struct SecretScenarioEntry {
    scenario: String,
    title: String,
    alpha: &'static str,
    beta: &'static str,
    candidate_backend: String,
    candidate_avg_synth_ms: f64,
    candidate_avg_rtf: f64,
    lookahead_hits: u64,
    bark_cache_hits: u64,
    barge_ins: u64,
    max_simultaneous_voices: usize,
    viseme_classes_active: usize,
}

#[derive(Serialize)]
struct SecretKeyManifest {
    seed: u64,
    scenarios: Vec<SecretScenarioEntry>,
}

struct RenderedScenario {
    report: ScenarioReport,
    base_pcm: Vec<f32>,
    cand_pcm: Vec<f32>,
    viseme_records: Vec<VisemeSampleRecord>,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn parse_backend(s: &str) -> VoiceBackendKind {
    match s.trim().to_ascii_lowercase().as_str() {
        "neural" | "tier_a" | "mlx" => VoiceBackendKind::NeuralWorker,
        "say" | "macos" | "tier_b" => VoiceBackendKind::MacOsSay,
        "rust" | "fallback" | "tier_c" => VoiceBackendKind::PureRustFallback,
        _ => VoiceBackendKind::Auto,
    }
}

fn write_wav_stereo_i16(path: &Path, stereo: &[f32]) -> Result<()> {
    let mut w = hound::WavWriter::create(
        path,
        hound::WavSpec {
            channels: 2,
            sample_rate: RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &s in stereo {
        let clamped = s.clamp(-1.0, 1.0);
        w.write_sample((clamped * 32767.0).round() as i16)?;
    }
    w.finalize()?;
    Ok(())
}

fn measure_stereo(stereo: &[f32], wav_path: &Path, limited_frames: u64) -> AudioMetrics {
    let n = (stereo.len() / 2).max(1);
    let (mut sq_l, mut sq_r, mut peak) = (0.0f64, 0.0f64, 0.0f32);
    let (mut diff_sq, mut mono_sq) = (0.0f64, 0.0f64);
    let mut prev_m = 0.0f32;
    for pair in stereo.chunks_exact(2) {
        let (l, r) = (pair[0], pair[1]);
        sq_l += (l as f64) * (l as f64);
        sq_r += (r as f64) * (r as f64);
        peak = peak.max(l.abs()).max(r.abs());
        let m = 0.5 * (l + r);
        mono_sq += (m as f64) * (m as f64);
        let dm = m - prev_m;
        diff_sq += (dm as f64) * (dm as f64);
        prev_m = m;
    }
    let rms_l = (sq_l / n as f64).sqrt() as f32;
    let rms_r = (sq_r / n as f64).sqrt() as f32;
    let peak_dbfs = if peak > 1e-6 { 20.0 * peak.log10() } else { -120.0 };
    let stereo_lr_diff_db = if rms_l > 1e-6 && rms_r > 1e-6 {
        20.0 * (rms_l / rms_r).log10()
    } else {
        0.0
    };
    let hf_energy_ratio = if mono_sq > 1e-9 { (diff_sq / mono_sq).sqrt() as f32 } else { 0.0 };
    AudioMetrics {
        wav_path: wav_path.display().to_string(),
        duration_s: n as f32 / RATE as f32,
        rms_l,
        rms_r,
        peak_dbfs,
        stereo_lr_diff_db,
        hf_energy_ratio,
        limited_frames,
    }
}

fn build_request(line: &ScriptLine, actor: &ActorSpec, prebuffer: bool, sim_time_s: f64) -> VoiceRequest {
    VoiceRequest {
        utterance_id: if prebuffer { line.id + 10_000 } else { line.id },
        citizen_id: line.citizen_id,
        text: line.text.into(),
        voice: actor.voice.clone(),
        emotion_tag: line.emotion.into(),
        arousal: line.arousal,
        anger: line.anger,
        valence: line.valence,
        exertion: line.exertion,
        world_pos: actor.pos,
        world_vel: actor.vel,
        speaker_yaw: actor.yaw,
        priority: line.priority,
        lookahead_prebuffer: prebuffer,
        interrupt_speaker: !prebuffer && line.interrupt,
        sim_time_s,
        slm_context_json: None,
    }
}

fn run_scenario(
    code: &str,
    title: &str,
    duration_s: f32,
    street_density: f32,
    actors: &[ActorSpec],
    lines: &[ScriptLine],
    listener_fn: &dyn Fn(f32) -> Listener,
    poses_fn: &dyn Fn(f32, &[ActorSpec]) -> Vec<SpeakerPose>,
    cfg: &NpcVoiceConfig,
    synth: &mut VoiceSynthesizer,
    out_dir: &Path,
    write_labeled: bool,
) -> Result<RenderedScenario> {
    let ticks = (duration_s * FPS as f32).ceil() as usize;

    // --------------------------------------------------------- 1) Baseline (procedural synth-npc-*)
    let mut base_bank = Bank::empty();
    base_bank.attach_procedural_cues();
    let base_bank = Arc::new(base_bank);
    let (mut base_engine, mut base_off) = Engine::offline(base_bank, RATE);
    let mut base_dir = Director::new(101);
    base_dir.enable_cues();
    let mut base_pcm = Vec::with_capacity(ticks * FRAMES_PER_TICK * 2);
    let mut base_fired = vec![false; lines.len()];

    for tick in 0..ticks {
        let t = tick as f32 * DT;
        let listener = listener_fn(t);
        let base_poses = poses_fn(t, actors);
        for (idx, line) in lines.iter().enumerate() {
            if !base_fired[idx] && t as f64 >= line.speak_at_s {
                base_fired[idx] = true;
                let (pos, vel) = base_poses
                    .iter()
                    .find(|p| p.citizen_id == line.citizen_id)
                    .map(|p| (p.pos, p.vel))
                    .unwrap_or_else(|| {
                        let a = actors.iter().find(|a| a.citizen_id == line.citizen_id).unwrap();
                        (a.pos, a.vel)
                    });
                base_dir.cues.as_deref_mut().unwrap().push(Cue {
                    source: line.citizen_id,
                    kind: line.baseline_cue,
                    pos,
                    vel,
                    intensity: (0.55 + 0.45 * line.arousal).clamp(0.2, 1.0),
                });
            }
        }
        let inp = CityInput {
            dt: DT,
            listener,
            player: PlayerAudio::None,
            cars: &[],
            walkers_near: 0.0,
            weather: Weather::default(),
            hour: 13.0,
            place: Place { density: street_density, water: 0.0, green: 0.1 },
            ui: 0,
            menu: Menu::None,
            volume: 1.0,
        };
        base_dir.frame(&mut base_engine, &inp);
        base_off.render(&mut base_pcm, FRAMES_PER_TICK);
    }
    let base_wav = out_dir.join(format!("{code}_baseline.wav"));
    if write_labeled {
        write_wav_stereo_i16(&base_wav, &base_pcm)?;
    }
    let base_limited = base_engine.stats.limited_frames.load(Ordering::Relaxed);
    let base_max_simul = base_engine.stats.max_mixed.load(Ordering::Relaxed) as usize;
    let baseline_metrics = measure_stereo(&base_pcm, &base_wav, base_limited);

    // --------------------------------------------------------- 2) Candidate (real spoken spatial NPC voices)
    let mut cand_cfg = cfg.clone();
    cand_cfg.enabled = true;
    cand_cfg.street_density = street_density;
    // Synthesize every scripted line through the selected backend first, measuring real latency & RTF,
    // then feed through `NpcVoiceRuntime` + `Mixer` at 60 Hz for deterministic sample-accurate proof WAVs.
    let mut synthesized: BTreeMap<u64, SynthesizedUtterance> = BTreeMap::new();
    let mut synth_ms_sum = 0.0f64;
    let mut rtf_sum = 0.0f64;
    let mut backend_used = VoiceBackendKind::PureRustFallback;
    for line in lines {
        let actor = actors.iter().find(|a| a.citizen_id == line.citizen_id).unwrap();
        let req = build_request(line, actor, false, line.speak_at_s);
        let utt = synth.synthesize(&req);
        synth_ms_sum += utt.synth_ms;
        rtf_sum += utt.rtf;
        backend_used = utt.backend_used;
        synthesized.insert(line.id, utt);
    }

    let (mut cand_engine, mut cand_off) = Engine::offline(Arc::new(Bank::empty()), RATE);
    let mut rt = NpcVoiceRuntime::new(NpcVoiceConfig {
        backend: VoiceBackendKind::PureRustFallback,
        ..cand_cfg.clone()
    });
    let mut cand_pcm = Vec::with_capacity(ticks * FRAMES_PER_TICK * 2);
    let mut prebuf_fired = vec![false; lines.len()];
    let mut speak_fired = vec![false; lines.len()];
    let mut viseme_records: Vec<VisemeSampleRecord> = Vec::new();
    let mut max_simul = 0usize;
    let mut peak_jaw = 0.0f32;
    let mut peak_stress = 0.0f32;
    let mut viseme_seen = [false; VISEME_COUNT];

    for tick in 0..ticks {
        let t = tick as f32 * DT;
        let t64 = tick as f64 * DT as f64;
        let listener = listener_fn(t);
        cand_engine.send(Cmd::Listener(listener));

        for (idx, line) in lines.iter().enumerate() {
            let actor = actors.iter().find(|a| a.citizen_id == line.citizen_id).unwrap();
            if let Some(pre_t) = line.prebuffer_at_s {
                if !prebuf_fired[idx] && t64 >= pre_t {
                    prebuf_fired[idx] = true;
                    let pre_req = build_request(line, actor, true, t64);
                    if let Some(utt) = synthesized.get(&line.id) {
                        rt.inject_cached(&pre_req, utt.clone(), true);
                    }
                }
            }
            if !speak_fired[idx] && t64 >= line.speak_at_s {
                speak_fired[idx] = true;
                let play_req = build_request(line, actor, false, t64);
                if line.prebuffer_at_s.is_none() {
                    if let Some(utt) = synthesized.get(&line.id) {
                        rt.inject_cached(&play_req, utt.clone(), false);
                    }
                }
                let outcome = rt.submit(play_req, listener.pos);
                let _ = matches!(outcome, SubmitOutcome::PlayedFromCache | SubmitOutcome::OutOfRange);
            }
        }

        let poses = poses_fn(t, actors);
        rt.frame(&mut cand_engine, &listener, &poses, t64);
        max_simul = max_simul.max(rt.active_speaker_count());

        for actor in actors {
            if let Some(vf) = rt.active_viseme_frame(actor.citizen_id, t64) {
                peak_jaw = peak_jaw.max(vf.jaw_open);
                peak_stress = peak_stress.max(vf.stress_beat);
                for (k, &w) in vf.visemes.iter().enumerate() {
                    if w > 0.15 {
                        viseme_seen[k] = true;
                    }
                }
                record_viseme(&mut viseme_records, t, actor.citizen_id, vf);
            }
        }

        cand_off.render(&mut cand_pcm, FRAMES_PER_TICK);
    }

    let cand_wav = out_dir.join(format!("{code}_candidate.wav"));
    let viseme_path = out_dir.join(format!("{code}_visemes.json"));
    if write_labeled {
        write_wav_stereo_i16(&cand_wav, &cand_pcm)?;
        std::fs::write(&viseme_path, serde_json::to_string_pretty(&viseme_records)?)?;
    }
    let cand_limited = cand_engine.stats.limited_frames.load(Ordering::Relaxed);
    let candidate_metrics = measure_stereo(&cand_pcm, &cand_wav, cand_limited);

    let st = rt.stats();
    let n_lines = lines.len().max(1);
    let viseme_classes_active = viseme_seen.iter().filter(|&&b| b).count();
    let report = ScenarioReport {
        scenario: code.into(),
        title: title.into(),
        backend_used: backend_used.name().into(),
        baseline: baseline_metrics,
        candidate: candidate_metrics,
        baseline_max_simultaneous_voices: base_max_simul,
        lines_synthesized: lines.len(),
        avg_synth_ms: synth_ms_sum / n_lines as f64,
        avg_rtf: rtf_sum / n_lines as f64,
        cache_hits: st.cache_hits,
        lookahead_hits: st.lookahead_hits,
        bark_cache_hits: st.bark_cache_hits,
        barge_ins: st.barge_ins,
        evicted_lower_priority: st.evicted_lower_priority,
        max_simultaneous_voices: max_simul,
        viseme_classes_active,
        viseme_frames_captured: viseme_records.len(),
        peak_jaw_open: peak_jaw,
        peak_stress_beat: peak_stress,
        viseme_dump_path: viseme_path.display().to_string(),
    };
    Ok(RenderedScenario { report, base_pcm, cand_pcm, viseme_records })
}

fn record_viseme(out: &mut Vec<VisemeSampleRecord>, t_s: f32, citizen_id: u32, vf: SpeechVisemeFrame) {
    out.push(VisemeSampleRecord {
        t_s: (t_s * 1000.0).round() / 1000.0,
        citizen_id,
        utterance_id: vf.utterance_id,
        jaw_open: vf.jaw_open,
        lip_round: vf.lip_round,
        vocal_energy: vf.vocal_energy,
        stress_beat: vf.stress_beat,
        vi_pp: vf.visemes[VI_PP],
        vi_ss: vf.visemes[VI_SS],
        vi_aa: vf.visemes[VI_AA],
        vi_o: vf.visemes[VI_O],
        visemes: vf.visemes,
    });
}

fn main() -> Result<()> {
    let mut out_dir = PathBuf::from("/tmp/eo-npc-voice-demo");
    let mut backend = VoiceBackendKind::Auto;
    let mut filter = String::from("all");
    let mut blind_pack = false;
    let mut seed: u64 = 777_123;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                if let Some(v) = args.next() {
                    out_dir = PathBuf::from(v);
                }
            }
            "--backend" => {
                if let Some(v) = args.next() {
                    backend = parse_backend(&v);
                }
            }
            "--scenarios" => {
                if let Some(v) = args.next() {
                    filter = v.to_ascii_lowercase();
                }
            }
            "--blind-pack" => {
                blind_pack = true;
            }
            "--seed" => {
                if let Some(v) = args.next() {
                    seed = v.parse().unwrap_or(seed);
                }
            }
            _ => {}
        }
    }
    std::fs::create_dir_all(&out_dir).with_context(|| format!("create {}", out_dir.display()))?;

    let cfg = NpcVoiceConfig {
        enabled: true,
        backend,
        ..Default::default()
    };
    let mut synth = VoiceSynthesizer::new(&cfg);

    let want = |code: &str| filter == "all" || filter.split(',').any(|s| s.trim() == code.to_ascii_lowercase());
    let mut rendered: Vec<RenderedScenario> = Vec::new();
    let write_labeled = !blind_pack;

    let static_poses = |_t: f32, actors: &[ActorSpec]| -> Vec<SpeakerPose> {
        actors
            .iter()
            .map(|a| SpeakerPose { citizen_id: a.citizen_id, pos: a.pos, vel: a.vel, yaw: a.yaw })
            .collect()
    };

    // --------------------------------------------------------- V1: Sidewalk Cafe Banter + Listener Walk-By (16m -> 2m -> 12m)
    if want("v1") {
        let actors = vec![
            ActorSpec {
                citizen_id: 101,
                voice: VoiceSpec {
                    citizen_id: 101,
                    persona_desc: "warm upbeat young woman, light conversational cafe cadence".into(),
                    gender: "female".into(),
                    age_band: "young".into(),
                    pitch_scale: 1.03,
                    speaking_rate: 1.02,
                    expressiveness: 0.72,
                },
                pos: [-1.1, 1.6, 0.0],
                vel: [0.0; 3],
                yaw: FRAC_PI_2, // facing east toward partner B
            },
            ActorSpec {
                citizen_id: 102,
                voice: VoiceSpec {
                    citizen_id: 102,
                    persona_desc: "relaxed warm baritone adult man, casual San Francisco pace".into(),
                    gender: "male".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.96,
                    speaking_rate: 0.98,
                    expressiveness: 0.68,
                },
                pos: [1.1, 1.6, 0.0],
                vel: [0.0; 3],
                yaw: -FRAC_PI_2, // facing west toward partner A
            },
        ];
        let lines = vec![
            ScriptLine {
                id: 1001,
                citizen_id: 101,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 0.35,
                text: "Did you try the cardamom bun at that new corner spot?",
                emotion: "warm",
                arousal: 0.42,
                anger: 0.0,
                valence: 0.65,
                exertion: 0.0,
                priority: 3,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
            ScriptLine {
                id: 1002,
                citizen_id: 102,
                prebuffer_at_s: Some(1.0),
                speak_at_s: 3.70,
                text: "Yeah! Sold out by nine though—had to settle for an espresso.",
                emotion: "amused",
                arousal: 0.48,
                anger: 0.0,
                valence: 0.60,
                exertion: 0.0,
                priority: 3,
                interrupt: false,
                baseline_cue: CueKind::Laugh,
            },
            ScriptLine {
                id: 1003,
                citizen_id: 101,
                prebuffer_at_s: Some(4.8),
                speak_at_s: 7.75,
                text: "Classic Mission morning. Let's beat the lunch crowd tomorrow.",
                emotion: "warm",
                arousal: 0.40,
                anger: 0.0,
                valence: 0.55,
                exertion: 0.0,
                priority: 3,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
            ScriptLine {
                id: 1004,
                citizen_id: 102,
                prebuffer_at_s: Some(8.5),
                speak_at_s: 11.20,
                text: "Deal—I'll text you before the fog even burns off.",
                emotion: "calm",
                arousal: 0.35,
                anger: 0.0,
                valence: 0.50,
                exertion: 0.0,
                priority: 3,
                interrupt: false,
                baseline_cue: CueKind::Greet,
            },
        ];
        // Listener walks past along x = 0.0 from z = +16.0 -> +2.0 (at t=7.5s) -> -12.0 (at t=15.0s).
        let walk_listener = |t: f32| {
            let z = if t <= 7.5 {
                16.0 - (14.0 * (t / 7.5))
            } else {
                2.0 - (14.0 * ((t - 7.5) / 7.5).min(1.0))
            };
            Listener {
                pos: [0.0, 1.6, z],
                forward: [0.0, 0.0, -1.0],
                up: [0.0, 1.0, 0.0],
                vel: [0.0, 0.0, -1.87],
            }
        };
        rendered.push(run_scenario(
            "V1",
            "Sidewalk cafe banter (A<->B) with listener walk-by 16m -> 2m -> 12m",
            15.0,
            0.72,
            &actors,
            &lines,
            &walk_listener,
            &static_poses,
            &cfg,
            &mut synth,
            &out_dir,
            write_labeled,
        )?);
    }

    // --------------------------------------------------------- V2: Bump + Heated Argument + Bystander Witness Gossip
    if want("v2") {
        let actors = vec![
            ActorSpec {
                citizen_id: 201,
                voice: VoiceSpec {
                    citizen_id: 201,
                    persona_desc: "brisk irritated middle-aged man, sharp clipped cadence".into(),
                    gender: "male".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.94,
                    speaking_rate: 1.08,
                    expressiveness: 0.85,
                },
                pos: [-1.65, 1.6, -2.1],
                vel: [0.0; 3],
                yaw: 0.82,
            },
            ActorSpec {
                citizen_id: 202,
                voice: VoiceSpec {
                    citizen_id: 202,
                    persona_desc: "grounded defensive adult woman, natural exasperated street voice".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 1.03,
                    speaking_rate: 1.04,
                    expressiveness: 0.84,
                },
                pos: [1.55, 1.6, -2.0],
                vel: [0.0; 3],
                yaw: -0.78,
            },
            ActorSpec {
                citizen_id: 203,
                voice: VoiceSpec {
                    citizen_id: 203,
                    persona_desc: "grounded casual adult woman, low-key amused street murmur".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.98,
                    speaking_rate: 0.97,
                    expressiveness: 0.62,
                },
                // Peripheral bystander further off-axis to the right & deeper on the sidewalk.
                pos: [4.6, 1.6, -4.2],
                vel: [0.0; 3],
                yaw: -1.18,
            },
        ];
        let lines = vec![
            ScriptLine {
                id: 2001,
                citizen_id: 202,
                prebuffer_at_s: None,
                speak_at_s: 0.25,
                text: "Hey! Watch where you're going!",
                emotion: "startled",
                arousal: 0.88,
                anger: 0.72,
                valence: -0.75,
                exertion: 0.2,
                priority: 6,
                interrupt: true,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 2002,
                citizen_id: 201,
                prebuffer_at_s: Some(0.5),
                speak_at_s: 2.1,
                text: "Excuse me, you stopped dead in the middle of the sidewalk!",
                emotion: "annoyed",
                arousal: 0.85,
                anger: 0.82,
                valence: -0.80,
                exertion: 0.25,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 2003,
                citizen_id: 202,
                prebuffer_at_s: Some(3.0),
                speak_at_s: 4.9,
                text: "Unbelievable—try looking up from your phone next time!",
                emotion: "annoyed",
                arousal: 0.90,
                anger: 0.88,
                valence: -0.85,
                exertion: 0.30,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Scoff,
            },
            ScriptLine {
                id: 2004,
                citizen_id: 203,
                prebuffer_at_s: Some(5.4),
                speak_at_s: 7.4,
                text: "Did you just see that guy slam right into her shoulder?",
                emotion: "calm",
                arousal: 0.40,
                anger: 0.0,
                valence: -0.10,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
        ];
        let static_listener = |_t: f32| Listener {
            pos: [0.0, 1.6, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            vel: [0.0; 3],
        };
        rendered.push(run_scenario(
            "V2",
            "Bump + heated argument + bystander witness gossip",
            11.0,
            0.85,
            &actors,
            &lines,
            &static_listener,
            &static_poses,
            &cfg,
            &mut synth,
            &out_dir,
            write_labeled,
        )?);
    }

    // --------------------------------------------------------- V3: Sudden Rain Onset & Umbrella Scramble (wide L/C/R + max-3 cap)
    if want("v3") {
        let actors = vec![
            ActorSpec {
                citizen_id: 301,
                voice: VoiceSpec {
                    citizen_id: 301,
                    persona_desc: "expressive exasperated young woman, natural quick sigh".into(),
                    gender: "female".into(),
                    age_band: "young".into(),
                    pitch_scale: 1.04,
                    speaking_rate: 1.00,
                    expressiveness: 0.82,
                },
                // Wide Left (-65 deg, 2.95 m) balanced cleanly against Center & Right.
                pos: [-2.68, 1.6, -1.25],
                vel: [-0.8, 0.0, 0.0],
                yaw: 0.55,
            },
            ActorSpec {
                citizen_id: 302,
                voice: VoiceSpec {
                    citizen_id: 302,
                    persona_desc: "crisp brisk adult woman, clear hurried San Francisco commuter".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.97,
                    speaking_rate: 1.08,
                    expressiveness: 0.78,
                },
                // Center (-2 deg, 2.75 m) — matched distance so center never drowns L/R peers!
                pos: [-0.1, 1.6, -2.75],
                vel: [0.0, 0.0, -0.5],
                yaw: 0.05,
            },
            ActorSpec {
                citizen_id: 303,
                voice: VoiceSpec {
                    citizen_id: 303,
                    persona_desc: "dry weary baritone middle-aged man, grounded gritty office commuter".into(),
                    gender: "male".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.92,
                    speaking_rate: 1.02,
                    expressiveness: 0.76,
                },
                // Wide Right (+67 deg, 2.98 m) for unmistakable L/C/R stereo crowd separation.
                pos: [2.74, 1.6, -1.16],
                vel: [0.9, 0.0, 0.0],
                yaw: -0.55,
            },
            ActorSpec {
                citizen_id: 304,
                voice: VoiceSpec::for_citizen(304),
                pos: [0.0, 1.6, -18.0],
                vel: [0.0; 3],
                yaw: 0.0,
            },
        ];
        let lines = vec![
            ScriptLine {
                id: 3001,
                citizen_id: 301,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 0.20,
                text: "Ugh, seriously? I forgot my umbrella again!",
                emotion: "wet_miserable",
                arousal: 0.65,
                anger: 0.35,
                valence: -0.60,
                exertion: 0.35,
                priority: 4,
                interrupt: false,
                baseline_cue: CueKind::Scoff,
            },
            ScriptLine {
                id: 3002,
                citizen_id: 302,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 1.85,
                text: "Quick, grab a spot under the awning before it pours!",
                emotion: "rushed",
                arousal: 0.78,
                anger: 0.10,
                valence: -0.25,
                exertion: 0.55,
                priority: 5,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
            ScriptLine {
                id: 3003,
                citizen_id: 303,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 3.65,
                text: "Of course it starts dumping the second I leave work!",
                emotion: "annoyed",
                arousal: 0.70,
                anger: 0.45,
                valence: -0.55,
                exertion: 0.40,
                priority: 4,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            // 4th simultaneous speaker farther away -> tests max-3 concurrency cap cleanly!
            ScriptLine {
                id: 3004,
                citizen_id: 304,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 3.70,
                text: "Anyone have a spare poncho down this block?",
                emotion: "wet_miserable",
                arousal: 0.50,
                anger: 0.0,
                valence: -0.40,
                exertion: 0.20,
                priority: 2,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
        ];
        let static_listener = |_t: f32| Listener {
            pos: [0.0, 1.6, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            vel: [0.0; 3],
        };
        rendered.push(run_scenario(
            "V3",
            "Sudden rain onset chatter & umbrella scramble (wide L/C/R, max-3 cap)",
            7.5,
            0.78,
            &actors,
            &lines,
            &static_listener,
            &static_poses,
            &cfg,
            &mut synth,
            &out_dir,
            write_labeled,
        )?);
    }

    // --------------------------------------------------------- V4: Mid-Sentence Barge-In Interruption (40 ms ramp cut)
    if want("v4") {
        let actors = vec![ActorSpec {
            citizen_id: 401,
            voice: VoiceSpec {
                citizen_id: 401,
                persona_desc: "friendly calm young man, conversational storytelling rhythm".into(),
                gender: "male".into(),
                age_band: "young".into(),
                pitch_scale: 1.00,
                speaking_rate: 0.96,
                expressiveness: 0.80,
            },
            pos: [0.4, 1.6, -2.2],
            vel: [0.0; 3],
            yaw: 0.0, // facing listener (+z toward z=0)
        }];
        let lines = vec![
            ScriptLine {
                id: 4001,
                citizen_id: 401,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 0.20,
                text: "So I was just telling Maya that the bakery over on Valencia actually stays open until midnight on Fridays—",
                emotion: "calm",
                arousal: 0.30,
                anger: 0.0,
                valence: 0.45,
                exertion: 0.0,
                priority: 3,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
            ScriptLine {
                id: 4002,
                citizen_id: 401,
                prebuffer_at_s: Some(0.5),
                speak_at_s: 1.85,
                text: "Whoa—hey! Watch out!",
                emotion: "startled",
                arousal: 1.00,
                anger: 0.65,
                valence: -0.75,
                exertion: 0.65,
                priority: 7,
                interrupt: true,
                baseline_cue: CueKind::Argue,
            },
        ];
        let static_listener = |_t: f32| Listener {
            pos: [0.0, 1.6, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            vel: [0.0; 3],
        };
        // Quick natural head-turn (~36 deg toward incoming street hazard at t=1.85s) so the
        // head-orientation directivity shifts subtly without robbing the startled shout's onset punch.
        let head_snap_poses = |t: f32, actors: &[ActorSpec]| -> Vec<SpeakerPose> {
            actors
                .iter()
                .map(|a| {
                    let yaw = if t < 1.85 {
                        0.0
                    } else if t < 2.00 {
                        let u = (t - 1.85) / 0.15;
                        0.62 * u * u * (3.0 - 2.0 * u)
                    } else if t < 2.70 {
                        0.62
                    } else {
                        let u = ((t - 2.70) / 0.65).clamp(0.0, 1.0);
                        0.62 - 0.38 * u * u * (3.0 - 2.0 * u)
                    };
                    SpeakerPose { citizen_id: a.citizen_id, pos: a.pos, vel: a.vel, yaw }
                })
                .collect()
        };
        rendered.push(run_scenario(
            "V4",
            "Mid-sentence barge-in interruption (40 ms smooth ramp cut)",
            4.5,
            0.65,
            &actors,
            &lines,
            &static_listener,
            &head_snap_poses,
            &cfg,
            &mut synth,
            &out_dir,
            write_labeled,
        )?);
    }

    // --------------------------------------------------------- V5: Escalating Shove -> Street Brawl + 2 Bystanders (12.0 s)
    if want("v5") {
        let actors = vec![
            ActorSpec {
                citizen_id: 501,
                voice: VoiceSpec {
                    citizen_id: 501,
                    persona_desc: "assertive adult San Francisco man, clear crisp male baritone".into(),
                    gender: "male".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.99,
                    speaking_rate: 1.08,
                    expressiveness: 0.88,
                },
                pos: [-1.60, 1.6, -2.1],
                vel: [0.0; 3],
                yaw: 0.85,
            },
            ActorSpec {
                citizen_id: 504,
                voice: VoiceSpec {
                    citizen_id: 504,
                    persona_desc: "deep gruff middle-aged man, rough heavy confrontational voice".into(),
                    gender: "male".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.88,
                    speaking_rate: 1.06,
                    expressiveness: 0.88,
                },
                pos: [1.60, 1.6, -2.0],
                vel: [0.0; 3],
                yaw: -0.82,
            },
            ActorSpec {
                citizen_id: 502,
                voice: VoiceSpec {
                    citizen_id: 502,
                    persona_desc: "mature grounded middle-aged woman, warm deep contralto authoritative street voice".into(),
                    gender: "female".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.93,
                    speaking_rate: 1.03,
                    expressiveness: 0.82,
                },
                pos: [-3.9, 1.6, -3.1],
                vel: [0.0; 3],
                yaw: 1.05,
            },
            ActorSpec {
                citizen_id: 503,
                voice: VoiceSpec {
                    citizen_id: 503,
                    persona_desc: "quick lively young adult woman, startled energetic street bystander".into(),
                    gender: "female".into(),
                    age_band: "young".into(),
                    pitch_scale: 1.06,
                    speaking_rate: 1.08,
                    expressiveness: 0.84,
                },
                pos: [3.9, 1.6, -3.0],
                vel: [0.0; 3],
                yaw: -1.05,
            },
        ];
        let lines = vec![
            ScriptLine {
                id: 5001,
                citizen_id: 501,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 0.20,
                text: "Yo, watch it!",
                emotion: "startled",
                arousal: 0.78,
                anger: 0.55,
                valence: -0.65,
                exertion: 0.20,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Scoff,
            },
            ScriptLine {
                id: 5002,
                citizen_id: 501,
                prebuffer_at_s: Some(0.6),
                speak_at_s: 1.75,
                text: "Touch me again, see what happens!",
                emotion: "shove_furious",
                arousal: 0.88,
                anger: 0.86,
                valence: -0.88,
                exertion: 0.30,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 5003,
                citizen_id: 504,
                prebuffer_at_s: Some(2.4),
                speak_at_s: 4.35,
                text: "Oh yeah? Don't push me, bro!",
                emotion: "brawl_aggressive",
                arousal: 0.94,
                anger: 0.92,
                valence: -0.92,
                exertion: 0.50,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 5004,
                citizen_id: 501,
                prebuffer_at_s: Some(4.5),
                speak_at_s: 6.00,
                text: "Alright, that's it—back up!",
                emotion: "brawl_aggressive",
                arousal: 0.96,
                anger: 0.96,
                valence: -0.95,
                exertion: 0.65,
                priority: 7,
                interrupt: true,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 5005,
                citizen_id: 502,
                prebuffer_at_s: Some(5.5),
                speak_at_s: 7.50,
                text: "Whoa, break it up! Hey, knock it off!",
                emotion: "panicked",
                arousal: 0.84,
                anger: 0.25,
                valence: -0.70,
                exertion: 0.30,
                priority: 5,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 5006,
                citizen_id: 503,
                prebuffer_at_s: Some(7.2),
                speak_at_s: 9.45,
                text: "Hold on, I'm getting this on video!",
                emotion: "amused",
                arousal: 0.80,
                anger: 0.0,
                valence: 0.20,
                exertion: 0.20,
                priority: 5,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
        ];
        let static_listener = |_t: f32| Listener {
            pos: [0.0, 1.6, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            vel: [0.0; 3],
        };
        let brawl_poses = |t: f32, actors: &[ActorSpec]| -> Vec<SpeakerPose> {
            let clash = ((t - 4.8) / 1.0).clamp(0.0, 1.0);
            let s = clash * clash * (3.0 - 2.0 * clash);
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    if a.citizen_id == 501 {
                        pos[0] += 0.55 * s;
                    } else if a.citizen_id == 504 {
                        pos[0] -= 0.55 * s;
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel: a.vel, yaw: a.yaw }
                })
                .collect()
        };
        rendered.push(run_scenario(
            "V5",
            "Escalating shove -> street brawl + two distinct bystanders",
            12.0,
            0.85,
            &actors,
            &lines,
            &static_listener,
            &brawl_poses,
            &cfg,
            &mut synth,
            &out_dir,
            write_labeled,
        )?);
    }

    // --------------------------------------------------------- V6: Occupied Carjacking + Passenger Bail + Bystander 911 (12.5 s)
    if want("v6") {
        let actors = vec![
            ActorSpec {
                citizen_id: 601,
                voice: VoiceSpec {
                    citizen_id: 601,
                    persona_desc: "strained adult baritone man, panicked commuter struggling at car door".into(),
                    gender: "male".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.95,
                    speaking_rate: 1.08,
                    expressiveness: 0.92,
                },
                pos: [-1.95, 1.4, -2.0],
                vel: [0.0; 3],
                yaw: 0.45,
            },
            ActorSpec {
                citizen_id: 602,
                voice: VoiceSpec {
                    citizen_id: 602,
                    persona_desc: "breathless young woman, urgent high-adrenaline crisis voice".into(),
                    gender: "female".into(),
                    age_band: "young".into(),
                    pitch_scale: 1.07,
                    speaking_rate: 1.12,
                    expressiveness: 0.94,
                },
                pos: [2.05, 1.4, -2.1],
                vel: [0.0; 3],
                yaw: -0.50,
            },
            ActorSpec {
                citizen_id: 603,
                voice: VoiceSpec {
                    citizen_id: 603,
                    persona_desc: "urgent breathless middle-aged woman, fast alarmed emergency phone call".into(),
                    gender: "female".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.96,
                    speaking_rate: 1.12,
                    expressiveness: 0.88,
                },
                // Peripheral witness across Market St (~8.0 m away, far-left depth contrast).
                pos: [-5.8, 1.6, -5.5],
                vel: [0.0; 3],
                yaw: 0.85,
            },
        ];
        let lines = vec![
            ScriptLine {
                id: 6001,
                citizen_id: 601,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 0.20,
                text: "Get off my door—hey! Let go of the wheel!",
                emotion: "carjack_panic",
                arousal: 0.96,
                anger: 0.78,
                valence: -0.92,
                exertion: 0.75,
                priority: 7,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 6002,
                citizen_id: 602,
                prebuffer_at_s: Some(0.8),
                speak_at_s: 2.35,
                text: "Run! Get out of the car! Move, move!",
                emotion: "carjack_panic",
                arousal: 0.98,
                anger: 0.15,
                valence: -0.95,
                exertion: 0.82,
                priority: 7,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 6003,
                citizen_id: 601,
                prebuffer_at_s: Some(2.8),
                speak_at_s: 4.50,
                text: "Somebody help! He's taking my car!",
                emotion: "carjack_panic",
                arousal: 0.94,
                anger: 0.65,
                valence: -0.95,
                exertion: 0.85,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 6004,
                citizen_id: 603,
                prebuffer_at_s: Some(4.8),
                speak_at_s: 6.55,
                text: "Nine-one-one! Hurry, someone just yanked a guy out of his car on Market!",
                emotion: "panicked",
                arousal: 0.92,
                anger: 0.0,
                valence: -0.85,
                exertion: 0.45,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
        ];
        let static_listener = |_t: f32| Listener {
            pos: [0.0, 1.6, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            vel: [0.0; 3],
        };
        let carjack_poses = |t: f32, actors: &[ActorSpec]| -> Vec<SpeakerPose> {
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    let mut vel = [0.0; 3];
                    let mut yaw = a.yaw;
                    if a.citizen_id == 602 && t >= 2.35 {
                        // Passenger bails out opposite right side and sprints away to the right!
                        let dt = (t - 2.35).min(2.6);
                        pos = [2.05 + 1.85 * dt, 1.6, -2.1 - 0.50 * dt];
                        vel = if dt < 2.6 { [1.85, 0.0, -0.50] } else { [0.0; 3] };
                        yaw = -0.35;
                    } else if a.citizen_id == 601 && t >= 4.20 {
                        // Driver yanked backward onto the asphalt.
                        let u = ((t - 4.20) / 0.65).clamp(0.0, 1.0);
                        pos = [-1.95 - 1.15 * u, 1.45, -2.0 - 0.25 * u];
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel, yaw }
                })
                .collect()
        };
        rendered.push(run_scenario(
            "V6",
            "Occupied carjacking + opposite-side passenger bail + peripheral witness 911",
            12.5,
            0.88,
            &actors,
            &lines,
            &static_listener,
            &carjack_poses,
            &cfg,
            &mut synth,
            &out_dir,
            write_labeled,
        )?);
    }

    // --------------------------------------------------------- V7: Bay Market Store Robbery (13.0 s)
    if want("v7") {
        let actors = vec![
            ActorSpec {
                citizen_id: 701,
                voice: VoiceSpec {
                    citizen_id: 701,
                    persona_desc: "adult man in his late twenties, distinct male baritone grocery cashier, shaky frightened voice".into(),
                    gender: "male".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.96,
                    speaking_rate: 1.05,
                    expressiveness: 0.90,
                },
                pos: [-1.85, 1.6, -2.15],
                vel: [0.0; 3],
                yaw: 0.30,
            },
            ActorSpec {
                citizen_id: 702,
                voice: VoiceSpec {
                    citizen_id: 702,
                    persona_desc: "frightened adult woman shopper, breathless hurried urgent voice".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 1.01,
                    speaking_rate: 1.08,
                    expressiveness: 0.88,
                },
                pos: [2.15, 1.6, -1.95],
                vel: [0.0; 3],
                yaw: -0.45,
            },
            ActorSpec {
                citizen_id: 703,
                voice: VoiceSpec {
                    citizen_id: 703,
                    persona_desc: "soft-spoken adult woman hiding in back aisle, quiet breathless stealth whisper".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.97,
                    speaking_rate: 1.06,
                    expressiveness: 0.84,
                },
                // Crouched covert 911 caller nearby behind shelves (leveled -23 dBFS hushed whisper).
                pos: [1.65, 1.25, -1.45],
                vel: [0.0; 3],
                yaw: -0.35,
            },
        ];
        let lines = vec![
            ScriptLine {
                id: 7001,
                citizen_id: 701,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 0.18,
                text: "Okay, okay, hands up—I'm opening the register, just stay calm!",
                emotion: "terrified_robbery",
                arousal: 0.92,
                anger: 0.0,
                valence: -0.90,
                exertion: 0.45,
                priority: 7,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 7002,
                citizen_id: 702,
                prebuffer_at_s: Some(2.0),
                speak_at_s: 3.90,
                text: "Get down! Behind the aisle—stay low!",
                emotion: "panicked",
                arousal: 0.90,
                anger: 0.0,
                valence: -0.85,
                exertion: 0.65,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Scoff,
            },
            ScriptLine {
                id: 7003,
                citizen_id: 701,
                prebuffer_at_s: Some(4.5),
                speak_at_s: 6.10,
                text: "Take it all—just please don't hurt anyone!",
                emotion: "terrified_robbery",
                arousal: 0.90,
                anger: 0.0,
                valence: -0.92,
                exertion: 0.55,
                priority: 6,
                interrupt: false,
                baseline_cue: CueKind::Argue,
            },
            ScriptLine {
                id: 7004,
                citizen_id: 703,
                prebuffer_at_s: Some(6.8),
                speak_at_s: 9.05,
                text: "Please hurry, someone's robbing Bay Market right now...",
                emotion: "whispered_911",
                arousal: 0.85,
                anger: 0.0,
                valence: -0.88,
                exertion: 0.30,
                priority: 7,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
        ];
        let static_listener = |_t: f32| Listener {
            pos: [0.0, 1.6, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            vel: [0.0; 3],
        };
        let robbery_poses = |t: f32, actors: &[ActorSpec]| -> Vec<SpeakerPose> {
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    let mut vel = [0.0; 3];
                    if a.citizen_id == 702 && t >= 3.90 {
                        // Panicked shopper ducks and bolts behind the right aisle!
                        let dt = (t - 3.90).min(2.4);
                        pos = [2.15 + 1.15 * dt, 1.35, -1.95 - 0.55 * dt];
                        vel = if dt < 2.4 { [1.15, 0.0, -0.55] } else { [0.0; 3] };
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel, yaw: a.yaw }
                })
                .collect()
        };
        rendered.push(run_scenario(
            "V7",
            "Bay Market store robbery (trembling cashier + bolting shopper + covert 911 whisper)",
            13.0,
            0.80,
            &actors,
            &lines,
            &static_listener,
            &robbery_poses,
            &cfg,
            &mut synth,
            &out_dir,
            write_labeled,
        )?);
    }

    // --------------------------------------------------------- V8: 3-Person Corner Hangout & Smoke Break + Walk-By Neighbor (14.5 s)
    if want("v8") {
        let actors = vec![
            ActorSpec {
                citizen_id: 801,
                voice: VoiceSpec {
                    citizen_id: 801,
                    persona_desc: "warm lively young woman, bright easygoing Bay Area laugh".into(),
                    gender: "female".into(),
                    age_band: "young".into(),
                    pitch_scale: 1.04,
                    speaking_rate: 1.03,
                    expressiveness: 0.84,
                },
                pos: [-1.95, 1.6, -1.85],
                vel: [0.0; 3],
                yaw: 1.05,
            },
            ActorSpec {
                citizen_id: 802,
                voice: VoiceSpec {
                    citizen_id: 802,
                    persona_desc: "laid-back warm adult man, relaxed humorous storytelling voice".into(),
                    gender: "male".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.98,
                    speaking_rate: 1.02,
                    expressiveness: 0.80,
                },
                pos: [0.15, 1.6, -2.45],
                vel: [0.0; 3],
                yaw: -0.30,
            },
            ActorSpec {
                citizen_id: 803,
                voice: VoiceSpec {
                    citizen_id: 803,
                    persona_desc: "deep mellow middle-aged man, warm smoky chuckle and relaxed exhale".into(),
                    gender: "male".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.88,
                    speaking_rate: 0.96,
                    expressiveness: 0.78,
                },
                pos: [2.10, 1.6, -1.90],
                vel: [0.0; 3],
                yaw: -1.10,
            },
            ActorSpec {
                citizen_id: 804,
                voice: VoiceSpec {
                    citizen_id: 804,
                    persona_desc: "cheerful friendly adult woman neighbor, breezy upbeat sidewalk greeting".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 1.00,
                    speaking_rate: 1.05,
                    expressiveness: 0.78,
                },
                pos: [-7.0, 1.6, -2.1],
                vel: [2.45, 0.0, 0.0],
                yaw: FRAC_PI_2,
            },
        ];
        let lines = vec![
            ScriptLine {
                id: 8001,
                citizen_id: 801,
                prebuffer_at_s: Some(0.0),
                speak_at_s: 0.20,
                text: "No way, he actually said that?",
                emotion: "relaxed_corner_laugh",
                arousal: 0.50,
                anger: 0.0,
                valence: 0.85,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
                baseline_cue: CueKind::Laugh,
            },
            ScriptLine {
                id: 8002,
                citizen_id: 802,
                prebuffer_at_s: Some(0.8),
                speak_at_s: 2.35,
                text: "Swear to god, right in front of the manager!",
                emotion: "relaxed_corner_laugh",
                arousal: 0.56,
                anger: 0.0,
                valence: 0.82,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
                baseline_cue: CueKind::Chat,
            },
            ScriptLine {
                id: 8003,
                citizen_id: 803,
                prebuffer_at_s: Some(3.2),
                speak_at_s: 4.95,
                text: "Ha, man, that's classic—only on a Friday!",
                emotion: "relaxed_corner_laugh",
                arousal: 0.48,
                anger: 0.0,
                valence: 0.88,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
                baseline_cue: CueKind::Laugh,
            },
            ScriptLine {
                id: 8004,
                citizen_id: 801,
                prebuffer_at_s: Some(4.8),
                speak_at_s: 7.25,
                text: "Haha, I would've walked right out!",
                emotion: "relaxed_corner_laugh",
                arousal: 0.54,
                anger: 0.0,
                valence: 0.90,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
                baseline_cue: CueKind::Laugh,
            },
            ScriptLine {
                id: 8005,
                citizen_id: 804,
                prebuffer_at_s: Some(7.5),
                speak_at_s: 9.20,
                text: "Yo, morning guys! Enjoy the sun before the fog rolls in!",
                emotion: "warm",
                arousal: 0.55,
                anger: 0.0,
                valence: 0.85,
                exertion: 0.15,
                priority: 5,
                interrupt: false,
                baseline_cue: CueKind::Greet,
            },
            ScriptLine {
                id: 8006,
                citizen_id: 802,
                prebuffer_at_s: Some(10.5),
                speak_at_s: 12.80,
                text: "Morning! See you later!",
                emotion: "warm",
                arousal: 0.46,
                anger: 0.0,
                valence: 0.82,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
                baseline_cue: CueKind::Greet,
            },
        ];
        let static_listener = |_t: f32| Listener {
            pos: [0.0, 1.6, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            vel: [0.0; 3],
        };
        let hangout_poses = |t: f32, actors: &[ActorSpec]| -> Vec<SpeakerPose> {
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    let mut vel = [0.0; 3];
                    let mut yaw = a.yaw;
                    if a.citizen_id == 804 {
                        // Passing neighbor approaches smoothly from farther left down the block
                        // (-7.0 m -> center 2.1 m -> +6.4 m) for a natural fade-in L -> C -> R sweep.
                        let dt = (t - 9.00).max(0.0);
                        let x = (-7.0 + 2.45 * dt).clamp(-7.0, 6.4);
                        pos = [x, 1.6, -2.1];
                        vel = if t >= 9.00 && x < 6.4 { [2.45, 0.0, 0.0] } else { [0.0; 3] };
                        // Glances slightly toward the corner group while passing.
                        yaw = if x < 0.0 { 1.15 } else { 1.75 };
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel, yaw }
                })
                .collect()
        };
        rendered.push(run_scenario(
            "V8",
            "3-person corner hangout & smoke break + passing neighbor walk-by sweep",
            14.5,
            0.72,
            &actors,
            &lines,
            &static_listener,
            &hangout_poses,
            &cfg,
            &mut synth,
            &out_dir,
            write_labeled,
        )?);
    }

    if blind_pack {
        let pack_dir = out_dir.join("blind_pack");
        std::fs::create_dir_all(&pack_dir)?;
        let brief = "\
BLIND STEREO AUDIO A/B EVALUATION PACK
======================================

This folder contains eight matched 48 kHz stereo street-voice scenarios (v1-v8).
Each scenario provides two anonymized mixes (`alpha` and `beta`), randomized
independently per scenario, plus anonymized acoustic/lip-sync telemetry JSON.

Evaluate each scenario (`alpha` vs `beta`) purely on listening quality and
objective telemetry:
  - Vocal naturalness, intelligibility, persona variety, and emotional realism
  - 3D spatial accuracy (stereo panning, distance rolloff, head-turn muffling,
    outdoor street reflections, moving walk-by and flee sweeps)
  - Turn-taking pacing, multi-speaker L/C/R clarity, and interruption smoothness
  - Mix cleanliness (zero clipping, balanced headroom, dynamic range between
    hushed whispers and urgent street shouts, lip-sync viseme coverage)

Scenarios
---------
v1: Sidewalk cafe conversation (2 speakers facing each other) while the listener
    walks past along the sidewalk from 16 m -> 2 m -> 12 m (15.0 s).
v2: Sidewalk shoulder bump escalating into a brief argument, followed by a
    nearby bystander commenting to the side (11.0 s).
v3: Sudden rain onset on a busy sidewalk with 3 nearby pedestrians staged wide
    across L/C/R reacting rapidly plus a 4th farther speaker testing active voice
    management (7.5 s).
v4: Mid-sentence interruption where a calm speaker at 2.2 m is abruptly cut off
    at 1.85 s by an urgent startled exclamation (4.5 s).
v5: Escalating sidewalk shove turning into a street brawl (1st bump shock ->
    2nd shove warning -> 3rd brawl clash) with two distinct bystanders reacting
    from opposite sides of the street (12.0 s).
v6: Occupied carjacking with driver shouting mid-struggle on the left, passenger
    screaming and bailing out to the right, and a distant peripheral witness
    urgently calling 911 from across Market Street (12.5 s).
v7: Corner market store robbery featuring a trembling compliant cashier, a
    panicked shopper bolting behind the aisle, and a covert hushed 911 whisper
    from the back of the store (13.0 s).
v8: Relaxed 3-person sidewalk corner hangout & smoke break with warm overlapping
    laughs and backchannels, plus a passing neighbor walking across the stereo
    field greeting the group (14.5 s).
";
        std::fs::write(pack_dir.join("README_AUDIO_BRIEF.txt"), brief)?;

        let mut secret_entries = Vec::new();
        for (idx, item) in rendered.iter().enumerate() {
            let code_lo = item.report.scenario.to_ascii_lowercase();
            let candidate_is_alpha = (splitmix64(seed ^ ((idx as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95))) & 1) == 0;
            let (alpha_pcm, beta_pcm) = if candidate_is_alpha {
                (&item.cand_pcm, &item.base_pcm)
            } else {
                (&item.base_pcm, &item.cand_pcm)
            };
            let alpha_name = format!("{code_lo}_alpha.wav");
            let beta_name = format!("{code_lo}_beta.wav");
            write_wav_stereo_i16(&pack_dir.join(&alpha_name), alpha_pcm)?;
            write_wav_stereo_i16(&pack_dir.join(&beta_name), beta_pcm)?;

            let make_side = |is_cand: bool, wav_file: String| {
                let m = if is_cand { &item.report.candidate } else { &item.report.baseline };
                BlindSideTelemetry {
                    wav_file,
                    duration_s: m.duration_s,
                    peak_dbfs: m.peak_dbfs,
                    rms_l: m.rms_l,
                    rms_r: m.rms_r,
                    stereo_lr_diff_db: m.stereo_lr_diff_db,
                    hf_energy_ratio: m.hf_energy_ratio,
                    limited_frames: m.limited_frames,
                    max_simultaneous_voices: if is_cand {
                        item.report.max_simultaneous_voices
                    } else {
                        item.report.baseline_max_simultaneous_voices
                    },
                    barge_in_cut_ms: if is_cand && item.report.barge_ins > 0 {
                        Some(VOICE_FADE_S * 1000.0)
                    } else {
                        None
                    },
                    viseme_classes_active: if is_cand { item.report.viseme_classes_active } else { 0 },
                    viseme_frames_captured: if is_cand { item.report.viseme_frames_captured } else { 0 },
                    peak_jaw_open: if is_cand { item.report.peak_jaw_open } else { 0.0 },
                    peak_stress_beat: if is_cand { item.report.peak_stress_beat } else { 0.0 },
                }
            };

            let telem = BlindScenarioTelemetry {
                scenario: code_lo.clone(),
                title: item.report.title.clone(),
                duration_s: item.report.candidate.duration_s,
                alpha: make_side(candidate_is_alpha, alpha_name),
                beta: make_side(!candidate_is_alpha, beta_name),
            };
            std::fs::write(
                pack_dir.join(format!("{code_lo}_telemetry.json")),
                serde_json::to_string_pretty(&telem)?,
            )?;

            secret_entries.push(SecretScenarioEntry {
                scenario: code_lo,
                title: item.report.title.clone(),
                alpha: if candidate_is_alpha { "candidate" } else { "baseline" },
                beta: if candidate_is_alpha { "baseline" } else { "candidate" },
                candidate_backend: item.report.backend_used.clone(),
                candidate_avg_synth_ms: item.report.avg_synth_ms,
                candidate_avg_rtf: item.report.avg_rtf,
                lookahead_hits: item.report.lookahead_hits,
                bark_cache_hits: item.report.bark_cache_hits,
                barge_ins: item.report.barge_ins,
                max_simultaneous_voices: item.report.max_simultaneous_voices,
                viseme_classes_active: item.report.viseme_classes_active,
            });
            let _ = &item.viseme_records;
        }
        let secret_path = out_dir.join("secret_key.json");
        std::fs::write(
            &secret_path,
            serde_json::to_string_pretty(&SecretKeyManifest { seed, scenarios: secret_entries })?,
        )?;
        println!("=== Blinded Stereo Audio A/B Pack Ready ===");
        println!("Blind pack: {}", pack_dir.display());
        println!("Secret key: {}", secret_path.display());
    } else {
        let reports: Vec<&ScenarioReport> = rendered.iter().map(|r| &r.report).collect();
        let summary_path = out_dir.join("summary.json");
        std::fs::write(&summary_path, serde_json::to_string_pretty(&reports)?)?;
        println!("=== Earth Online NPC Voice A/B Audio Proof ===");
        println!("Output dir: {}", out_dir.display());
        for r in &reports {
            println!(
                "[{}] {} | backend={} | avg_synth={:.1}ms (RTF={:.3}) | lookahead_hits={} bark_hits={} barge_ins={} max_simul={} | cand_peak={:.1} dBFS lim={} visemes={} ({}/15 classes)",
                r.scenario,
                r.title,
                r.backend_used,
                r.avg_synth_ms,
                r.avg_rtf,
                r.lookahead_hits,
                r.bark_cache_hits,
                r.barge_ins,
                r.max_simultaneous_voices,
                r.candidate.peak_dbfs,
                r.candidate.limited_frames,
                r.viseme_frames_captured,
                r.viseme_classes_active
            );
        }
        println!("Summary JSON: {}", summary_path.display());
    }
    Ok(())
}
