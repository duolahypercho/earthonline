//! Audio Proof & Blind-Listening Demo for the Real-Time Spatialized Neural NPC Voice Engine.
//!
//! Renders matched stereo 48 kHz `.wav` clips plus JSON telemetry & 60 Hz viseme timelines
//! for 4 rich San Francisco street scenarios in BOTH:
//!   - **Baseline:** Current procedural `synth-npc-*` formants via `WorldCues` + `Bank::attach_procedural_cues()`.
//!   - **Candidate:** Real spoken spatialized NPC voices via `NpcVoiceRuntime` (with binaural ITD,
//!     inverse-distance rolloff, speaker head-orientation directional low-pass cone, 18-35 ms
//!     street-canyon early reflections, lookahead pre-buffer cache, max-3 concurrency cap,
//!     and 40 ms smooth barge-in interruption cuts).
//!
//! Scenarios:
//!   - `V1`: 2-NPC sidewalk cafe banter (4-turn A<->B) while listener walks 16 m -> 2 m -> 12 m
//!   - `V2`: Bump + heated argument + bystander witness gossip
//!   - `V3`: Sudden rain onset chatter & umbrella scramble (3 close + 1 far testing concurrency cap)
//!   - `V4`: Mid-sentence barge-in interruption (calm speech cut cleanly in 40 ms by startled exclamation)
//!
//! Usage:
//!   cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
//!       --out /tmp/eo-npc-voice-demo --backend auto

use anyhow::{Context, Result};
use eo_audio::bank::Bank;
use eo_audio::city::{CityInput, Director, Menu, Place, PlayerAudio, Weather};
use eo_audio::cues::{Cue, CueKind};
use eo_audio::npc_voice::{
    NpcVoiceConfig, NpcVoiceRuntime, SpeakerPose, SpeechVisemeFrame, SubmitOutcome,
    SynthesizedUtterance, VI_AA, VI_O, VI_PP, VI_SS, VOICE_SAMPLE_RATE, VoiceBackendKind,
    VoiceRequest, VoiceSpec, VoiceSynthesizer,
};
use eo_audio::{Cmd, Engine, Listener};
use serde::Serialize;
use std::collections::BTreeMap;
use std::f32::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
    lines_synthesized: usize,
    avg_synth_ms: f64,
    avg_rtf: f64,
    cache_hits: u64,
    lookahead_hits: u64,
    barge_ins: u64,
    evicted_lower_priority: u64,
    max_simultaneous_voices: usize,
    viseme_frames_captured: usize,
    peak_jaw_open: f32,
    peak_stress_beat: f32,
    viseme_dump_path: String,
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
    cfg: &NpcVoiceConfig,
    synth: &mut VoiceSynthesizer,
    out_dir: &Path,
) -> Result<ScenarioReport> {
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
        for (idx, line) in lines.iter().enumerate() {
            if !base_fired[idx] && t as f64 >= line.speak_at_s {
                base_fired[idx] = true;
                let actor = actors.iter().find(|a| a.citizen_id == line.citizen_id).unwrap();
                base_dir.cues.as_deref_mut().unwrap().push(Cue {
                    source: line.citizen_id,
                    kind: line.baseline_cue,
                    pos: actor.pos,
                    vel: actor.vel,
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
    write_wav_stereo_i16(&base_wav, &base_pcm)?;
    let base_limited = base_engine.stats.limited_frames.load(std::sync::atomic::Ordering::Relaxed);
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

        let poses: Vec<SpeakerPose> = actors
            .iter()
            .map(|a| SpeakerPose { citizen_id: a.citizen_id, pos: a.pos, vel: a.vel, yaw: a.yaw })
            .collect();
        rt.frame(&mut cand_engine, &listener, &poses, t64);
        max_simul = max_simul.max(rt.active_speaker_count());

        for actor in actors {
            if let Some(vf) = rt.active_viseme_frame(actor.citizen_id, t64) {
                peak_jaw = peak_jaw.max(vf.jaw_open);
                peak_stress = peak_stress.max(vf.stress_beat);
                record_viseme(&mut viseme_records, t, actor.citizen_id, vf);
            }
        }

        cand_off.render(&mut cand_pcm, FRAMES_PER_TICK);
    }

    let cand_wav = out_dir.join(format!("{code}_candidate.wav"));
    write_wav_stereo_i16(&cand_wav, &cand_pcm)?;
    let cand_limited = cand_engine.stats.limited_frames.load(std::sync::atomic::Ordering::Relaxed);
    let candidate_metrics = measure_stereo(&cand_pcm, &cand_wav, cand_limited);

    let viseme_path = out_dir.join(format!("{code}_visemes.json"));
    std::fs::write(&viseme_path, serde_json::to_string_pretty(&viseme_records)?)?;

    let st = rt.stats();
    let n_lines = lines.len().max(1);
    Ok(ScenarioReport {
        scenario: code.into(),
        title: title.into(),
        backend_used: backend_used.name().into(),
        baseline: baseline_metrics,
        candidate: candidate_metrics,
        lines_synthesized: lines.len(),
        avg_synth_ms: synth_ms_sum / n_lines as f64,
        avg_rtf: rtf_sum / n_lines as f64,
        cache_hits: st.cache_hits,
        lookahead_hits: st.lookahead_hits,
        barge_ins: st.barge_ins,
        evicted_lower_priority: st.evicted_lower_priority,
        max_simultaneous_voices: max_simul,
        viseme_frames_captured: viseme_records.len(),
        peak_jaw_open: peak_jaw,
        peak_stress_beat: peak_stress,
        viseme_dump_path: viseme_path.display().to_string(),
    })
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
    let mut reports = Vec::new();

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
                speak_at_s: 0.4,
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
                speak_at_s: 3.8,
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
                prebuffer_at_s: Some(4.4),
                speak_at_s: 7.5,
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
                prebuffer_at_s: Some(8.0),
                speak_at_s: 10.7,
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
        // Listener walks past along x = 0.0 from z = +16.0 -> +2.0 (at t=6.8s) -> -12.0 (at t=13.6s).
        let walk_listener = |t: f32| {
            let z = if t <= 6.8 {
                16.0 - (14.0 * (t / 6.8))
            } else {
                2.0 - (14.0 * ((t - 6.8) / 6.8).min(1.0))
            };
            Listener {
                pos: [0.0, 1.6, z],
                forward: [0.0, 0.0, -1.0],
                up: [0.0, 1.0, 0.0],
                vel: [0.0, 0.0, -2.06],
            }
        };
        reports.push(run_scenario(
            "V1",
            "Sidewalk cafe banter (A<->B) with listener walk-by 16m -> 2m -> 12m",
            14.0,
            0.72,
            &actors,
            &lines,
            &walk_listener,
            &cfg,
            &mut synth,
            &out_dir,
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
                pos: [-1.0, 1.6, -2.4],
                vel: [0.0; 3],
                yaw: 0.65,
            },
            ActorSpec {
                citizen_id: 202,
                voice: VoiceSpec {
                    citizen_id: 202,
                    persona_desc: "sharp defensive adult woman, energetic clear voice".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 1.06,
                    speaking_rate: 1.05,
                    expressiveness: 0.88,
                },
                pos: [0.9, 1.6, -2.2],
                vel: [0.0; 3],
                yaw: -0.55,
            },
            ActorSpec {
                citizen_id: 203,
                voice: VoiceSpec {
                    citizen_id: 203,
                    persona_desc: "expressive young woman, hushed curious gossip tone".into(),
                    gender: "female".into(),
                    age_band: "young".into(),
                    pitch_scale: 1.02,
                    speaking_rate: 1.00,
                    expressiveness: 0.78,
                },
                pos: [2.8, 1.6, -3.0],
                vel: [0.0; 3],
                yaw: -0.70,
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
                text: "Whoa, did you just see that guy slam right into her shoulder?",
                emotion: "amused",
                arousal: 0.58,
                anger: 0.05,
                valence: -0.15,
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
        reports.push(run_scenario(
            "V2",
            "Bump + heated argument + bystander witness gossip",
            11.0,
            0.85,
            &actors,
            &lines,
            &static_listener,
            &cfg,
            &mut synth,
            &out_dir,
        )?);
    }

    // --------------------------------------------------------- V3: Sudden Rain Onset & Umbrella Scramble (concurrency cap)
    if want("v3") {
        let actors = vec![
            ActorSpec {
                citizen_id: 301,
                voice: VoiceSpec::for_citizen(301),
                pos: [-2.8, 1.6, -3.2],
                vel: [-0.8, 0.0, 0.0],
                yaw: 0.45,
            },
            ActorSpec {
                citizen_id: 302,
                voice: VoiceSpec::for_citizen(302),
                pos: [0.2, 1.6, -2.5],
                vel: [0.0, 0.0, -0.5],
                yaw: 0.0,
            },
            ActorSpec {
                citizen_id: 303,
                voice: VoiceSpec::for_citizen(303),
                pos: [3.1, 1.6, -3.6],
                vel: [0.9, 0.0, 0.0],
                yaw: -0.5,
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
                speak_at_s: 0.30,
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
                speak_at_s: 0.75,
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
                speak_at_s: 1.25,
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
                speak_at_s: 1.35,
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
        reports.push(run_scenario(
            "V3",
            "Sudden rain onset chatter & umbrella scramble (max-3 cap)",
            5.5,
            0.78,
            &actors,
            &lines,
            &static_listener,
            &cfg,
            &mut synth,
            &out_dir,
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
                arousal: 0.96,
                anger: 0.55,
                valence: -0.70,
                exertion: 0.60,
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
        reports.push(run_scenario(
            "V4",
            "Mid-sentence barge-in interruption (40 ms smooth ramp cut)",
            4.5,
            0.65,
            &actors,
            &lines,
            &static_listener,
            &cfg,
            &mut synth,
            &out_dir,
        )?);
    }

    let summary_path = out_dir.join("summary.json");
    std::fs::write(&summary_path, serde_json::to_string_pretty(&reports)?)?;
    println!("=== Earth Online NPC Voice A/B Audio Proof ===");
    println!("Output dir: {}", out_dir.display());
    for r in &reports {
        println!(
            "[{}] {} | backend={} | avg_synth={:.1}ms (RTF={:.3}) | lookahead_hits={} barge_ins={} max_simul={} | cand_peak={:.1} dBFS visemes={}",
            r.scenario,
            r.title,
            r.backend_used,
            r.avg_synth_ms,
            r.avg_rtf,
            r.lookahead_hits,
            r.barge_ins,
            r.max_simultaneous_voices,
            r.candidate.peak_dbfs,
            r.viseme_frames_captured
        );
    }
    println!("Summary JSON: {}", summary_path.display());
    Ok(())
}
