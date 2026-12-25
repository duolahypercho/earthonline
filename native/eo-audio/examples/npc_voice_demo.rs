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
//!
//! Live CPU Qwen3 LLM -> MLX Qwen3-TTS end-to-end showcase mode (scenes L1..L5):
//!   EO_NPC_TTS_USE_UV=1 EO_NPC_LLM_URL=http://127.0.0.1:8088/v1/chat/completions \
//!   cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
//!       --live-llm-showcase --out /tmp/live_qwen3_r1

use anyhow::{Context, Result, bail};
use eo_audio::bank::Bank;
use eo_audio::city::{CityInput, Director, Menu, Place, PlayerAudio, Weather};
use eo_audio::cues::{Cue, CueKind};
use eo_audio::npc_voice::{
    NpcVoiceConfig, NpcVoiceRuntime, SpeakerPose, SpeechVisemeFrame, SubmitOutcome,
    SynthesizedUtterance, VI_AA, VI_O, VI_PP, VI_SS, VISEME_COUNT, VOICE_FADE_S,
    VOICE_SAMPLE_RATE, VoiceBackendKind, VoiceRequest, VoiceSpec, VoiceSynthesizer,
};
use eo_audio::{Cmd, Engine, Listener};
use serde::{Deserialize, Serialize};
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

#[derive(Clone)]
struct LiveScriptLine {
    id: u64,
    citizen_id: u32,
    speaker_role: &'static str,
    min_speak_at_s: f64,
    gap_after_prev_s: f64,
    fallback_text: &'static str,
    emotion: &'static str,
    situation: &'static str,
    goal: &'static str,
    require_911: bool,
    arousal: f32,
    anger: f32,
    valence: f32,
    exertion: f32,
    priority: u8,
    interrupt: bool,
}

#[derive(Deserialize, Clone, Debug)]
struct WorkerTelemetryEntry {
    id: u64,
    #[serde(default)]
    backend: String,
    #[serde(default)]
    tts_synth_ms: f64,
    #[serde(default)]
    synth_ms: f64,
    #[serde(default)]
    total_ms: f64,
    #[serde(default)]
    rtf: f64,
    #[serde(default)]
    llm_used: bool,
    #[serde(default)]
    llm_ms: f64,
    #[serde(default)]
    llm_model: String,
    #[serde(default)]
    llm_text: Option<String>,
    #[serde(default)]
    llm_tok_s: f64,
    #[serde(default)]
    llm_prompt_tokens: u64,
    #[serde(default)]
    llm_completion_tokens: u64,
    #[serde(default)]
    llm_error: Option<String>,
}

#[derive(Serialize)]
struct LiveLineReport {
    id: u64,
    citizen_id: u32,
    speaker_role: String,
    emotion: String,
    speak_at_s: f64,
    clip_duration_s: f32,
    fallback_line: String,
    llm_line: Option<String>,
    spoken_text: String,
    word_count: usize,
    llm_used: bool,
    llm_model: String,
    llm_ms: f64,
    llm_tok_s: f64,
    llm_prompt_tokens: u64,
    llm_completion_tokens: u64,
    llm_error: Option<String>,
    tts_backend: String,
    tts_synth_ms: f64,
    rtf: f64,
    total_ms: f64,
    require_911: bool,
    articulation_911_clean: bool,
    zero_think_tags: bool,
}

#[derive(Serialize)]
struct LiveSceneReport {
    scene_id: String,
    title: String,
    location: String,
    wav_path: String,
    duration_s: f32,
    peak_dbfs: f32,
    rms_l_dbfs: f32,
    rms_r_dbfs: f32,
    rms_dbfs: f32,
    stereo_lr_diff_db: f32,
    limited_frames: u64,
    max_simultaneous_voices: usize,
    viseme_classes_active: usize,
    viseme_frames_captured: usize,
    all_lines_llm_used: bool,
    all_lines_mlx_tts: bool,
    zero_think_tags: bool,
    articulation_911_clean: bool,
    avg_llm_ms: f64,
    avg_llm_tok_s: f64,
    avg_tts_synth_ms: f64,
    avg_rtf: f64,
    lines: Vec<LiveLineReport>,
}

#[derive(Serialize)]
struct LiveShowcaseReport {
    llm_url: String,
    llm_model: String,
    tts_backend: String,
    total_scenes: usize,
    total_lines: usize,
    llm_used_count: usize,
    mlx_tts_count: usize,
    all_llm_used: bool,
    all_mlx_tts: bool,
    zero_think_tags_ok: bool,
    articulation_911_ok: bool,
    avg_llm_ms: f64,
    min_llm_ms: f64,
    max_llm_ms: f64,
    avg_llm_tok_s: f64,
    avg_tts_synth_ms: f64,
    avg_rtf: f64,
    avg_total_ms: f64,
    scenes: Vec<LiveSceneReport>,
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

fn rms_to_dbfs(rms: f32) -> f32 {
    if rms > 1e-6 { 20.0 * rms.log10() } else { -120.0 }
}

fn has_raw_911_digits(text: &str) -> bool {
    let bytes = text.as_bytes();
    for i in 0..bytes.len() {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if !prev_ok {
            continue;
        }
        if bytes[i..].starts_with(b"911") {
            let end = i + 3;
            if end == bytes.len() || !bytes[end].is_ascii_alphanumeric() {
                return true;
            }
        }
        if bytes[i..].starts_with(b"9-1-1") {
            let end = i + 5;
            if end == bytes.len() || !bytes[end].is_ascii_alphanumeric() {
                return true;
            }
        }
    }
    false
}

fn check_zero_think_tags(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    !low.contains("<think") && !low.contains("</think")
}

fn load_worker_telemetry(path: &Path) -> BTreeMap<u64, WorkerTelemetryEntry> {
    let mut map = BTreeMap::new();
    let Ok(raw) = std::fs::read_to_string(path) else {
        return map;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<WorkerTelemetryEntry>(trimmed) {
            map.insert(entry.id, entry);
        }
    }
    map
}

fn run_live_llm_scene(
    scene_id: &str,
    title: &str,
    location: &str,
    street_density: f32,
    actors: &[ActorSpec],
    lines: &[LiveScriptLine],
    listener_fn: &dyn Fn(f32) -> Listener,
    poses_fn: &dyn Fn(f32, &[ActorSpec], &[f32]) -> Vec<SpeakerPose>,
    cfg: &NpcVoiceConfig,
    synth: &mut VoiceSynthesizer,
    telemetry_path: &Path,
    out_dir: &Path,
) -> Result<LiveSceneReport> {
    let mut scheduled: Vec<(f64, &LiveScriptLine, SynthesizedUtterance)> = Vec::with_capacity(lines.len());
    let mut prev_spoken: Option<String> = None;
    let mut prev_citizen_id: Option<u32> = None;
    let mut prev_end_s = 0.0f64;
    let mut used_openers: Vec<String> = Vec::new();
    let mut used_phrases: Vec<String> = Vec::new();
    let pass_prev_line = matches!(scene_id, "L1" | "L2" | "L5");
    const TRACKED_OPENERS: &[&str] = &[
        "hey", "whoa", "man", "wait", "look", "listen", "back", "get", "stop",
        "watch", "don't", "okay", "good", "morning", "afternoon", "right",
        "yeah", "totally", "haha", "well", "break",
    ];
    const TRACKED_PHRASES: &[&str] = &[
        "right now",
        "back off",
        "watch where",
        "into me",
        "hands off",
        "fog rolls",
        "fog returns",
    ];

    for line in lines {
        let actor = actors.iter().find(|a| a.citizen_id == line.citizen_id).unwrap();
        let speak_at_s = if scheduled.is_empty() {
            line.min_speak_at_s
        } else {
            line.min_speak_at_s.max(prev_end_s + line.gap_after_prev_s)
        };
        let must_reply = line.id == 95005;
        let slm_ctx = serde_json::json!({
            "scene_id": scene_id,
            "scene": title,
            "location": location,
            "speaker_role": line.speaker_role,
            "persona": actor.voice.persona_desc,
            "emotion": line.emotion,
            "situation": line.situation,
            "goal": line.goal,
            "previous_line": if pass_prev_line && prev_citizen_id != Some(line.citizen_id) { prev_spoken.clone() } else { None },
            "must_reply": must_reply,
            "avoid_openers": used_openers,
            "avoid_phrases": used_phrases,
            "require_911": line.require_911,
        });
        let req = VoiceRequest {
            utterance_id: line.id,
            citizen_id: line.citizen_id,
            text: line.fallback_text.into(),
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
            lookahead_prebuffer: false,
            interrupt_speaker: line.interrupt,
            sim_time_s: speak_at_s,
            slm_context_json: Some(slm_ctx.to_string()),
        };
        let utt = synth.synthesize(&req);
        let low_spoken = utt.spoken_text.to_ascii_lowercase();
        if let Some(first_raw) = low_spoken.split_whitespace().next() {
            let opener: String = first_raw
                .chars()
                .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
                .collect();
            if TRACKED_OPENERS.contains(&opener.as_str()) && !used_openers.contains(&opener) {
                used_openers.push(opener);
            }
        }
        for &phrase in TRACKED_PHRASES {
            if low_spoken.contains(phrase) && !used_phrases.iter().any(|p| p == phrase) {
                used_phrases.push(phrase.to_string());
            }
        }
        prev_end_s = speak_at_s + utt.duration_s as f64;
        prev_spoken = Some(utt.spoken_text.clone());
        prev_citizen_id = Some(line.citizen_id);
        scheduled.push((speak_at_s, line, utt));
    }

    let duration_s = (prev_end_s as f32 + 0.90).max(5.0);
    let ticks = (duration_s * FPS as f32).ceil() as usize;
    let turn_starts: Vec<f32> = scheduled.iter().map(|(s, _, _)| *s as f32).collect();

    let mut rt_cfg = cfg.clone();
    rt_cfg.enabled = true;
    rt_cfg.street_density = street_density;
    let (mut engine, mut offline) = Engine::offline(Arc::new(Bank::empty()), RATE);
    let mut rt = NpcVoiceRuntime::new(NpcVoiceConfig {
        backend: VoiceBackendKind::PureRustFallback,
        ..rt_cfg
    });
    let mut pcm = Vec::with_capacity(ticks * FRAMES_PER_TICK * 2);
    let mut fired = vec![false; scheduled.len()];
    let mut max_simul = 0usize;
    let mut viseme_seen = [false; VISEME_COUNT];
    let mut viseme_frames = 0usize;

    for tick in 0..ticks {
        let t = tick as f32 * DT;
        let t64 = tick as f64 * DT as f64;
        let listener = listener_fn(t);
        engine.send(Cmd::Listener(listener));

        for (idx, (speak_at_s, line, utt)) in scheduled.iter().enumerate() {
            if !fired[idx] && t64 >= *speak_at_s {
                fired[idx] = true;
                let actor = actors.iter().find(|a| a.citizen_id == line.citizen_id).unwrap();
                let play_req = VoiceRequest {
                    utterance_id: line.id,
                    citizen_id: line.citizen_id,
                    text: utt.spoken_text.clone(),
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
                    lookahead_prebuffer: false,
                    interrupt_speaker: line.interrupt,
                    sim_time_s: t64,
                    slm_context_json: None,
                };
                rt.inject_cached(&play_req, utt.clone(), false);
                let _ = rt.submit(play_req, listener.pos);
            }
        }

        let poses = poses_fn(t, actors, &turn_starts);
        rt.frame(&mut engine, &listener, &poses, t64);
        max_simul = max_simul.max(rt.active_speaker_count());

        for actor in actors {
            if let Some(vf) = rt.active_viseme_frame(actor.citizen_id, t64) {
                viseme_frames += 1;
                for (k, &w) in vf.visemes.iter().enumerate() {
                    if w > 0.15 {
                        viseme_seen[k] = true;
                    }
                }
            }
        }

        offline.render(&mut pcm, FRAMES_PER_TICK);
    }

    let wav_path = out_dir.join(format!("{scene_id}_live.wav"));
    write_wav_stereo_i16(&wav_path, &pcm)?;
    let limited_frames = engine.stats.limited_frames.load(Ordering::Relaxed);
    let metrics = measure_stereo(&pcm, &wav_path, limited_frames);
    let rms_combined = ((metrics.rms_l * metrics.rms_l + metrics.rms_r * metrics.rms_r) * 0.5).sqrt();

    let telemetry_map = load_worker_telemetry(telemetry_path);
    let mut line_reports = Vec::with_capacity(scheduled.len());
    for (speak_at_s, line, utt) in &scheduled {
        let telem = telemetry_map.get(&line.id);
        let llm_used = telem.map(|t| t.llm_used).unwrap_or(false);
        let llm_ms = telem.map(|t| t.llm_ms).unwrap_or(0.0);
        let llm_tok_s = telem.map(|t| t.llm_tok_s).unwrap_or(0.0);
        let llm_model = telem.map(|t| t.llm_model.clone()).unwrap_or_default();
        let llm_line = telem.and_then(|t| t.llm_text.clone());
        let llm_prompt_tokens = telem.map(|t| t.llm_prompt_tokens).unwrap_or(0);
        let llm_completion_tokens = telem.map(|t| t.llm_completion_tokens).unwrap_or(0);
        let llm_error = telem.and_then(|t| t.llm_error.clone());
        let tts_backend = telem
            .map(|t| t.backend.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| utt.backend_used.name().to_string());
        let tts_synth_ms = telem
            .map(|t| if t.tts_synth_ms > 0.0 { t.tts_synth_ms } else { t.synth_ms })
            .filter(|&v| v > 0.0)
            .unwrap_or(utt.synth_ms);
        let total_ms = telem
            .map(|t| t.total_ms)
            .filter(|&v| v > 0.0)
            .unwrap_or(llm_ms + tts_synth_ms);
        let rtf = telem.map(|t| t.rtf).filter(|&v| v > 0.0).unwrap_or(utt.rtf);

        let spoken_text = utt.spoken_text.clone();
        let zero_think = check_zero_think_tags(&spoken_text)
            && llm_line.as_deref().is_none_or(check_zero_think_tags);
        let no_raw_911 = !has_raw_911_digits(&spoken_text)
            && llm_line.as_deref().is_none_or(|s| !has_raw_911_digits(s));
        let articulated_911 = !line.require_911
            || spoken_text.to_ascii_lowercase().contains("nine-one-one");
        let articulation_911_clean = no_raw_911 && articulated_911;

        line_reports.push(LiveLineReport {
            id: line.id,
            citizen_id: line.citizen_id,
            speaker_role: line.speaker_role.into(),
            emotion: line.emotion.into(),
            speak_at_s: (*speak_at_s * 1000.0).round() / 1000.0,
            clip_duration_s: (utt.duration_s * 1000.0).round() / 1000.0,
            fallback_line: line.fallback_text.into(),
            llm_line,
            spoken_text: spoken_text.clone(),
            word_count: spoken_text.split_whitespace().count(),
            llm_used,
            llm_model,
            llm_ms,
            llm_tok_s,
            llm_prompt_tokens,
            llm_completion_tokens,
            llm_error,
            tts_backend,
            tts_synth_ms,
            rtf,
            total_ms,
            require_911: line.require_911,
            articulation_911_clean,
            zero_think_tags: zero_think,
        });
    }

    let n = line_reports.len().max(1) as f64;
    let avg_llm_ms = line_reports.iter().map(|l| l.llm_ms).sum::<f64>() / n;
    let avg_llm_tok_s = line_reports.iter().map(|l| l.llm_tok_s).sum::<f64>() / n;
    let avg_tts_synth_ms = line_reports.iter().map(|l| l.tts_synth_ms).sum::<f64>() / n;
    let avg_rtf = line_reports.iter().map(|l| l.rtf).sum::<f64>() / n;
    let all_lines_llm_used = line_reports.iter().all(|l| l.llm_used);
    let all_lines_mlx_tts = line_reports.iter().all(|l| l.tts_backend == "mlx_qwen3_tts");
    let zero_think_tags = line_reports.iter().all(|l| l.zero_think_tags);
    let articulation_911_clean = line_reports.iter().all(|l| l.articulation_911_clean);

    Ok(LiveSceneReport {
        scene_id: scene_id.into(),
        title: title.into(),
        location: location.into(),
        wav_path: wav_path.display().to_string(),
        duration_s: metrics.duration_s,
        peak_dbfs: metrics.peak_dbfs,
        rms_l_dbfs: rms_to_dbfs(metrics.rms_l),
        rms_r_dbfs: rms_to_dbfs(metrics.rms_r),
        rms_dbfs: rms_to_dbfs(rms_combined),
        stereo_lr_diff_db: metrics.stereo_lr_diff_db,
        limited_frames,
        max_simultaneous_voices: max_simul,
        viseme_classes_active: viseme_seen.iter().filter(|&&b| b).count(),
        viseme_frames_captured: viseme_frames,
        all_lines_llm_used,
        all_lines_mlx_tts,
        zero_think_tags,
        articulation_911_clean,
        avg_llm_ms: (avg_llm_ms * 100.0).round() / 100.0,
        avg_llm_tok_s: (avg_llm_tok_s * 100.0).round() / 100.0,
        avg_tts_synth_ms: (avg_tts_synth_ms * 100.0).round() / 100.0,
        avg_rtf: (avg_rtf * 10000.0).round() / 10000.0,
        lines: line_reports,
    })
}

fn run_live_llm_showcase(out_dir: &Path, backend: VoiceBackendKind, llm_url_arg: Option<String>, filter: &str) -> Result<()> {
    let llm_url = llm_url_arg
        .or_else(|| std::env::var("EO_NPC_LLM_URL").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .context("EO_NPC_LLM_URL (or --llm-url) must be set for --live-llm-showcase")?;

    let telemetry_path = out_dir.join("worker_telemetry.jsonl");
    let _ = std::fs::remove_file(&telemetry_path);

    // Single-threaded setup before spawning the persistent Python neural TTS worker.
    unsafe {
        std::env::set_var("EO_NPC_VOICE_TELEMETRY_LOG", &telemetry_path);
        std::env::set_var("EO_NPC_LLM_URL", &llm_url);
        if std::env::var("EO_NPC_LLM_TIMEOUT").is_err() {
            std::env::set_var("EO_NPC_LLM_TIMEOUT", "10.0");
        }
        if std::env::var("EO_NPC_TTS_PYTHON").is_err() && std::env::var("EO_NPC_TTS_USE_UV").is_err() {
            let py_has_mlx = std::process::Command::new("python3")
                .args(["-c", "import mlx_audio"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            if !py_has_mlx {
                let has_uv = std::process::Command::new("uv")
                    .arg("--version")
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success());
                if has_uv {
                    std::env::set_var("EO_NPC_TTS_USE_UV", "1");
                }
            }
        }
    }

    let cfg = NpcVoiceConfig {
        enabled: true,
        backend,
        llm_url: Some(llm_url.clone()),
        ..Default::default()
    };
    let mut synth = VoiceSynthesizer::new(&cfg);
    let want = |code: &str| filter == "all" || filter.split(',').any(|s| s.trim() == code.to_ascii_lowercase());
    let mut scenes: Vec<LiveSceneReport> = Vec::new();

    let static_listener = |_t: f32| Listener {
        pos: [0.0, 1.6, 0.0],
        forward: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
        vel: [0.0; 3],
    };

    // --------------------------------------------------------- L1: Player Greets Sidewalk Stranger
    if want("l1") {
        let actors = vec![
            ActorSpec {
                citizen_id: 9101,
                voice: VoiceSpec {
                    citizen_id: 9101,
                    persona_desc: "twenty-eight-year-old woman, steady warm mid-range alto voice, natural relaxed San Francisco tone".into(),
                    gender: "female".into(),
                    age_band: "young".into(),
                    pitch_scale: 1.01,
                    speaking_rate: 1.01,
                    expressiveness: 0.78,
                },
                pos: [-1.15, 1.6, -2.15],
                vel: [0.0; 3],
                yaw: 0.35,
            },
            ActorSpec {
                citizen_id: 9102,
                voice: VoiceSpec {
                    citizen_id: 9102,
                    persona_desc: "forty-five-year-old man walking a dog, cheerful warm conversational baritone voice".into(),
                    gender: "male".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.94,
                    speaking_rate: 0.98,
                    expressiveness: 0.74,
                },
                pos: [2.85, 1.6, -2.55],
                vel: [-0.45, 0.0, 0.0],
                yaw: -0.65,
            },
        ];
        let lines = vec![
            LiveScriptLine {
                id: 91001,
                citizen_id: 9101,
                speaker_role: "Sidewalk stranger holding fresh coffee",
                min_speak_at_s: 0.25,
                gap_after_prev_s: 0.0,
                fallback_text: "Morning! Feels great out here before the fog rolls back in.",
                emotion: "warm",
                situation: "A friendly pedestrian smiled and said good morning on Valencia Street.",
                goal: "Morning! Feels awesome out here while the sun's still shining.",
                require_911: false,
                arousal: 0.45,
                anger: 0.0,
                valence: 0.80,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
            },
            LiveScriptLine {
                id: 91002,
                citizen_id: 9102,
                speaker_role: "Passing neighbor walking a dog",
                min_speak_at_s: 3.10,
                gap_after_prev_s: 0.35,
                fallback_text: "Right? Even my dog didn't want to head back inside today.",
                emotion: "amused",
                situation: "A passing neighbor walking a dog overhears the cheerful morning greeting.",
                goal: "Totally, even my dog practically dragged me out the front door today!",
                require_911: false,
                arousal: 0.48,
                anger: 0.0,
                valence: 0.82,
                exertion: 0.05,
                priority: 4,
                interrupt: false,
            },
            LiveScriptLine {
                id: 91003,
                citizen_id: 9101,
                speaker_role: "Sidewalk stranger holding fresh coffee",
                min_speak_at_s: 6.20,
                gap_after_prev_s: 0.35,
                fallback_text: "Enjoy the sunshine, hope you both have a great rest of your day!",
                emotion: "warm",
                situation: "The local smiles warmly before heading down the block.",
                goal: "Enjoy the walk, hope you two have a great rest of the morning!",
                require_911: false,
                arousal: 0.45,
                anger: 0.0,
                valence: 0.85,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
            },
        ];
        let walk_up_listener = |t: f32| {
            let z = (1.6 - 0.50 * t).clamp(0.0, 1.6);
            Listener {
                pos: [0.0, 1.6, z],
                forward: [0.0, 0.0, -1.0],
                up: [0.0, 1.0, 0.0],
                vel: if z > 0.0 { [0.0, 0.0, -0.50] } else { [0.0; 3] },
            }
        };
        let greet_poses = |t: f32, actors: &[ActorSpec], turn_starts: &[f32]| -> Vec<SpeakerPose> {
            let t_pass = turn_starts.get(1).copied().unwrap_or(3.1) - 0.45;
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    let mut vel = [0.0; 3];
                    let mut yaw = a.yaw;
                    if a.citizen_id == 9102 {
                        // Dog-walker sweeps smoothly Right (+5.4 m) -> Center -> Left (-3.6 m) while chiming in.
                        let dt = (t - t_pass).max(0.0);
                        let x = (5.4 - 2.15 * dt).clamp(-3.6, 5.4);
                        pos = [x, 1.6, -2.25];
                        vel = if t >= t_pass && x > -3.6 { [-2.15, 0.0, 0.0] } else { [0.0; 3] };
                        yaw = if x > 0.0 { -0.95 } else { -1.45 };
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel, yaw }
                })
                .collect()
        };
        scenes.push(run_live_llm_scene(
            "L1",
            "Player Greets Sidewalk Stranger",
            "Valencia Street morning sidewalk, San Francisco",
            0.70,
            &actors,
            &lines,
            &walk_up_listener,
            &greet_poses,
            &cfg,
            &mut synth,
            &telemetry_path,
            out_dir,
        )?);
    }

    // --------------------------------------------------------- L2: Escalating Shove Confrontation
    if want("l2") {
        let actors = vec![
            ActorSpec {
                citizen_id: 9201,
                voice: VoiceSpec {
                    citizen_id: 9201,
                    persona_desc: "thirty-year-old man, steady clear smooth mid-tenor voice, crisp San Francisco diction".into(),
                    gender: "male".into(),
                    age_band: "adult".into(),
                    pitch_scale: 1.00,
                    speaking_rate: 1.06,
                    expressiveness: 0.86,
                },
                pos: [-1.60, 1.6, -2.1],
                vel: [0.0; 3],
                yaw: 0.85,
            },
            ActorSpec {
                citizen_id: 9202,
                voice: VoiceSpec {
                    citizen_id: 9202,
                    persona_desc: "forty-eight-year-old man, deep low bass-baritone voice, heavy gruff confrontational rumble".into(),
                    gender: "male".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.87,
                    speaking_rate: 1.04,
                    expressiveness: 0.88,
                },
                pos: [1.60, 1.6, -2.0],
                vel: [0.0; 3],
                yaw: -0.82,
            },
            ActorSpec {
                citizen_id: 9203,
                voice: VoiceSpec {
                    citizen_id: 9203,
                    persona_desc: "fifty-year-old woman, strong authoritative contralto street voice".into(),
                    gender: "female".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.94,
                    speaking_rate: 1.04,
                    expressiveness: 0.88,
                },
                pos: [-3.0, 1.6, -2.5],
                vel: [0.0; 3],
                yaw: 0.95,
            },
        ];
        let lines = vec![
            LiveScriptLine {
                id: 92001,
                citizen_id: 9201,
                speaker_role: "Pedestrian bumped hard on the shoulder",
                min_speak_at_s: 0.20,
                gap_after_prev_s: 0.0,
                fallback_text: "Hey! Watch where you're going, man!",
                emotion: "startled",
                situation: "Someone slammed hard into the pedestrian's shoulder on a crowded sidewalk.",
                goal: "Whoa, watch where you're walking, you slammed right into my shoulder!",
                require_911: false,
                arousal: 0.78,
                anger: 0.58,
                valence: -0.70,
                exertion: 0.20,
                priority: 6,
                interrupt: false,
            },
            LiveScriptLine {
                id: 92002,
                citizen_id: 9201,
                speaker_role: "Furious pedestrian shoved a second time",
                min_speak_at_s: 2.20,
                gap_after_prev_s: 0.55,
                fallback_text: "Don't touch me again, back off!",
                emotion: "shove_furious",
                situation: "Instead of apologizing, the stranger shoved the pedestrian hard in the chest.",
                goal: "Hands off me! Shove me one more time and we're gonna have a real problem!",
                require_911: false,
                arousal: 0.88,
                anger: 0.85,
                valence: -0.90,
                exertion: 0.30,
                priority: 6,
                interrupt: false,
            },
            LiveScriptLine {
                id: 92003,
                citizen_id: 9202,
                speaker_role: "Aggressive confrontational man squaring up",
                min_speak_at_s: 4.80,
                gap_after_prev_s: 0.25,
                fallback_text: "Get out of my face! You stepped right in my path!",
                emotion: "brawl_aggressive",
                situation: "The aggressive man steps chest-to-chest ready to fight after the mutual shove.",
                goal: "You stepped straight in my path, buddy, watch your mouth!",
                require_911: false,
                arousal: 0.95,
                anger: 0.94,
                valence: -0.92,
                exertion: 0.55,
                priority: 7,
                interrupt: false,
            },
            LiveScriptLine {
                id: 92004,
                citizen_id: 9203,
                speaker_role: "Alarmed nearby bystander intervening",
                min_speak_at_s: 7.50,
                gap_after_prev_s: 0.30,
                fallback_text: "Whoa, break it up! Both of you, knock it off!",
                emotion: "panicked",
                situation: "Two angry men are about to throw punches right on the Powell Street sidewalk.",
                goal: "Knock it off, both of you, step back before someone gets hurt!",
                require_911: false,
                arousal: 0.90,
                anger: 0.35,
                valence: -0.75,
                exertion: 0.35,
                priority: 6,
                interrupt: false,
            },
        ];
        let brawl_poses = |t: f32, actors: &[ActorSpec], turn_starts: &[f32]| -> Vec<SpeakerPose> {
            let t_clash = turn_starts.get(2).copied().unwrap_or(4.5) - 0.3;
            let clash = ((t - t_clash) / 0.9).clamp(0.0, 1.0);
            let s = clash * clash * (3.0 - 2.0 * clash);
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    if a.citizen_id == 9201 {
                        pos[0] += 0.55 * s;
                    } else if a.citizen_id == 9202 {
                        pos[0] -= 0.55 * s;
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel: a.vel, yaw: a.yaw }
                })
                .collect()
        };
        scenes.push(run_live_llm_scene(
            "L2",
            "Escalating Shove Confrontation",
            "Downtown San Francisco sidewalk near Powell Street",
            0.85,
            &actors,
            &lines,
            &static_listener,
            &brawl_poses,
            &cfg,
            &mut synth,
            &telemetry_path,
            out_dir,
        )?);
    }

    // --------------------------------------------------------- L3: Occupied Carjacking + Witness 911
    if want("l3") {
        let actors = vec![
            ActorSpec {
                citizen_id: 9301,
                voice: VoiceSpec {
                    citizen_id: 9301,
                    persona_desc: "thirty-five-year-old man, strong resonant deep baritone voice, clear crisp enunciation and forceful male projection".into(),
                    gender: "male".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.95,
                    speaking_rate: 1.02,
                    expressiveness: 0.92,
                },
                pos: [-1.95, 1.4, -2.0],
                vel: [0.0; 3],
                yaw: 0.45,
            },
            ActorSpec {
                citizen_id: 9302,
                voice: VoiceSpec {
                    citizen_id: 9302,
                    persona_desc: "twenty-two-year-old young woman, bright high soprano voice, sharp panicked female crisis tone".into(),
                    gender: "female".into(),
                    age_band: "young".into(),
                    pitch_scale: 1.08,
                    speaking_rate: 1.12,
                    expressiveness: 0.94,
                },
                pos: [2.05, 1.4, -2.1],
                vel: [0.0; 3],
                yaw: -0.50,
            },
            ActorSpec {
                citizen_id: 9303,
                voice: VoiceSpec {
                    citizen_id: 9303,
                    persona_desc: "fifty-two-year-old woman, mature deep husky contralto voice, urgent alarmed emergency phone call".into(),
                    gender: "female".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.93,
                    speaking_rate: 1.10,
                    expressiveness: 0.88,
                },
                pos: [-4.6, 1.6, -4.4],
                vel: [0.0; 3],
                yaw: 0.85,
            },
        ];
        let lines = vec![
            LiveScriptLine {
                id: 93001,
                citizen_id: 9301,
                speaker_role: "Driver fighting off a carjacker at the driver door",
                min_speak_at_s: 0.20,
                gap_after_prev_s: 0.0,
                fallback_text: "Get off me! Let go of my steering wheel!",
                emotion: "carjack_panic",
                situation: "A carjacker yanked the driver's door open at a red light and is grabbing at the steering wheel.",
                goal: "Get your hands off me! Let go of my steering wheel!",
                require_911: false,
                arousal: 0.95,
                anger: 0.75,
                valence: -0.92,
                exertion: 0.70,
                priority: 7,
                interrupt: false,
            },
            LiveScriptLine {
                id: 93002,
                citizen_id: 9302,
                speaker_role: "Passenger bailing out the opposite door and sprinting",
                min_speak_at_s: 2.35,
                gap_after_prev_s: 0.20,
                fallback_text: "Get out of the car! Run, hurry, move!",
                emotion: "carjack_panic",
                situation: "The passenger throws open the opposite door and sprints away from the carjacking.",
                goal: "Jump out the door! Run, get away from the car!",
                require_911: false,
                arousal: 0.94,
                anger: 0.15,
                valence: -0.95,
                exertion: 0.70,
                priority: 7,
                interrupt: false,
            },
            LiveScriptLine {
                id: 93003,
                citizen_id: 9301,
                speaker_role: "Driver thrown onto the street yelling for help",
                min_speak_at_s: 4.80,
                gap_after_prev_s: 0.25,
                fallback_text: "Somebody help! He's stealing my car!",
                emotion: "carjack_panic",
                situation: "The driver was yanked onto the street as the thief jumps into the driver seat.",
                goal: "Somebody stop him! Help, he's taking off with my car!",
                require_911: false,
                arousal: 0.95,
                anger: 0.75,
                valence: -0.95,
                exertion: 0.70,
                priority: 6,
                interrupt: false,
            },
            LiveScriptLine {
                id: 93004,
                citizen_id: 9303,
                speaker_role: "Peripheral witness across Market Street calling 911",
                min_speak_at_s: 7.10,
                gap_after_prev_s: 0.30,
                fallback_text: "911! Please hurry, someone just carjacked a driver on Market Street!",
                emotion: "panicked",
                situation: "A terrified witness across Market Street is on the phone with emergency dispatch watching the carjacking.",
                goal: "911, please send police fast, someone just carjacked a driver on Market Street!",
                require_911: true,
                arousal: 0.92,
                anger: 0.0,
                valence: -0.85,
                exertion: 0.40,
                priority: 6,
                interrupt: false,
            },
        ];
        let carjack_poses = |t: f32, actors: &[ActorSpec], turn_starts: &[f32]| -> Vec<SpeakerPose> {
            let t_bail = turn_starts.get(1).copied().unwrap_or(2.35);
            let t_yank = turn_starts.get(2).copied().unwrap_or(4.80) - 0.3;
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    let mut vel = [0.0; 3];
                    let mut yaw = a.yaw;
                    if a.citizen_id == 9302 && t >= t_bail {
                        let dt = (t - t_bail).min(2.6);
                        pos = [2.05 + 1.85 * dt, 1.6, -2.1 - 0.50 * dt];
                        vel = if dt < 2.6 { [1.85, 0.0, -0.50] } else { [0.0; 3] };
                        yaw = -0.35;
                    } else if a.citizen_id == 9301 && t >= t_yank {
                        let u = ((t - t_yank) / 0.65).clamp(0.0, 1.0);
                        pos = [-1.95 - 0.55 * u, 1.45, -2.0 - 0.15 * u];
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel, yaw }
                })
                .collect()
        };
        scenes.push(run_live_llm_scene(
            "L3",
            "Occupied Carjacking + Witness 911",
            "Market Street intersection, San Francisco",
            0.88,
            &actors,
            &lines,
            &static_listener,
            &carjack_poses,
            &cfg,
            &mut synth,
            &telemetry_path,
            out_dir,
        )?);
    }

    // --------------------------------------------------------- L4: Bay Market Store Robbery + Covert 911 Whisper
    if want("l4") {
        let actors = vec![
            ActorSpec {
                citizen_id: 9401,
                voice: VoiceSpec {
                    citizen_id: 9401,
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
                citizen_id: 9402,
                voice: VoiceSpec {
                    citizen_id: 9402,
                    persona_desc: "frightened adult woman shopper ducking low behind grocery shelves, tense hushed urgent voice".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 1.01,
                    speaking_rate: 1.08,
                    expressiveness: 0.88,
                },
                pos: [2.85, 1.45, -2.75],
                vel: [0.0; 3],
                yaw: -0.45,
            },
            ActorSpec {
                citizen_id: 9403,
                voice: VoiceSpec {
                    citizen_id: 9403,
                    persona_desc: "soft-spoken adult woman hiding in back aisle, quiet breathless stealth whisper".into(),
                    gender: "female".into(),
                    age_band: "adult".into(),
                    pitch_scale: 0.97,
                    speaking_rate: 1.06,
                    expressiveness: 0.84,
                },
                pos: [1.65, 1.25, -1.45],
                vel: [0.0; 3],
                yaw: -0.35,
            },
        ];
        let lines = vec![
            LiveScriptLine {
                id: 94001,
                citizen_id: 9401,
                speaker_role: "Terrified Bay Market cashier complying at register",
                min_speak_at_s: 0.20,
                gap_after_prev_s: 0.0,
                fallback_text: "Okay, hands up, I'm opening the register, just stay calm!",
                emotion: "terrified_robbery",
                situation: "An armed robber just demanded all the cash from the Bay Market checkout register.",
                goal: "Okay, hands are up, I'm opening the drawer now, please stay calm!",
                require_911: false,
                arousal: 0.92,
                anger: 0.0,
                valence: -0.90,
                exertion: 0.45,
                priority: 7,
                interrupt: false,
            },
            LiveScriptLine {
                id: 94002,
                citizen_id: 9402,
                speaker_role: "Panicked shopper bolting behind the back aisle",
                min_speak_at_s: 3.50,
                gap_after_prev_s: 0.25,
                fallback_text: "Get down behind the shelves, stay low and don't move!",
                emotion: "panicked",
                situation: "A frightened shopper ducks behind the grocery aisle during the Bay Market robbery.",
                goal: "Duck down behind the shelves, stay low and don't make a sound!",
                require_911: false,
                arousal: 0.62,
                anger: 0.0,
                valence: -0.85,
                exertion: 0.45,
                priority: 6,
                interrupt: false,
            },
            LiveScriptLine {
                id: 94003,
                citizen_id: 9401,
                speaker_role: "Terrified Bay Market cashier pleading",
                min_speak_at_s: 6.00,
                gap_after_prev_s: 0.30,
                fallback_text: "Take every dollar in the register, just please don't hurt anyone!",
                emotion: "terrified_robbery",
                situation: "The trembling Bay Market cashier hands over the cash during the store robbery.",
                goal: "Just please don't hurt anybody, I'm giving you all the cash in the register!",
                require_911: false,
                arousal: 0.90,
                anger: 0.0,
                valence: -0.92,
                exertion: 0.55,
                priority: 6,
                interrupt: false,
            },
            LiveScriptLine {
                id: 94004,
                citizen_id: 9403,
                speaker_role: "Crouched shopper covertly whispering to 911 in back aisle",
                min_speak_at_s: 8.80,
                gap_after_prev_s: 0.35,
                fallback_text: "911, please hurry, someone's robbing Bay Market right now.",
                emotion: "whispered_911",
                situation: "Hiding quietly behind the back aisle of Bay Market trying not to be overheard, a shopper calls 911.",
                goal: "911, please send police to Bay Market right now, someone is robbing the store!",
                require_911: true,
                arousal: 0.85,
                anger: 0.0,
                valence: -0.88,
                exertion: 0.30,
                priority: 7,
                interrupt: false,
            },
        ];
        let robbery_poses = |t: f32, actors: &[ActorSpec], turn_starts: &[f32]| -> Vec<SpeakerPose> {
            let t_bolt = turn_starts.get(1).copied().unwrap_or(3.50);
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    let mut vel = [0.0; 3];
                    if a.citizen_id == 9402 && t >= t_bolt {
                        let dt = (t - t_bolt).min(2.4);
                        pos = [2.85 + 1.05 * dt, 1.35, -2.75 - 0.55 * dt];
                        vel = if dt < 2.4 { [1.05, 0.0, -0.55] } else { [0.0; 3] };
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel, yaw: a.yaw }
                })
                .collect()
        };
        scenes.push(run_live_llm_scene(
            "L4",
            "Bay Market Store Robbery + Covert 911 Whisper",
            "Bay Market corner grocery, San Francisco",
            0.80,
            &actors,
            &lines,
            &static_listener,
            &robbery_poses,
            &cfg,
            &mut synth,
            &telemetry_path,
            out_dir,
        )?);
    }

    // --------------------------------------------------------- L5: 3-Person Corner Hangout Smoke Break
    if want("l5") {
        let actors = vec![
            ActorSpec {
                citizen_id: 9501,
                voice: VoiceSpec {
                    citizen_id: 9501,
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
                citizen_id: 9502,
                voice: VoiceSpec {
                    citizen_id: 9502,
                    persona_desc: "thirty-two-year-old man, relaxed mid-register warm tenor, easygoing Bay Area cadence".into(),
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
                citizen_id: 9503,
                voice: VoiceSpec {
                    citizen_id: 9503,
                    persona_desc: "fifty-year-old man, deep mellow warm baritone voice, easygoing Bay Area cadence".into(),
                    gender: "male".into(),
                    age_band: "middle".into(),
                    pitch_scale: 0.88,
                    speaking_rate: 1.00,
                    expressiveness: 0.78,
                },
                pos: [2.10, 1.6, -1.90],
                vel: [0.0; 3],
                yaw: -1.10,
            },
            ActorSpec {
                citizen_id: 9504,
                voice: VoiceSpec {
                    citizen_id: 9504,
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
            LiveScriptLine {
                id: 95001,
                citizen_id: 9501,
                speaker_role: "Coworker laughing on afternoon smoke break",
                min_speak_at_s: 0.20,
                gap_after_prev_s: 0.0,
                fallback_text: "No way, he actually said that right in front of everyone?",
                emotion: "relaxed_corner_laugh",
                situation: "Three coworkers are hanging out on a sunny sidewalk corner smoke break cracking up over a hilarious work story.",
                goal: "Wait, seriously? He really said that right in front of everybody?",
                require_911: false,
                arousal: 0.50,
                anger: 0.0,
                valence: 0.85,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
            },
            LiveScriptLine {
                id: 95002,
                citizen_id: 9502,
                speaker_role: "Storytelling friend grinning on corner break",
                min_speak_at_s: 2.50,
                gap_after_prev_s: 0.25,
                fallback_text: "I swear, totally deadpan straight to the manager's face!",
                emotion: "relaxed_corner_laugh",
                situation: "The storyteller confirms the absurd boss story with an easy laugh during the corner smoke break.",
                goal: "I swear, totally deadpan straight to the manager's face!",
                require_911: false,
                arousal: 0.56,
                anger: 0.0,
                valence: 0.82,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
            },
            LiveScriptLine {
                id: 95003,
                citizen_id: 9503,
                speaker_role: "Mellow older friend chuckling on the right",
                min_speak_at_s: 5.10,
                gap_after_prev_s: 0.25,
                fallback_text: "Man, that's classic, only happens on a Friday shift!",
                emotion: "relaxed_corner_laugh",
                situation: "The older friend lets out a relaxed chuckle during the corner smoke break.",
                goal: "Man, wild work stories like that only ever happen on a Friday.",
                require_911: false,
                arousal: 0.48,
                anger: 0.0,
                valence: 0.88,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
            },
            LiveScriptLine {
                id: 95004,
                citizen_id: 9504,
                speaker_role: "Friendly neighbor walking past left to right",
                min_speak_at_s: 8.20,
                gap_after_prev_s: 0.30,
                fallback_text: "Afternoon guys! Grabbing a quick break in the sun?",
                emotion: "warm",
                situation: "A cheerful neighbor walks past the three friends hanging out on the Mission corner.",
                goal: "Afternoon guys! Catching a little sunshine out here on your break?",
                require_911: false,
                arousal: 0.55,
                anger: 0.0,
                valence: 0.85,
                exertion: 0.15,
                priority: 5,
                interrupt: false,
            },
            LiveScriptLine {
                id: 95005,
                citizen_id: 9502,
                speaker_role: "Coworker answering the passing neighbor warmly",
                min_speak_at_s: 11.40,
                gap_after_prev_s: 0.30,
                fallback_text: "Yeah, soaking up the sun! Have a great afternoon!",
                emotion: "warm",
                situation: "The passing neighbor just asked a friendly question while walking past; briefly answer yes and wish them a great afternoon.",
                goal: "Yeah, soaking up five minutes of sun! Have a great afternoon!",
                require_911: false,
                arousal: 0.46,
                anger: 0.0,
                valence: 0.82,
                exertion: 0.0,
                priority: 4,
                interrupt: false,
            },
        ];
        let hangout_poses = |t: f32, actors: &[ActorSpec], turn_starts: &[f32]| -> Vec<SpeakerPose> {
            // Anchor passing neighbor's L (-5.2 m) -> Center (0 m) -> R (+5.4 m) walk-by right onto turn 4!
            let t_pass = turn_starts.get(3).copied().unwrap_or(8.20) - 0.55;
            actors
                .iter()
                .map(|a| {
                    let mut pos = a.pos;
                    let mut vel = [0.0; 3];
                    let mut yaw = a.yaw;
                    if a.citizen_id == 9504 {
                        let dt = (t - t_pass).max(0.0);
                        let x = (-5.2 + 2.15 * dt).clamp(-5.2, 5.4);
                        pos = [x, 1.6, -2.1];
                        vel = if t >= t_pass && x < 5.4 { [2.15, 0.0, 0.0] } else { [0.0; 3] };
                        yaw = if x < 0.0 { 1.10 } else { 1.75 };
                    }
                    SpeakerPose { citizen_id: a.citizen_id, pos, vel, yaw }
                })
                .collect()
        };
        scenes.push(run_live_llm_scene(
            "L5",
            "3-Person Corner Hangout Smoke Break",
            "Sunny Mission District corner sidewalk, San Francisco",
            0.72,
            &actors,
            &lines,
            &static_listener,
            &hangout_poses,
            &cfg,
            &mut synth,
            &telemetry_path,
            out_dir,
        )?);
    }

    let all_lines: Vec<&LiveLineReport> = scenes.iter().flat_map(|s| s.lines.iter()).collect();
    let total_lines = all_lines.len();
    let llm_used_count = all_lines.iter().filter(|l| l.llm_used).count();
    let mlx_tts_count = all_lines.iter().filter(|l| l.tts_backend == "mlx_qwen3_tts").count();
    let all_llm_used = total_lines > 0 && llm_used_count == total_lines;
    let all_mlx_tts = total_lines > 0 && mlx_tts_count == total_lines;
    let zero_think_tags_ok = all_lines.iter().all(|l| l.zero_think_tags);
    let articulation_911_ok = all_lines.iter().all(|l| l.articulation_911_clean);

    let llm_ms_vals: Vec<f64> = all_lines.iter().filter(|l| l.llm_used).map(|l| l.llm_ms).collect();
    let avg_llm_ms = if llm_ms_vals.is_empty() { 0.0 } else { llm_ms_vals.iter().sum::<f64>() / llm_ms_vals.len() as f64 };
    let min_llm_ms = llm_ms_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_llm_ms = llm_ms_vals.iter().copied().fold(0.0f64, f64::max);
    let tps_vals: Vec<f64> = all_lines.iter().filter(|l| l.llm_used && l.llm_tok_s > 0.0).map(|l| l.llm_tok_s).collect();
    let avg_llm_tok_s = if tps_vals.is_empty() { 0.0 } else { tps_vals.iter().sum::<f64>() / tps_vals.len() as f64 };
    let avg_tts_synth_ms = if total_lines == 0 { 0.0 } else { all_lines.iter().map(|l| l.tts_synth_ms).sum::<f64>() / total_lines as f64 };
    let avg_rtf = if total_lines == 0 { 0.0 } else { all_lines.iter().map(|l| l.rtf).sum::<f64>() / total_lines as f64 };
    let avg_total_ms = if total_lines == 0 { 0.0 } else { all_lines.iter().map(|l| l.total_ms).sum::<f64>() / total_lines as f64 };
    let llm_model = all_lines
        .iter()
        .find(|l| l.llm_used && !l.llm_model.is_empty())
        .or_else(|| all_lines.iter().find(|l| !l.llm_model.is_empty()))
        .map(|l| l.llm_model.clone())
        .unwrap_or_default();
    let tts_backend = all_lines
        .first()
        .map(|l| l.tts_backend.clone())
        .unwrap_or_else(|| backend.name().into());

    let report = LiveShowcaseReport {
        llm_url,
        llm_model,
        tts_backend,
        total_scenes: scenes.len(),
        total_lines,
        llm_used_count,
        mlx_tts_count,
        all_llm_used,
        all_mlx_tts,
        zero_think_tags_ok,
        articulation_911_ok,
        avg_llm_ms: (avg_llm_ms * 100.0).round() / 100.0,
        min_llm_ms: if min_llm_ms.is_finite() { (min_llm_ms * 100.0).round() / 100.0 } else { 0.0 },
        max_llm_ms: (max_llm_ms * 100.0).round() / 100.0,
        avg_llm_tok_s: (avg_llm_tok_s * 100.0).round() / 100.0,
        avg_tts_synth_ms: (avg_tts_synth_ms * 100.0).round() / 100.0,
        avg_rtf: (avg_rtf * 10000.0).round() / 10000.0,
        avg_total_ms: (avg_total_ms * 100.0).round() / 100.0,
        scenes,
    };

    let report_path = out_dir.join("live_llm_report.json");
    std::fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;

    println!("=== Earth Online Live CPU Qwen3 LLM -> MLX Qwen3-TTS Showcase (L1-L5) ===");
    println!("Output dir:  {}", out_dir.display());
    println!("LLM model:   {} ({})", report.llm_model, report.llm_url);
    println!("TTS backend: {}", report.tts_backend);
    println!(
        "Lines:       {}/{} llm_used | {}/{} mlx_qwen3_tts | zero_think={} | 911_clean={}",
        report.llm_used_count,
        report.total_lines,
        report.mlx_tts_count,
        report.total_lines,
        report.zero_think_tags_ok,
        report.articulation_911_ok
    );
    println!(
        "Latency:     avg_llm={:.1}ms (min={:.1}ms, max={:.1}ms, {:.1} tok/s) | avg_tts={:.1}ms (RTF={:.3}) | avg_total={:.1}ms",
        report.avg_llm_ms,
        report.min_llm_ms,
        report.max_llm_ms,
        report.avg_llm_tok_s,
        report.avg_tts_synth_ms,
        report.avg_rtf,
        report.avg_total_ms
    );
    for s in &report.scenes {
        println!(
            "[{}] {} ({:.2}s) | peak={:.1} dBFS rms={:.1} dBFS lim={} | llm={:.1}ms ({:.1} tok/s) tts={:.1}ms RTF={:.3} | wav={}",
            s.scene_id,
            s.title,
            s.duration_s,
            s.peak_dbfs,
            s.rms_dbfs,
            s.limited_frames,
            s.avg_llm_ms,
            s.avg_llm_tok_s,
            s.avg_tts_synth_ms,
            s.avg_rtf,
            s.wav_path
        );
        for l in &s.lines {
            println!(
                "  turn {} [{} | {}] llm={} ({:.0}ms, {:.1} tok/s) tts={:.0}ms: {:?}",
                l.id, l.speaker_role, l.emotion, l.llm_used, l.llm_ms, l.llm_tok_s, l.tts_synth_ms, l.spoken_text
            );
        }
    }
    println!("Report JSON: {}", report_path.display());

    if !report.all_llm_used {
        bail!("Live showcase failed: only {}/{} lines used live LLM", report.llm_used_count, report.total_lines);
    }
    if backend == VoiceBackendKind::NeuralWorker && !report.all_mlx_tts {
        bail!("Live showcase failed: only {}/{} lines used mlx_qwen3_tts", report.mlx_tts_count, report.total_lines);
    }
    if !report.zero_think_tags_ok {
        bail!("Live showcase failed: detected <think> tag residue in output");
    }
    if !report.articulation_911_ok {
        bail!("Live showcase failed: 911 articulation check failed");
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out_dir = PathBuf::from("/tmp/eo-npc-voice-demo");
    let mut backend = VoiceBackendKind::Auto;
    let mut backend_explicit = false;
    let mut filter = String::from("all");
    let mut blind_pack = false;
    let mut live_llm_showcase = false;
    let mut llm_url_arg: Option<String> = None;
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
                    backend_explicit = true;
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
            "--live-llm-showcase" => {
                live_llm_showcase = true;
            }
            "--llm-url" => {
                if let Some(v) = args.next() {
                    llm_url_arg = Some(v);
                }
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

    if live_llm_showcase {
        let live_backend = if backend_explicit { backend } else { VoiceBackendKind::NeuralWorker };
        return run_live_llm_showcase(&out_dir, live_backend, llm_url_arg, &filter);
    }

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
                pos: [-4.6, 1.6, -4.4],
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
                pos: [2.45, 1.5, -2.35],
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
                    persona_desc: "thirty-two-year-old man, relaxed mid-register warm tenor, easygoing Bay Area cadence".into(),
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
