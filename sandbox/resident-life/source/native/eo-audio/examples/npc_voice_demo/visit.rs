//! Offline speech mix for npc_sandbox --cafe. Read committed turns only,
//! and use the production resident identities, mixer and lip-sync clock.
use super::*;
use anyhow::ensure;
use eo_audio::npc_voice::fit_neural_window;
use serde_json::json;

#[derive(Deserialize)]
struct Visit {
    source: String,
    seed: u32,
    followed: Option<u32>,
    hz: usize,
    ticks: usize,
    listener: [f32; 3],
    aim: [f32; 3],
    #[serde(default)]
    fps: usize,
    #[serde(default)]
    camera_frames: Vec<[f32; 4]>,
    dialogue: Vec<Turn>,
    speakers: Vec<Position>,
}

#[derive(Deserialize)]
struct Position {
    tick: usize,
    id: u32,
    pos: [f32; 3],
    yaw: f32,
}

#[derive(Deserialize)]
struct Identity {
    timbre_descriptor: String,
    gender: String,
    age_band: String,
    base_pitch_scale: f32,
    speaking_rate: f32,
    expressiveness: f32,
}

#[derive(Deserialize)]
struct Turn {
    utterance_id: u64,
    speaker_id: u32,
    text: String,
    voice_profile: Identity,
    emotion_tag: String,
    arousal: f32,
    anger: f32,
    valence: f32,
    exertion: f32,
    world_pos: [f32; 3],
    speaker_yaw: f32,
    priority: u8,
    interrupt_speaker: bool,
    lookahead_prebuffer: bool,
    exchange: bool,
    started_at_s: f64,
    est_duration_s: f32,
    #[serde(skip)]
    interrupted: bool,
}

impl Turn {
    fn until(&self) -> f64 {
        self.started_at_s + f64::from(self.est_duration_s)
    }

    fn fit(&self, req: &VoiceRequest, clip: &mut SynthesizedUtterance, time: f64, end: f64) {
        // The director's deadline is a delivery window. A player cut or the
        // end of the recording must leave the original performance intact.
        if self.exchange && !self.interrupted && self.until() <= end {
            fit_neural_window(req, clip, self.until() - time);
        }
    }

    fn request(&self) -> VoiceRequest {
        let profile = &self.voice_profile;
        let voice = VoiceSpec {
            citizen_id: self.speaker_id,
            persona_desc: profile.timbre_descriptor.clone(),
            gender: profile.gender.to_ascii_lowercase(),
            age_band: match profile.age_band.as_str() {
                "YoungAdult" => "young_adult".into(),
                "MiddleAged" => "middle_aged".into(),
                a => a.to_ascii_lowercase(),
            },
            pitch_scale: profile.base_pitch_scale,
            speaking_rate: profile.speaking_rate,
            expressiveness: profile.expressiveness,
        };
        VoiceRequest {
            utterance_id: self.utterance_id,
            citizen_id: self.speaker_id,
            text: self.text.clone(),
            voice,
            emotion_tag: self.emotion_tag.clone(),
            arousal: self.arousal,
            anger: self.anger,
            valence: self.valence,
            exertion: self.exertion,
            world_pos: self.world_pos,
            world_vel: [0.; 3],
            speaker_yaw: self.speaker_yaw,
            priority: ((u16::from(self.priority) * 7 + 50) / 100).min(7) as u8,
            lookahead_prebuffer: false,
            interrupt_speaker: self.interrupt_speaker,
            sim_time_s: self.started_at_s,
            slm_context_json: None,
        }
    }
}

fn committed_turns(mut turns: Vec<Turn>) -> Vec<Turn> {
    turns.retain(|e| !e.lookahead_prebuffer);
    turns.sort_by(|a, b| {
        a.started_at_s
            .total_cmp(&b.started_at_s)
            .then(a.utterance_id.cmp(&b.utterance_id))
    });
    // Mark the line being cut, not its replacement. Keep the cut event in
    // the queue so the mixer applies its normal fade at the recorded tick.
    let mut next_cut = BTreeMap::new();
    for turn in turns.iter_mut().rev() {
        turn.interrupted = next_cut.get(&turn.speaker_id).is_some_and(|&cut| cut < turn.until());
        if turn.interrupt_speaker {
            next_cut.insert(turn.speaker_id, turn.started_at_s);
        }
    }
    turns
}

fn next_due_line(
    turns: &mut std::iter::Peekable<std::vec::IntoIter<Turn>>,
    time: f64,
    runtime: &mut NpcVoiceRuntime,
    engine: &mut Engine,
) -> Option<Turn> {
    while turns.peek().is_some_and(|e| e.started_at_s <= time + 1e-8) {
        let e = turns.next().unwrap();
        if e.interrupt_speaker {
            runtime.interrupt_citizen(engine, e.speaker_id, VOICE_FADE_S);
        }
        if !e.text.is_empty() {
            return Some(e);
        }
    }
    None
}

fn camera_stride(hz: usize, ticks: usize, fps: usize, frames: &[[f32; 4]]) -> Result<usize> {
    if frames.is_empty() {
        return Ok(1);
    }
    ensure!(fps > 0 && fps <= hz && hz % fps == 0, "invalid camera rate");
    let step = hz / fps;
    ensure!(
        frames.len() == ticks.div_ceil(step),
        "incomplete follow camera trace"
    );
    ensure!(
        frames.iter().all(|&[x, y, z, tan_half]| {
            ((x * x + y * y + z * z) - 1.).abs() < 1e-4 && tan_half.is_finite() && tan_half > 0.
        }),
        "invalid follow camera direction"
    );
    Ok(step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_audio::npc_voice::VoiceWorkerBackend;

    fn turn(id: u64, speaker: u32, start: f64) -> Turn {
        Turn {
            utterance_id: id,
            speaker_id: speaker,
            text: "Hello.".into(),
            voice_profile: Identity {
                timbre_descriptor: String::new(),
                gender: "Feminine".into(),
                age_band: "Adult".into(),
                base_pitch_scale: 1.,
                speaking_rate: 1.,
                expressiveness: 0.5,
            },
            emotion_tag: "calm".into(),
            arousal: 0.2,
            anger: 0.,
            valence: 0.,
            exertion: 0.,
            world_pos: [0., 1.6, 2.],
            speaker_yaw: 0.,
            priority: 65,
            interrupt_speaker: false,
            lookahead_prebuffer: false,
            exchange: true,
            started_at_s: start,
            est_duration_s: 1.,
            interrupted: false,
        }
    }

    fn clip(req: &VoiceRequest, ticks: usize) -> SynthesizedUtterance {
        let pcm: Vec<f32> = (0..ticks * FRAMES_PER_TICK)
            .map(|i| 0.25 * (std::f32::consts::TAU * i as f32 / 240.).sin())
            .collect();
        SynthesizedUtterance {
            utterance_id: req.utterance_id,
            citizen_id: req.citizen_id,
            spoken_text: req.text.clone(),
            pcm: pcm.into(),
            sample_rate: RATE,
            duration_s: ticks as f32 / FPS as f32,
            visemes: vec![SpeechVisemeFrame::default(); ticks].into(),
            word_spans: Vec::new(),
            backend_used: VoiceBackendKind::NeuralWorker,
            worker_backend: Some(VoiceWorkerBackend::PiperOnnxTts),
            synth_ms: 0.,
            rtf: 0.,
        }
    }

    #[test]
    fn exchange_fits_only_the_time_left_at_the_playback_tick() {
        let line = turn(1, 7, 0.01);
        let req = line.request();
        let mut audio = clip(&req, 72);
        let original = audio.pcm.clone();
        let start = 1. / FPS as f64;
        line.fit(&req, &mut audio, start, 2.);
        let target = ((line.until() - start) * RATE as f64).floor() as usize;
        assert_eq!(audio.pcm.len(), target);
        assert_eq!(&audio.pcm[..480], &original[..480]);
        assert_eq!(&audio.pcm[target - 480..], &original[original.len() - 480..]);
        assert_eq!(audio.visemes.len(), target.div_ceil(FRAMES_PER_TICK));
        assert!(audio.visemes.iter().any(|v| v.vocal_energy > 0.));
        assert_eq!(audio.word_spans.len(), 1);
        assert!(audio.word_spans[0].end_s <= audio.duration_s);
        assert_eq!(audio.spoken_text, req.text);
    }

    #[test]
    fn short_overlong_and_unfinished_clips_keep_their_original_samples() {
        let mut line = turn(1, 7, 0.);
        let req = line.request();
        for (ticks, end, exchange) in [
            (45, 2., true),
            (76, 2., true),
            (72, 0.9, true),
            (72, 2., false),
        ] {
            line.exchange = exchange;
            let mut audio = clip(&req, ticks);
            let original = audio.clone();
            line.fit(&req, &mut audio, 0., end);
            assert!(Arc::ptr_eq(&original.pcm, &audio.pcm));
            assert!(Arc::ptr_eq(&original.visemes, &audio.visemes));
            assert_eq!(audio.duration_s, original.duration_s);
        }
    }

    #[test]
    fn an_unfittable_exchange_still_expires_at_the_recorded_deadline() {
        let line = turn(1, 7, 0.);
        let req = line.request();
        let mut audio = clip(&req, 76);
        line.fit(&req, &mut audio, 0., 2.);
        assert_eq!(audio.pcm.len(), 76 * FRAMES_PER_TICK);
        let mut runtime = NpcVoiceRuntime::new(NpcVoiceConfig {
            enabled: true,
            backend: VoiceBackendKind::PureRustFallback,
            local_only: true,
            ..Default::default()
        });
        let (mut engine, mut mixer) = Engine::offline(Arc::new(Bank::empty()), RATE);
        let listener = Listener::default();
        assert!(runtime.preload_dialogue(&req, audio));
        assert_eq!(
            runtime.submit_exchange(req, listener.pos, line.until()),
            SubmitOutcome::PlayedFromCache
        );
        let mut pcm = Vec::new();
        for tick in 0..=FPS {
            let time = tick as f64 / FPS as f64;
            runtime.frame(&mut engine, &listener, &[], time);
            assert_eq!(runtime.active_viseme_frame(7, time).is_some(), tick < FPS);
            pcm.clear();
            mixer.render(&mut pcm, FRAMES_PER_TICK);
        }
        assert_eq!(runtime.stats().neural_overruns, 1);
        assert_eq!(runtime.stats().barge_ins, 0);
    }

    #[test]
    fn an_empty_cut_stops_only_its_speaker_on_the_recorded_tick() {
        let mut cut = turn(3, 7, 27. / FPS as f64);
        cut.interrupt_speaker = true;
        cut.text.clear();
        cut.est_duration_s = 0.;
        let mut preview = turn(4, 8, 0.25);
        preview.lookahead_prebuffer = true;
        preview.interrupt_speaker = true;
        let turns = committed_turns(vec![cut, turn(2, 8, 0.), preview, turn(1, 7, 0.)]);
        assert_eq!(turns.len(), 3);
        assert!(turns[0].interrupted && !turns[1].interrupted);
        let mut turns = turns.into_iter().peekable();
        let mut runtime = NpcVoiceRuntime::new(NpcVoiceConfig {
            enabled: true,
            backend: VoiceBackendKind::PureRustFallback,
            local_only: true,
            ..Default::default()
        });
        let (mut engine, mut mixer) = Engine::offline(Arc::new(Bank::empty()), RATE);
        let listener = Listener::default();
        let mut pcm = Vec::new();
        for tick in 0..=27 {
            let time = tick as f64 / FPS as f64;
            while let Some(line) = next_due_line(&mut turns, time, &mut runtime, &mut engine) {
                assert_eq!(tick, 0);
                let req = line.request();
                let mut audio = clip(&req, 72);
                line.fit(&req, &mut audio, time, 2.);
                assert_eq!(audio.pcm.len(), if line.speaker_id == 7 { 57_600 } else { 48_000 });
                assert!(runtime.preload_dialogue(&req, audio));
                assert_eq!(
                    runtime.submit_exchange(req, listener.pos, line.until()),
                    SubmitOutcome::PlayedFromCache
                );
            }
            runtime.frame(&mut engine, &listener, &[], time);
            assert_eq!(runtime.stats().barge_ins, u64::from(tick == 27));
            assert_eq!(runtime.active_speaker_count(), if tick == 27 { 1 } else { 2 });
            assert_eq!(runtime.active_viseme_frame(8, time).unwrap().utterance_id, 2);
            pcm.clear();
            mixer.render(&mut pcm, FRAMES_PER_TICK);
        }
        assert!(turns.next().is_none());
    }

    #[test]
    fn listener_matches_even_frames_and_the_last_half_frame() {
        let frames = [[0., 0., -1., 0.5], [1., 0., 0., 0.5]];
        for ticks in [3, 4] {
            assert_eq!(camera_stride(60, ticks, 30, &frames).unwrap(), 2);
        }
        assert_eq!(camera_stride(60, 40, 0, &[]).unwrap(), 1);
        assert!(camera_stride(60, 4, 0, &frames).is_err());
        assert!(camera_stride(60, 4, 25, &frames).is_err());
        assert!(camera_stride(60, 5, 30, &frames).is_err());
        assert!(camera_stride(60, 4, 30, &[[0.; 4]; 2]).is_err());
    }
}

pub(super) fn mix(path: &Path, dir: &Path, backend: VoiceBackendKind) -> Result<()> {
    let mut visit: Visit = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        visit.source == "npc_sandbox" && visit.hz == FPS && (1..=FPS * 1800).contains(&visit.ticks),
        "expected a 60 Hz native sandbox trace"
    );
    visit.speakers.sort_by_key(|p| p.tick);
    let mut turns = committed_turns(visit.dialogue).into_iter().peekable();
    let end = visit.ticks as f64 / FPS as f64;
    let mut positions = visit.speakers.into_iter().peekable();
    let cfg = NpcVoiceConfig {
        enabled: true,
        backend,
        local_only: true,
        ..Default::default()
    };
    let mut synth = VoiceSynthesizer::new(&cfg);
    let mut runtime = NpcVoiceRuntime::new(NpcVoiceConfig {
        backend: VoiceBackendKind::PureRustFallback,
        ..cfg
    });
    let (mut engine, mut mixer) = Engine::offline(Arc::new(Bank::empty()), RATE);
    let mut pcm = Vec::new();
    let mut voices = BTreeMap::new();
    let mut weights = Vec::new();
    let mut lines = BTreeMap::new();
    let mut playback = Vec::new();
    let direction: [f32; 3] = std::array::from_fn(|k| visit.aim[k] - visit.listener[k]);
    let norm = direction.iter().map(|v| v * v).sum::<f32>().sqrt();
    ensure!(norm > 1e-5);
    let stride = camera_stride(visit.hz, visit.ticks, visit.fps, &visit.camera_frames)?;
    let mut listener = Listener {
        pos: visit.listener,
        forward: direction.map(|v| v / norm),
        up: [0., 1., 0.],
        vel: [0.; 3],
    };
    let mut speakers = vec![];
    let mut wav = hound::WavWriter::create(
        dir.join("visit.wav"),
        hound::WavSpec {
            channels: 2,
            sample_rate: RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    let mut peak = 0f32;
    let mut energy = 0f64;
    for tick in 0..visit.ticks {
        let time = tick as f64 / FPS as f64;
        // The listener stays at the tripod. Follow its current view
        // throughout this frame, including the half tick at the end.
        if let Some(&[x, y, z, _]) = visit.camera_frames.get(tick / stride) {
            listener.forward = [x, y, z];
        }
        engine.send(Cmd::Listener(listener));
        while let Some(e) = next_due_line(&mut turns, time, &mut runtime, &mut engine) {
            let req = e.request();
            let mut clip = synth.synthesize(&req);
            let original_duration_s = clip.duration_s;
            e.fit(&req, &mut clip, time, end);
            let measured = (
                clip.duration_s,
                clip.synth_ms,
                format!("{:?}", clip.worker_backend),
            );
            ensure!(
                backend != VoiceBackendKind::NeuralWorker || clip.backend_used == backend,
                "turn {} fell back from neural synthesis",
                e.utterance_id
            );
            ensure!(
                runtime.preload_dialogue(&req, clip),
                "mismatched speech on turn {}",
                e.utterance_id
            );
            let until = e.until();
            let outcome = if e.exchange {
                runtime.submit_exchange(req, listener.pos, until)
            } else {
                runtime.submit_dialogue(req, listener.pos, until)
            };
            playback.push(
                json!({"tick":tick, "id":e.utterance_id, "speaker":e.speaker_id,
                "status":format!("{outcome:?}"), "duration_s":measured.0, "synth_ms":measured.1,
                "worker":measured.2, "original_duration_s":original_duration_s,
                "fitted":measured.0 < original_duration_s, "until_s":until,
                "interrupted":e.interrupted}),
            );
            ensure!(
                lines.insert(e.utterance_id, e.text).is_none(),
                "duplicate utterance {}",
                e.utterance_id
            );
            voices.insert(
                e.speaker_id,
                SpeakerPose {
                    citizen_id: e.speaker_id,
                    pos: e.world_pos,
                    yaw: e.speaker_yaw,
                    vel: [0.; 3],
                },
            );
        }
        while positions.peek().is_some_and(|p| p.tick <= tick) {
            let p = positions.next().unwrap();
            if let Some(v) = voices.get_mut(&p.id) {
                v.pos = p.pos;
                v.yaw = p.yaw;
            }
        }
        speakers.clear();
        speakers.extend(voices.values().copied());
        runtime.frame(&mut engine, &listener, &speakers, time);
        for &id in voices.keys() {
            if let Some(v) = runtime.active_viseme_frame(id, time) {
                weights.push(json!({"tick":tick,"citizen_id":id,"utterance_id":v.utterance_id,
                    "visemes":v.visemes, "jaw_open":v.jaw_open,"lip_round":v.lip_round,
                    "stress_beat":v.stress_beat,"vocal_energy":v.vocal_energy,"is_speaking":v.is_speaking}));
            }
        }
        pcm.clear();
        mixer.render(&mut pcm, FRAMES_PER_TICK);
        ensure!(pcm.len() == 2 * FRAMES_PER_TICK);
        for &s in &pcm {
            peak = peak.max(s.abs());
            energy += f64::from(s).powi(2);
            wav.write_sample((s.clamp(-1., 1.) * 32767.).round() as i16)?;
        }
    }
    wav.finalize()?;
    let rms = (energy / (2 * FRAMES_PER_TICK * visit.ticks).max(1) as f64).sqrt();
    eprintln!(
        "{} submitted turns, {} viseme frames, peak {peak:.4} rms {rms:.5}",
        lines.len(),
        weights.len()
    );
    let data = json!({"seed":visit.seed,"followed":visit.followed,"hz":visit.hz,"ticks":visit.ticks,
        "camera_frames":visit.camera_frames,
        "listener":visit.listener,"aim":visit.aim,"frames":weights,"lines":lines,"playback":playback,
        "stats":runtime.stats(), "peak":peak, "rms":rms});
    serde_json::to_writer(std::fs::File::create(dir.join("speech.json"))?, &data)?;
    Ok(())
}
