//! Observe a visit using the ordinary LifeSim, feed and live pose pool.
//! The supplied stimulus is a player wave. No orders, goals, paths,
//! dialogue or animation keys are assigned to the residents by this example.
use super::{Cast, Options, Room};
use crate::contacts::{ContactHistory, ContactStats, Grip};
use crate::render::cafe_mesh::{FollowView, Tripod};
use anyhow::{Context, Result, ensure};
use eo_agents::feed::{FeedHeroConfig, Feeder, Ground, LiveCitizenSpeechCue};
use eo_agents::library::Meta;
use eo_agents::morphs::SpeechVisemeTimeline;
use eo_data::DataPaths;
use eo_data::places::{DoorAnchor, Place, PlaceIndex, PlaceKind};
use eo_sim::cafe::{CafeIntent, Placing};
use eo_sim::dialogue::{DialogueEvent, VoiceGender};
use eo_sim::life::LifeSim;
use eo_sim::navigation::WalkMap;
use eo_sim::output::{AVATAR_DEFAULT, AgentBuffer, NpcBodyKind};
use eo_sim::vehicles::Fleet;
use eo_sim::venues::VenueRegistry;
use eo_sim::world::Frame;
use eo_sim::{Network, ParkingDims, SignalTiming, StallRegistry, Standards};
use glam::Vec3;
use serde::Deserialize;
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

const HZ: usize = 60;
const FPS: usize = 30;
const WIDTH: usize = 960;
const HEIGHT: usize = 540;
const EYE: Vec3 = Vec3::new(-2.47, 1.93, -0.42);
const AIM: Vec3 = Vec3::new(-0.05, 1.08, -2.40);

fn district(
    paths: &DataPaths,
    record: &eo_sim::cafe::CafeRecord,
    seed: u32,
) -> Result<(Network, LifeSim)> {
    let mut net = Network::new(SignalTiming::from_standards(&Standards::load(paths)?)?);
    net.walk_map = Some(Arc::new(WalkMap::default()));
    let at = Placing {
        origin: [0.; 3],
        into: [0., -1.],
        mirrored: false,
    };
    let place = |id, name: &str, kind, pos| Place {
        id,
        building_id: name.into(),
        name: name.into(),
        kind,
        door: DoorAnchor {
            pos,
            normal: [0., 1.],
        },
        centroid: pos,
        residential_units: 1,
        storeys: 2,
        open_hours: [0., 24.],
    };
    let mut places = vec![place(0, "cafe", PlaceKind::Cafe, [record.door[0], 1.])];
    for i in 0..40 {
        places.push(place(
            i + 1,
            &format!("home{i}"),
            PlaceKind::Home,
            [-60. + 3. * f64::from(i), 14.],
        ));
    }
    places.push(place(41, "office", PlaceKind::Workplace, [20., 14.]));
    let mut venues = VenueRegistry::new();
    venues.register(record.layout("cafe", "Corner cafe", &at));
    let stalls = StallRegistry::new(ParkingDims::bundled()?);
    let mut life = LifeSim::new(
        seed,
        Arc::new(PlaceIndex::from_places(places)),
        stalls,
        venues,
    );
    life.enable_vehicles = false;
    life.enable_behavior = true;
    life.enable_social = true;
    life.populate_near(&net, [0., 0.], 300., 40, 9.);
    life.enable_cafe_life = true;
    life.set_dialogue_listener(Some(EYE.as_dvec3().to_array()));
    Ok((net, life))
}

/// Hand consecutive, unmodified RGB frames to a single software encoder.
/// Closing stdin before waiting also makes an early error release the pipe.
struct Encoder(Child);

impl Encoder {
    fn open(dir: &Path, with_audio: bool) -> Result<Self> {
        let mut command =
            Command::new(std::env::var_os("EO_FFMPEG").unwrap_or_else(|| "ffmpeg".into()));
        command.args([
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &format!("{WIDTH}x{HEIGHT}"),
            "-framerate",
            &FPS.to_string(),
            "-i",
            "pipe:0",
        ]);
        let name = if with_audio {
            command.arg("-i").arg(dir.join("visit.wav")).args([
                "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "160k",
            ]);
            "visit.mp4"
        } else {
            command.arg("-an");
            "visit-silent.mp4"
        };
        let child = command
            .args([
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ])
            .arg(dir.join(name))
            .stdin(Stdio::piped())
            .spawn()
            .context("start the software encoder with EO_FFMPEG")?;
        Ok(Self(child))
    }

    fn push(&mut self, rgb: &[u8]) -> Result<()> {
        ensure!(rgb.len() == WIDTH * HEIGHT * 3);
        self.0
            .stdin
            .as_mut()
            .context("video pipe closed")?
            .write_all(rgb)?;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.0.stdin.take();
        ensure!(self.0.wait()?.success(), "video encoding failed");
        Ok(())
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        self.0.stdin.take();
        let _ = self.0.wait();
    }
}

// A speech track is a sample of the existing eo-audio mix, not a script.
// The same resident, utterance, and text must occur naturally on this run.
#[derive(Deserialize)]
struct Track {
    seed: u32,
    followed: Option<u32>,
    hz: usize,
    ticks: usize,
    listener: [f32; 3],
    aim: [f32; 3],
    #[serde(default)]
    camera_frames: Vec<[f32; 4]>,
    lines: BTreeMap<u64, String>,
    playback: Vec<Playback>,
    frames: Vec<Viseme>,
}

#[derive(Deserialize)]
struct Playback {
    id: u64,
    speaker: u32,
    tick: usize,
}

impl Track {
    fn check(&self, id: u64, speaker: u32, start_s: f64, text: &str) -> Result<()> {
        let turn = self
            .playback
            .iter()
            .find(|p| p.id == id)
            .context("unexpected speech")?;
        ensure!(
            self.lines.get(&id).is_some_and(|s| s == text),
            "different dialogue in utterance {id}"
        );
        ensure!(
            turn.speaker == speaker,
            "different speaker for utterance {id}"
        );
        let tick = (start_s * HZ as f64 - 1e-6).ceil() as usize;
        ensure!(turn.tick == tick, "speech shifted for utterance {id}");
        Ok(())
    }
}

#[derive(Deserialize)]
struct Viseme {
    tick: usize,
    citizen_id: u32,
    utterance_id: u64,
    jaw_open: f32,
    lip_round: f32,
    vocal_energy: f32,
    stress_beat: f32,
    is_speaking: bool,
    visemes: [f32; 15],
}

struct Speech {
    sources: BTreeMap<u64, DialogueEvent>,
    text: BTreeMap<u64, SpeechVisemeTimeline>,
    track: Option<Track>,
}

impl Speech {
    fn new(seed: u32, path: Option<&Path>) -> Result<Self> {
        let track = if let Some(path) = path {
            let mut data: Track = serde_json::from_slice(&std::fs::read(path)?)?;
            ensure!(
                data.seed == seed,
                "speech belongs to another simulation seed"
            );
            ensure!(
                data.listener == EYE.to_array() && data.aim == AIM.to_array(),
                "speech was mixed from a different observer position"
            );
            ensure!(
                data.hz == HZ && data.playback.len() == data.lines.len(),
                "bad speech timeline"
            );
            // Pop frames as they become audible.
            data.frames.sort_by_key(|v| std::cmp::Reverse(v.tick));
            Some(data)
        } else {
            None
        };
        Ok(Self {
            sources: BTreeMap::new(),
            text: BTreeMap::new(),
            track,
        })
    }

    fn observe(&mut self, line: DialogueEvent) -> Result<()> {
        if line.lookahead_prebuffer {
            return Ok(());
        }
        let id = line.utterance_id;
        if self.sources.contains_key(&id) {
            return Ok(());
        }
        if let Some(track) = &self.track {
            if !line.text.is_empty() {
                track.check(id, line.speaker_id, line.started_at_s, &line.text)?;
            }
        } else if !line.text.is_empty() {
            self.text.insert(
                id,
                SpeechVisemeTimeline::from_text(
                    &line.text,
                    line.voice_profile.speaking_rate,
                    line.anger,
                    line.valence,
                    0.,
                ),
            );
        }
        self.sources.insert(id, line);
        Ok(())
    }

    fn cues(
        &mut self,
        tick: usize,
        buffer: &AgentBuffer,
    ) -> Result<HashMap<u64, LiveCitizenSpeechCue>> {
        use eo_agents::morphs::SpeechVisemeInput;
        use eo_sim::output::SocialState;
        let mut speaking = HashMap::<u32, SpeechVisemeInput>::new();
        let time = tick as f64 / HZ as f64;
        if let Some(track) = &mut self.track {
            while track.frames.last().is_some_and(|v| v.tick <= tick) {
                let v = track.frames.pop().unwrap();
                let line = self
                    .sources
                    .get(&v.utterance_id)
                    .context("unobserved speech")?;
                ensure!(
                    line.speaker_id == v.citizen_id,
                    "speaker mismatch at tick {tick}"
                );
                if v.tick != tick {
                    continue;
                }
                speaking.insert(
                    v.citizen_id,
                    SpeechVisemeInput {
                        visemes: v.visemes,
                        jaw_open: v.jaw_open,
                        lip_round: v.lip_round,
                        vocal_energy: v.vocal_energy,
                        stress_beat: v.stress_beat,
                        is_speaking: v.is_speaking,
                        emotion_anger: line.anger,
                        emotion_valence: line.valence,
                        emotion_surprise: 0.,
                    },
                );
            }
        } else {
            for (&id, e) in &self.sources {
                let age = (time - e.started_at_s) as f32;
                if age < 0. {
                    continue;
                }
                if e.interrupt_speaker {
                    speaking.remove(&e.speaker_id);
                }
                if age < e.est_duration_s
                    && let Some(tl) = self.text.get(&id)
                {
                    speaking.insert(
                        e.speaker_id,
                        tl.sample(age / e.est_duration_s * tl.duration_s()),
                    );
                }
            }
        }
        let mut cues = HashMap::new();
        for npc in &buffer.npc_rich {
            let p = npc.behavior.conversation_partner_pos;
            let mut speech_viseme = speaking.get(&npc.citizen_id).copied();
            if self.track.is_some() && npc.behavior.is_speaking {
                // A short clip can end before the simulated turn. Keep the
                // mouth on the recorded silence instead of starting fallback syllables.
                speech_viseme.get_or_insert_with(SpeechVisemeInput::default);
            }
            let listening_engagement = if speech_viseme.is_some() || npc.behavior.is_speaking {
                0.
            } else {
                match npc.social_state {
                    SocialState::ChatListen => 0.85,
                    SocialState::ArgueListen => 0.90,
                    SocialState::Greeting | SocialState::Laugh => 0.55,
                    _ if npc.behavior.listening_nod > 0.05 => 0.65,
                    _ => 0.,
                }
            };
            let cue = LiveCitizenSpeechCue {
                speech_viseme,
                listening_engagement,
                listening_nod: npc.behavior.listening_nod,
                conversation_partner_world: p
                    .iter()
                    .all(|x| x.is_finite())
                    .then(|| p.map(|x| x as f32)),
                sweat_exertion: npc.behavior.sweat_exertion,
                ..Default::default()
            };
            cues.insert(u64::from(npc.citizen_id), cue);
            cues.insert(u64::from(npc.walker_id), cue);
        }
        Ok(cues)
    }
}

// This packet holds fixed-size records only. The text lives on Speech.
fn sample_bytes(b: &AgentBuffer) -> usize {
    fn storage<T>(v: &Vec<T>) -> usize {
        v.capacity() * std::mem::size_of::<T>()
    }
    std::mem::size_of::<(usize, bool, AgentBuffer)>()
        + storage(&b.activities)
        + storage(&b.former_drivers)
        + storage(&b.vehicles)
        + storage(&b.vehicle_incident_fx)
        + storage(&b.walkers)
        + storage(&b.npc_rich)
        + storage(&b.vehicle_rich)
}

fn timings(ms: &mut [f64]) -> serde_json::Value {
    if ms.is_empty() {
        return serde_json::Value::Null;
    }
    ms.sort_unstable_by(f64::total_cmp);
    let percentile = |permille: usize| ms[(permille * ms.len()).div_ceil(1000) - 1];
    json!({
        "samples":ms.len(), "mean":ms.iter().sum::<f64>() / ms.len() as f64,
        "median":percentile(500), "p95":percentile(950), "p99":percentile(990),
        "p99_9":percentile(999), "max":ms[ms.len()-1],
        "at_least_10_ms":ms.len() - ms.partition_point(|&t| t < 10.),
    })
}

/// Only this fresh study district uses a small sample of the installed
/// adult pack. Assign identities in order of first appearance in the
/// simulation feed. Later arrivals, the follow camera and playback never
/// change a resident already seen. Leave children and companions alone.
#[derive(Default)]
struct StudyCast {
    adults: Vec<(u32, VoiceGender)>,
}

impl StudyCast {
    fn observe(&mut self, life: &LifeSim, packet: &AgentBuffer) {
        for actor in &packet.npc_rich {
            let id = actor.citizen_id;
            if actor.body_kind == NpcBodyKind::Adult
                && id != eo_sim::output::ID_NONE
                && !self.adults.iter().any(|(seen, _)| *seen == id)
            {
                self.adults
                    .push((id, life.citizen_voice_profile(id).gender));
            }
        }
    }

    fn allocate(&self, meta: &Meta) -> Result<BTreeMap<u32, u16>> {
        self.assign(meta, false)
    }

    /// A mixed study may draw from the generator after the first pass
    /// through compatible fitted faces. Keep the strict study separate so
    /// a fallback can never be mistaken for successful character coverage.
    fn assign(&self, meta: &Meta, mixed: bool) -> Result<BTreeMap<u32, u16>> {
        let collection = meta
            .metahuman_actor
            .as_ref()
            .filter(|c| c.portrait_model().is_none());
        let start = collection.map_or(0, |c| c.first_pool);
        let count = meta.people_models.len();
        ensure!(
            start < count && count <= usize::from(AVATAR_DEFAULT),
            "invalid adult pool"
        );
        let faces = (0..count)
            .map(|i| match collection {
                Some(c) if i >= start => c
                    .identity_group(i - start)
                    .map(|x| start + x)
                    .context("missing fitted face"),
                _ => Ok(i),
            })
            .collect::<Result<Vec<_>>>()?;
        self.assign_faces(meta, &faces, start, mixed)
    }

    fn assign_faces(
        &self,
        meta: &Meta,
        faces: &[usize],
        start: usize,
        mixed: bool,
    ) -> Result<BTreeMap<u32, u16>> {
        let variants = faces.len() - start;
        let mut frequency = vec![0usize; faces.len()];
        let mut used = vec![0usize; faces.len()];
        let mut slots = BTreeMap::new();
        for &(id, gender) in &self.adults {
            let female = match gender {
                VoiceGender::Feminine => true,
                VoiceGender::Masculine => false,
                // Piper resolves a neutral profile by the high word of its
                // citizen-keyed draw (npc_voice_worker.py, speaker_id).
                VoiceGender::Neutral => {
                    let stable = (id ^ (id >> 16)).wrapping_mul(0x9e37_79b1) >> 16;
                    stable % 2 == 0
                }
            };
            let key = eo_sim::rng::Key::new().str("citizen-").int(u64::from(id));
            let draw = key.sep().str("civilian-family").draw();
            let first = (draw * variants as f64) as usize;
            // The extra pool is independent of the collection's size.
            // Keep tie breaks identical to strict mode on the first pass.
            let offset = (draw * start as f64) as usize;
            let backups = (0..if mixed { start } else { 0 }).map(|i| (offset + i) % start.max(1));
            let slot = (0..variants)
                .map(|i| start + (first + i) % variants)
                .chain(backups)
                .filter(|&i| meta.person_female(i) == Some(female))
                .min_by_key(|&i| {
                    // A measured and a compact cook may share one identity.
                    // Spend the best available rig first, never a second
                    // outfit of the same person before a distinct face.
                    let measured = i >= start && meta.metahuman_actor.as_ref().is_some_and(|c| {
                        c.actor_bind(meta.people_models[i]).is_some()
                    });
                    (frequency[faces[i]], i < start, used[i], !measured)
                })
                .with_context(|| format!("no compatible adult model for resident {id}"))?;
            frequency[faces[slot]] += 1;
            used[slot] += 1;
            slots.insert(id, slot as u16);
        }
        Ok(slots)
    }
}

fn apply_study_cast(packet: &mut AgentBuffer, slots: &BTreeMap<u32, u16>) {
    for npc in &mut packet.npc_rich {
        if npc.body_kind == NpcBodyKind::Adult
            && let Some(&slot) = slots.get(&npc.citizen_id)
        {
            npc.avatar_override = slot;
        }
    }
    for car in &mut packet.vehicle_rich {
        if let Some(&slot) = slots.get(&car.seated_driver_citizen_id) {
            car.driver_avatar_override = slot;
        }
    }
}

pub(super) fn run(
    paths: &DataPaths,
    room: Room,
    dir: &Path,
    seed: u32,
    options: Options,
) -> Result<()> {
    let seconds = options.seconds.unwrap_or(360);
    ensure!(
        (1..=1800).contains(&seconds),
        "specify between 1 and 1800 seconds"
    );
    let (net, mut life) = district(paths, &room.record, seed)?;
    // The flat room and camera are fixed. Retain the baked color and
    // depth only. The large decoded fixture maps can leave memory before
    // the planner, speech mixer and character library have to share it.
    let door_x = room.record.door[0];
    let frontage = room.record.frontage();
    let types = room.meshes.len();
    let placements = room.plan.placements.len();
    let background = (!options.survey).then(|| {
        if options.pan {
            // Cache room colour and distance over a wider field. Nothing
            // dynamic, including the customer, is baked into this image.
            room.view(EYE, AIM, 88., 2048, 1152)
        } else {
            room.view(EYE, AIM, 66., WIDTH, HEIGHT)
        }
    });
    drop(room);
    let mut speech = Speech::new(seed, options.speech.as_deref())?;
    if options.planner {
        let url = std::env::var("EO_NPC_LLM_URL").context("--planner needs EO_NPC_LLM_URL")?;
        // WorldMindWorker::residents validates that this endpoint is loopback.
        life.enable_planner(eo_sim::world_mind::WorldMindConfig {
            endpoint_url: Some(url),
            worker_threads: 2,
            time_of_day_hour: 9.,
            seed,
            ..Default::default()
        })?;
        life.planner_limits(2, 10.);
    }
    let fleet = Fleet::default();
    let dt = eo_sim::consts::FIXED_STEP_S;
    ensure!((dt * HZ as f64 - 1.).abs() < 1e-6);
    let mut changes = vec![];
    let mut speakers = vec![];
    let mut revisions = BTreeMap::new();
    let mut followed = options.observe;
    if let Some(id) = followed {
        ensure!(life.follow_citizen(Some(id)), "resident {id} is outside this study district");
        eprintln!("observing resident {id} from the start of the study");
    }
    let mut observer = super::observer::Observer::new(options.wave_stdin)?;
    let automatic_wave = !options.wave_stdin && options.observe.is_none();
    let mut was_active = false;
    let mut entered_at = None;
    let mut waved_at = None;
    let mut departed_at = None;
    let mut end_tick = seconds as usize * HZ;
    let mut pending_image = false;
    let mut mid_sip = false;
    let mut study_cast = StudyCast::default();
    let mut samples = Vec::new();
    let mut bytes = 0usize;
    let mut step_times = Vec::new();
    let mut lag_s = 0.0f64;
    let epoch = Instant::now();
    let mut tick = 0;
    // Vary the time of the external input independently of the guest's
    // decisions. The resident can ignore it, answer in passing or pause.
    let wave_delay = 8. + f64::from(seed.wrapping_mul(2_654_435_761) % 2400) * 0.01;
    while tick < end_tick {
        let time = tick as f64 * dt;
        if options.planner || options.wave_stdin {
            // Do not give the planner extra time during an expensive render.
            // Keep every fixed update, including on an overrun.
            let deadline = epoch + Duration::from_secs_f64(time);
            if let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
                std::thread::sleep(remaining);
            }
            lag_s = lag_s.max(deadline.elapsed().as_secs_f64());
        }
        let start = Instant::now();
        life.step(&net, &fleet, [0., 0.], 9. + time / 3600., time, dt, &[]);
        step_times.push(start.elapsed().as_secs_f64() * 1000.);
        if followed.is_none() {
            let candidate = life
                .active_cafe_decisions()
                .filter(|d| {
                    !d.staff
                        && options.follow.is_none_or(|id| id == d.cid)
                        && !matches!(d.intent, CafeIntent::Leave | CafeIntent::Consider)
                })
                .min_by(|a, b| {
                    let distance = |i: usize| {
                        let p = life.citizens[i].pos;
                        (p[0] - door_x).hypot(p[1])
                    };
                    distance(a.actor_index)
                        .total_cmp(&distance(b.actor_index))
                        .then(a.cid.cmp(&b.cid))
                })
                .map(|d| d.cid);
            if let Some(id) = candidate
                && life.follow_citizen(Some(id))
            {
                followed = Some(id);
                eprintln!("following resident {id} at {time:.2}s");
            }
        }
        if observer.sample(&mut life, tick, time) {
            waved_at.get_or_insert(time);
        }
        if let Some(id) = followed {
            if life.cafe_active(id) {
                was_active = true;
                if let Some(p) = life.followed_position()
                    && p[2] < -0.5
                {
                    let entered = *entered_at.get_or_insert(time);
                    if automatic_wave && waved_at.is_none()
                        && time >= entered + wave_delay
                        && life.wave_at_followed(id, time)
                    {
                        waved_at = Some(time);
                        eprintln!("greeting accepted at {time:.3}s");
                    }
                }
            } else if was_active && departed_at.is_none() {
                departed_at = Some(time);
                if options.observe.is_none() && options.seconds.is_none() {
                    end_tick = end_tick.min(tick + 3 * HZ);
                }
            }
        }

        for d in life.active_cafe_decisions() {
            if revisions.insert(d.cid, d.revision) == Some(d.revision) {
                continue;
            }
            let c = &life.citizens[d.actor_index];
            changes.push(json!({"tick":tick,"time":time,"pos":c.pos,"yaw":c.yaw,"decision":d}));
            if Some(d.cid) == followed {
                eprintln!(
                    "{time:7.2}s id={} {:?} {:?} wallet={} position={:.2?}",
                    d.cid, d.intent, d.outcome, d.balance_cents, c.pos
                );
                pending_image = true;
            }
        }
        for event in life.recent_dialogue_events() {
            speech.observe(event)?;
        }
        // Track the mouth as a turn moves. Positions in this small
        // district are already world coordinates (the origin is zero).
        if tick % (HZ / 10) == 0 {
            for e in speech
                .sources
                .values()
                .rev()
                .take_while(|e| time - e.started_at_s < 15.)
            {
                let age = time - e.started_at_s;
                if e.text.is_empty() || age < 0. || age > f64::from(e.est_duration_s) + 1. {
                    continue;
                }
                if let Some(c) = life.citizens.iter().find(|c| c.id == e.speaker_id) {
                    speakers.push(json!({"tick":tick, "id":c.id,
                        "pos":[c.pos[0], e.world_pos[1], c.pos[1]],"yaw":c.yaw}));
                }
            }
        }
        if !options.survey && tick % (HZ / FPS) == 0 {
            let mut packet = AgentBuffer::default();
            life.write_output(&mut packet, [0., 0.]);
            study_cast.observe(&life, &packet);
            let at_lips = packet.npc_rich.iter().any(|r| {
                Some(r.citizen_id) == followed
                    && r.activity_hint == eo_sim::output::NpcActivityHint::SitDrink
                    && (0.45..0.60).contains(&r.hint_progress)
            });
            pending_image |= at_lips && !mid_sip;
            mid_sip = at_lips;
            // Dialogue is retained once per utterance above. The pose feed
            // reads the mixer cues, never this sliding two-second window.
            packet.npc_dialogue = Vec::new();
            packet.walkers.shrink_to_fit();
            packet.npc_rich.shrink_to_fit();
            bytes += sample_bytes(&packet);
            ensure!(
                bytes <= 512 * 1024 * 1024,
                "visit exceeded the 512 MiB pose input limit. Use a shorter --seconds or --survey"
            );
            let subject = life
                .followed_position()
                .map(|p| Vec3::from(p.map(|x| x as f32)));
            samples.push((tick, std::mem::take(&mut pending_image), packet, subject));
        }
        tick += 1;
    }
    let planner = life.planner_stats();
    let dialogue = life.dialogue_stats();
    let diagnostics = life.cafe_diagnostics();
    let elapsed = epoch.elapsed().as_secs_f64();
    drop(life);
    let mut tripod = Tripod::default();
    let mut camera_frames = Vec::new();
    if options.pan {
        let room = background.as_ref().context("panning requires a room")?;
        for (_, _, _, subject) in &samples {
            camera_frames.push(tripod.advance(room, *subject, 1. / FPS as f32));
        }
    }
    let mut report = json!({
        "source": "npc_sandbox", "seed":seed,"hz":HZ, "ticks":tick,"fps":FPS, "frames":0,
        "listener":EYE.to_array(), "aim":AIM.to_array(), "followed":followed, "track":options.track || options.pan,
        "camera_frames":camera_frames,
        "entered_at_s":entered_at, "wave_at_s":waved_at,"departed_at_s":departed_at,
        "observer":{
            "from_start":options.observe, "activities":observer.history, "attempts":observer.attempts,
            "wave_source":if automatic_wave { "seeded" } else if options.wave_stdin { "stdin" } else { "none" },
        },
        "fixture_types":types, "placements":placements,
        "peak_heroes":0,"peak_contacts":0,"changes":changes,
        "dialogue":speech.sources.values().collect::<Vec<_>>(), "speakers":speakers,
        "statistics":diagnostics,"planner":planner, "exchanges":{
           "requests":dialogue.exchange_requests, "late":dialogue.exchange_late_results,
           "interruptions":dialogue.exchange_interruptions, "turns":dialogue.exchange_turns,
           "model_turns":dialogue.exchange_model_turns,"max_wait_ms":dialogue.exchange_max_wait_ms,
        },
        "pose_input_bytes":bytes, "step_ms":timings(&mut step_times),
        "observation_elapsed_s":elapsed, "pacing_lag_s":lag_s,
    });
    serde_json::to_writer_pretty(std::fs::File::create(dir.join("visit.json"))?, &report)?;
    if options.survey {
        eprintln!(
            "survey {tick} ticks, {} committed events, planner {planner:?}",
            speech.sources.len()
        );
        return Ok(());
    }
    if options.neural {
        let mixer = std::env::current_exe()?
            .with_file_name(format!("npc_voice_demo{}", std::env::consts::EXE_SUFFIX));
        let status = Command::new(&mixer)
            .env_remove("EO_NPC_LLM_URL")
            .args(["--backend", "neural", "--visit"])
            .arg(dir.join("visit.json"))
            .arg("--out")
            .arg(dir)
            .status()
            .with_context(|| format!("start {}", mixer.display()))?;
        ensure!(status.success(), "neural voice mix failed");
        let mut mixed = Speech::new(seed, Some(&dir.join("speech.json")))?;
        for event in speech.sources.into_values() {
            mixed.observe(event)?;
        }
        speech = mixed;
    }
    if let Some(track) = &speech.track {
        ensure!(
            track.camera_frames.len() == camera_frames.len()
                && track.camera_frames.iter().flatten().zip(camera_frames.iter().flatten())
                    .all(|(a, b)| (a-b).abs() < 1e-5),
            "the sound and picture have different camera directions"
        );
    }
    let cast = Cast::load(&paths.repo_root, options.metahuman_crowd, options.people_wardrobe)?;
    let slots = if options.mixed_cast {
        study_cast.assign(&cast.library.meta, true)?
    } else {
        study_cast.allocate(&cast.library.meta)?
    };
    eo_agents::npc_live_motion::set_enabled(true);
    let mut feeder = Feeder::new(cast.library.clone(), Ground::Flat, None, 11)?;
    feeder.hero = FeedHeroConfig {
        live_pose: true,
        max_live_slots: 16,
        live_radius_m: 13.,
        ..Default::default()
    };
    feeder.context.cam_pos = EYE.to_array();
    feeder.walk_map = net.walk_map.clone();
    feeder.life.handheld_props = true;
    let background = background.context("rendering requires a furnished room")?;
    let mut encoder = options
        .record
        .then(|| Encoder::open(dir, options.neural))
        .transpose()?;

    let mut frame = Frame::default();
    let mut instances = vec![];
    let mut feed_times = vec![];
    let mut slowest_feed = (0.0f64, 0usize, 0usize);
    let mut images = 0usize;
    let mut frames = 0usize;
    let mut history = BTreeMap::<u32, ContactHistory>::new();
    let mut motion = BTreeMap::<u32, ContactStats>::new();
    // The general contact log is thinned. Preserve both frames around
    // every resident's worst material slip at full presentation rate.
    let mut last_pose = BTreeMap::new();
    let mut peak_slip = BTreeMap::new();
    let mut peak_swing = BTreeMap::new();
    let mut extrema = BTreeMap::<u32, BTreeMap<&str, (f32, usize)>>::new();
    let mut peak_samples = BTreeMap::<u32, BTreeMap<&str, _>>::new();
    let mut cast_by_id = BTreeMap::new();
    let mut peak_heroes = 0;
    let mut max_contacts = 0;
    let mut last_pose_report = 0;
    let mut poses = std::io::BufWriter::new(std::fs::File::create(dir.join("contacts.jsonl"))?);
    let mut posture = options.contact_detail.then(|| super::posture::PostureAudit::new(&cast.library, dir, frontage)).transpose()?;
    let mut sips = options.contact_detail.then(|| super::sips::SipAudit::new(&cast.library, dir)).transpose()?;
    let mut skin = options.contact_detail.then(|| super::digits::SkinAudit::new(&cast.library, dir)).transpose()?;
    let mut lips = if options.contact_detail {
        super::lips::LipAudit::new(&cast.library, dir, speech.track.is_some())?
    } else {
        None
    };
    // Drain the observed frames once. Voice preparation and drawing do
    // not steer or re-run the simulation.
    let mut lens = options.track.then(FollowView::default);
    for (sample_tick, save, mut buffer, subject) in samples {
        apply_study_cast(&mut buffer, &slots);
        if let Some(lens) = &mut lens {
            lens.advance(&background, subject, 1. / FPS as f32);
        }
        let tick = sample_tick;
        let time = tick as f64 * dt;
        frame.time = time;
        frame.regions.clear();
        frame.regions.push(buffer);
        let start = Instant::now();
        feeder.set_live_speech(speech.cues(tick, &frame.regions[0])?);
        instances.clear();
        feeder.build(&frame, &mut instances);
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        feed_times.push(elapsed);
        let actors = &feeder.hero_output;
        if elapsed > slowest_feed.0 {
            slowest_feed = (elapsed, tick, actors.instances.len());
        }
        peak_heroes = peak_heroes.max(actors.instances.len());
        if let Some(audit) = &mut lips {
            audit.sample(&cast, &feeder, &frame.regions[0], &instances, tick, &background, dir)?;
        }
        let contacts = feeder.interaction_diagnostics();
        max_contacts = max_contacts.max(contacts.len());
        for pose in contacts {
            // Only compare the same physical object, owner and hand on
            // consecutive frames with a closed, attached grip.
            let grip = (|| {
                if !pose.object_attached || pose.hand_weight < 0.99 {
                    return None;
                }
                let object = pose.object_id?;
                let target = frame.regions[0]
                    .npc_rich
                    .iter()
                    .find(|r| r.citizen_id == pose.citizen_id)?
                    .interaction?;
                let hand = [target.hand, target.carry]
                    .into_iter()
                    .flatten()
                    .find(|h| h.object_id == object)?;
                Some(Grip {
                    object,
                    left: hand.left,
                    hand: pose.hand_world?.into(),
                    target: pose.object_world?.into(),
                })
            })();
            let id = pose.citizen_id;
            if let Some(audit) = &mut posture {
                audit.sample(&cast, actors, &instances, pose, tick, Some(id) == followed)?;
            }
            if let Some(audit) = &mut skin
                && let Some(rich) = frame.regions[0].npc_rich.iter().find(|r| r.citizen_id == id)
            {
                audit.sample(&cast, actors, &instances, pose, rich, tick)?;
            }
            if let Some(sips) = &mut sips
                && pose.object_attached
                && let Some(centre) = pose.object_world
                && let Some(rich) = frame.regions[0].npc_rich.iter().find(|r| r.citizen_id == id)
                && rich.activity_hint == eo_sim::output::NpcActivityHint::SitDrink
            {
                sips.sample(
                    &cast, actors, &instances, pose.agent_index as usize, id, centre.into(),
                    rich.hint_progress, tick, &background, dir, Some(id) == followed,
                )?;
            }
            if let Some(model) = instances.get(pose.agent_index as usize)
                && let Some(name) = cast.library.meta.model_names.get(model.model as usize)
            {
                let previous = cast_by_id.entry(id).or_insert(name);
                ensure!(
                    *previous == name,
                    "resident {id} changed models at tick {tick}"
                );
            }
            let prior = last_pose.insert(id, (tick, *pose));
            let h = history.entry(id).or_default();
            if let Some(stats) = h.published(actors, pose, time, 1. / FPS as f32, grip) {
                let peaks = extrema.entry(id).or_default();
                let mut peak = |name: &'static str, value: f32| {
                    if value > 0. {
                        let p = peaks.entry(name).or_default();
                        if value > p.0 {
                            *p = (value, tick);
                            peak_samples.entry(id).or_default().insert(name, *pose);
                        }
                    }
                };
                // Inspect all displayed samples, including the frames
                // between the five-per-second diagnostic records.
                peak("trunk_yaw_deg", stats.max_trunk_yaw_deg);
                peak("head_yaw_deg", stats.max_head_yaw_deg);
                peak("head_pitch_deg", stats.max_head_pitch_deg);
                peak("eye_yaw_deg", stats.max_eye_yaw_deg);
                peak("finger_reversal_rad_s", stats.max_finger_reversal_rad_s);
                peak("finger_speed_rad_s", stats.max_finger_speed_rad_s);
                peak("finger_accel_rad_s2", stats.max_finger_accel_rad_s2);
                peak("finger_jerk_rad_s3", stats.max_finger_jerk_rad_s3);
                peak("grip_drift_m_s", stats.max_grip_drift_m_s);
                peak("contact_travel_m", stats.max_contact_travel_m);
                peak("sliding_m_s", stats.max_sole_slip_m_s);
                peak("leg_rad", pose.max_leg_delta_rad);
                peak("planted_m", pose.foot_slide_m);
                peak("sole_m", pose.sole_error_m);
                if let Some(feet) = pose.walking_feet {
                    for foot in feet.into_iter().filter(|f| f.planted && f.measured_skin) {
                        peak(
                            "tread_m",
                            foot.clearance_m[0].min(foot.clearance_m[1]).abs(),
                        );
                    }
                }
                peak("support_m", pose.foot_support_miss_m.unwrap_or_default());
                peak("joint_rad", pose.max_joint_delta_rad);
                peak("penetration_m", pose.penetration_m);
                if pose.hand_weight >= 0.99 {
                    peak("grip_m", pose.grip_error_m.unwrap_or_default());
                }
                if let Some(other) = pose.carry {
                    peak("other_penetration_m", other.penetration_m);
                    if other.hand_weight >= 0.99 {
                        peak("other_grip_m", other.grip_error_m.unwrap_or_default());
                    }
                }
                let totals = motion.entry(id).or_default();
                if stats.max_planted_slip_m_s > totals.max_planted_slip_m_s
                    && let Some((before, old)) = prior
                {
                    peak_slip.insert(id, json!({
                        "before_tick":before, "tick":tick, "speed_m_s":stats.max_planted_slip_m_s,
                        "from":old, "to":pose,
                    }));
                }
                if stats.max_sole_slip_m_s > totals.max_sole_slip_m_s
                    && let Some((before, old)) = prior
                {
                    peak_swing.insert(
                        id,
                        json!({
                            "before_tick":before, "tick":tick, "speed_m_s":stats.max_sole_slip_m_s,
                            "from":old, "to":pose,
                        }),
                    );
                }
                totals.merge(stats);
            }
        }
        if !contacts.is_empty()
            && (options.contact_detail || tick >= last_pose_report + HZ / 5 || save)
        {
            last_pose_report = tick;
            // Both measurements end before the audit, rasterization or
            // encoding. The outer period also includes the speech inputs.
            serde_json::to_writer(&mut poses, &json!({
                "tick":tick, "contacts":contacts,
                "feed_ms":elapsed, "build_ms":feeder.last_ms, "poses":actors.instances.len(),
            }))?;
            writeln!(poses)?;
        }
        let checkpoint = (save || (tick % (10 * HZ) == 0 && images < 16)) && images < 48;
        if encoder.is_some() || checkpoint {
            let mut scene = if options.pan {
                tripod.frame(&background, camera_frames[tick / (HZ / FPS)], WIDTH, HEIGHT)
            } else {
                background.clone()
            };
            cast.paint(&mut scene, actors, &instances);
            let image = lens
                .as_ref()
                .map_or_else(|| scene.image(), |lens| lens.image(&scene));
            if let Some(encoder) = &mut encoder {
                encoder.push(&image.rgb)?;
                frames += 1;
            }
            if checkpoint {
                image.save_png(&dir.join(format!("room-{tick:06}.png")))?;
                images += 1;
            }
        }
        if tick % (30 * HZ) == 0 {
            eprintln!(
                "time={time:.1}s, {} live palettes, {} rendered bodies and props, {} contacts",
                actors.instances.len(),
                instances.len(),
                contacts.len()
            );
        }
    }
    if let Some(encoder) = &mut encoder {
        encoder.finish()?;
        ensure!(frames == tick.div_ceil(HZ / FPS), "missing video frames");
    }
    if let Some(track) = &speech.track {
        ensure!(
            track.ticks == tick && track.followed == followed,
            "speech from another visit"
        );
        ensure!(
            track
                .lines
                .keys()
                .all(|id| speech.sources.get(id).is_some_and(|e| !e.text.is_empty())),
            "simulation omitted a recorded line"
        );
        // A 30 Hz movie ends on the last even tick. The audio may have
        // one more 60 Hz sample for the last half of the final frame.
        ensure!(
            track.frames.iter().all(|f| f.tick + 1 == tick
                && f.tick % (HZ / FPS) != 0
                && speech
                    .sources
                    .get(&f.utterance_id)
                    .is_some_and(|e| e.speaker_id == f.citizen_id)),
            "speech extends past the last picture"
        );
    }
    poses.flush()?;
    if let Some(audit) = &mut lips {
        audit.flush()?;
    }
    report["frames"] = json!(frames);
    report["peak_heroes"] = json!(peak_heroes);
    report["peak_contacts"] = json!(max_contacts);
    report["feed_ms"] = timings(&mut feed_times);
    report["slowest_feed"] = json!({
        "elapsed_ms":slowest_feed.0, "tick":slowest_feed.1, "live_poses":slowest_feed.2,
    });
    if options.metahuman_crowd {
        let pack = cast.library.meta.metahuman_actor.as_ref().context("crowd was not installed")?;
        ensure!(pack.portrait_model().is_none(), "expected a resident collection");
        let mut generated = Vec::new();
        let mut measured = Vec::new();
        let mut identities = BTreeMap::<usize, Vec<u32>>::new();
        for (&id, &name) in &cast_by_id {
            let slot = usize::from(*slots.get(&id).context("missing resident assignment")?);
            let model = cast.library.meta.people_models[slot];
            ensure!(
                cast.library.meta.model_names.get(model as usize) == Some(name),
                "resident {id} did not draw the assigned model"
            );
            if let Some(slot) = slot.checked_sub(pack.first_pool) {
                let group = pack.identity_group(slot).context("missing resident identity")?;
                identities.entry(group).or_default().push(id);
                if pack.actor_bind(model).is_some() {
                    measured.push(id);
                }
            } else {
                generated.push(id);
            }
        }
        if !options.mixed_cast {
            ensure!(generated.is_empty(), "unexpected stand-in");
        }
        ensure!(generated.len() < cast_by_id.len(), "no fitted actor was evaluated");
        report["collection"] = json!({
            "wardrobe":options.people_wardrobe, "mixed":options.mixed_cast,
            "generated_residents":generated, "measured_residents":measured,
            "distinct_faces":identities.len(), "resident_ids_by_fitted_face":identities,
            "sha256":pack.manifest_sha256, "targets":pack.target_count(),
            "expression_source_sha256":pack.expression_source_sha256,
            "looks":pack.models.len(), "morph_deltas":cast.library.morph_deltas.len(),
            "hd_heads":cast.library.hd_heads.len(), "strand_grooms":cast.library.strand_grooms.len(),
        });
    }
    report["cast"] = serde_json::to_value(cast_by_id)?;
    report["peak_slip"] = serde_json::to_value(peak_slip)?;
    report["peak_swing"] = serde_json::to_value(peak_swing)?;
    report["peak_value_tick"] = serde_json::to_value(extrema)?;
    report["peak_samples"] = serde_json::to_value(peak_samples)?;
    report["motion"] = serde_json::to_value(motion)?;
    report["speech_track"] = json!(speech.track.is_some());
    serde_json::to_writer_pretty(std::fs::File::create(dir.join("visit.json"))?, &report)?;
    eprintln!(
        "sandbox {} ticks, {} consecutive video frames, {} dialogue events, {} maximum live poses, {} contacts",
        tick,
        frames,
        speech.sources.len(),
        peak_heroes,
        max_contacts
    );
    if let Some(audit) = &mut posture {
        audit.flush()?;
    }
    if let Some(sips) = sips.as_mut() {
        sips.flush()?;
    }
    if let Some(audit) = &mut skin {
        audit.flush()?;
    }
    ensure!(peak_heroes > 0, "no live palettes");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track() -> Track {
        Track {
            seed: 2,
            followed: Some(7),
            hz: HZ,
            ticks: 720,
            listener: EYE.to_array(),
            aim: AIM.to_array(),
            camera_frames: vec![],
            frames: Vec::new(),
            playback: vec![Playback {
                id: 9,
                speaker: 7,
                tick: 73,
            }],
            lines: BTreeMap::from([(9, "Hi!".to_owned())]),
        }
    }

    #[test]
    fn short_recorded_clip_leaves_silence_until_the_turn_ends() {
        use eo_sim::output::NpcRichState;

        let mut speech = Speech::new(2, None).unwrap();
        let mut npc = NpcRichState {
            citizen_id: 7,
            walker_id: 107,
            ..Default::default()
        };
        npc.behavior.is_speaking = true;
        npc.expression.speaking = 0.8;
        let mut buffer = AgentBuffer::default();
        buffer.npc_rich.push(npc);

        // Without audio, the pose controller can still supply fallback speech.
        assert!(
            speech.cues(90, &buffer).unwrap()[&7]
                .speech_viseme
                .is_none()
        );

        // The simulated turn is still active, but the track has no more frames.
        speech.track = Some(track());
        let cues = speech.cues(90, &buffer).unwrap();
        assert_eq!(cues[&7].speech_viseme, Some(Default::default()));
        assert_eq!(cues[&107].speech_viseme, cues[&7].speech_viseme);

        buffer.npc_rich[0].behavior.is_speaking = false;
        assert!(
            speech.cues(92, &buffer).unwrap()[&7]
                .speech_viseme
                .is_none()
        );
    }

    #[test]
    fn timings_keep_the_entire_tail_and_the_budget_boundary() {
        assert!(timings(&mut []).is_null());
        let mut sample = vec![1.; 1000];
        sample[12] = 10.;
        sample[0] = 45.;
        sample[1..=10].fill(7.);
        let report = timings(&mut sample);
        assert_eq!(report["p95"], 1.);
        assert_eq!(report["p99"], 7.);
        assert_eq!(report["p99_9"], 10.);
        assert_eq!(report["max"], 45.);
        assert_eq!(report["at_least_10_ms"], 2);
        assert_eq!(timings(&mut [0.31])["median"], 0.31);
    }

    #[test]
    fn study_cast_keeps_the_first_assignments_and_matches_voice_profiles() {
        let mut meta = Meta::default();
        // A non-identity mapping catches confusion between pool and GPU indices.
        meta.model_names = vec![
            "car".into(),
            "business-female-01".into(),
            "male-adult-01".into(),
            "female-adult-02".into(),
            "business-male-02".into(),
        ];
        meta.people_models = vec![3, 4, 1, 2];
        let mut cast = StudyCast::default();
        cast.adults.extend([
            (12, VoiceGender::Feminine),
            (16, VoiceGender::Neutral),
            (33, VoiceGender::Neutral),
            (40, VoiceGender::Masculine),
        ]);
        let slots = cast.allocate(&meta).unwrap();
        let distinct: std::collections::BTreeSet<_> = slots.values().collect();
        assert_eq!(distinct.len(), 4);
        cast.adults.push((0, VoiceGender::Feminine));
        let with_arrival = cast.allocate(&meta).unwrap();
        for (&id, &slot) in &slots {
            assert_eq!(with_arrival[&id], slot);
        }
        assert_eq!(meta.person_female(slots[&12] as usize), Some(true));
        assert_eq!(meta.person_female(slots[&40] as usize), Some(false));
        assert_eq!(meta.person_female(slots[&16] as usize), Some(false));
        assert_eq!(meta.person_female(slots[&33] as usize), Some(true));
        assert_eq!(cast.allocate(&meta).unwrap(), with_arrival);
        meta.people_models = vec![3, 1];
        assert!(cast.allocate(&meta).is_err());
    }

    #[test]
    fn mixed_cast_uses_distinct_faces_before_outfits_and_reports_missing_profiles() {
        let mut meta = Meta::default();
        meta.model_names = [
            "original-female",
            "original-male",
            "fitted-female-1",
            "fitted-female-2",
        ]
        .map(String::from)
        .into();
        meta.people_models = vec![0, 1, 2, 3];
        let mut cast = StudyCast::default();
        let faces = [0, 1, 2, 2];
        cast.adults = vec![(1, VoiceGender::Feminine), (2, VoiceGender::Feminine)];
        let strict = cast.assign_faces(&meta, &faces, 2, false).unwrap();
        assert!(strict[&1] >= 2 && strict[&2] >= 2);
        assert_ne!(strict[&1], strict[&2]);
        cast.adults.push((3, VoiceGender::Masculine));
        assert!(cast.assign_faces(&meta, &faces, 2, false).is_err());
        let mixed = cast.assign_faces(&meta, &faces, 2, true).unwrap();
        assert_eq!(mixed[&1], strict[&1]);
        assert_eq!(mixed[&2], 0);
        assert_eq!(mixed[&3], 1);
    }

    #[test]
    fn study_cast_survives_reentry_and_hands_the_same_model_to_the_driver() {
        use eo_sim::output::{NpcRichState, VehicleRichState};

        let slots = BTreeMap::from([(12, 5)]);
        let mut packet = AgentBuffer::default();
        packet.npc_rich.push(NpcRichState {
            citizen_id: 12,
            walker_id: 9,
            ..Default::default()
        });
        packet.npc_rich.push(NpcRichState {
            citizen_id: 12,
            walker_id: 10,
            body_kind: NpcBodyKind::CompanionDog,
            ..Default::default()
        });
        packet.vehicle_rich.push(VehicleRichState {
            seated_driver_citizen_id: 12,
            ..Default::default()
        });
        apply_study_cast(&mut packet, &slots);
        assert_eq!(packet.npc_rich[0].avatar_override, 5);
        assert_eq!(packet.npc_rich[1].avatar_override, AVATAR_DEFAULT);
        assert_eq!(packet.vehicle_rich[0].driver_avatar_override, 5);
        packet.npc_rich[0].walker_id = 17;
        packet.npc_rich[0].avatar_override = AVATAR_DEFAULT;
        apply_study_cast(&mut packet, &slots);
        assert_eq!(packet.npc_rich[0].avatar_override, 5);
    }

    #[test]
    fn recorded_speech_must_match_the_autonomous_turn_and_clock() {
        let track = track();
        let now = 73. / HZ as f64;
        track.check(9, 7, now, "Hi!").unwrap();
        assert!(track.check(9, 7, now + 1. / HZ as f64, "Hi!").is_err());
        assert!(track.check(9, 6, now, "Hi!").is_err());
        assert!(track.check(8, 7, now, "Hi!").is_err());
        assert!(track.check(9, 7, now, "Hi?").is_err());
    }
}

#[cfg(test)]
mod installed {
    use super::*;
    use eo_sim::cafe::{CafeOutcome, CafeRecord};
    use eo_sim::interaction::{Use, belonging};
    use eo_sim::output::HeldPropKind;
    use std::collections::BTreeMap;

    /// A borrowed phone pose must not silently swap the object in a
    /// seated guest's hands while a real drink is off the table.
    #[test]
    #[ignore = "requires the original household item meshes"]
    fn fitted_guests_keep_their_cups_through_each_sip() -> Result<()> {
        use eo_sim::output::NpcActivityHint;
        let paths = DataPaths::discover()?;
        let record = Room::load(&paths.repo_root)?.record;
        let (net, mut life) = district(&paths, &record, 71)?;
        let mut samples = BTreeMap::<u32, usize>::new();
        let fleet = Fleet::default();
        for tick in 0..290 * HZ {
            let time = tick as f64 / HZ as f64;
            life.step(&net, &fleet, [0.; 2], 9. + time / 3600., time, 1. / HZ as f64, &[]);
            if tick % (HZ / FPS) != 0 {
                continue;
            }
            let mut packet = AgentBuffer::default();
            life.write_output(&mut packet, [0.; 2]);
            for rich in &packet.npc_rich {
                if rich.activity_hint != NpcActivityHint::SitDrink {
                    continue;
                }
                *samples.entry(rich.citizen_id).or_default() += 1;
                let c = life.citizens.iter().find(|c| c.id == rich.citizen_id).unwrap();
                assert_eq!(c.held_prop, HeldPropKind::CoffeeCup, "{tick} {}", c.id);
                assert_eq!(rich.held_prop, c.held_prop, "{tick} {} {:?} {:?}", c.id, rich.interaction, rich.social_state);
                assert!(rich.set_down[0].is_nan(), "two copies at {tick}");
                let hand = rich.interaction.and_then(|pose| pose.hand);
                assert!(hand.is_some(), "missing grip at tick {tick} for {}", c.id);
            }
        }
        eprintln!("observed {samples:?} seated drink samples");
        assert!(samples.len() >= 2 && samples.values().sum::<usize>() >= FPS * 10);
        Ok(())
    }

    /// The backless seat can swivel. The cup and its owner must agree
    /// with the counter even when the sitter is facing along the edge.
    #[test]
    #[ignore = "requires the original household item meshes"]
    fn fitted_stool_keeps_cup_on_the_counter_and_in_the_owners_reach() -> Result<()> {
        use eo_sim::interaction::{Use, belonging};
        use eo_sim::life::{CitizenLeg, VenueStage};
        use eo_sim::output::HeldPropKind;
        use eo_sim::venues::SmartSlotKind;

        let paths = DataPaths::discover()?;
        let record = Room::load(&paths.repo_root)?.record;
        let geometry = record.counter_geometry.as_ref().unwrap();
        let places = &geometry.seat_landings;
        let (net, mut life) = district(&paths, &record, 5)?;
        let mut placed = BTreeMap::new();
        let mut arrivals = BTreeMap::new();
        let mut lowered = 0;
        let mut crossings = 0;
        let edge = record
            .solid
            .iter()
            .filter(|s| s[0] <= record.pickup[0] && record.pickup[0] <= s[1] && s[2] >= record.pickup[1])
            .map(|s| s[2])
            .min_by(f64::total_cmp)
            .unwrap();
        let mut lifts = 0;
        let mut rests = 0;
        let fleet = Fleet::default();
        for tick in 0..260 * HZ {
            let time = tick as f64 / HZ as f64;
            life.step(
                &net,
                &fleet,
                [0.; 2],
                9. + time / 3600.,
                time,
                1. / HZ as f64,
                &[],
            );
            let mut packet = AgentBuffer::default();
            life.write_output(&mut packet, [0.; 2]);
            for rich in &packet.npc_rich {
                let Some(c) = life.citizens.iter().find(|c| c.id == rich.citizen_id) else {
                    continue;
                };
                let CitizenLeg::InVenue {
                    venue_id,
                    slot_id: Some(seat),
                    stage: stage @ (VenueStage::CafeSitDown | VenueStage::CafeSeated),
                    ..
                } = c.leg
                else {
                    continue;
                };
                let v = life.venues.get(venue_id).unwrap();
                let n = v.slots[..seat as usize]
                    .iter()
                    .filter(|s| s.kind == SmartSlotKind::CafeSeat)
                    .count();
                let Some([across, height, depth]) = places[n] else {
                    continue;
                };
                let item = belonging(c.id, Use::Carry);
                let expected = [record.pickup[0] - across, height, -record.pickup[1] - depth];
                let cup = life.interactions.get(item).unwrap();
                if stage == VenueStage::CafeSitDown {
                    assert_eq!(cup.occupant, Some(c.id));
                    if let Some(last) = arrivals.insert(c.id, cup.point) {
                        let r = f64::from(cup.radius_m);
                        if -cup.point[2] + r >= edge {
                            assert!(
                                cup.point[1] >= height - 1e-6,
                                "tick {tick} guest {} at {:?}, {last:?} to {:?}, edge {edge} r={r}, goal {expected:?}, {:?}",
                                c.id, c.pos, cup.point, c.leg
                            );
                            if -last[2] + r < edge {
                                assert!(cup.point[1] >= height + 0.015);
                                crossings += 1;
                            }
                        }
                    }
                    continue;
                }
                if let Some(last) = arrivals.remove(&c.id) {
                    for i in 0..3 {
                        assert!((last[i] - expected[i]).abs() < 0.005, "{last:?} to {expected:?}");
                    }
                    lowered += 1;
                }
                if tick % (HZ / 5) != 0 {
                    continue;
                }
                if rich.held_prop == HeldPropKind::CoffeeCup {
                    if placed.remove(&c.id).is_some() {
                        assert!(life.interactions.on_surface(item).is_none());
                        assert_eq!(life.interactions.get(item).unwrap().occupant, Some(c.id));
                        lifts += 1;
                    }
                    continue;
                }
                assert_eq!(cup.owner, Some(c.id));
                assert_eq!(cup.occupant, None);
                assert!(life.interactions.on_surface(item).is_some());
                for i in 0..3 {
                    assert!((cup.point[i] - expected[i]).abs() < 1e-6);
                    assert!((f64::from(rich.set_down[i]) - expected[i]).abs() < 1e-6);
                }
                assert!((c.pos[0] - cup.point[0]).hypot(c.pos[1] - cup.point[2]) < 0.5);
                for lane in &geometry.pickup_offsets {
                    assert!((across - lane).abs() >= 0.15);
                }
                placed.insert(c.id, seat);
                rests += 1;
            }
        }
        eprintln!(
            "observed {crossings} clear edges, {lowered} arrivals, {rests} supported samples and {lifts} regrips at the bar"
        );
        assert!(crossings > 0 && lowered > 0 && rests > 0 && lifts > 0);
        Ok(())
    }

    /// Check against the plan independently of the route solver. Account
    /// for the body beside the jamb even before the root crosses the plane.
    #[test]
    #[ignore = "requires the original household item meshes"]
    fn fitted_entrance_keeps_the_body_off_both_jambs() -> Result<()> {
        let paths = DataPaths::discover()?;
        let record = Room::load(&paths.repo_root)?.record;
        let [width, depth] = record.entry_m.context("fitted entrance")?;
        let [center, face] = record.door;
        let radius = 0.22;
        let fleet = Fleet::default();
        let mut failed = 0;
        for seed in [5, 19, 71, 14, 921, 881, 71_819] {
            let (net, mut life) = district(&paths, &record, seed)?;
            let mut last = BTreeMap::new();
            let mut closest = f64::INFINITY;
            let mut who = None;
            let mut crossed = [0; 2];
            for tick in 0..800 * HZ {
                let time = tick as f64 / HZ as f64;
                life.step(&net, &fleet, [0.; 2], 9. + time / 3600., time, 1. / HZ as f64, &[]);
                for d in life.active_cafe_decisions() {
                    let p = life.citizens[d.actor_index].pos;
                    let outside = p[1] > -face;
                    if let Some((old, before)) = last.insert(d.cid, (tick, outside))
                        && old + 1 == tick && outside != before
                    {
                        crossed[usize::from(outside)] += 1;
                    }
                    let z = p[1] + face;
                    if z < -0.6 || z > depth + 0.6 || p[0].abs() > record.size[0] * 0.5 {
                        continue;
                    }
                    let side = (width * 0.5 - (p[0] - center).abs()).max(0.);
                    let gap = side.hypot(z - z.clamp(0., depth)) - radius;
                    if gap < closest {
                        closest = gap;
                        who = Some((tick, d.cid, d.intent, p));
                    }
                }
            }
            eprintln!("entry seed={seed} in={} out={} min={closest:.7} {who:?}", crossed[0], crossed[1]);
            if closest < -1.0e-6 || crossed.contains(&0) {
                failed += 1;
            }
        }
        assert_eq!(failed, 0, "a body crossed a jamb or the route never passed the door");
        Ok(())
    }

    /// Exercise the placed supports, including the farther of two pickup
    /// pads. The bundled plan alone cannot reproduce its reach boundary.
    #[test]
    #[ignore = "requires the original household item meshes"]
    fn fitted_cafe_mornings_preserve_handovers() -> Result<()> {
        let paths = DataPaths::discover()?;
        let record = Room::load(&paths.repo_root)?.record;
        let mut both_ready = false;
        for seed in [5, 19, 71, 14, 921, 881, 71_819] {
            both_ready |= morning(&paths, &record, seed)?;
        }
        assert!(both_ready, "the fitted second pad was never exercised");
        Ok(())
    }

    fn morning(paths: &DataPaths, record: &CafeRecord, seed: u32) -> Result<bool> {
        let (net, mut life) = district(paths, record, seed)?;
        let mut open = BTreeMap::new();
        let mut handed = 0;
        let mut payments = 0;
        let mut longest = 0;
        let mut simultaneous = 0;
        let fleet = Fleet::default();
        let until = 800 * HZ;
        // Track only the orders made in this window, then follow the
        // outstanding customers to the actual pickup without closing the till.
        for tick in 0..until + 300 * HZ {
            let time = tick as f64 / HZ as f64;
            life.step(
                &net,
                &fleet,
                [0.; 2],
                9. + time / 3600.,
                time,
                1. / HZ as f64,
                &[],
            );
            let counter = life.venues.all()[0].counter.as_ref().unwrap();
            if tick < until {
                simultaneous = simultaneous.max(counter.ready.len());
                for cup in counter
                    .ordered
                    .iter()
                    .chain(&counter.making)
                    .chain(&counter.ready)
                {
                    let d = life.cafe_decision(cup.guest).expect("missing guest");
                    open.entry(cup.guest).or_insert((d.balance_cents, None));
                }
            }
            open.retain(|&id, (balance, ready)| {
                let d = life
                    .cafe_decision(id)
                    .expect("guest disappeared before pickup");
                let c = &life.citizens[d.actor_index];
                assert_eq!(c.id, id);
                assert_eq!(
                    d.balance_cents, *balance,
                    "second charge, seed {seed} guest {id}"
                );
                if counter
                    .ordered
                    .iter()
                    .chain(&counter.making)
                    .any(|cup| cup.guest == id)
                {
                    return true;
                }
                if counter.is_ready(id) {
                    let first = *ready.get_or_insert(tick);
                    assert!(
                        tick - first < 180 * HZ,
                        "seed {seed} guest {id} waiting since {first} at {:?}, {:?}",
                        c.pos,
                        c.leg
                    );
                    return true;
                }
                let since = ready.expect("removed before the drink was ready");
                let item = belonging(id, Use::Carry);
                let cup = life.interactions.get(item).unwrap_or_else(|| {
                    panic!("missing drink at tick {tick}, ready at {since}, seed {seed}, guest {id} at {:?} with {:?}, decision {d:?}, leg {:?}", c.pos, c.held_prop, c.leg)
                });
                assert_eq!(d.outcome, CafeOutcome::Served, "seed {seed} guest {id}");
                assert_eq!(
                    c.held_prop,
                    HeldPropKind::CoffeeCup,
                    "seed {seed} guest {id}"
                );
                assert_eq!((cup.owner, cup.occupant), (Some(id), Some(id)));
                assert!(life.interactions.on_surface(item).is_none());
                handed += 1;
                longest = longest.max(tick - since);
                eprintln!(
                    "fitted pickup hz={HZ} seed={seed} guest={id} ready={since} ticks={}",
                    tick - since
                );
                false
            });
            if tick + 1 == until {
                let d = life.cafe_diagnostics();
                payments = d.payments;
                assert!(payments > 1);
                assert_eq!(
                    d.abandoned_ready + d.abandoned_before_ready,
                    0,
                    "seed {seed}"
                );
                assert_eq!(payments, handed + open.len() as u64, "seed {seed}");
            }
            if tick + 1 >= until && open.is_empty() {
                break;
            }
        }
        eprintln!(
            "fitted sales seed={seed} payments={payments} handed={handed} simultaneous={simultaneous} longest_ticks={longest}"
        );
        assert_eq!(handed, payments, "seed {seed}, outstanding {open:?}");
        Ok(simultaneous >= 2)
    }
}
