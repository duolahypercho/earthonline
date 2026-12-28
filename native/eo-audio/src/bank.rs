//! The sound bank: the clips the game plays, listed with their provenance in
//! `native/assets/audio-manifest.json` (written by
//! `native/tools/write-audio-manifest.mjs` from the automatic screen), read
//! from `<repo>/external/audio` (git-ignored, filled by
//! `scripts/setup-assets.py`) or the folder `EO_AUDIO_ROOT` names instead,
//! and refused unless each file's length and SHA-256 match the manifest.
//!
//! Streaming or in memory is decided per clip by length: clips longer than
//! `stream_over_s` (the ambience, rain and wind beds) stay on disk and are
//! read ahead by the stream thread; the rest are decoded once to 16-bit mono
//! in memory (the one-shots: steps, horns, doors, birds; and the engine loops,
//! which the mixer pitches and loops sample-accurately).

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const MANIFEST_JSON: &str = include_str!("../../assets/audio-manifest.json");
pub const ROOT_ENV: &str = eo_data::external::AUDIO.env;
const RADIO_MANIFEST_JSON: &str = include_str!("../../assets/radio-manifest.json");
const RADIO_SET: eo_data::external::Set = eo_data::external::Set {
    env: "EO_RADIO_ROOT",
    dir: "radio",
};

#[derive(Clone, Debug, Deserialize)]
pub struct ManifestClip {
    pub id: String,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub role: String,
    pub source: String,
    #[serde(default)]
    pub freesound_id: Option<u64>,
    #[serde(default)]
    pub uploader: Option<String>,
    pub licence: String,
    #[serde(default)]
    pub title: String,
    pub rate: u32,
    pub channels: u16,
    pub frames: u32,
    pub lufs: f32,
    pub peak_db: f32,
    /// Level correction toward the role's loudness target, dB.
    pub gain_db: f32,
    /// One-shot slices inside the clip (footsteps: one step each), frames [start, len].
    #[serde(default)]
    pub slices: Vec<[u32; 2]>,
    /// A loop region with its crossfade, frames [start, end, crossfade] (engine and squeal loops).
    #[serde(default, rename = "loop")]
    pub loop_region: Option<[u32; 3]>,
    /// Decode only the first frames (a loop taken from the start of a long recording).
    #[serde(default)]
    pub decode_frames: Option<u32>,
    /// Played through from disk (a bed); else decoded to memory.
    #[serde(default)]
    pub stream: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub stream_over_s: f32,
    pub clips: Vec<ManifestClip>,
}

impl Manifest {
    pub fn embedded() -> Result<Manifest> {
        serde_json::from_str(MANIFEST_JSON).context("audio-manifest.json")
    }
}

pub type ClipId = u32;

#[derive(Debug, Deserialize)]
struct RadioManifest {
    version: u32,
    files: Vec<RadioFile>,
}

#[derive(Debug, Deserialize)]
struct RadioFile {
    station: String,
    title: String,
    artist: String,
    path: String,
    bytes: u64,
    sha256: String,
    url: String,
    source_page: String,
    license: String,
}

#[derive(Debug)]
pub(crate) struct RadioStation {
    pub name: String,
    pub tracks: Vec<ClipId>,
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub id: String,
    pub role: String,
    pub rate: u32,
    pub frames: u32,
    /// Linear gain toward the role's loudness target.
    pub gain: f32,
    /// Decoded 16-bit mono, or None when the clip streams from `path`.
    pub data: Option<Arc<[i16]>>,
    pub path: PathBuf,
    pub channels: u16,
    pub slices: Vec<[u32; 2]>,
    pub loop_region: Option<[u32; 3]>,
    pub lufs: f32,
}

impl Clip {
    pub fn duration_s(&self) -> f32 {
        self.frames as f32 / self.rate.max(1) as f32
    }
    pub fn streamed(&self) -> bool {
        self.data.is_none()
    }
}

#[derive(Debug, Default)]
pub struct Bank {
    pub clips: Vec<Clip>,
    pub by_role: HashMap<String, Vec<ClipId>>,
    pub root: Option<PathBuf>,
    /// Decoded sample memory, bytes.
    pub memory_bytes: usize,
    pub streamed: usize,
    pub load_ms: f64,
    pub errors: Vec<String>,
    pub(crate) radio: Vec<RadioStation>,
}

impl Bank {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn role(&self, r: &str) -> &[ClipId] {
        self.by_role.get(r).map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn clip(&self, id: ClipId) -> Option<&Clip> {
        self.clips.get(id as usize)
    }

    /// The bank's folder this run: the one `EO_AUDIO_ROOT` names, else `<repo>/external/audio`.
    pub fn folder() -> Option<PathBuf> {
        eo_data::external::AUDIO.root()
    }

    /// The bank's folder ([`Bank::folder`]) when it holds a copy (its `MANIFEST.tsv`); else None.
    pub fn root_from_env() -> Option<PathBuf> {
        let p = Self::folder()?;
        p.join("MANIFEST.tsv").is_file().then_some(p)
    }

    /// Load (verify, decode the short clips) every clip of `m` under `root`.
    /// A clip that fails its check is left out and named in `errors`.
    /// The game's bank: the world manifest under `root`, the procedural cues where asked,
    /// then each extra manifest from its own folder.
    pub fn assemble(root: Option<PathBuf>, procedural_cues: bool, extra: &[(Manifest, PathBuf)]) -> Bank {
        let mut b = match (root, Manifest::embedded()) {
            (Some(r), Ok(m)) => Bank::load(&m, &r),
            (_, Err(err)) => Bank { errors: vec![format!("{err:#}")], ..Bank::empty() },
            (None, _) => Bank::empty(),
        };
        if procedural_cues {
            b.attach_procedural_cues(); // (`--audio-cues`)
        }
        for (m, r) in extra {
            b.attach(m, r);
        }
        b
    }

    pub fn load(m: &Manifest, root: &Path) -> Bank {
        let t = std::time::Instant::now();
        let mut b = Bank { root: Some(root.to_path_buf()), ..Default::default() };
        b.attach(m, root);
        b.load_ms = t.elapsed().as_secs_f64() * 1e3;
        b
    }

    /// Add another manifest's clips, read from `root` and checked the same way
    /// (`--npc-life` dogs, `--pigeons`: the shipped animal sounds under
    /// `public/assets/animals/sfx`). Clips already in the bank keep their ids;
    /// a refused clip is named in `errors`.
    pub fn attach(&mut self, m: &Manifest, root: &Path) {
        let t = std::time::Instant::now();
        let b = self;
        for c in &m.clips {
            match load_clip(c, root, m.stream_over_s) {
                Ok(clip) => {
                    if let Some(d) = &clip.data {
                        b.memory_bytes += d.len() * 2;
                    } else {
                        b.streamed += 1;
                    }
                    let id = b.clips.len() as ClipId;
                    b.by_role.entry(clip.role.clone()).or_default().push(id);
                    b.clips.push(clip);
                }
                Err(e) => b.errors.push(format!("{}: {e:#}", c.id)),
            }
        }
        b.load_ms += t.elapsed().as_secs_f64() * 1e3;
    }

    /// For tests and tools: a bank from clips made in memory.
    pub fn from_clips(clips: Vec<Clip>) -> Bank {
        let mut b = Bank::default();
        for c in clips {
            if let Some(d) = &c.data {
                b.memory_bytes += d.len() * 2;
            } else {
                b.streamed += 1;
            }
            let id = b.clips.len() as ClipId;
            b.by_role.entry(c.role.clone()).or_default().push(id);
            b.clips.push(c);
        }
        b
    }

    /// (`--audio-cues`) Add the procedural cues (synth.rs) for every role this bank
    /// has no recorded clip for; a role it has keeps its recordings only.
    pub fn attach_procedural_cues(&mut self) {
        let recorded: std::collections::HashSet<String> = self.by_role.iter().filter(|(_, ids)| !ids.is_empty()).map(|(r, _)| r.clone()).collect();
        for c in crate::synth::procedural_cues() {
            if recorded.contains(&c.role) {
                continue;
            }
            if let Some(d) = &c.data {
                self.memory_bytes += d.len() * 2;
            }
            let id = self.clips.len() as ClipId;
            self.by_role.entry(c.role.clone()).or_default().push(id);
            self.clips.push(c);
        }
    }

    /// Verify the optional station pack before making it available to the mixer.
    pub(crate) fn attach_radio(&mut self) {
        let Some(root) = RADIO_SET.root() else { return };
        if !root.is_dir() {
            if RADIO_SET.from_env() {
                self.errors.push(format!("radio: no pack at {}", root.display()));
            }
            return;
        }
        self.load_radio(RADIO_MANIFEST_JSON, &root);
    }

    fn load_radio(&mut self, json: &str, root: &Path) {
        let manifest = match serde_json::from_str::<RadioManifest>(json) {
            Ok(m) if m.version == 1 => m,
            Ok(m) => {
                self.errors.push(format!("radio: unsupported manifest version {}", m.version));
                return;
            }
            Err(e) => {
                self.errors.push(format!("radio-manifest.json: {e}"));
                return;
            }
        };
        for file in manifest.files {
            let clip = match load_radio_clip(&file, root) {
                Ok(clip) => clip,
                Err(e) => {
                    self.errors.push(format!("radio {}: {e:#}", file.path));
                    continue;
                }
            };
            let id = self.clips.len() as ClipId;
            self.by_role.entry(clip.role.clone()).or_default().push(id);
            self.clips.push(clip);
            self.streamed += 1;
            if let Some(station) = self.radio.iter_mut().find(|s| s.name == file.station) {
                station.tracks.push(id);
            } else {
                self.radio.push(RadioStation { name: file.station, tracks: vec![id] });
            }
        }
    }
}

fn safe_rel(rel: &str) -> Result<()> {
    if rel.is_empty() || rel.split('/').any(|c| c.is_empty() || c == "." || c == ".." || !c.chars().all(|ch| ch.is_ascii_alphanumeric() || "-_.".contains(ch))) {
        bail!("refused path {rel}");
    }
    Ok(())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    digest_hex(&Sha256::digest(bytes))
}

fn digest_hex(digest: &[u8]) -> String {
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn load_radio_clip(c: &RadioFile, root: &Path) -> Result<Clip> {
    safe_rel(&c.path)?;
    if [&c.station, &c.title, &c.artist, &c.url, &c.source_page, &c.license]
        .into_iter()
        .any(|value| value.trim().is_empty())
    {
        bail!("incomplete station metadata");
    }
    let path = root.join(&c.path);
    let mut file = File::open(&path).with_context(|| format!("reading {}", path.display()))?;
    let bytes = file.metadata()?.len();
    if bytes != c.bytes {
        bail!("{bytes} bytes, the manifest says {}", c.bytes);
    }

    // Validate the whole recording without holding it in memory.
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut checked = (&mut file).take(c.bytes.saturating_add(1));
    loop {
        let n = checked.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    if digest_hex(&hasher.finalize()) != c.sha256 {
        bail!("SHA-256 differs from the manifest");
    }
    file.rewind()?;
    let wav = hound::WavReader::new(BufReader::new(file))?;
    let spec = wav.spec();
    let frames = wav.duration();
    let supported_samples = matches!(
        (spec.sample_format, spec.bits_per_sample),
        (hound::SampleFormat::Int, 8 | 16 | 24 | 32) | (hound::SampleFormat::Float, 32)
    );
    if !supported_samples || !matches!(spec.channels, 1 | 2) || spec.sample_rate == 0 || frames < 5 {
        bail!("unsupported radio WAV format");
    }
    Ok(Clip {
        id: format!("{} by {}", c.title, c.artist),
        role: "radio".into(),
        rate: spec.sample_rate,
        frames,
        gain: 1.0,
        data: None,
        path,
        channels: spec.channels,
        slices: vec![],
        loop_region: None,
        lufs: 0.0,
    })
}

fn load_clip(c: &ManifestClip, root: &Path, stream_over_s: f32) -> Result<Clip> {
    safe_rel(&c.path)?;
    let p = c.path.split('/').fold(root.to_path_buf(), |acc, part| acc.join(part));
    let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    if bytes.len() as u64 != c.bytes {
        bail!("{} bytes, the manifest says {}", bytes.len(), c.bytes);
    }
    let sha = sha256_hex(&bytes);
    if sha != c.sha256 {
        bail!("SHA-256 {sha} differs from the manifest");
    }
    let reader = hound::WavReader::new(std::io::Cursor::new(&bytes)).map_err(|e| anyhow!("not a WAV: {e}"))?;
    let spec = reader.spec();
    let frames = reader.duration();
    if spec.sample_rate != c.rate || spec.channels != c.channels || frames != c.frames {
        bail!("header {} Hz x{} {} frames differs from the manifest", spec.sample_rate, spec.channels, frames);
    }
    // Beds longer than the threshold stream; everything else is decoded (a loop only as far as it needs).
    let streamed = c.stream && frames as f32 / spec.sample_rate as f32 > stream_over_s;
    let keep = c.decode_frames.unwrap_or(frames).min(frames);
    let data: Option<Arc<[i16]>> = if streamed { None } else { Some(decode_mono_i16(reader, keep)?.into()) };
    let frames = if streamed { frames } else { keep };
    Ok(Clip {
        id: c.id.clone(),
        role: c.role.clone(),
        rate: spec.sample_rate,
        frames,
        gain: 10f32.powf(c.gain_db / 20.0),
        data,
        path: p,
        channels: spec.channels,
        slices: c.slices.clone(),
        loop_region: c.loop_region,
        lufs: c.lufs,
    })
}

/// Decode a WAV to 16-bit mono (channels averaged; 24/32-bit and float scaled).
pub fn decode_mono_i16<R: std::io::Read>(mut reader: hound::WavReader<R>, max_frames: u32) -> Result<Vec<i16>> {
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let limit = max_frames.min(reader.duration()) as usize;
    let take = limit * ch;
    let mut out = Vec::with_capacity(limit);
    let mut acc = 0f32;
    let mut k = 0usize;
    let mut push = |v: f32, out: &mut Vec<i16>| {
        acc += v;
        k += 1;
        if k == ch {
            out.push(((acc / ch as f32) * 32767.0).round().clamp(-32768.0, 32767.0) as i16);
            acc = 0.0;
            k = 0;
        }
    };
    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, _) => {
            for s in reader.samples::<f32>().take(take) {
                push(s?, &mut out);
            }
        }
        (hound::SampleFormat::Int, 16) => {
            for s in reader.samples::<i16>().take(take) {
                push(s? as f32 / 32768.0, &mut out);
            }
        }
        (hound::SampleFormat::Int, bits) => {
            let scale = 1.0 / (1u64 << (bits - 1)) as f32;
            for s in reader.samples::<i32>().take(take) {
                push(s? as f32 * scale, &mut out);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bank's folder is `<repo>/external/audio` unless EO_AUDIO_ROOT names another.
    #[test]
    fn folder_defaults_to_external() {
        let repo = eo_data::DataPaths::discover().expect("the repository").repo_root;
        match std::env::var_os(ROOT_ENV).filter(|v| !v.is_empty()) {
            Some(v) => assert_eq!(Bank::folder(), Some(PathBuf::from(v))),
            None => assert_eq!(Bank::folder(), Some(repo.join("external").join("audio"))),
        }
    }

    #[test]
    fn verified_radio_streams_cycle_and_rejoin_a_station_in_progress() {
        use crate::{Engine, NULL_RATE, Offline, radio::Radio};
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("eo-radio-{}-{nonce}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let mut files = Vec::new();
        for (station, path, sample, frames) in [
            ("First", "high.wav", 20_000i16, NULL_RATE / 2),
            ("Second", "other.wav", 10_000i16, NULL_RATE * 4),
            ("First", "low.wav", -20_000i16, NULL_RATE / 2),
        ] {
            let wav = root.join(path);
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: NULL_RATE,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&wav, spec).unwrap();
            for _ in 0..frames {
                writer.write_sample(sample).unwrap();
                writer.write_sample(sample).unwrap();
            }
            writer.finalize().unwrap();
            let bytes = fs::read(wav).unwrap();
            files.push(serde_json::json!({
                "station": station,
                "title": path,
                "artist": "Test artist",
                "path": path,
                "bytes": bytes.len(),
                "sha256": sha256_hex(&bytes),
                "url": "https://example.test/track.wav",
                "source_page": "https://example.test/album",
                "license": "CC0-1.0"
            }));
        }
        let mut bad = files[0].clone();
        bad["station"] = "Invalid".into();
        bad["sha256"] = "0".repeat(64).into();
        files.push(bad);

        let mut bank = Bank::empty();
        let manifest = serde_json::json!({ "version": 1, "files": files });
        bank.load_radio(&manifest.to_string(), &root);
        assert_eq!(bank.radio.len(), 2);
        assert_eq!(bank.radio[0].tracks, [0, 2]);
        assert_eq!(bank.streamed, 3);
        assert_eq!(bank.memory_bytes, 0);
        assert_eq!(bank.errors.len(), 1);
        assert!(bank.errors[0].contains("SHA-256"));

        let (mut engine, mut offline) = Engine::offline(Arc::new(bank), NULL_RATE);
        let mut radio = Radio::default();
        let render = |radio: &mut Radio, engine: &mut Engine, offline: &mut Offline, ticks, audible| {
            let mut stereo = Vec::new();
            for _ in 0..ticks {
                stereo.clear();
                radio.frame(engine, 0.01, audible, 1.0);
                offline.render(&mut stereo, NULL_RATE as usize / 100);
            }
            *stereo.last().unwrap()
        };

        assert_eq!(radio.label(&engine), "Off");
        assert!(render(&mut radio, &mut engine, &mut offline, 65, true).abs() < 1e-4);
        radio.cycle(&engine);
        assert_eq!(radio.label(&engine), "First");
        assert!(render(&mut radio, &mut engine, &mut offline, 20, true) < -0.08);
        assert!(render(&mut radio, &mut engine, &mut offline, 37, true) > 0.08);
        assert!(render(&mut radio, &mut engine, &mut offline, 50, false).abs() < 1e-4);
        assert!(render(&mut radio, &mut engine, &mut offline, 20, true) < -0.08);

        radio.cycle(&engine);
        assert_eq!(radio.label(&engine), "Second");
        assert!(render(&mut radio, &mut engine, &mut offline, 20, true) > 0.04);
        radio.cycle(&engine);
        assert_eq!(radio.label(&engine), "Off");
        assert!(render(&mut radio, &mut engine, &mut offline, 20, true).abs() < 1e-4);
        fs::remove_dir_all(root).unwrap();
    }
}
