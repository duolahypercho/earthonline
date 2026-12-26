//! Speech-only observations stage bounded PCM alongside the H.264 stream.
//! A private directory is owned by one encoder and removed on all exit paths.
use super::*;
use eo_audio::npc_voice::{SpeechMix, SpeechSampleCounts, SpeechSync};
use std::fs;
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const RATE: u32 = 48_000;
const SAMPLES_PER_SLOT: u32 = RATE / FPS;

#[derive(Default)]
pub(super) struct Progress {
    // Only the encoder writes. Keep samples and active_samples coherent even
    // if the live status reader happens to overlap a backend update.
    totals: AtomicU64,
    revision: AtomicU64,
    neural_fallback: AtomicU64,
    macos_native: AtomicU64,
    other_sources: AtomicU64,
    mixed_and_resyncs: AtomicU64,
    drift_and_skipped: AtomicU64,
    held: AtomicU64,
}

impl Progress {
    fn publish(&self, written: u32, counts: SpeechSampleCounts, sync: SpeechSync) {
        self.revision.fetch_add(1, Ordering::SeqCst);
        self.neural_fallback.store(
            (u64::from(counts.neural) << 32) | u64::from(counts.fallback),
            Ordering::SeqCst,
        );
        self.macos_native.store(
            (u64::from(counts.macos) << 32) | u64::from(counts.native),
            Ordering::SeqCst,
        );
        self.other_sources.store(
            (u64::from(counts.mock) << 32) | u64::from(counts.unverified),
            Ordering::SeqCst,
        );
        self.mixed_and_resyncs.store(
            (u64::from(counts.mixed) << 32) | u64::from(sync.resyncs),
            Ordering::SeqCst,
        );
        self.drift_and_skipped.store(
            (u64::from(sync.max_drift_samples) << 32) | u64::from(sync.skipped_samples),
            Ordering::SeqCst,
        );
        self.held.store(u64::from(sync.held_samples), Ordering::SeqCst);
        self.totals.store(
            (u64::from(written) << 32) | u64::from(counts.active),
            Ordering::SeqCst,
        );
        self.revision.fetch_add(1, Ordering::SeqCst);
    }

    pub(super) fn status(&self) -> Value {
        let revision = self.revision.load(Ordering::SeqCst);
        let totals = self.totals.load(Ordering::SeqCst);
        let first = self.neural_fallback.load(Ordering::SeqCst);
        let second = self.macos_native.load(Ordering::SeqCst);
        let other = self.other_sources.load(Ordering::SeqCst);
        let mixed = self.mixed_and_resyncs.load(Ordering::SeqCst);
        let drift = self.drift_and_skipped.load(Ordering::SeqCst);
        let held = self.held.load(Ordering::SeqCst);
        let stable = revision % 2 == 0 && revision == self.revision.load(Ordering::SeqCst);
        let neural = (first >> 32) as u32;
        let fallback = first as u32;
        let active = totals as u32;
        // Never wait for the recording worker. If an update is in progress,
        // the next status read will include the complete source breakdown.
        json!({
            "codec":"aac", "sample_rate": RATE, "channels": 2,
            "samples": (totals >> 32) as u32, "active_samples": active,
            "neural_samples": stable.then_some(neural),
            "macos_samples": stable.then_some((second >> 32) as u32),
            "native_samples": stable.then_some(second as u32),
            "fallback_samples": stable.then_some(fallback),
            "mixed_samples": stable.then_some((mixed >> 32) as u32),
            "mock_samples": stable.then_some((other >> 32) as u32),
            "unverified_samples": stable.then_some(other as u32),
            "resyncs": stable.then_some(mixed as u32),
            "max_drift_ms": stable.then(|| (drift >> 32) as f64 * 1000.0 / f64::from(RATE)),
            "skipped_samples": stable.then_some(drift as u32),
            "held_samples": stable.then_some(held as u32)
        })
    }
}

struct Staging(PathBuf);

impl Drop for Staging {
    fn drop(&mut self) {
        for name in ["voice.pcm", "video.mp4", "mux.mp4"] {
            let _ = fs::remove_file(self.0.join(name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}

pub(super) struct Track {
    pcm: fs::File,
    stage: Staging,
    mixer: SpeechMix,
    samples: Vec<i16>,
    progress: Arc<Progress>,
    written: u32,
    counts: SpeechSampleCounts,
}

impl Track {
    pub(super) fn create(path: &std::path::Path, progress: Arc<Progress>) -> Result<Self> {
        let dir = path.with_extension("speech");
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        let stage = Staging(dir);
        let pcm = fs::File::create_new(stage.0.join("voice.pcm"))?;
        Ok(Self {
            pcm,
            stage,
            mixer: SpeechMix::default(),
            samples: Vec::new(),
            progress,
            written: 0,
            counts: SpeechSampleCounts::default(),
        })
    }

    pub(super) fn video(&self) -> PathBuf {
        self.stage.0.join("video.mp4")
    }

    /// A repeated image occupies the entire interval until the next captured
    /// image. Advance the same snapshot through that interval at the PCM rate.
    /// Limit the working buffer to one second even after a long surface stall.
    pub(super) fn append(&mut self, snapshot: &SpeechFrame, slots: u32) -> Result<()> {
        let mut frames = slots
            .checked_mul(SAMPLES_PER_SLOT)
            .context("speech duration overflow")?;
        self.mixer.begin_interval(snapshot);
        while frames > 0 {
            let count = frames.min(RATE);
            let block = self
                .mixer
                .render(snapshot, count as usize, &mut self.samples);
            ensure!(
                self.samples.len() == count as usize * 2,
                "invalid resident speech sample count"
            );
            self.pcm.write_all(bytemuck::cast_slice(&self.samples))?;
            self.written += count;
            self.counts.active += block.active;
            self.counts.neural += block.neural;
            self.counts.macos += block.macos;
            self.counts.native += block.native;
            self.counts.fallback += block.fallback;
            self.counts.mock += block.mock;
            self.counts.unverified += block.unverified;
            self.counts.mixed += block.mixed;
            self.progress.publish(self.written, self.counts, self.mixer.sync());
            frames -= count;
        }
        Ok(())
    }

    pub(super) fn mux(mut self, target: &std::path::Path, max_bytes: u64) -> Result<()> {
        self.pcm.flush()?;
        ensure!(
            self.written > 0 && self.pcm.metadata()?.len() == u64::from(self.written) * 4,
            "incomplete resident audio"
        );
        let output = self.stage.0.join("mux.mp4");
        let mut command =
            Command::new(std::env::var_os("EO_FFMPEG").unwrap_or_else(|| "ffmpeg".into()));
        command
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-i"])
            .arg(self.video())
            .args([
                "-f",
                if cfg!(target_endian = "little") {
                    "s16le"
                } else {
                    "s16be"
                },
                "-ar",
                "48000",
                "-ac",
                "2",
                "-i",
            ])
            .arg(self.stage.0.join("voice.pcm"))
            .args([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                "-fs",
            ])
            .arg(max_bytes.to_string())
            .arg(&output);
        let code = command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .status()
            .context("mux resident audio with FFmpeg")?;
        ensure!(code.success(), "FFmpeg failed to mux speech ({code})");
        let size = output.metadata()?.len();
        ensure!(
            size > 0 && size < max_bytes,
            "speech observation reached its file size limit"
        );
        // Publish only the complete MP4. A collision must never replace an older clip.
        fs::hard_link(&output, target)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_progress_reports_backend_overlap_without_double_counting() {
        let progress = Progress::default();
        progress.publish(
            2400,
            SpeechSampleCounts {
                active: 1500,
                neural: 1200,
                macos: 200,
                native: 600,
                fallback: 700,
                mixed: 400,
                ..Default::default()
            },
            SpeechSync {
                max_drift_samples: 2400,
                skipped_samples: 2600,
                held_samples: 900,
                resyncs: 1,
            },
        );
        let data = progress.status();
        assert_eq!(data["samples"], 2400);
        assert_eq!(data["active_samples"], 1500);
        assert_eq!(data["neural_samples"], 1200);
        assert_eq!(data["macos_samples"], 200);
        assert_eq!(data["native_samples"], 600);
        assert_eq!(data["fallback_samples"], 700);
        assert_eq!(data["mixed_samples"], 400);
        assert_eq!(data["mock_samples"], 0);
        assert_eq!(data["unverified_samples"], 0);
        assert_eq!(data["max_drift_ms"], 50.0);
        assert_eq!(data["skipped_samples"], 2600);
        assert_eq!(data["held_samples"], 900);
        assert_eq!(data["resyncs"], 1);
    }

    #[test]
    fn speech_pcm_tracks_every_slot_and_cleans_up_cancelled_observations() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "eo-speech-{}-{}.mp4",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)?
                .as_nanos()
        ));
        let progress = Arc::new(Progress::default());
        let mut track = Track::create(&path, progress.clone())?;
        let staging = track.stage.0.clone();
        let silent = SpeechFrame::default();
        for slots in [1, 137, 2] {
            track.append(&silent, slots)?;
            assert!(track.samples.len() <= RATE as usize * 2);
        }
        let count = 140 * (RATE / FPS);
        let data = progress.status();
        assert_eq!(data["samples"], count);
        assert_eq!(data["active_samples"], 0);
        for key in [
            "neural_samples",
            "macos_samples",
            "native_samples",
            "fallback_samples",
            "mixed_samples",
        ] {
            assert_eq!(data[key], 0);
        }
        assert_eq!(track.pcm.metadata()?.len(), u64::from(count) * 4);
        assert!(
            fs::read(staging.join("voice.pcm"))?
                .iter()
                .all(|&sample| sample == 0)
        );
        assert!(Track::create(&path, Arc::default()).is_err());
        assert!(staging.join("voice.pcm").is_file());
        drop(track);
        assert!(!staging.exists() && !path.exists());
        Ok(())
    }
}
