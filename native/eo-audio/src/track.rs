//! A sound track on the caller's clock: one tick of game time, one tick of samples,
//! through the same engine and mixer play uses. Never the wall clock.

use crate::{Offline, NULL_RATE};
use std::path::Path;

/// Game ticks a second.
pub const TICK_HZ: u32 = 60;
/// Stereo frames a tick renders.
pub const TICK_FRAMES: usize = (NULL_RATE / TICK_HZ) as usize;

pub struct Track {
    offline: Offline,
    out: Vec<f32>,
}

impl Track {
    pub fn new(offline: Offline) -> Self {
        Track { offline, out: Vec::new() }
    }

    /// The sound of one tick, after that tick's cues were sent.
    pub fn tick(&mut self) {
        self.offline.render(&mut self.out, TICK_FRAMES);
    }

    /// Exactly `ticks` ticks of sound, what is still playing rung on to the end.
    pub fn finish(mut self, ticks: usize) -> Vec<f32> {
        let want = 2 * ticks * TICK_FRAMES;
        if self.out.len() < want {
            let more = (want - self.out.len()) / 2;
            self.offline.render(&mut self.out, more);
        }
        self.out.truncate(want);
        self.out
    }
}

/// Stereo 32-bit float at 48 kHz.
pub fn write_wav(path: &Path, samples: &[f32]) -> anyhow::Result<()> {
    let spec = hound::WavSpec { channels: 2, sample_rate: NULL_RATE, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        w.write_sample(s)?;
    }
    w.finalize()?;
    Ok(())
}
