//! Only this generation accesses the Rust object. Persistent values cross the
//! swap as Snapshot fields. Generation-specific data is rebuilt by restore.
use super::abi::Snapshot;

pub struct Gameplay {
    frames: u64,
    active: u64,
    short: u64,
}

impl Gameplay {
    pub fn restore(saved: Snapshot) -> Self {
        Self {
            frames: saved.frames,
            active: saved.play_frames,
            short: saved.short_frames,
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            frames: self.frames,
            play_frames: self.active,
            short_frames: self.short,
        }
    }

    pub fn frame(&mut self, dt: f64, in_play: bool, fixed_step: f64) -> Snapshot {
        self.frames += 1;
        if in_play {
            self.active += 1;
            self.short += u64::from(dt < fixed_step);
        }
        self.snapshot()
    }
}
