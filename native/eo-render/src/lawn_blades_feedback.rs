//! Stamp paired camera and shadow submissions through the renderer's readback ring.
use super::Shape;
use crate::{bounds, cluster_draw::PresentedFrame};
use serde_json::{Value, json};
use std::sync::Mutex;

const COMMAND_BYTES: u64 = 80;
const QUERY_BYTES: u64 = 8;
const COMMAND_WORDS: usize = COMMAND_BYTES as usize / 4;

fn payload() -> u64 {
    COMMAND_BYTES + if crate::city_probe::coverage_enabled() { QUERY_BYTES } else { 0 }
}

pub(super) fn bytes() -> u64 {
    16 + bounds::FEEDBACK_SLOTS as u64 * (16 + payload())
}

#[derive(Default, Clone, Copy)]
struct Sample {
    serial: u64,
    clock: f32,
    eye: [f32; 3],
    selected: bool,
    c0: bool,
    tile_views: u32,
    hzb: bool,
    drawn: bool,
    commands: [u32; COMMAND_WORDS],
    copy_missed: bool,
    queried: bool,
    visible: Option<bool>,
    presented: Option<PresentedFrame>,
}

impl Sample {
    fn decode(mut self, serial: u64, words: &[u32]) -> Option<Self> {
        if self.serial != serial {
            return None;
        }
        self.commands.copy_from_slice(words.get(..COMMAND_WORDS)?);
        if self.queried {
            let result = words.get(COMMAND_WORDS..COMMAND_WORDS + 2)?;
            self.visible = Some(result[0] != 0 || result[1] != 0);
        }
        Some(self)
    }

    fn observation(self, current: Sample, frame: PresentedFrame) -> Option<bool> {
        if current.copy_missed || self.serial != current.serial || self.presented != Some(frame)
            || !self.drawn || !self.queried {
            return None;
        }
        self.visible
    }
}

fn counts(cmd: &[u32], capacity: u32) -> Value {
    json!({
        "root": cmd[1], "detail": cmd[6],
        "instances": cmd[1]+cmd[6],
        "at_capacity": cmd[1]+cmd[6] >= capacity,
        "submitted_triangles": (cmd[0]*cmd[1]+cmd[5]*cmd[6])/3,
    })
}

struct State {
    current: Sample,
    completed: Option<Sample>,
    staging: bounds::Feedback<Sample>,
}

impl State {
    fn collect(&mut self) {
        let serial = self.current.serial;
        self.staging.collect(
            |s| s.serial,
            |s, words| {
                if let Some(decoded) = s.decode(serial, words) {
                    self.completed = Some(decoded);
                }
            },
        );
    }
}

pub(super) struct Feedback {
    source: Shape,
    may_include_thatch_floor: bool,
    state: Mutex<State>,
}

impl Feedback {
    pub fn new(d: &wgpu::Device, source: Shape) -> Self {
        Self {
            source,
            // Capture the shader specialization at construction. Lab swaps can
            // replace it, so keep their evidence conservative.
            may_include_thatch_floor: source == Shape::Sward
                && (crate::lab::enabled() || !crate::lawn_blades::sward::lawn_photoreal_enabled()),
            state: Mutex::new(State {
                current: Sample::default(),
                completed: None,
                staging: bounds::Feedback::new(d, payload()),
            }),
        }
    }

    pub fn begin(&self, queue: &wgpu::Queue, clock: f32, eye: [f32; 3]) {
        let mut state = self.state.lock().unwrap();
        state.current = Sample {
            serial: state.current.serial + 1,
            clock,
            eye,
            ..Sample::default()
        };
        state.completed = None;
        state.staging.stamp(queue, state.current.serial);
    }

    pub fn selected(&self) {
        self.state.lock().unwrap().current.selected = true;
    }

    pub fn camera(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        state.current.hzb = state.current.selected;
        state.current.hzb
    }

    pub fn caster(&self, view: usize) -> bool {
        let mut state = self.state.lock().unwrap();
        let s = &mut state.current;
        // The HZB pass reuses the caster IDs. An out-of-order replay
        // would pair the camera IDs with the wrong instance counts.
        if !s.selected || s.hzb {
            return false;
        }
        if view == 0 {
            s.c0 = true;
        } else {
            s.tile_views += 1;
        }
        true
    }

    pub fn camera_cut(&self, color: bool) -> Option<bool> {
        let mut state = self.state.lock().unwrap();
        let s = &mut state.current;
        s.drawn |= color && s.selected;
        s.selected.then_some(s.hzb)
    }

    pub fn copy(
        &self, enc: &mut wgpu::CommandEncoder, commands: &wgpu::Buffer,
        visibility: Option<&wgpu::Buffer>, origin: Option<PresentedFrame>,
    ) {
        let mut state = self.state.lock().unwrap();
        let mut sample = state.current;
        if sample.drawn {
            state.collect();
            let counts = (commands, COMMAND_BYTES, 0);
            let recorded = if let Some(query) = visibility {
                sample.queried = true;
                sample.presented = origin;
                state.staging.record(enc, sample.serial, &[
                    counts, (query, QUERY_BYTES, COMMAND_BYTES),
                ], sample)
            } else {
                state.staging.record(enc, sample.serial, &[counts], sample)
            };
            state.current.copy_missed = !recorded;
        }
    }

    pub fn observe_grass(&self, frame: PresentedFrame, active: bool, capacity: u32) -> Option<Value> {
        if !active { return None; }
        let mut state = self.state.lock().unwrap();
        state.collect();
        let sample = state.completed?;
        let passed = sample.observation(state.current, frame)?;
        Some(json!({
            "serial":sample.serial, "hzb":sample.hzb,
            "camera":counts(&sample.commands[if sample.hzb {10} else {0}..], capacity),
            "c0":sample.c0.then(|| counts(&sample.commands[..10], capacity)),
            "c0_tile_replays":sample.tile_views,
            "passed_camera_depth":passed,
            "may_include_thatch_floor":self.may_include_thatch_floor,
        }))
    }

    pub fn diagnostics(&self, active: bool, capacity: u32, bytes: u64) -> Value {
        let mut state = self.state.lock().unwrap();
        state.collect();
        let current = state.current;
        let sample = state
            .completed
            .filter(|s| active && !current.copy_missed && s.serial == current.serial);
        drop(state);

        let kinds: &[&str] = match self.source {
            Shape::Clump => &[
                "live",
                "straw",
                "thatch",
                "dandelion",
                "clover",
                "seed_stalk",
            ],
            Shape::Tuft(false) => &[
                "live",
                "white_flower",
                "gold_flower",
                "straw",
                "thatch",
                "rosette",
            ],
            Shape::Tuft(true) => &[
                "live",
                "white_flower",
                "gold_flower",
                "straw",
                "thatch",
                "rosette",
                "clover",
                "dandelion",
                "daisy_or_puff",
                "seed_stalk",
                "fallen_leaf",
            ],
            Shape::Sward => &["live", "straw", "thatch", "rosette", "clover"],
        };
        let mut out = json!({
            "family": format!("{:?}", self.source),
            "family_kinds": kinds,
            "active": active,
            "copy_missed": active && current.copy_missed,
            "serial": current.serial,
            "capacity": capacity, "extra_bytes": bytes,
            "resident_pages": 1, "missing_pages": 0,
            "gpu": sample.map(|s| json!({
                "serial": s.serial, "world_clock_s_mod_3600": s.clock, "eye": s.eye,
                "hzb": s.hzb,
                "pre_hzb": counts(&s.commands[..10], capacity),
                "c0_tile_replays": s.tile_views,
                "camera": counts(&s.commands[if s.hzb {10} else {0}..], capacity),
                "c0": s.c0.then(|| counts(&s.commands[..10], capacity)),
            })),
        });
        if let Some(passed) = sample.and_then(|s| s.visible) {
            out["gpu"]["passed_camera_depth"] = json!(passed);
            out["gpu"]["may_include_thatch_floor"] = json!(self.may_include_thatch_floor);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanite_grass_observation_matches_presented_frame_revision_and_copy() {
        let source = PresentedFrame { frame: 20, revision: Some((0xab, 4)) };
        let current = Sample { serial: 12, ..Default::default() };
        let sample = Sample { serial: 12, drawn: true, queried: true, visible: Some(false),
            presented: Some(source), ..Default::default() };
        assert_eq!(sample.observation(current, source), Some(false));
        assert_eq!(sample.observation(current, PresentedFrame { frame: 21, ..source }), None);
        assert_eq!(sample.observation(current, PresentedFrame { revision: Some((0xab, 5)), ..source }), None);
        assert_eq!(sample.observation(Sample { serial: 13, ..current }, source), None);
        assert_eq!(sample.observation(Sample { copy_missed: true, ..current }, source), None);
        assert_eq!(Sample { queried: false, ..sample }.observation(current, source), None);
        assert_eq!(Sample { presented: None, ..sample }.observation(current, source), None);
    }

    #[test]
    fn nanite_grass_visibility_requires_this_draw_and_the_current_camera() {
        let mut words = [0; COMMAND_WORDS + 2];
        words[1] = 17;
        words[6] = 26;
        words[11] = 5;
        words[16] = 9;
        let sample = Sample { serial: 21, hzb: true, drawn: true, queried: true, ..Default::default() };
        let hidden = sample.decode(21, &words).unwrap();
        assert_eq!(hidden.visible, Some(false));
        assert_eq!(hidden.commands[11] + hidden.commands[16], 14);
        assert_eq!(hidden.commands[1] + hidden.commands[6], 43);
        words[COMMAND_WORDS + 1] = 1;
        assert_eq!(sample.decode(21, &words).unwrap().visible, Some(true));
        assert!(sample.decode(22, &words).is_none());
        assert!(sample.decode(21, &words[..COMMAND_WORDS]).is_none());
        // A reused slot may contain the last query even when no query was issued.
        let plain = Sample { queried: false, ..sample };
        assert_eq!(plain.decode(21, &words).unwrap().visible, None);
        assert_eq!(plain.decode(21, &words[..COMMAND_WORDS]).unwrap().visible, None);
    }
}
