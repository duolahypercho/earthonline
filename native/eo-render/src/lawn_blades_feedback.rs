//! Stamp paired camera and shadow submissions through the renderer's readback ring.
use super::Shape;
use crate::bounds;
use serde_json::{Value, json};
use std::sync::Mutex;

const COMMAND_BYTES: u64 = 80;
pub(super) const BYTES: u64 = 16 + bounds::FEEDBACK_SLOTS as u64 * (16 + COMMAND_BYTES);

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
    commands: [u32; 20],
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
            |mut s, words| {
                if s.serial == serial {
                    s.commands.copy_from_slice(words);
                    self.completed = Some(s);
                }
            },
        );
    }
}

pub(super) struct Feedback {
    source: Shape,
    state: Mutex<State>,
}

impl Feedback {
    pub fn new(d: &wgpu::Device, source: Shape) -> Self {
        Self {
            source,
            state: Mutex::new(State {
                current: Sample::default(),
                completed: None,
                staging: bounds::Feedback::new(d, COMMAND_BYTES),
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

    pub fn copy(&self, enc: &mut wgpu::CommandEncoder, commands: &wgpu::Buffer) {
        let mut state = self.state.lock().unwrap();
        let sample = state.current;
        if sample.drawn {
            state.collect();
            state
                .staging
                .record(enc, sample.serial, &[(commands, COMMAND_BYTES, 0)], sample);
        }
    }

    pub fn diagnostics(&self, active: bool, capacity: u32, bytes: u64) -> Value {
        let mut state = self.state.lock().unwrap();
        state.collect();
        let current = state.current;
        let sample = state
            .completed
            .filter(|s| active && s.serial == current.serial);
        drop(state);
        let counts = |cmd: &[u32]| {
            json!({
                "root": cmd[1], "detail": cmd[6],
                "instances": cmd[1]+cmd[6],
                "at_capacity": cmd[1]+cmd[6] >= capacity,
                "submitted_triangles": (cmd[0]*cmd[1]+cmd[5]*cmd[6])/3,
            })
        };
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
        json!({
            "family": format!("{:?}", self.source),
            "family_kinds": kinds,
            "active": active,
            "serial": current.serial,
            "capacity": capacity, "extra_bytes": bytes,
            "resident_pages": 1, "missing_pages": 0,
            "gpu": sample.map(|s| json!({
                "serial": s.serial, "world_clock_s_mod_3600": s.clock, "eye": s.eye,
                "hzb": s.hzb,
                "pre_hzb": counts(&s.commands[..10]),
                "c0_tile_replays": s.tile_views,
                "camera": counts(&s.commands[if s.hzb {10} else {0}..]),
                "c0": s.c0.then(|| counts(&s.commands[..10])),
            })),
        })
    }
}
