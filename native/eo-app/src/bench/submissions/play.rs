//! Optional per-redraw measurements from the normal player loop.
//! Start-to-start intervals include input, simulation, presentation,
//! the event loop, logging and any aborted attempts between frames.
use super::{Capture, Submitted, measure};
use eo_render::{
    Renderer,
    camera::Camera,
    hitch,
    perf_log::{self, Tag},
};
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    sync::OnceLock,
    time::Instant,
};

// Keep the boundaries themselves cheap. JSON is assembled after the next
// successful redraw starts, alongside the existing start-to-start sample.
#[derive(Clone, Copy)]
struct Clock {
    wall: Instant,
    cycles: u64,
}

impl Clock {
    fn now() -> Self {
        Self { wall: Instant::now(), cycles: hitch::thread_cycles() }
    }

    fn delta(self, next: Self) -> (Option<f64>, Option<f64>) {
        let wall = next.wall.checked_duration_since(self.wall).map(|d| d.as_secs_f64() * 1e3);
        let active = if self.cycles != 0 && next.cycles != 0 {
            // This module is macOS-only: CLOCK_THREAD_CPUTIME_ID is in ns.
            next.cycles.checked_sub(self.cycles).map(|ns| ns as f64 * 1e-6)
        } else {
            None
        };
        (wall, active)
    }
}

struct PhaseSample {
    name: &'static str,
    wall_ms: Option<f64>,
    active_ms: Option<f64>,
}

struct FrameDetail {
    phase: &'static str,
    last: Clock,
    samples: Vec<PhaseSample>,
}

impl FrameDetail {
    fn new(start: Clock) -> Self {
        Self { phase: "input_and_setup", last: start, samples: Vec::with_capacity(24) }
    }

    fn boundary(&mut self, next_phase: &'static str, now: Clock) {
        let (wall_ms, active_ms) = self.last.delta(now);
        self.samples.push(PhaseSample { name: self.phase, wall_ms, active_ms });
        self.last = now;
        self.phase = next_phase;
    }

    fn complete(mut self, next: Clock, next_attempt: u64) -> Value {
        self.boundary("complete", next);
        let phases = self.samples.into_iter().map(|s| {
            json!({"phase":s.name, "wall_ms":s.wall_ms, "active_ms":s.active_ms})
        }).collect::<Vec<_>>();
        json!({"next_completed_redraw_attempt":next_attempt, "phases":phases})
    }
}

pub(crate) struct Redraw {
    attempt: u64,
    start: Instant,
    cycles: u64,
    capture: Option<Capture>,
    detail: Option<RefCell<FrameDetail>>,
}

struct Pending {
    start: Instant,
    cycles: u64,
    commands: Submitted,
    data: Value,
    detail: Option<FrameDetail>,
}

thread_local! {
    static ATTEMPT: Cell<u64> = const { Cell::new(0) };
    static PENDING: RefCell<VecDeque<Pending>> = const { RefCell::new(VecDeque::new()) };
}

impl Drop for Redraw {
    fn drop(&mut self) {
        if self.capture.is_some() {
            perf_log::emit(
                Tag::Draws,
                &format!(
                    "metal_frame {}",
                    json!({"attempt":self.attempt,"aborted":true})
                ),
            );
        }
    }
}

impl Redraw {
    pub fn begin() -> Option<Self> {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        if !perf_log::tag_on(Tag::Draws)
            || !*ENABLED.get_or_init(|| std::env::var("EO_METAL_FRAME_TIMES").as_deref() == Ok("1"))
        {
            return None;
        }
        let attempt = ATTEMPT.with(|n| n.replace(n.get() + 1));
        let start = Clock::now();
        static DETAIL_ENABLED: OnceLock<bool> = OnceLock::new();
        let detail = (*DETAIL_ENABLED.get_or_init(|| {
            std::env::var("EO_LAB_FRAME_DETAIL").as_deref() == Ok("1")
        })).then(|| RefCell::new(FrameDetail::new(start)));
        Some(Self {
            attempt,
            start: start.wall,
            cycles: start.cycles,
            capture: Some(Capture::begin()),
            detail,
        })
    }

    pub fn detail_boundary(&self, phase: &'static str) {
        if let Some(detail) = &self.detail {
            detail.borrow_mut().boundary(phase, Clock::now());
        }
    }

    pub fn capture(&self) -> &Capture {
        self.capture.as_ref().expect("unfinished redraw")
    }

    pub fn finish(
        mut self,
        id: u64,
        presented_frame: u64,
        renderer: &Renderer,
        camera: &Camera,
        output: (u32, u32),
        offscreen: bool,
    ) {
        let commands = self.capture.take().unwrap().finish();
        let detail = self.detail.take().map(|detail| {
            let mut detail = detail.into_inner();
            // Existing frame_end, logging, event loop and any aborted attempts
            // lie in this final interval, up to the next successful start.
            detail.boundary("after_redraw_to_next_completed_start", Clock::now());
            detail
        });
        // Performance attempts can advance before surface acquisition. Live
        // status and readback use the successful presentation counter instead.
        let data = json!({"attempt":self.attempt, "frame":id, "presented_frame":presented_frame,
            "offscreen":offscreen, "output":output,
            "render_size":renderer.look.render_size(), "drs_scale":renderer.drs_scale(),
            "eye":camera.eye.to_array(), "forward":camera.forward().to_array(),
            "redraw_to_end_ms":self.start.elapsed().as_secs_f64() * 1000.});
        PENDING.with_borrow_mut(|pending| {
            if let Some(prev) = pending.back_mut() {
                prev.data["wall_ms"] = json!(self.start.duration_since(prev.start).as_secs_f64() * 1000.);
                if prev.cycles > 0 && self.cycles >= prev.cycles {
                    // CLOCK_THREAD_CPUTIME_ID reports nanoseconds on macOS.
                    prev.data["active_ms"] = json!((self.cycles - prev.cycles) as f64 * 1e-6);
                }
                if let Some(detail) = prev.detail.take() {
                    prev.data["phase_detail"] = detail.complete(
                        Clock { wall:self.start, cycles:self.cycles }, self.attempt,
                    );
                }
            }
            // Never wait for GPU work in the window. Mark a lost sample
            // explicitly and bound the number of retained command buffers.
            while pending.len() >= 8 || pending.front().is_some_and(|p| p.commands.ready()) {
                let mut p = pending.pop_front().unwrap();
                p.data["present_command_completed"] = json!(p.commands.present_command_completed());
                p.data["present_gpu_ms"] = json!(p.commands.present_seconds().map(|s| s * 1000.));
                if let Some(t) = p.commands.times().and_then(measure) {
                    p.data["gpu"] = json!(t);
                } else {
                    p.data["gpu"] = Value::Null;
                }
                perf_log::emit(Tag::Draws, &format!("metal_frame {}", p.data));
            }
            pending.push_back(Pending { start:self.start, cycles:self.cycles, commands, data, detail });
        });
    }
}


#[cfg(test)]
mod detail_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn detail_partitions_the_existing_start_to_start_interval() {
        let start = Instant::now();
        let stamp = |ms, ns| Clock { wall:start + Duration::from_millis(ms), cycles:ns };
        let mut detail = FrameDetail::new(stamp(0, 1_000_000));
        detail.boundary("player", stamp(1, 1_500_000));
        detail.boundary("offscreen_gpu_wait", stamp(3, 2_000_000));
        detail.boundary("after_redraw_to_next_completed_start", stamp(10, 2_000_000));
        let report = detail.complete(stamp(12, 3_000_000), 8);
        let phases = report["phases"].as_array().unwrap();
        assert_eq!(report["next_completed_redraw_attempt"], 8);
        assert_eq!(phases.len(), 4);
        assert_eq!(phases[0]["phase"], "input_and_setup");
        assert_eq!(phases[1]["phase"], "player");
        assert_eq!(phases[2]["phase"], "offscreen_gpu_wait");
        assert_eq!(phases[2]["wall_ms"].as_f64(), Some(7.0));
        assert_eq!(phases[2]["active_ms"].as_f64(), Some(0.0)); // Measured zero, not missing data.
        assert_eq!(phases[3]["phase"], "after_redraw_to_next_completed_start");
        assert_eq!(phases.iter().map(|v| v["wall_ms"].as_f64().unwrap()).sum::<f64>(), 12.);
        assert_eq!(phases.iter().map(|v| v["active_ms"].as_f64().unwrap()).sum::<f64>(), 2.);
        assert!(!phases.iter().any(|v| v["phase"] == "present")); // No fabricated phase.
    }

    #[test]
    fn unavailable_or_reversed_thread_clock_is_reported_as_null() {
        let start = Instant::now();
        let stamp = |ms, ns| Clock { wall:start + Duration::from_millis(ms), cycles:ns };
        let mut detail = FrameDetail::new(stamp(0, 2_000_000));
        detail.boundary("player", stamp(1, 0));
        detail.boundary("finish", stamp(2, 1_000_000));
        let report = detail.complete(stamp(3, 999_999), 7);
        for phase in report["phases"].as_array().unwrap() {
            assert_eq!(phase["wall_ms"].as_f64(), Some(1.0));
            assert!(phase["active_ms"].is_null());
        }
        let (wall, active) = stamp(3, 1_000_000).delta(stamp(2, 1_000_000));
        assert!(wall.is_none());
        assert_eq!(active, Some(0.0));
    }
}
