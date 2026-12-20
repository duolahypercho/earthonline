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

pub(crate) struct Redraw {
    attempt: u64,
    start: Instant,
    cycles: u64,
    capture: Option<Capture>,
}

struct Pending {
    start: Instant,
    cycles: u64,
    commands: Submitted,
    data: Value,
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
        Some(Self {
            attempt,
            start: Instant::now(),
            cycles: hitch::thread_cycles(),
            capture: Some(Capture::begin()),
        })
    }

    pub fn finish(
        mut self,
        id: u64,
        renderer: &Renderer,
        camera: &Camera,
        output: (u32, u32),
        offscreen: bool,
    ) {
        let commands = self.capture.take().unwrap().finish();
        let data = json!({"attempt":self.attempt, "frame":id, "offscreen":offscreen, "output":output,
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
            }
            // Never wait for GPU work in the window. Mark a lost sample
            // explicitly and bound the number of retained command buffers.
            while pending.len() >= 8 || pending.front().is_some_and(|p| p.commands.ready()) {
                let mut p = pending.pop_front().unwrap();
                p.data["present_command_completed"] = json!(p.commands.present_command_completed());
                p.data["present_gpu_ms"] = json!(p.commands.present_seconds().map(|s| s * 1000.));
                if let Some(t) = p.commands.times().and_then(measure) {
                    p.data["gpu"] = json!({"union_ms":t.union_ms, "span_ms":t.span_ms,
                        "earlier_ms":t.earlier_ms, "buffers":t.buffers, "earlier_buffers":t.earlier_buffers});
                } else {
                    p.data["gpu"] = Value::Null;
                }
                perf_log::emit(Tag::Draws, &format!("metal_frame {}", p.data));
            }
            pending.push_back(Pending { start:self.start, cycles:self.cycles, commands, data });
        });
    }
}
