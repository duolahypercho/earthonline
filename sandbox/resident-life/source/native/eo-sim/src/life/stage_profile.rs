//! Sandbox-only marks for a single LifeSim::step_with_world call.
//! No allocation, serialization, external I/O or platform code inside the step.
use std::{cell::Cell, time::Instant};

pub const STAGES: [&str; 12] = [
    "setup_and_needs", "schedule", "cafes", "venues", "social", "behavior",
    "stories", "dialogue", "planner_recess_gatherings", "obstacles",
    "resident_legs", "offsets_interactions_households",
];

pub(super) enum Stage {
    Setup, Schedule, Cafes, Venues, Social, Behavior, Stories, Dialogue,
    Planner, Obstacles, Movement, Households,
}

type Counter = fn() -> Option<u64>;

#[derive(Clone, Copy)]
pub struct Reading {
    pub wall: Instant,
    pub cycles: Option<u64>,
}

pub type Trace = [Reading; STAGES.len() + 1];

thread_local! {
    static CLOCK: Cell<Option<Counter>> = const { Cell::new(None) };
    static LAST: Cell<Option<Trace>> = const { Cell::new(None) };
}

/// Install a thread-local, nonblocking cycle reader. The caller owns the
/// platform implementation. An unavailable reading stays absent.
pub fn set_counter(read: Counter) {
    CLOCK.set(Some(read));
    LAST.set(None);
}

pub fn take() -> Option<Trace> {
    LAST.take()
}

pub(super) struct Recorder {
    counter: Option<Counter>,
    marks: Trace,
}

fn read(counter: Option<Counter>) -> Reading {
    Reading { wall: Instant::now(), cycles: counter.and_then(|f| f()) }
}

impl Recorder {
    pub(super) fn begin() -> Self {
        let counter = CLOCK.get();
        Self { counter, marks: [read(counter); STAGES.len() + 1] }
    }

    pub(super) fn mark(&mut self, stage: Stage) {
        self.marks[stage as usize + 1] = read(self.counter);
    }

    pub(super) fn finish(self) {
        LAST.set(Some(self.marks));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicles::Fleet;

    #[test]
    fn stage_profile_records_each_boundary_once_and_consumes_each_trace() {
        thread_local! {
            static TICKS: Cell<u64> = const { Cell::new(0) };
        }
        set_counter(|| {
            let current = TICKS.get();
            TICKS.set(current + 1);
            Some(current)
        });
        let (net, mut life, _, _) = crate::cafe::tests::town(0.);
        let fleet = Fleet::default();
        for i in 0..2 {
            life.step(&net, &fleet, [0., 0.], 0., i as f64 / 60., 1. / 60., &[]);
            let trace = take().unwrap();
            for (index, reading) in trace.iter().enumerate() {
                assert_eq!(reading.cycles, Some((i * trace.len() + index) as u64));
            }
            assert!(trace.windows(2).all(|pair| pair[0].wall <= pair[1].wall));
            assert!(take().is_none());
        }
    }
}
