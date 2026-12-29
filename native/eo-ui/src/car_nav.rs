//! (`--car-hud`) What a driven car navigates by: the screen's streets, the road graph, the marked
//! place and the way to it, recalculated when the car leaves it.

use crate::nav::NavIndex;
use crate::route::{RoadGraph, Route};
use eo_data::City;

/// Off the line by this much and a new way is sought, at most every [`AGAIN_S`].
const OFF_M: f32 = 35.0;
const AGAIN_S: f64 = 2.0;
/// This near the marked place the trip is over.
const THERE_M: f32 = 25.0;

/// A destination asked for from outside (a tool, the live rows `car/nav`), taken on the next frame.
static ASKED: std::sync::Mutex<Option<Option<[f32; 2]>>> = std::sync::Mutex::new(None);

/// Mark the place to drive to, or take the mark away (`None`).
pub fn car_mark_request(dest: Option<[f32; 2]>) {
    *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(dest);
}

pub(crate) struct CarNav {
    pub streets: NavIndex,
    graph: RoadGraph,
    pub dest: Option<[f32; 2]>,
    pub route: Option<Route>,
    planned_at: f64,
}

impl CarNav {
    pub fn new(city: &City) -> CarNav {
        CarNav { streets: NavIndex::build(city), graph: RoadGraph::of_city(city), dest: None, route: None, planned_at: f64::NEG_INFINITY }
    }

    pub fn mark(&mut self, dest: Option<[f32; 2]>) {
        self.dest = dest;
        self.route = None;
        self.planned_at = f64::NEG_INFINITY;
    }

    /// Once a frame with the car's (or the walker's) place.
    pub fn tick(&mut self, at: [f32; 2], heading: f32, now: f64) {
        if let Some(asked) = ASKED.lock().unwrap_or_else(|e| e.into_inner()).take() {
            self.mark(asked);
        }
        let Some(dest) = self.dest else { return };
        if (at[0] - dest[0]).hypot(at[1] - dest[1]) < THERE_M {
            self.mark(None);
            return;
        }
        let off = self.route.as_ref().is_none_or(|r| r.nearest(at).1 > OFF_M);
        if off && now - self.planned_at >= AGAIN_S {
            self.planned_at = now;
            self.route = self.graph.route(at, heading, dest);
        }
    }
}
