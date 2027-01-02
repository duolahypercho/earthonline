//! What actually reached the shared probe face draw. Bound planning stays
//! independent, including when an attached grid is idle and the single cube
//! uses its count-emulated list.

use super::{ProbeGpu, face_view_proj, frustum_planes};
use crate::FrameBounds;
use glam::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Owner {
    Single,
    Grid { anchor: u32, slot: u32, interior: bool },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Submitted {
    pub owner: Owner,
    pub started: u64,
    pub face: u32,
    pub pos: Vec3,
    pub bound: u32,
    pub counted: bool,
    near: f32,
    far: f32,
}

impl Owner {
    pub(crate) fn grid(grid: &crate::probe_grid::Grid, job: crate::probe_grid::Capture) -> Option<Self> {
        if grid.this_frame() != Some(job) || grid.capture() != Some(job) {
            return None;
        }
        Some(Self::Grid {
            anchor: job.anchor,
            slot: job.slot,
            interior: grid.anchors().interior_probes().iter().any(|(id, _)| *id == job.anchor),
        })
    }
}

/// The owner that actually encoded a face during this probe update.
/// Neither the next scheduled job nor a delayed counter is a current draw.
#[derive(Clone, Copy, Debug, Default)]
pub(super) enum Encoded {
    #[default]
    Idle,
    Face(u64, Submitted),
    Ambiguous,
}

impl ProbeGpu {
    /// Called only after the face pass, before another owner can encode or
    /// the list can advance. Mirror the same per-list clamp as draw_indexed.
    pub(crate) fn submitted_face(
        &self,
        owner: impl FnOnce() -> Option<Owner>,
        started: u64,
        face: u32,
        pos: Vec3,
        planned: Option<u32>,
    ) -> Option<Submitted> {
        let owner = owner()?;
        self.record_face(&mut self.state.lock().unwrap(), owner, started, face, pos, planned)
    }

    pub(super) fn record_face(
        &self,
        state: &mut super::State,
        owner: Owner,
        started: u64,
        face: u32,
        pos: Vec3,
        planned: Option<u32>,
    ) -> Option<Submitted> {
        let limit = planned.or_else(|| self.counted.get().map(|lists| lists.bound(0)));
        let receipt = Submitted {
            owner,
            started,
            face,
            pos,
            bound: limit.unwrap_or(self.object_count).min(self.object_count),
            counted: planned.is_none() && limit.is_some(),
            near: self.c.near,
            far: self.c.far,
        };
        // Record the actual draw even on adapters without bounded feedback.
        // The native indirect count is unknown here. Its limit is a capacity.
        state.encoded = match state.encoded {
            Encoded::Idle => Encoded::Face(state.frame, receipt),
            _ => Encoded::Ambiguous,
        };
        (self.bounded && self.cluster_views && limit.is_some()).then_some(receipt)
    }
}

impl Encoded {
    /// The single probe owns the source texture for sparse layer copies.
    /// Its update number is independent of the bounded draw frame.
    pub(super) fn single_for_capture(
        self,
        update: u64,
        job: Option<(u32, Vec3)>,
        bounds: &FrameBounds,
    ) -> Option<Submitted> {
        let Self::Face(at, draw) = self else { return None; };
        (at == update && draw.started <= at && draw.owner == Owner::Single
            && job == Some((draw.face, draw.pos)) && draw.matches_frame(bounds)).then_some(draw)
    }
}

impl Submitted {
    /// Associate only a submitted draw with its counter copy. An emulated
    /// list has no planned bound. A count-only pass or a zero limit cannot
    /// attest to any drawn geometry.
    fn matches_frame(self, frame: &FrameBounds) -> bool {
        frame.frame != 0 && frame.probe_count.is_none() && self.started != 0
            && self.face < 6 && self.bound != 0 && self.pos.is_finite()
            && if self.counted {
                frame.probe.is_none()
            } else {
                self.owner == Owner::Single && frame.probe == Some((self.pos, self.face, self.bound))
            }
    }

    pub(crate) fn matches(self, frame: &FrameBounds, serial: Option<u64>, read: impl Fn(usize) -> u32) -> bool {
        if !self.matches_frame(frame) {
            return false;
        }
        // The instrumented cull stores the actual planes at command zero.
        // Empty lists have no plane stamp. Never manufacture one for them.
        if serial == Some(0) {
            return false;
        }
        if serial.is_some() && read(0) > 0 {
            let prefix = crate::cluster_geometry::shared::views::source::Capture(false).bytes(false) as usize / 4;
            let planes = frustum_planes(face_view_proj(self.pos, self.face, self.near, self.far));
            return planes.into_iter().enumerate().all(|(i, p)| {
                p.is_finite()
                    && p.to_array()
                        .into_iter()
                        .enumerate()
                        .all(|(k, v)| read(prefix + 4 + 4 * i + k) == v.to_bits())
            });
        }
        true
    }

    pub(crate) fn describe(self, report: &mut serde_json::Value) {
        use serde_json::json;
        report["capture_start"] = json!(self.started);
        report["position"] = json!(self.pos.to_array());
        report["bound"] = json!(self.bound);
        report["mode"] = json!(if self.counted { "count_emulation" } else { "bounded" });
        match self.owner {
            Owner::Single => report["owner"] = json!("single"),
            Owner::Grid { anchor, slot, interior } => {
                report["owner"] = json!("grid");
                report["anchor"] = json!(anchor);
                report["slot"] = json!(slot);
                report["interior"] = json!(interior);
            }
        }
    }
}

// A cached cube can be available on an update that submits no faces.
// The grid's published entry count is separate from its allocated slots.
#[derive(Default)]
struct Status {
    update: u64,
    encoded: Encoded,
    requested: bool,
    compact: bool,
    regional: bool,
    grid: bool,
    pending: bool,
    front: bool,
    grid_entries: u32,
    native_count: bool,
    grid_unavailable: bool,
}

impl crate::Renderer {
    pub fn reflection_probe_status(&self) -> serde_json::Value {
        let (update, encoded, front, single_job) = {
            let s = self.probe.state.lock().unwrap();
            (s.frame, s.encoded, s.front_pos.is_some(), s.this_frame.is_some())
        };
        let grid = self.probe_grid.active(&self.look);
        let grid_entries =
            if grid { self.look.lighting_params()[crate::look::LX_PROBE_GRID][0] as u32 } else { 0 };
        Status {
            update,
            encoded,
            front,
            grid,
            grid_entries,
            requested: self.facade_flags.load(std::sync::atomic::Ordering::Relaxed) & crate::facade::RUN_PROBE
                != 0,
            compact: self.compact,
            regional: self.planet_scene().is_some(),
            native_count: !self.bounded && !self.probe.in_count_emulation(),
            pending: if grid { self.probe_grid.draws_this_frame() } else { single_job },
            grid_unavailable: self.look.options.lighting.probe_grid > 0 && !self.probe_grid.attached(),
        }
        .report()
    }
}

impl Status {
    fn report(&self) -> serde_json::Value {
        use serde_json::{Value, json};
        let blocked = if self.regional {
            Some(("parked", "City probes are parked in regional views"))
        } else if !self.requested {
            Some(("off", "Reflection probes disabled"))
        } else if !self.compact {
            Some(("unavailable", "Probe draws require compacted lists"))
        } else if self.update == 0 {
            Some(("unavailable", "No city probe update yet"))
        } else {
            None
        };
        let enabled = blocked.is_none();
        let mut submitted = Value::Null;
        let retained = enabled && (self.front || self.grid_entries != 0);
        let route = if self.grid { "grid" } else { "single" };
        let (state, reason) = if let Some((state, reason)) = blocked {
            (state, Some(reason))
        } else {
            match self.encoded {
                Encoded::Face(frame, job)
                    if frame == self.update
                        && matches!(job.owner, Owner::Grid { .. }) == self.grid
                        && job.face < 6
                        && job.bound != 0
                        && job.pos.is_finite()
                        && job.started > 0 =>
                {
                    submitted = json!({"update":frame, "face":job.face});
                    job.describe(&mut submitted);
                    if self.native_count {
                        submitted["mode"] = json!("indirect_count");
                    }
                    ("submitted", None)
                }
                Encoded::Face(_, _) | Encoded::Ambiguous => ("unavailable", Some("No matching face submission")),
                Encoded::Idle if self.pending => ("scheduled", None),
                Encoded::Idle if retained => ("retained", None),
                Encoded::Idle => ("idle", Some("No face or retained cube for this update")),
            }
        };
        let fallback = reason.or_else(|| self.grid_unavailable.then_some("Grid unavailable, using single probe"));
        json!({
            "requested":self.requested, "active":submitted.is_object() || retained,
            "state":state, "route":enabled.then_some(route), "update":self.update,
            "submitted":submitted, "single_retained":enabled && self.front,
            "grid_entries":if enabled { self.grid_entries } else { 0 },
            "fallback_reason":fallback
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::shared::views::Observed;
    use crate::probe_grid::{Anchors, Grid, InteriorProbe, interior_level};

    fn single() -> Submitted {
        Submitted {
            owner: Owner::Single,
            started: 9,
            pos: Vec3::new(6., 8., -3.),
            face: 4,
            bound: 8,
            counted: true,
            near: 0.35,
            far: 1400.,
        }
    }

    /// Emulate the stamped first command from the existing GPU handoff.
    fn counter(job: Submitted, commands: u32) -> impl Fn(u64, usize) -> u32 {
        let planes = frustum_planes(face_view_proj(job.pos, job.face, job.near, job.far));
        move |at, lane| {
            assert_eq!(at, crate::FB_PROBE);
            match lane {
                0 => commands,
                16..=39 => planes[(lane - 16) / 4][lane % 4].to_bits(),
                _ => 0,
            }
        }
    }

    #[test]
    fn reflection_probe_status_is_scoped_to_the_current_update_and_owner() {
        let mut input = Status { requested: true, compact: true, update: 10, ..Default::default() };
        let job = single();
        input.encoded = Encoded::Face(10, job);
        let single_draw = input.report();
        assert_eq!(single_draw["active"], true);
        assert_eq!(single_draw["state"], "submitted");
        assert_eq!(single_draw["submitted"]["owner"], "single");
        assert_eq!(single_draw["submitted"]["mode"], "count_emulation");
        input.update += 1;
        let old = input.report();
        assert_eq!(old["state"], "unavailable");
        assert_eq!(old["active"], false);
        assert!(old["submitted"].is_null());
        input.encoded = Encoded::Idle;
        assert_eq!(input.report()["state"], "idle");
        input.pending = true;
        assert_eq!(input.report()["state"], "scheduled");
        assert!(input.report()["submitted"].is_null());
        input.pending = false;
        input.front = true;
        assert_eq!(input.report()["state"], "retained");
        assert_eq!(input.report()["active"], true);
        input.grid = true;
        input.encoded = Encoded::Face(11, job);
        assert!(input.report()["submitted"].is_null());
        let grid = Submitted { owner: Owner::Grid { anchor: 13, slot: 2, interior: true }, ..job };
        input.encoded = Encoded::Face(11, grid);
        let presented = input.report();
        assert_eq!(presented["submitted"]["owner"], "grid");
        assert_eq!(presented["submitted"]["interior"], true);
        assert_eq!(presented["submitted"]["anchor"], 13);
        assert_eq!(presented["submitted"]["update"], 11);
        input.encoded = Encoded::Idle;
        input.grid_entries = 3;
        assert_eq!(input.report()["state"], "retained");
        assert!(input.report()["submitted"].is_null());
    }

    #[test]
    fn reflection_probe_status_disabled_or_parked_never_credits_old_work() {
        let mut input = Status {
            requested: true,
            compact: true,
            update: 5,
            encoded: Encoded::Face(5, single()),
            front: true,
            ..Default::default()
        };
        input.requested = false;
        let off = input.report();
        assert_eq!(off["state"], "off");
        assert_eq!(off["active"], false);
        assert!(off["submitted"].is_null());
        assert_eq!(off["single_retained"], false);
        input.requested = true;
        input.regional = true;
        assert_eq!(input.report()["state"], "parked");
        assert_eq!(input.report()["active"], false);
        input.regional = false;
        input.compact = false;
        assert_eq!(input.report()["state"], "unavailable");
        assert!(input.report()["submitted"].is_null());
        input.compact = true;
        input.update = 0;
        assert_eq!(input.report()["active"], false);
        input.update = 5;
        input.front = false;
        input.encoded = Encoded::Face(5, Submitted { bound: 0, ..single() });
        assert!(input.report()["submitted"].is_null());
        input.encoded = Encoded::Ambiguous;
        assert_eq!(input.report()["active"], false);
        input.encoded = Encoded::Face(5, Submitted { counted: false, ..single() });
        input.native_count = true;
        assert_eq!(input.report()["submitted"]["mode"], "indirect_count");
    }

    #[test]
    fn sparse_probe_copy_requires_this_single_face_and_its_actual_bound_mode() {
        let draw = single();
        let current = Encoded::Face(15, draw);
        let frame = FrameBounds { frame: 28, ..Default::default() };
        let job = Some((draw.face, draw.pos));
        let valid = |encoded: Encoded| encoded.single_for_capture(15, job, &frame).is_some();
        assert!(valid(current));
        for invalid in [
            Encoded::Idle,
            Encoded::Ambiguous,
            Encoded::Face(14, draw),
            Encoded::Face(15, Submitted { bound: 0, ..draw }),
            Encoded::Face(15, Submitted { started: 16, ..draw }),
            Encoded::Face(15, Submitted { face: 5, ..draw }),
            Encoded::Face(15, Submitted { pos: Vec3::Y, ..draw }),
            Encoded::Face(15, Submitted { counted: false, ..draw }),
            Encoded::Face(15, Submitted { owner: Owner::Grid { anchor: 0, slot: 1, interior: false }, ..draw }),
        ] {
            assert!(!valid(invalid));
        }
        assert!(current.single_for_capture(15, None, &frame).is_none());
        let count_only = FrameBounds { probe_count: Some(draw.pos), ..frame };
        assert!(current.single_for_capture(15, job, &count_only).is_none());
        let planned = FrameBounds { probe: Some((draw.pos, draw.face, draw.bound)), ..frame };
        assert!(current.single_for_capture(15, job, &planned).is_none());
        let bounded = Encoded::Face(15, Submitted { counted: false, ..draw });
        assert!(bounded.single_for_capture(15, job, &planned).is_some());
        let changed = FrameBounds { probe: Some((draw.pos, draw.face, 1)), ..frame };
        assert!(bounded.single_for_capture(15, job, &changed).is_none());
    }

    #[test]
    fn counted_single_retains_its_actual_frame_and_limit_without_planning_a_bound() {
        let job = single();
        let mut records = Observed::default();
        let frame = FrameBounds { frame: 28, ..Default::default() };
        records.record_submitted(frame, Some(17), Some(job), counter(job, 7));
        assert!(frame.probe.is_none());
        let report = records.report(30, 20);
        let row = &report["probe"];
        assert_eq!(row["frame"], 28);
        assert_eq!(row["face"], 4);
        assert_eq!(row["owner"], "single");
        assert_eq!(row["capture_start"], 9);
        assert_eq!(row["mode"], "count_emulation");
        assert_eq!(row["sources"]["serial"], 17);
        assert_eq!(row["sources"]["bound"], 8);
        assert_eq!(row["sources"]["valid"], true);
        assert_eq!(row["within_bounds"], true);
        assert!(records.report(33, 20)["probe"].is_null());
        assert!(records.report(30, 28)["probe"].is_null());

        records.record_submitted(FrameBounds { frame: 29, ..frame }, Some(18), Some(job), counter(job, 9));
        let report = records.report(30, 20);
        assert_eq!(report["probe"]["within_bounds"], false);
        assert_eq!(report["probe"]["sources"]["valid"], false);
    }

    #[test]
    fn grid_receipt_tracks_the_encoded_anchor_through_defer_restart_and_reuse() {
        let anchors = Anchors::default().with_interior_probes(&[InteriorProbe {
            pos: [0.; 3],
            box_min: [-4.; 3],
            box_max: [4.; 3],
            radius_m: 10.,
        }]);
        let mut grid = Grid::new(interior_level(), anchors);
        let advance = |g: &mut Grid, cut| g.update(0.016, Vec3::ZERO, Vec3::Z, 14., 1., cut).unwrap();
        let pending = advance(&mut grid, false);
        assert!(grid.defer());
        assert!(Owner::grid(&grid, pending).is_none());
        let first = advance(&mut grid, false);
        assert_eq!(first, pending);
        let job = Submitted {
            owner: Owner::grid(&grid, first).unwrap(),
            face: first.face,
            pos: first.pos,
            started: first.started,
            ..single()
        };
        let _ = grid.face_drawn();
        assert!(Owner::grid(&grid, first).is_none());
        let next = advance(&mut grid, true);
        assert_eq!(first.slot, next.slot);
        assert_ne!(first.started, next.started);
        assert!(Owner::grid(&grid, first).is_none());
        let mut records = Observed::default();
        let frame = FrameBounds { frame: 12, ..Default::default() };
        records.record_submitted(frame, Some(42), Some(job), counter(job, 3));
        records.record_submitted(
            FrameBounds { frame: 11, ..frame },
            Some(41),
            Some(single()),
            counter(single(), 4),
        );
        let report = records.report(14, 10);
        let row = &report["probe"];
        assert_eq!(row["owner"], "grid");
        assert_eq!(row["anchor"], first.anchor);
        assert_eq!(row["slot"], first.slot);
        assert_eq!(row["interior"], true);
        assert_eq!(row["capture_start"], first.started);
        assert_eq!(row["sources"]["view"], first.face);
        assert_eq!(row["sources"]["serial"], 42);
        grid.hold();
        assert!(Owner::grid(&grid, next).is_none());
    }

    #[test]
    fn empty_draw_has_no_planes_and_a_later_idle_copy_gets_no_credit() {
        let job = single();
        let frame = FrameBounds { frame: 91, ..Default::default() };
        let mut records = Observed::default();
        records.record_submitted(frame, Some(51), Some(job), |_, _| 0);
        let report = records.report(92, 90);
        assert_eq!(report["probe"]["sources"]["commands"], 0);
        assert!(report["probe"]["sources"]["planes"].is_null());
        records.record_submitted(FrameBounds { frame: 92, ..frame }, Some(52), None, counter(job, 9));
        assert_eq!(records.report(93, 90)["probe"], report["probe"]);
        assert!(records.report(93, 91)["probe"].is_null());
    }

    #[test]
    fn idle_count_only_wrong_planes_and_zero_limits_cannot_claim_a_face() {
        let job = single();
        let frame = FrameBounds { frame: 17, ..Default::default() };
        let mut records = Observed::default();
        let planned = FrameBounds { probe: Some((job.pos, job.face, job.bound)), ..frame };
        let bounded = Submitted { counted: false, ..job };
        records.record_submitted(planned, Some(3), None, counter(job, 1));
        records.record_submitted(planned, Some(3), Some(job), counter(job, 1));
        records.record_submitted(frame, Some(3), Some(bounded), counter(job, 1));
        records.record_submitted(
            FrameBounds { probe_count: Some(job.pos), ..frame },
            Some(3),
            Some(job),
            counter(job, 1),
        );
        for invalid in [
            Submitted { face: 6, ..job },
            Submitted { bound: 0, ..job },
            Submitted { started: 0, ..job },
            Submitted { face: 3, ..job },
            Submitted { pos: Vec3::ZERO, ..job },
        ] {
            records.record_submitted(frame, Some(3), Some(invalid), counter(job, 1));
        }
        assert!(records.report(19, 1)["probe"].is_null());
        records.record_submitted(planned, Some(3), Some(bounded), counter(job, 1));
        let report = records.report(19, 1);
        assert_eq!(report["probe"]["mode"], "bounded");
        assert_eq!(report["probe"]["owner"], "single");
        assert_eq!(report["probe"]["sources"]["valid"], true);
    }
}
