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
        if !self.bounded || !self.cluster_views {
            return None;
        }
        let limit = planned.or_else(|| self.counted.get().map(|lists| lists.bound(0)))?;
        Some(Submitted {
            owner: owner()?,
            started,
            face,
            pos,
            bound: limit.min(self.object_count),
            counted: planned.is_none(),
            near: self.c.near,
            far: self.c.far,
        })
    }
}

impl Submitted {
    /// Associate only a submitted draw with its counter copy. An emulated
    /// list has no planned bound. A count-only pass or a zero limit cannot
    /// attest to any drawn geometry.
    pub(crate) fn matches(self, frame: &FrameBounds, serial: Option<u64>, read: impl Fn(usize) -> u32) -> bool {
        if frame.frame == 0
            || frame.probe_count.is_some()
            || self.started == 0
            || self.face >= 6
            || self.bound == 0
            || !self.pos.is_finite()
            || (if self.counted {
                frame.probe.is_some()
            } else {
                self.owner != Owner::Single || frame.probe != Some((self.pos, self.face, self.bound))
            })
        {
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
