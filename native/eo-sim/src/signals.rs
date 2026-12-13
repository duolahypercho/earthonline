//! Per-junction signal control: phase plan, legal indication sequence and the
//! pedestrian windows. A port of the timing half of `buildSignalControlPlan`
//! and of the pure evaluators (`axisAspectAt`, `axisRedRemaining`,
//! `axisCrossedByBearing`, `crossingPedestrianRemaining`,
//! `pedestrianCrossingLengthM`, `crossingPedestrianIndication`) in
//! src/simulation/traffic/signal-control-plan.js.
//!
//! The plan is built from geometric inputs - which approaches form which axis,
//! each approach's stop offset and drawn half-width, the crossing length each
//! crossed axis is sized on, the posted and recorded approach speeds - and
//! every interval follows from those and the CA MUTCD values in
//! `SignalTiming`. Evaluation is a pure function of the simulation clock, so
//! any thread may ask any junction for its aspect without shared state.

use crate::contract::{IntersectionSignalPlan, TurnArc, TurnConflict};
use crate::geom::{P2, class_rank, design_speed, js_clamp};
use crate::standards::SignalTiming;

pub const RED: u8 = 0;
pub const YELLOW: u8 = 1;
pub const GREEN: u8 = 2;

/// Vehicle signal head indication evaluated from the single simulation clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VehicleHeadAspect {
    RedBall,
    YellowBall,
    GreenBall,
    RedArrow,
    YellowArrow,
    GreenArrow,
    FlashingYellowArrow,
}

impl VehicleHeadAspect {
    /// True when the indication permits entering the intersection (ball or arrow).
    #[inline]
    pub const fn permits_entry(self) -> bool {
        matches!(
            self,
            VehicleHeadAspect::GreenBall
                | VehicleHeadAspect::GreenArrow
                | VehicleHeadAspect::FlashingYellowArrow
        )
    }

    /// True when the indication is a permissive turn requiring yield to opposing
    /// traffic and conflicting crosswalk pedestrians.
    #[inline]
    pub const fn is_permissive(self) -> bool {
        matches!(self, VehicleHeadAspect::GreenBall | VehicleHeadAspect::FlashingYellowArrow)
    }

    /// True when the indication is a protected arrow (conflicting ped heads MUST be steady DON'T WALK).
    #[inline]
    pub const fn is_protected_arrow(self) -> bool {
        matches!(self, VehicleHeadAspect::GreenArrow | VehicleHeadAspect::YellowArrow)
    }
}

/// Pedestrian signal head indication evaluated from the single simulation clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PedHeadAspect {
    /// Steady DON'T WALK (upraised hand).
    DontWalk,
    /// Steady WALK (walking person).
    Walk,
    /// Flashing DON'T WALK with remaining countdown seconds (`crosswalk_len_m / walk_speed_mps`).
    FlashingDontWalk { countdown_s: f64 },
}

impl PedHeadAspect {
    /// True while pedestrians are legally inside or starting the crosswalk (`Walk` or `FlashingDontWalk`).
    #[inline]
    pub const fn active(self) -> bool {
        !matches!(self, PedHeadAspect::DontWalk)
    }
}

/// One approach of an axis, as the plan's timing reads it.
#[derive(Clone, Debug)]
pub struct MemberInput {
    /// Index of the lane in the network build (resolved to a `LaneId` later).
    pub lane: u32,
    pub highway: String,
    /// `postedSpeedMps(segment)`: the contract's speed, else the CVC prima facie limit.
    pub posted_mps: f64,
    /// `contractSpeedMps(segment)`: the contract's speed or none.
    pub recorded_mps: Option<f64>,
    pub stop_offset_m: f64,
    /// The drawn carriageway half-width of this approach, if known.
    pub carriageway_half_m: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct AxisInput {
    pub bearing: f64,
    pub members: Vec<MemberInput>,
}

#[derive(Clone, Debug)]
pub struct JunctionInput {
    pub signal_ids: Vec<String>,
    pub centre: P2,
    /// The authored `signal.phaseOffset` nudge.
    pub phase_offset: f64,
    /// No lane arrives: the junction controls nothing.
    pub orphan: bool,
    /// Axes in plan order (after the MAX_PHASES ranking, kept axes first).
    pub axes: Vec<AxisInput>,
    /// Per axis: the longest carriageway a crosswalk across it spans (0 = not known: fallback).
    pub crossing_m: Vec<f64>,
    /// The tile that owns the controller (None: the tile of its centre).
    pub tile: Option<(i32, i32)>,
}

#[derive(Clone, Debug, Default)]
pub struct PedWindow {
    pub crossing_m: f64,
    pub walk_s: f64,
    pub clearance_s: f64,
    pub buffer_s: f64,
    pub span_s: f64,
    pub required_total_s: f64,
    pub release_axis: i32,
    pub walk_start_s: f64,
    pub clearance_end_s: f64,
    pub buffer_end_s: f64,
}

#[derive(Clone, Debug)]
pub struct SignalAxis {
    pub bearing: f64,
    pub suppressed: bool,
    pub class_rank: i32,
    pub v85: f64,
    pub posted_mps: f64,
    pub yellow_table_s: f64,
    pub green_base_s: f64,
    pub green_s: f64,
    pub yellow_s: f64,
    pub all_red_s: f64,
    pub red_clearance_distance_m: f64,
    pub red_clearance_speed_mps: f64,
    pub ped: Option<PedWindow>,
}

#[derive(Clone, Debug)]
pub struct SignalJunction {
    pub signal_ids: Vec<String>,
    pub centre: P2,
    pub orphan: bool,
    pub degenerate: bool,
    pub single_axis: bool,
    pub phase_count: usize,
    pub primary_axis: usize,
    pub cycle_s: f64,
    pub offset_s: f64,
    pub intervals: Vec<f64>,
    pub pedestrian_interval_s: f64,
    pub axes: Vec<SignalAxis>,
}

fn positive_modulo(v: f64, span: f64) -> f64 {
    if !(span > 0.0) {
        return 0.0;
    }
    let r = v % span;
    if r < 0.0 { r + span } else { r }
}

fn fold_axis(b: f64) -> f64 {
    positive_modulo(b, std::f64::consts::PI)
}

fn folded_gap(a: f64, b: f64) -> f64 {
    let mut d = (a - b).abs() % std::f64::consts::PI;
    if d > std::f64::consts::PI / 2.0 {
        d = std::f64::consts::PI - d;
    }
    d
}

fn crossed_axis_index(bearings: &[f64], bearing: f64) -> usize {
    let target = fold_axis(bearing + std::f64::consts::FRAC_PI_2);
    let mut best = 0;
    let mut best_gap = f64::INFINITY;
    for (i, &b) in bearings.iter().enumerate() {
        let gap = folded_gap(b, target);
        if gap < best_gap {
            best_gap = gap;
            best = i;
        }
    }
    best
}

/// `clusterAxes`: approach bearings into street axes (each bearing with its member index).
pub fn cluster_axes(approaches: &[(f64, String)], tolerance: f64) -> Vec<(f64, Vec<usize>)> {
    let mut sorted: Vec<(f64, &str, usize)> =
        approaches.iter().enumerate().map(|(i, (b, id))| (fold_axis(*b), id.as_str(), i)).collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
    let mut clusters: Vec<(Vec<usize>, Vec<f64>, f64, f64)> = vec![];
    for (folded, _, i) in sorted {
        if let Some(open) = clusters.last_mut() {
            if folded - open.2 <= tolerance {
                open.0.push(i);
                open.1.push(folded);
                open.3 = folded;
                continue;
            }
        }
        clusters.push((vec![i], vec![folded], folded, folded));
    }
    if clusters.len() > 1 {
        let last_min = clusters.last().unwrap().2;
        let first_max = clusters[0].3;
        if first_max - (last_min - std::f64::consts::PI) <= tolerance {
            let last = clusters.pop().unwrap();
            clusters[0].0.extend(last.0);
            clusters[0].1.extend(last.1);
            clusters[0].2 = last_min - std::f64::consts::PI;
        }
    }
    let mut axes: Vec<(f64, Vec<usize>, String)> = clusters
        .into_iter()
        .map(|(members, folded, _, _)| {
            let (mut sx, mut sz) = (0.0, 0.0);
            for f in &folded {
                sx += (f * 2.0).cos();
                sz += (f * 2.0).sin();
            }
            let first = approaches[members[0]].1.clone();
            (positive_modulo(sz.atan2(sx) / 2.0, std::f64::consts::PI), members, first)
        })
        .collect();
    axes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
    axes.into_iter().map(|(b, m, _)| (b, m)).collect()
}

impl SignalJunction {
    /// The timing half of `buildSignalControlPlan` for one junction.
    pub fn build(input: &JunctionInput, t: &SignalTiming) -> SignalJunction {
        let mut j = SignalJunction {
            signal_ids: input.signal_ids.clone(),
            centre: input.centre,
            orphan: input.orphan || input.axes.is_empty(),
            degenerate: false,
            single_axis: false,
            phase_count: 0,
            primary_axis: 0,
            cycle_s: 0.0,
            offset_s: 0.0,
            intervals: vec![],
            pedestrian_interval_s: f64::NAN,
            axes: vec![],
        };
        if j.orphan {
            j.degenerate = true;
            return j;
        }
        let n_axes = input.axes.len();
        j.phase_count = n_axes.min(t.max_phases);
        j.single_axis = j.phase_count == 1;
        j.degenerate = j.phase_count < 1;
        let widest_stop = input
            .axes
            .iter()
            .flat_map(|a| a.members.iter())
            .map(|m| m.stop_offset_m.max(0.0))
            .fold(0.0f64, f64::max);
        for (index, axis) in input.axes.iter().enumerate() {
            let v85 = {
                let m = axis.members.iter().map(|x| design_speed(&x.highway)).fold(0.0f64, f64::max);
                if m > 0.0 { m } else { design_speed("") }
            };
            let suppressed = index >= j.phase_count;
            let live = !suppressed && !j.degenerate;
            let (mut posted, mut yellow_table, mut yellow) = (0.0f64, 0.0f64, 0.0f64);
            if live {
                for m in &axis.members {
                    posted = posted.max(m.posted_mps);
                    yellow_table = yellow_table.max(t.yellow_minimum_for_posted(m.posted_mps));
                    yellow = yellow.max(t.yellow_change_interval(m.posted_mps, v85));
                }
            }
            let green_base = if live {
                js_clamp(
                    t.green_base_s + t.green_per_lane_s * axis.members.len() as f64,
                    t.green_min_s,
                    t.green_max_s,
                )
            } else {
                0.0
            };
            let near_stop = axis.members.iter().map(|m| m.stop_offset_m.max(0.0)).fold(0.0f64, f64::max);
            let mut conflict_half: Option<f64> = None;
            for (oi, other) in input.axes.iter().enumerate() {
                if oi == index {
                    continue;
                }
                for m in &other.members {
                    if let Some(h) = m.carriageway_half_m {
                        conflict_half = Some(conflict_half.map_or(h, |c| c.max(h)));
                    }
                }
            }
            let clearance_w = match conflict_half {
                Some(h) => near_stop + h,
                None => near_stop + widest_stop,
            };
            let mut clearance_v = f64::INFINITY;
            if live {
                for m in &axis.members {
                    clearance_v = clearance_v.min(m.recorded_mps.unwrap_or_else(|| design_speed(&m.highway)));
                }
            }
            if !clearance_v.is_finite() {
                clearance_v = v85;
            }
            let all_red = if live {
                js_clamp((clearance_w + t.nominal_vehicle_len_m) / clearance_v, t.all_red_min_s, t.all_red_max_s)
            } else {
                0.0
            };
            let class_rank = axis.members.iter().map(|m| class_rank(&m.highway)).max().unwrap_or(0);
            j.axes.push(SignalAxis {
                bearing: axis.bearing,
                suppressed,
                class_rank,
                v85,
                posted_mps: posted,
                yellow_table_s: yellow_table,
                green_base_s: green_base,
                green_s: green_base,
                yellow_s: yellow,
                all_red_s: all_red,
                red_clearance_distance_m: if live { clearance_w } else { 0.0 },
                red_clearance_speed_mps: if live { clearance_v } else { 0.0 },
                ped: None,
            });
            if !suppressed && class_rank > j.axes[j.primary_axis].class_rank {
                j.primary_axis = index;
            }
        }

        // Pedestrian phases (CA MUTCD 4I.06).
        if !j.degenerate {
            let bearings: Vec<f64> = j.axes.iter().map(|a| a.bearing).collect();
            for crossed in 0..n_axes {
                if j.single_axis && crossed > 0 {
                    break;
                }
                let sized = input.crossing_m.get(crossed).copied().unwrap_or(0.0);
                let length = if sized > 0.0 { sized } else { t.ped_fallback_crossing_m };
                let (walk, clearance, span, required) = t.pedestrian_timing(length);
                let release_axis = if j.single_axis {
                    -1
                } else {
                    // `releaseAxisIndex`
                    let target = fold_axis(bearings[crossed] + std::f64::consts::FRAC_PI_2);
                    let mut best = -1i32;
                    let mut best_gap = f64::INFINITY;
                    for i in 0..j.axes.len().min(j.phase_count) {
                        if i == crossed || j.axes[i].suppressed {
                            continue;
                        }
                        let gap = folded_gap(j.axes[i].bearing, target);
                        if gap < best_gap {
                            best_gap = gap;
                            best = i as i32;
                        }
                    }
                    best
                };
                j.axes[crossed].ped = Some(PedWindow {
                    crossing_m: length,
                    walk_s: walk,
                    clearance_s: clearance,
                    buffer_s: t.ped_buffer_s,
                    span_s: span,
                    required_total_s: required,
                    release_axis,
                    walk_start_s: f64::NAN,
                    clearance_end_s: f64::NAN,
                    buffer_end_s: f64::NAN,
                });
                if release_axis >= 0 {
                    let r = &mut j.axes[release_axis as usize];
                    if span > r.green_s {
                        r.green_s = span;
                    }
                }
            }
        }

        let mut intervals = vec![0.0; j.phase_count * 3];
        let mut cursor = 0.0;
        for (index, axis) in j.axes.iter().enumerate() {
            if axis.suppressed || j.degenerate {
                continue;
            }
            intervals[index * 3] = cursor;
            intervals[index * 3 + 1] = cursor + axis.green_s;
            intervals[index * 3 + 2] = cursor + axis.green_s + axis.yellow_s;
            cursor += axis.green_s + axis.yellow_s + axis.all_red_s;
        }
        if j.single_axis {
            let ped = j.axes[0].ped.as_mut().expect("single-axis junction has a pedestrian interval");
            ped.walk_start_s = cursor;
            j.pedestrian_interval_s = ped.span_s + ped.buffer_s;
            cursor += j.pedestrian_interval_s;
        } else if !j.degenerate {
            for axis in j.axes.iter_mut() {
                if let Some(ped) = axis.ped.as_mut() {
                    if ped.release_axis < 0 {
                        axis.ped = None;
                    } else {
                        ped.walk_start_s = intervals[ped.release_axis as usize * 3];
                    }
                }
            }
        }
        for axis in j.axes.iter_mut() {
            if let Some(ped) = axis.ped.as_mut() {
                ped.clearance_end_s = ped.walk_start_s + ped.span_s;
                ped.buffer_end_s = ped.clearance_end_s + ped.buffer_s;
            }
        }
        j.cycle_s = if j.degenerate { 0.0 } else { cursor };
        j.intervals = intervals;

        if !j.degenerate {
            let dominant = &j.axes[j.primary_axis];
            let progression = (input.centre[0] * dominant.bearing.cos() + input.centre[1] * dominant.bearing.sin())
                / t.progression_speed_mps;
            j.offset_s = positive_modulo(progression + input.phase_offset, j.cycle_s);
            let mut epoch = positive_modulo(-j.offset_s, j.cycle_s);
            for k in 0..j.phase_count {
                let green_end = j.intervals[k * 3 + 1];
                let phase_end = if k + 1 < j.phase_count { j.intervals[(k + 1) * 3] } else { j.cycle_s };
                if epoch >= green_end && epoch < phase_end {
                    epoch = if k + 1 < j.phase_count { j.intervals[(k + 1) * 3] } else { 0.0 };
                    break;
                }
            }
            j.offset_s = positive_modulo(-epoch, j.cycle_s);
        }
        j
    }

    /// `axisAspectAt(junction, axisIndex, seconds)`.
    #[inline]
    pub fn aspect_at(&self, axis: usize, seconds: f64) -> u8 {
        if self.orphan {
            return RED;
        }
        if self.degenerate {
            return GREEN;
        }
        if axis >= self.phase_count {
            return RED;
        }
        let u = positive_modulo(seconds - self.offset_s, self.cycle_s);
        let b = axis * 3;
        if u < self.intervals[b] {
            RED
        } else if u < self.intervals[b + 1] {
            GREEN
        } else if u < self.intervals[b + 2] {
            YELLOW
        } else {
            RED
        }
    }

    /// `axisRedRemaining`.
    pub fn red_remaining(&self, axis: usize, seconds: f64) -> f64 {
        if self.degenerate || self.aspect_at(axis, seconds) != RED {
            return 0.0;
        }
        if axis >= self.phase_count {
            return f64::INFINITY;
        }
        let u = positive_modulo(seconds - self.offset_s, self.cycle_s);
        let mut wait = self.intervals[axis * 3] - u;
        if wait <= 0.0 {
            wait += self.cycle_s;
        }
        wait
    }

    /// `axisCrossedByBearing`.
    pub fn axis_crossed_by_bearing(&self, bearing: f64) -> usize {
        if self.axes.is_empty() {
            return 0;
        }
        if !bearing.is_finite() {
            return self.primary_axis;
        }
        let bearings: Vec<f64> = self.axes.iter().map(|a| a.bearing).collect();
        crossed_axis_index(&bearings, bearing)
    }

    /// `crossingPedestrianRemaining`.
    pub fn ped_remaining(&self, crossed: usize, seconds: f64) -> f64 {
        if self.degenerate || self.orphan || !(self.cycle_s > 0.0) {
            return 0.0;
        }
        let Some(ped) = self.axes.get(crossed).and_then(|a| a.ped.as_ref()) else { return 0.0 };
        let u = positive_modulo(seconds - self.offset_s, self.cycle_s);
        let since = positive_modulo(u - ped.walk_start_s, self.cycle_s);
        let window = ped.span_s + ped.buffer_s;
        if since < window { window - since } else { 0.0 }
    }

    /// `pedestrianCrossingLengthM`.
    pub fn ped_crossing_length(&self, crossed: usize, link_length: f64) -> f64 {
        let sized = self.axes.get(crossed).and_then(|a| a.ped.as_ref()).map(|p| p.crossing_m);
        if !(link_length > 0.0) {
            return sized.unwrap_or(0.0);
        }
        match sized {
            Some(s) => link_length.min(s),
            None => link_length,
        }
    }

    /// `signalCrossingAxis(signal, link)`: the crossed axis whose pedestrian
    /// interval serves a crossing of this bearing, or none (take a gap).
    pub fn crossing_axis(&self, bearing: f64) -> Option<usize> {
        if self.degenerate || self.orphan {
            return None;
        }
        if self.single_axis && bearing.is_finite() {
            let axis = self.axes[0].bearing;
            let folded = (((bearing - axis) % std::f64::consts::PI) + std::f64::consts::PI) % std::f64::consts::PI;
            let off = folded.min(std::f64::consts::PI - folded);
            if off < std::f64::consts::FRAC_PI_4 {
                return None;
            }
        }
        let axis = self.axis_crossed_by_bearing(bearing);
        self.axes.get(axis).and_then(|a| a.ped.as_ref()).map(|_| axis)
    }

    /// Synchronized vehicle head indication (ball or arrow) from the same clock.
    pub fn vehicle_head_at(&self, axis: usize, protected_arrow: bool, seconds: f64) -> VehicleHeadAspect {
        match (self.aspect_at(axis, seconds), protected_arrow) {
            (GREEN, true) => VehicleHeadAspect::GreenArrow,
            (YELLOW, true) => VehicleHeadAspect::YellowArrow,
            (_, true) => VehicleHeadAspect::RedArrow,
            (GREEN, false) => VehicleHeadAspect::GreenBall,
            (YELLOW, false) => VehicleHeadAspect::YellowBall,
            (_, false) => VehicleHeadAspect::RedBall,
        }
    }

    /// Synchronized pedestrian signal head indication (`Walk`, `FlashingDontWalk` with
    /// remaining countdown seconds, or steady `DontWalk`) from the same clock.
    pub fn ped_head_at(&self, crossed: usize, seconds: f64) -> PedHeadAspect {
        if self.degenerate || self.orphan || !(self.cycle_s > 0.0) {
            return PedHeadAspect::DontWalk;
        }
        let Some(ped) = self.axes.get(crossed).and_then(|a| a.ped.as_ref()) else {
            return PedHeadAspect::DontWalk;
        };
        let u = positive_modulo(seconds - self.offset_s, self.cycle_s);
        let since = positive_modulo(u - ped.walk_start_s, self.cycle_s);
        if since < ped.walk_s {
            PedHeadAspect::Walk
        } else if since < ped.walk_s + ped.clearance_s {
            PedHeadAspect::FlashingDontWalk {
                countdown_s: (ped.walk_s + ped.clearance_s - since).max(0.0),
            }
        } else {
            PedHeadAspect::DontWalk
        }
    }

    /// Verify zero phase contradictions across the entire signal cycle:
    /// 1. At most one vehicle axis is GREEN or YELLOW at any instant.
    /// 2. Whenever a crosswalk shows WALK or FLASHING DON'T WALK, the crossed
    ///    vehicle axis MUST be RED (including through its pedestrian buffer).
    pub fn verify_phase_invariants(&self) -> Result<(), String> {
        if self.orphan || self.degenerate || !(self.cycle_s > 0.0) {
            return Ok(());
        }
        let steps = ((self.cycle_s * 20.0).ceil() as usize).max(20);
        let mut samples: Vec<f64> = (0..steps).map(|k| self.offset_s + self.cycle_s * (k as f64) / (steps as f64)).collect();
        for &edge in &self.intervals {
            samples.push(self.offset_s + edge + 1e-4);
            samples.push(self.offset_s + edge - 1e-4);
        }
        for axis in &self.axes {
            if let Some(p) = &axis.ped {
                for &edge in &[p.walk_start_s, p.walk_start_s + p.walk_s, p.clearance_end_s, p.buffer_end_s] {
                    samples.push(self.offset_s + edge + 1e-4);
                    samples.push(self.offset_s + edge - 1e-4);
                }
            }
        }
        for t in samples {
            let active_axes: Vec<usize> = (0..self.phase_count)
                .filter(|&a| self.aspect_at(a, t) != RED)
                .collect();
            if active_axes.len() > 1 {
                return Err(format!("conflicting active vehicle axes {active_axes:?} at t={t:.3}s"));
            }
            for crossed in 0..self.axes.len() {
                let ped_head = self.ped_head_at(crossed, t);
                let rem = self.ped_remaining(crossed, t);
                if (ped_head.active() || rem > 1e-6) && self.aspect_at(crossed, t) != RED {
                    return Err(format!(
                        "pedestrian head {ped_head:?} (rem={rem:.2}s) contradicts non-RED crossed axis {crossed} at t={t:.3}s"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// `crossingPedestrianIndication`: 0 dont-walk, 1 buffer, 2 clearance, 3 walk.
pub fn ped_indication(j: &SignalJunction, crossed: usize, seconds: f64, length_m: f64, t: &SignalTiming) -> u8 {
    let remaining = j.ped_remaining(crossed, seconds);
    let buffer = t.ped_buffer_s;
    if remaining >= length_m / t.ped_speed_mps + buffer {
        3
    } else if remaining > buffer {
        2
    } else if remaining > 0.0 {
        1
    } else {
        0
    }
}

/// Evaluate one vehicle movement/lane/arc ID on a creator-bound [`IntersectionSignalPlan`]
/// from the single simulation clock (including CA MUTCD LPI hold on vehicle ball/permissive turns).
pub fn evaluate_plan_vehicle(plan: &IntersectionSignalPlan, id: u64, seconds: f64) -> VehicleHeadAspect {
    if !(plan.cycle_s > 0.0) || plan.phases.is_empty() {
        return VehicleHeadAspect::GreenBall;
    }
    let u = positive_modulo(seconds, plan.cycle_s);
    let is_protected_anywhere = plan.phases.iter().any(|p| p.protected_turns.contains(&id));
    let mut cursor = 0.0;
    for phase in &plan.phases {
        let phase_len = phase.green_s + phase.yellow_s + phase.all_red_s;
        if u < cursor + phase_len {
            let local = u - cursor;
            let in_protected = phase.protected_turns.contains(&id);
            let in_permissive = phase.permissive_turns.contains(&id);
            let in_vehicle = phase.vehicle_movements.contains(&id);
            if !in_protected && !in_permissive && !in_vehicle {
                return if is_protected_anywhere {
                    VehicleHeadAspect::RedArrow
                } else {
                    VehicleHeadAspect::RedBall
                };
            }
            // CA MUTCD 4I.06 Leading Pedestrian Interval: hold concurrent vehicle ball / permissive turns
            // while pedestrians receive their head start.
            let lpi = if !phase.ped_heads.is_empty() && !in_protected {
                plan.lpi_s.max(0.0).min(phase.green_s)
            } else {
                0.0
            };
            if local < lpi {
                return VehicleHeadAspect::RedBall;
            }
            if local < phase.green_s {
                return if in_protected {
                    VehicleHeadAspect::GreenArrow
                } else if in_permissive && !phase.ped_heads.is_empty() {
                    VehicleHeadAspect::FlashingYellowArrow
                } else {
                    VehicleHeadAspect::GreenBall
                };
            }
            if local < phase.green_s + phase.yellow_s {
                return if in_protected {
                    VehicleHeadAspect::YellowArrow
                } else {
                    VehicleHeadAspect::YellowBall
                };
            }
            return if in_protected {
                VehicleHeadAspect::RedArrow
            } else {
                VehicleHeadAspect::RedBall
            };
        }
        cursor += phase_len;
    }
    if is_protected_anywhere {
        VehicleHeadAspect::RedArrow
    } else {
        VehicleHeadAspect::RedBall
    }
}

/// Evaluate one pedestrian crosswalk head on a creator-bound [`IntersectionSignalPlan`]
/// from the single simulation clock (synchronized to both ends of the crosswalk).
pub fn evaluate_plan_ped(plan: &IntersectionSignalPlan, crosswalk_id: u64, seconds: f64) -> PedHeadAspect {
    if !(plan.cycle_s > 0.0) || plan.phases.is_empty() {
        return PedHeadAspect::DontWalk;
    }
    let u = positive_modulo(seconds, plan.cycle_s);
    let mut cursor = 0.0;
    for phase in &plan.phases {
        let phase_len = phase.green_s + phase.yellow_s + phase.all_red_s;
        if u < cursor + phase_len {
            let local = u - cursor;
            if let Some(head) = phase.ped_heads.iter().find(|h| h.crosswalk_id == crosswalk_id) {
                let speed = head.walk_speed_mps.max(0.5);
                let fdw = (head.crosswalk_len_m / speed).max(head.fdw_s);
                if local < head.walk_s {
                    return PedHeadAspect::Walk;
                }
                if local < head.walk_s + fdw {
                    return PedHeadAspect::FlashingDontWalk {
                        countdown_s: (head.walk_s + fdw - local).max(0.0),
                    };
                }
            }
            return PedHeadAspect::DontWalk;
        }
        cursor += phase_len;
    }
    PedHeadAspect::DontWalk
}

/// Verify zero phase contradictions on a creator-bound [`IntersectionSignalPlan`]:
/// 1. No two conflicting turn arcs (`TurnConflict`) receive green/yellow concurrently.
/// 2. No protected arrow (`GreenArrow`/`YellowArrow`) runs while any crosswalk in its
///    `yields_to_crosswalks` list shows `Walk` or `FlashingDontWalk`.
/// 3. Every pedestrian head completes `walk + fdw + buffer` within its phase duration.
pub fn verify_contract_plan(
    plan: &IntersectionSignalPlan,
    conflicts: &[TurnConflict],
    turn_arcs: &[TurnArc],
) -> Result<(), String> {
    if !(plan.cycle_s > 0.0) || plan.phases.is_empty() {
        return Err("signal plan has empty phases or non-positive cycle".into());
    }
    for (pi, phase) in plan.phases.iter().enumerate() {
        let phase_len = phase.green_s + phase.yellow_s + phase.all_red_s;
        for head in &phase.ped_heads {
            let speed = head.walk_speed_mps.max(0.5);
            let min_fdw = head.crosswalk_len_m / speed;
            if head.fdw_s + 1e-6 < min_fdw {
                return Err(format!(
                    "phase {pi} crosswalk {} fdw {:.2}s < crosswalk_len/walk_speed {:.2}s",
                    head.crosswalk_id, head.fdw_s, min_fdw
                ));
            }
            if head.walk_s + head.fdw_s + head.buffer_s > phase_len + 1e-6 {
                return Err(format!(
                    "phase {pi} crosswalk {} ped total {:.2}s exceeds phase length {:.2}s",
                    head.crosswalk_id,
                    head.walk_s + head.fdw_s + head.buffer_s,
                    phase_len
                ));
            }
        }
    }
    let steps = ((plan.cycle_s * 10.0).ceil() as usize).max(20);
    for k in 0..steps {
        let t = plan.cycle_s * (k as f64) / (steps as f64);
        for c in conflicts {
            let a = evaluate_plan_vehicle(plan, c.arc_a, t);
            let b = evaluate_plan_vehicle(plan, c.arc_b, t);
            let a_active = !matches!(a, VehicleHeadAspect::RedBall | VehicleHeadAspect::RedArrow);
            let b_active = !matches!(b, VehicleHeadAspect::RedBall | VehicleHeadAspect::RedArrow);
            if a_active && b_active {
                return Err(format!(
                    "conflicting turn arcs {} ({a:?}) and {} ({b:?}) both active at t={t:.2}s",
                    c.arc_a, c.arc_b
                ));
            }
        }
        for arc in turn_arcs {
            let aspect = evaluate_plan_vehicle(plan, arc.id, t);
            if aspect.is_protected_arrow() {
                for &cw in &arc.yields_to_crosswalks {
                    let ped = evaluate_plan_ped(plan, cw, t);
                    if ped.active() {
                        return Err(format!(
                            "protected arrow arc {} ({aspect:?}) contradicts active crosswalk {} ({ped:?}) at t={t:.2}s",
                            arc.id, cw
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{PedSignalHead, SignalPhase, TurnMovement, VehicleEnvelope};
    use crate::standards::Standards;

    fn timing() -> SignalTiming {
        let paths = eo_data::DataPaths::discover().unwrap();
        let standards = Standards::load(&paths).unwrap();
        SignalTiming::from_standards(&standards).unwrap()
    }

    #[test]
    fn signal_junction_has_zero_phase_contradictions_across_full_cycle() {
        let t = timing();
        let member = |lane: u32| MemberInput {
            lane,
            highway: "secondary".into(),
            posted_mps: t.prima_facie_mps,
            recorded_mps: Some(t.prima_facie_mps),
            stop_offset_m: 12.0,
            carriageway_half_m: Some(7.0),
        };
        let j = SignalJunction::build(
            &JunctionInput {
                signal_ids: vec!["s1".into()],
                centre: [0.0, 0.0],
                phase_offset: 0.0,
                orphan: false,
                axes: vec![
                    AxisInput { bearing: 0.0, members: vec![member(0), member(1)] },
                    AxisInput { bearing: std::f64::consts::FRAC_PI_2, members: vec![member(2), member(3)] },
                ],
                crossing_m: vec![14.0, 14.0],
                tile: None,
            },
            &t,
        );
        j.verify_phase_invariants().unwrap();
        let ped = j.axes[0].ped.as_ref().unwrap();
        // Verify WALK -> FDW countdown -> DON'T WALK sequence on axis 0.
        assert_eq!(j.ped_head_at(0, j.offset_s + ped.walk_start_s + 0.5), PedHeadAspect::Walk);
        match j.ped_head_at(0, j.offset_s + ped.walk_start_s + ped.walk_s + 1.0) {
            PedHeadAspect::FlashingDontWalk { countdown_s } => {
                let expected = ped.crossing_m / t.ped_speed_mps - 1.0;
                assert!((countdown_s - expected).abs() < 1e-6);
            }
            other => panic!("expected FlashingDontWalk, got {other:?}"),
        }
        assert_eq!(j.ped_head_at(0, j.offset_s + ped.clearance_end_s + 0.5), PedHeadAspect::DontWalk);
    }

    #[test]
    fn contract_signal_plan_synchronizes_lpi_protected_arrows_and_ped_countdown() {
        let t = timing();
        let cw_len = 14.0;
        let fdw = cw_len / t.ped_speed_mps;
        let walk = t.ped_walk_s;
        let buf = t.ped_buffer_s;
        let lpi = t.ped_lpi_s;
        assert!(lpi >= 3.0 - 1e-6, "CA MUTCD 4I.06 LPI from standards");

        let env = VehicleEnvelope { max_length_m: 12.0, max_width_m: 2.6, max_height_m: 4.1, min_turn_radius_m: 12.0 };
        let arcs = vec![
            TurnArc {
                id: 101, junction_id: 1, from_lane_id: 1, to_lane_id: 2, movement: TurnMovement::Left,
                points_3d: vec![[0.0, 0.0, 0.0], [10.0, 0.0, -10.0]], envelope: env,
                yields_to_crosswalks: vec![201], yields_to_crossbikes: vec![],
                protected_arrow_only: false, legal: true,
            },
            TurnArc {
                id: 102, junction_id: 1, from_lane_id: 3, to_lane_id: 4, movement: TurnMovement::Through,
                points_3d: vec![[0.0, 0.0, 0.0], [0.0, 0.0, -20.0]], envelope: env,
                yields_to_crosswalks: vec![201], yields_to_crossbikes: vec![],
                protected_arrow_only: false, legal: true,
            },
        ];
        let conflicts = vec![TurnConflict { arc_a: 101, arc_b: 102, point_xz: [0.0, -5.0] }];
        let p0_green = 10.0;
        let p0_yel = t.yellow_min_s;
        let p0_red = t.all_red_min_s;
        let p1_green = (walk + fdw).max(20.0);
        let p1_yel = t.yellow_min_s;
        let p1_red = t.all_red_min_s.max(buf);
        let plan = IntersectionSignalPlan {
            junction_id: 1,
            center_xz: [0.0, 0.0],
            driving_side: crate::contract::DrivingSide::Right,
            cycle_s: p0_green + p0_yel + p0_red + p1_green + p1_yel + p1_red,
            lpi_s: lpi,
            turn_on_red_allowed: t.turn_on_red_allowed,
            phases: vec![
                // Phase 0: protected left arrow 101 (crosswalk 201 is steady DON'T WALK).
                SignalPhase {
                    id: 0,
                    green_s: p0_green, yellow_s: p0_yel, all_red_s: p0_red,
                    protected_turns: vec![101], permissive_turns: vec![], vehicle_movements: vec![],
                    ped_heads: vec![],
                },
                // Phase 1: through 102 + permissive turn 103 + crosswalk 201 with LPI.
                SignalPhase {
                    id: 1,
                    green_s: p1_green, yellow_s: p1_yel, all_red_s: p1_red,
                    protected_turns: vec![], permissive_turns: vec![103], vehicle_movements: vec![102],
                    ped_heads: vec![PedSignalHead {
                        crosswalk_id: 201, walk_s: walk, fdw_s: fdw, dont_walk_s: p0_green + p0_yel + p0_red,
                        buffer_s: buf, crosswalk_len_m: cw_len, walk_speed_mps: t.ped_speed_mps,
                        ends_3d: [[0.0, 0.0, 0.0], [cw_len, 0.0, 0.0]],
                    }],
                },
            ],
        };
        verify_contract_plan(&plan, &conflicts, &arcs).unwrap();

        // Protected phase: arrow green, conflicting ped head steady DON'T WALK.
        assert_eq!(evaluate_plan_vehicle(&plan, 101, 2.0), VehicleHeadAspect::GreenArrow);
        assert_eq!(evaluate_plan_ped(&plan, 201, 2.0), PedHeadAspect::DontWalk);

        // Phase 1 LPI window: ped has WALK while concurrent vehicles hold RedBall!
        let p1_start = p0_green + p0_yel + p0_red;
        assert_eq!(evaluate_plan_ped(&plan, 201, p1_start + 1.0), PedHeadAspect::Walk);
        assert_eq!(evaluate_plan_vehicle(&plan, 102, p1_start + 1.0), VehicleHeadAspect::RedBall);
        assert_eq!(evaluate_plan_vehicle(&plan, 103, p1_start + 1.0), VehicleHeadAspect::RedBall);

        // After LPI: through gets GreenBall, permissive turn gets FlashingYellowArrow.
        assert_eq!(evaluate_plan_vehicle(&plan, 102, p1_start + lpi + 0.5), VehicleHeadAspect::GreenBall);
        assert_eq!(evaluate_plan_vehicle(&plan, 103, p1_start + lpi + 0.5), VehicleHeadAspect::FlashingYellowArrow);

        // Negative test: injecting a protected arrow during active WALK MUST be caught.
        let mut bad = plan;
        bad.phases[1].protected_turns.push(101);
        assert!(verify_contract_plan(&bad, &conflicts, &arcs).is_err());
    }
}
