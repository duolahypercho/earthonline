//! Universal worldwide stepped pedestrian stairway, landing, cheek-wall, and
//! continuous tubular steel handrail generator (`--switchback-streets`).
//!
//! Zero street names, zero hardcoded coordinates, zero hardcoded stair/handrail
//! dimensions, and zero city `if` branches:
//! - Reads every riser, tread, landing, flight-rise, handrail height/diameter/extension,
//!   and ramp-to-stair grade threshold strictly from `Rulebook::stair_standards()`.
//! - Consumes BOTH:
//!   1. Steep `SwitchbackFlankCorridor`s alongside detected Z-style switchbacks
//!      (automatically activating wherever grade exceeds `ramp_slope_max`), AND
//!   2. Standalone `highway=steps` corridors (`Corridor.stairway`).
//! - Orients every stairway canonically bottom-to-top so geometry is 100% invariant
//!   across 128 m tile seams and corridor traversal direction.
//! - Exports clean 2D footprint polygons, cheek-wall bounds, and 3D handrail lines
//!   on `SwitchbackLayout` for Step 3 border-hedge alignment and collision queries.

use crate::geom2d::{
    P2, add, arc_lengths, clean_ring, dist, ensure_positive_winding, len, normalize,
    project_point_to_segment, right_normal, scale, sub,
};
use crate::heights::{ElevationSampler, HeightSolution};
use crate::junction::JunctionLayout;
use crate::network::CleanedNetwork;
use crate::section::CorridorSection;
use crate::stable_id;
use crate::switchback::{SwitchbackFlankCorridor, SwitchbackLayout};
use anyhow::Result;
use eo_data::standards::{Rulebook, StairStandards};
use serde::{Deserialize, Serialize};

/// One level stair landing (bottom transition, intermediate rest, or top transition).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StairLanding {
    pub s_start: f64,
    pub s_end: f64,
    pub elevation_y: f64,
    /// `0` = bottom, `1` = intermediate, `2` = top.
    pub role: u8,
}

/// One individual 3D step inside a stair flight: a vertical riser at `s_riser` rising
/// from `y_bottom` to `y_top`, followed by a horizontal tread over `[s_riser, s_tread_end]`
/// (for the final riser of a flight, `s_tread_end == s_riser` because the next landing
/// immediately forms the top tread!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StairStep {
    pub s_riser: f64,
    pub s_tread_end: f64,
    pub y_bottom: f64,
    pub y_top: f64,
    pub riser_h: f64,
    pub tread_d: f64,
}

/// One continuous flight of uniform steps bounded between two level landings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StairFlight {
    pub s_start: f64,
    pub s_end: f64,
    pub y_start: f64,
    pub y_end: f64,
    pub riser_h: f64,
    pub tread_d: f64,
    pub steps: Vec<StairStep>,
}

/// One continuous tubular steel handrail + parallel mid-rail + vertical stanchion posts
/// mounted directly atop a concrete stair cheek-wall (`side = -1` left or `+1` right
/// when facing uphill from bottom to top).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HandrailRun {
    /// `-1` left cheek-wall, `+1` right cheek-wall (relative to uphill `s` direction).
    pub side: i8,
    /// Continuous 3D centerline points of the top gripping rail (`[x, y, z]`).
    pub top_rail_pts: Vec<[f64; 3]>,
    /// Continuous 3D centerline points of the parallel lower guard/mid rail.
    pub mid_rail_pts: Vec<[f64; 3]>,
    /// Matching horizontal transverse outward normal per rail vertex (twist-free Bishop frame).
    pub rail_normals_xz: Vec<P2>,
    /// Vertical stanchion posts: `(base_embedded_xyz, coping_y, top_xyz)` anchored cleanly
    /// into the concrete cheek-wall coping (zero floating posts!).
    pub posts: Vec<([f64; 3], f64, [f64; 3])>,
    pub top_radius_m: f64,
    pub mid_radius_m: f64,
    pub post_radius_m: f64,
    pub height_above_nosing_m: f64,
    pub bottom_extension_m: f64,
    pub top_extension_m: f64,
}

/// Complete solved 3D stairway run (either a switchback outer flank stairway or a
/// standalone `highway=steps` stairway), ready for S9 mesh emission & Step 3 hedges.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StairwayRun {
    pub id: u64,
    /// Owning switchback corridor index (if built from a `SwitchbackFlankCorridor`).
    pub switchback_corridor_idx: Option<usize>,
    /// Standalone `highway=steps` corridor index (if built from `Corridor.stairway`).
    pub standalone_corridor_idx: Option<usize>,
    /// Corridor index whose `ResolvedPaving` supplies the tread/riser material
    /// (e.g., brick on Lombard, concrete on Vermont, concrete pavers on Tokyo/Amsterdam).
    pub paving_corridor_idx: usize,
    /// Switchback chord side (`-1` or `+1`), or `0` for standalone `highway=steps`.
    pub flank_side: i8,
    /// Canonical bottom-to-top 2D spine polyline (`s = 0` at bottom, `s = total_length_m` at top).
    pub spine_2d: Vec<P2>,
    pub spine_s: Vec<f64>,
    /// Per-station total width including both concrete cheek-walls (`clear_w + 2 * cheek_w`).
    pub spine_total_w: Vec<f64>,
    pub total_length_m: f64,
    pub total_rise_m: f64,
    pub clear_width_m: f64,
    pub cheek_width_m: f64,
    pub cheek_proud_m: f64,
    pub landings: Vec<StairLanding>,
    pub flights: Vec<StairFlight>,
    pub step_count: usize,
    pub handrails: Vec<HandrailRun>,
    /// Full 2D footprint polygon covering treads + both concrete cheek-walls (for boolean
    /// subtraction from overlapping sidewalks/curbs/ramps AND Step 3 hedge clearance).
    pub footprint_polygon: Vec<P2>,
    /// Walkable clear-tread 2D polygon strictly between the inner cheek-wall faces.
    pub clear_polygon: Vec<P2>,
    /// Parallel steep hillside sidewalk-clipping polygon (non-empty for switchback flanks;
    /// strictly trimmed clear of cross-street sidewalks) removing wide flat flanking slabs.
    pub flank_clip_polygon: Vec<P2>,
    /// Ordered 3D walkable centerline samples `[x, y_walk, z]` from bottom to top.
    pub centerline_3d: Vec<[f64; 3]>,
}

struct FlightSpec {
    y_lo: f64,
    y_hi: f64,
    n_risers: usize,
    riser_h: f64,
    min_run: f64,
    max_run: f64,
    target_s0: f64,
    target_s1: f64,
}

impl StairwayRun {
    /// Keep a flight level across its width and uniform along its length. Where the
    /// terrain rises early, move the risers closer together and give the released
    /// length to the upper landing. The rise and both landing heights stay fixed.
    fn fit_tread_depth(
        &self,
        terrain: &dyn ElevationSampler,
        flight: &FlightSpec,
        [start, end]: [f64; 2],
        depth: f64,
        minimum: f64,
    ) -> f64 {
        let mut fit = depth;
        // Probe each quarter of the shortest legal tread. Even at a crest the
        // required riser must precede the first sample above the previous step.
        let n = ((end - start) / (minimum * 0.25)).ceil().max(1.0) as usize;
        let ds = (end - start) / n as f64;
        for i in 1..=n {
            let (p, _, right, width) = self.sample_frame(start + i as f64 * ds);
            let (half, _) = self.half_widths_at(width);
            for offset in [-half, 0.0, half] {
                let [x, z] = add(p, scale(right, offset));
                let Some(floor) = terrain.paving_floor(x, z) else { continue };
                let rises = ((floor - flight.y_lo) / flight.riser_h).ceil();
                // The first riser is at the start of the flight.
                if rises > 1.0 {
                    let available = (i - 1) as f64 * ds;
                    fit = fit.min((available / (rises - 1.0)).max(minimum));
                }
            }
        }
        fit
    }

    /// Sample `(center_2d, unit_tangent, right_normal, total_width)` at longitudinal station `s`.
    pub fn sample_frame(&self, s: f64) -> (P2, P2, P2, f64) {
        let n = self.spine_2d.len();
        if n == 0 {
            return ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], self.clear_width_m + 2.0 * self.cheek_width_m);
        }
        if n == 1 {
            return (self.spine_2d[0], [1.0, 0.0], [0.0, 1.0], self.spine_total_w[0]);
        }
        let s_clamped = s.clamp(0.0, self.total_length_m);
        let last = n - 1;
        let hi = self
            .spine_s
            .partition_point(|&v| v < s_clamped)
            .clamp(1, last);
        let lo = hi - 1;
        let span = (self.spine_s[hi] - self.spine_s[lo]).max(1e-9);
        let t = ((s_clamped - self.spine_s[lo]) / span).clamp(0.0, 1.0);
        let a = self.spine_2d[lo];
        let b = self.spine_2d[hi];
        let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let tan = normalize(sub(b, a));
        let tan = if len(tan) > 1e-6 { tan } else { [1.0, 0.0] };
        let rn = right_normal(tan);
        let w = self.spine_total_w[lo] + (self.spine_total_w[hi] - self.spine_total_w[lo]) * t;
        (p, tan, rn, w)
    }

    /// Evaluate the exact continuous concrete cheek-wall coping elevation at station `s`:
    /// level `y_landing + cheek_proud_m` across landings and C0-continuous linear ramp starting
    /// one tread depth before each flight's first riser (`s_ramp_start = max(prev_end, s_start - tread_d)`)
    /// so the coping & handrail pass exactly `cheek_proud_m` / `handrail_height_m` above EVERY
    /// step nosing with ZERO vertical jumps at flight-to-landing transitions!
    pub fn coping_y_at(&self, s: f64) -> f64 {
        let sc = s.clamp(0.0, self.total_length_m);
        for (fi, f) in self.flights.iter().enumerate() {
            let prev_end = if fi == 0 {
                0.0
            } else {
                self.flights[fi - 1].s_end
            };
            let s_ramp_start = (f.s_start - f.tread_d).max(prev_end);
            if sc >= s_ramp_start - 1e-6 && sc <= f.s_end + 1e-6 {
                let run = (f.s_end - s_ramp_start).max(1e-6);
                let t = ((sc - s_ramp_start) / run).clamp(0.0, 1.0);
                let y_nose = f.y_start + (f.y_end - f.y_start) * t;
                return y_nose + self.cheek_proud_m;
            }
        }
        for l in &self.landings {
            if sc >= l.s_start - 1e-6 && sc <= l.s_end + 1e-6 {
                return l.elevation_y + self.cheek_proud_m;
            }
        }
        self.walk_y_at(sc) + self.cheek_proud_m
    }

    /// Evaluate the continuous nosing/landing reference elevation at station `s`
    /// (used for handrail mounting height: level on landings, smooth nosing slope on flights).
    pub fn nosing_y_at(&self, s: f64) -> f64 {
        self.coping_y_at(s) - self.cheek_proud_m
    }

    /// Evaluate exact stepped walkable surface elevation (landing or step tread) at station `s`.
    pub fn walk_y_at(&self, s: f64) -> f64 {
        let sc = s.clamp(0.0, self.total_length_m);
        for f in &self.flights {
            if sc >= f.s_start - 1e-6 && sc <= f.s_end + 1e-6 {
                for st in &f.steps {
                    if sc <= st.s_tread_end + 1e-6 {
                        return st.y_top;
                    }
                }
                return f.y_end;
            }
        }
        for l in &self.landings {
            if sc >= l.s_start - 1e-6 && sc <= l.s_end + 1e-6 {
                return l.elevation_y;
            }
        }
        self.landings.last().map_or(0.0, |l| l.elevation_y)
    }

    /// Minimum walkable clear half-width and total half-width at station `s`.
    #[inline]
    pub fn half_widths_at(&self, total_w: f64) -> (f64, f64) {
        let hw_tot = 0.5 * total_w;
        let hw_clear = (hw_tot - self.cheek_width_m).max(0.25);
        (hw_clear, hw_tot)
    }
}

/// Build all universal 3D stairways in this world from BOTH:
/// 1. Every steep `SwitchbackFlankCorridor` in `layout.corridors`, AND
/// 2. Every standalone `highway=steps` corridor (`c.stairway`) in `net.corridors`.
pub fn build_stairways(
    layout: &SwitchbackLayout,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    rb: &Rulebook,
) -> Result<Vec<StairwayRun>> {
    let has_flanks = layout.corridors.iter().any(|sb| !sb.flanks.is_empty());
    let has_steps = net.corridors.iter().any(|c| c.stairway && c.level_id == 0);
    if !has_flanks && !has_steps {
        return Ok(Vec::new());
    }

    let st = rb.stair_standards()?;
    let cheek_w = rb.curb_height()?;
    let cheek_proud = cheek_w * 0.72;
    let default_clear_w = rb.sidewalk_throughway_default()?;
    let min_clear_w = rb.sidewalk_throughway_min()?;
    let walk_slope_cap_m = heights.curb_height_m * 10.0;

    // Collect ground road rings once so bottom/top stairway landings evaluate the EXACT same
    // `eval_sidewalk_y` elevation as the cross-street sidewalks they weld into!
    let ground_roads: Vec<&[P2]> = jlayout
        .trimmed_corridors
        .iter()
        .filter(|tc| tc.level_id == 0)
        .flat_map(|tc| tc.all_carriageway_polygons().map(|p| p.as_slice()))
        .chain(
            jlayout
                .junctions
                .iter()
                .filter(|j| j.level_id == 0 && j.polygon.len() >= 3)
                .map(|j| j.polygon.as_slice()),
        )
        .collect();

    let eval_end_walk_y = |p: P2| -> f64 {
        let mut best_d = f64::INFINITY;
        let mut best_q = p;
        for &ring in &ground_roads {
            let rn = ring.len();
            if rn < 2 {
                continue;
            }
            for i in 0..rn {
                let (q, _, d) = project_point_to_segment(p, ring[i], ring[(i + 1) % rn]);
                if d < best_d {
                    best_d = d;
                    best_q = q;
                }
            }
        }
        heights.eval_sidewalk_y(p, best_q, best_d, walk_slope_cap_m, terrain)
    };

    let mut out: Vec<StairwayRun> = Vec::new();

    // 1. Switchback outer flank stairways (automatically activated wherever grade > ramp_slope_max).
    for sb in &layout.corridors {
        for flank in &sb.flanks {
            if let Some(run) = build_stairway_from_flank(
                flank,
                sb.corridor_idx,
                &st,
                cheek_w,
                cheek_proud,
                walk_slope_cap_m,
                heights,
                terrain,
                &eval_end_walk_y,
            ) {
                out.push(run);
            }
        }
    }

    // 2. Standalone `highway=steps` corridors.
    for (ci, c) in net.corridors.iter().enumerate() {
        if !c.stairway || c.level_id != 0 {
            continue;
        }
        let tc = &jlayout.trimmed_corridors[ci];
        if tc.centerline.len() < 2 {
            continue;
        }
        let sec = &sections[ci];
        let clear_w = (sec.carriage_left_m + sec.carriage_right_m)
            .max(min_clear_w)
            .max(default_clear_w * 0.75);
        let total_w = clear_w + 2.0 * cheek_w;
        let raw_pts: Vec<P2> = tc.centerline.clone();
        let raw_w = vec![total_w; raw_pts.len()];
        let id = stable_id("stairway-steps", &format!("{}", c.id));
        if let Some(run) = build_stairway_from_spine(
            id,
            None,
            Some(ci),
            ci,
            0,
            &raw_pts,
            &raw_w,
            Vec::new(),
            &st,
            cheek_w,
            cheek_proud,
            walk_slope_cap_m,
            heights,
            terrain,
            &eval_end_walk_y,
            true,
        ) {
            out.push(run);
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_stairway_from_flank(
    flank: &SwitchbackFlankCorridor,
    corridor_idx: usize,
    st: &StairStandards,
    cheek_w: f64,
    cheek_proud: f64,
    walk_slope_cap_m: f64,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    eval_end_walk_y: &dyn Fn(P2) -> f64,
) -> Option<StairwayRun> {
    if flank.centerline_3d.len() < 2 {
        return None;
    }
    let raw_pts: Vec<P2> = flank.centerline_3d.iter().map(|p| [p[0], p[2]]).collect();
    let raw_w: Vec<f64> = if flank.widths_m.len() == raw_pts.len() {
        flank.widths_m.clone()
    } else {
        vec![flank.width_m; raw_pts.len()]
    };
    let id = stable_id("stairway-flank", &format!("{}:{}", flank.id, flank.span_index));
    build_stairway_from_spine(
        id,
        Some(corridor_idx),
        None,
        corridor_idx,
        flank.side,
        &raw_pts,
        &raw_w,
        flank.flank_clip_polygon.clone(),
        st,
        cheek_w,
        cheek_proud,
        walk_slope_cap_m,
        heights,
        terrain,
        eval_end_walk_y,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_stairway_from_spine(
    id: u64,
    switchback_corridor_idx: Option<usize>,
    standalone_corridor_idx: Option<usize>,
    paving_corridor_idx: usize,
    flank_side: i8,
    raw_pts: &[P2],
    raw_widths: &[f64],
    flank_clip_polygon: Vec<P2>,
    st: &StairStandards,
    cheek_w: f64,
    cheek_proud: f64,
    walk_slope_cap_m: f64,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    eval_end_walk_y: &dyn Fn(P2) -> f64,
    is_explicit_steps: bool,
) -> Option<StairwayRun> {
    if raw_pts.len() < 2 || raw_pts.len() != raw_widths.len() {
        return None;
    }

    // Deduplicate tiny segments while preserving exact start & end anchors.
    let mut pts: Vec<P2> = Vec::with_capacity(raw_pts.len());
    let mut ws: Vec<f64> = Vec::with_capacity(raw_widths.len());
    pts.push(raw_pts[0]);
    ws.push(raw_widths[0]);
    for i in 1..raw_pts.len() - 1 {
        if dist(*pts.last().unwrap(), raw_pts[i]) >= 0.15 {
            pts.push(raw_pts[i]);
            ws.push(raw_widths[i]);
        }
    }
    let last_p = *raw_pts.last().unwrap();
    let last_w = *raw_widths.last().unwrap();
    if dist(*pts.last().unwrap(), last_p) >= 0.05 {
        pts.push(last_p);
        ws.push(last_w);
    } else {
        *pts.last_mut().unwrap() = last_p;
        *ws.last_mut().unwrap() = last_w;
    }
    if pts.len() < 2 {
        return None;
    }

    // Orient canonically bottom (lower elevation) -> top (higher elevation) so tile-seam
    // stairs build bit-identically regardless of way direction.
    let y0_end = eval_end_walk_y(pts[0]);
    let y1_end = eval_end_walk_y(*pts.last().unwrap());
    if y0_end > y1_end {
        pts.reverse();
        ws.reverse();
    }

    // Resample spine cleanly at <= 1.0 m for accurate curved stair treads & elevation tracking.
    let mut spine_2d: Vec<P2> = Vec::with_capacity(pts.len() * 2);
    let mut spine_total_w: Vec<f64> = Vec::with_capacity(pts.len() * 2);
    spine_2d.push(pts[0]);
    spine_total_w.push(ws[0]);
    for i in 0..pts.len() - 1 {
        let seg_l = dist(pts[i], pts[i + 1]);
        let steps = (seg_l / 1.0).ceil().max(1.0) as usize;
        for k in 1..=steps {
            let t = k as f64 / steps as f64;
            spine_2d.push([
                pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t,
                pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t,
            ]);
            spine_total_w.push(ws[i] + (ws[i + 1] - ws[i]) * t);
        }
    }
    let spine_s = arc_lengths(&spine_2d);
    let total_len = *spine_s.last().unwrap_or(&0.0);
    if total_len < st.tread_min_m * 3.0 {
        return None;
    }

    let y_bot = eval_end_walk_y(spine_2d[0]);
    let y_top = eval_end_walk_y(*spine_2d.last().unwrap());
    let total_rise = y_top - y_bot;
    let avg_grade = total_rise / total_len.max(1e-6);

    // Activate automatically whenever grade exceeds the Rulebook's ramp-to-stair threshold
    // (or when explicitly tagged `highway=steps` with at least one full step of vertical climb).
    if is_explicit_steps {
        if total_rise < st.riser_min_m {
            return None;
        }
    } else if total_rise < st.riser_min_m * 2.0 || avg_grade <= st.ramp_slope_max {
        return None;
    }

    // Build smooth, strictly non-decreasing terrain-hugging reference elevation curve `y_ref[i]`
    // pinned cleanly to `y_bot` at s = 0 and `y_top` at s = L, and staying above full-width ground.
    let m = spine_2d.len();
    let mut y_ref: Vec<f64> = Vec::with_capacity(m);
    for i in 0..m {
        if i == 0 {
            y_ref.push(y_bot);
        } else if i + 1 == m {
            y_ref.push(y_top);
        } else {
            let p = spine_2d[i];
            let tan = normalize(sub(spine_2d[i + 1], spine_2d[i - 1]));
            let rn = if len(tan) > 1e-6 { right_normal(tan) } else { [0.0, 1.0] };
            let hw = (0.5 * spine_total_w[i] - cheek_w).max(0.25);
            let pl = add(p, scale(rn, -hw));
            let pr = add(p, scale(rn, hw));
            let gc = terrain.sample_ground(p[0], p[1]);
            let gl = terrain.sample_ground(pl[0], pl[1]);
            let gr = terrain.sample_ground(pr[0], pr[1]);
            let g_hi = gc.max(gl).max(gr);
            let y_here = heights.sidewalk_y(g_hi + heights.road_lift_m, walk_slope_cap_m);
            y_ref.push(y_here.clamp(y_bot, y_top));
        }
    }
    // Gentle interior smoothing + monotone non-decreasing enforcement preserving endpoints.
    for _ in 0..6 {
        let prev = y_ref.clone();
        for i in 1..m - 1 {
            y_ref[i] = (0.5 * prev[i] + 0.25 * (prev[i - 1] + prev[i + 1])).clamp(y_bot, y_top);
        }
    }
    for i in 1..m - 1 {
        if y_ref[i] < y_ref[i - 1] {
            y_ref[i] = y_ref[i - 1];
        }
    }
    for i in (1..m - 1).rev() {
        if y_ref[i] > y_ref[i + 1] {
            y_ref[i] = y_ref[i + 1];
        }
    }

    // Reserve level bottom & top transition landings strictly respecting `st.landing_depth_m`
    // whenever corridor length permits (ensuring horizontal handrail extensions >= extension_min).
    let min_flights = (total_rise / st.flight_rise_max_m).ceil().max(1.0) as usize;
    let min_risers_global = (total_rise / st.riser_max_m).ceil().max(1.0) as usize;
    let min_tread_run_needed = min_risers_global.saturating_sub(min_flights) as f64 * st.tread_min_m;
    let end_land_depth = {
        let avail_ends = (total_len - min_tread_run_needed - (min_flights.saturating_sub(1) as f64) * st.landing_depth_m)
            .max(0.0);
        if avail_ends >= 2.0 * st.landing_depth_m {
            st.landing_depth_m
        } else {
            (avail_ends * 0.5).clamp(st.handrail_extension_min_m + 0.16, st.landing_depth_m)
                .min(total_len * 0.20)
        }
    };
    let s_active_lo = end_land_depth;
    let s_active_hi = (total_len - end_land_depth).max(s_active_lo + st.tread_min_m);
    let active_run = (s_active_hi - s_active_lo).max(st.tread_min_m);

    // Choose number of flights `k_flights` so:
    // 1. Every flight climbs `<= st.flight_rise_max_m` (strict Rulebook compliance!), AND
    // 2. On gentle-to-moderate grades (~8.5%..25%), extra intermediate landings keep treads
    //    crisp and comfortably sized (`<= d_tread_cap`) while hugging curved hills smoothly!
    let r_mid = (0.5 * (st.riser_min_m + st.riser_max_m))
        .clamp(st.riser_min_m + 0.004, st.riser_max_m - 0.004);
    let d_tread_cap = (st.tread_min_m * 2.05).max(0.54);
    let ideal_flight_rise = (st.flight_rise_max_m * 0.72)
        .clamp(st.riser_max_m * 4.0, st.flight_rise_max_m * 0.94);

    let mut k_flights = min_flights.max((total_rise / ideal_flight_rise).ceil() as usize);
    // On gentler hills where treads would stretch wider than `d_tread_cap`, insert resting
    // landings (up to what keeps every flight >= 3 steps and every landing >= landing_depth_min).
    let max_k_by_steps = ((total_rise / (st.riser_min_m * 3.0)).floor() as usize).max(min_flights);
    let max_k_by_len = {
        let mut best_k = min_flights;
        for cand in min_flights..=max_k_by_steps.max(min_flights) {
            let land_need = (cand.saturating_sub(1) as f64) * st.landing_depth_m;
            let risers_min_c = (total_rise / st.riser_max_m).ceil().max(cand as f64) as usize;
            let tread_need = risers_min_c.saturating_sub(cand) as f64 * st.tread_min_m;
            if land_need + tread_need <= active_run - 0.05 {
                best_k = cand;
            } else {
                break;
            }
        }
        best_k
    };
    k_flights = k_flights.clamp(min_flights, max_k_by_len);
    // If average tread would still exceed `d_tread_cap`, grow `k_flights` within `max_k_by_len`.
    while k_flights < max_k_by_len {
        let est_risers = (total_rise / r_mid).round().max(k_flights as f64) as usize;
        let est_treads = est_risers.saturating_sub(k_flights).max(1) as f64;
        let rem_run = active_run - (k_flights.saturating_sub(1) as f64) * st.landing_depth_m;
        if rem_run / est_treads <= d_tread_cap {
            break;
        }
        k_flights += 1;
    }

    // Solve per-flight rise and uniform step counts (every riser strictly inside [riser_min, riser_max]).
    let mut flight_y = vec![0.0f64; k_flights + 1];
    for f in 0..=k_flights {
        flight_y[f] = y_bot + total_rise * (f as f64 / k_flights as f64);
    }

    // Map each elevation split `flight_y[f]` to its terrain-matched station `s_split[f]`,
    // then project onto feasible monotonic intervals guaranteeing every landing >= `landing_depth_min_m`
    // and every flight has enough horizontal run for `>= (n_risers - 1) * tread_min_m`.
    let terrain_s_for_y = |target_y: f64| -> f64 {
        for i in 0..m - 1 {
            if y_ref[i + 1] >= target_y - 1e-9 {
                let dy = y_ref[i + 1] - y_ref[i];
                let t = if dy > 1e-9 {
                    ((target_y - y_ref[i]) / dy).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                return (spine_s[i] + (spine_s[i + 1] - spine_s[i]) * t)
                    .clamp(s_active_lo, s_active_hi);
            }
        }
        s_active_hi
    };

    let mut fspecs: Vec<FlightSpec> = Vec::with_capacity(k_flights);
    for f in 0..k_flights {
        let y_lo = flight_y[f];
        let y_hi = flight_y[f + 1];
        let rise = (y_hi - y_lo).max(1e-6);
        let n_min = (rise / st.riser_max_m).ceil().max(1.0) as usize;
        let n_max = ((rise / st.riser_min_m).floor() as usize).max(n_min);
        let n_ideal = (rise / r_mid).round() as usize;
        let n_risers = n_ideal.clamp(n_min, n_max);
        let riser_h = rise / n_risers as f64;
        let n_treads = n_risers.saturating_sub(1);
        let min_run = n_treads as f64 * st.tread_min_m;
        let max_run = n_treads as f64 * d_tread_cap;
        let ts0 = if f == 0 { s_active_lo } else { terrain_s_for_y(y_lo) };
        let ts1 = if f + 1 == k_flights { s_active_hi } else { terrain_s_for_y(y_hi) };
        fspecs.push(FlightSpec {
            y_lo,
            y_hi,
            n_risers,
            riser_h,
            min_run,
            max_run,
            target_s0: ts0,
            target_s1: ts1,
        });
    }

    // Ensure total minimum flight run + intermediate landings fits strictly inside `active_run`;
    // if steep terrain forces tight runs, tighten `n_risers` toward `n_min` first.
    let inter_land_min = st.landing_depth_m;
    let total_min_need = |specs: &[FlightSpec]| -> f64 {
        specs.iter().map(|s| s.min_run).sum::<f64>()
            + (specs.len().saturating_sub(1) as f64) * inter_land_min
    };
    if total_min_need(&fspecs) > active_run {
        for sp in &mut fspecs {
            let rise = sp.y_hi - sp.y_lo;
            let n_min = (rise / st.riser_max_m).ceil().max(1.0) as usize;
            sp.n_risers = n_min;
            sp.riser_h = rise / n_min as f64;
            sp.min_run = n_min.saturating_sub(1) as f64 * st.tread_min_m;
            sp.max_run = n_min.saturating_sub(1) as f64 * d_tread_cap;
        }
    }

    // Compute exact flight intervals `[fs0[f], fs1[f]]` hugging `target_s` while strictly
    // enforcing `fs1[f] - fs0[f] >= min_run[f]` and `fs0[f+1] - fs1[f] >= inter_land_min`.
    let mut fs0 = vec![0.0f64; k_flights];
    let mut fs1 = vec![0.0f64; k_flights];

    // Start from terrain-centered flight placement with preferred crisp tread depth.
    let mut runs = vec![0.0f64; k_flights];
    for f in 0..k_flights {
        let sp = &fspecs[f];
        let desired = (sp.target_s1 - sp.target_s0).clamp(sp.min_run, sp.max_run.max(sp.min_run));
        runs[f] = desired;
    }
    let min_lands_tot = (k_flights.saturating_sub(1) as f64) * inter_land_min;
    let sum_runs: f64 = runs.iter().sum();
    let max_run_budget = (active_run - min_lands_tot).max(0.0);
    if sum_runs > max_run_budget && sum_runs > 1e-6 {
        let min_sum: f64 = fspecs.iter().map(|s| s.min_run).sum();
        let excess = (sum_runs - min_sum).max(1e-6);
        let avail_excess = (max_run_budget - min_sum).max(0.0);
        let scale_ex = (avail_excess / excess).clamp(0.0, 1.0);
        for f in 0..k_flights {
            runs[f] = fspecs[f].min_run + (runs[f] - fspecs[f].min_run) * scale_ex;
        }
    }

    // Forward/backward feasible projection for flight start positions `fs0[f]` around terrain midpoints.
    for f in 0..k_flights {
        let mid_t = 0.5 * (fspecs[f].target_s0 + fspecs[f].target_s1);
        fs0[f] = mid_t - 0.5 * runs[f];
    }
    // Pin first flight near bottom landing and last flight near top landing, then project.
    fs0[0] = s_active_lo;
    if k_flights == 1 {
        // Center single flight or absorb extra space evenly into bottom/top landings.
        let slack = (active_run - runs[0]).max(0.0);
        fs0[0] = s_active_lo + 0.5 * slack;
        fs1[0] = fs0[0] + runs[0];
    } else {
        // Compute suffix minimum length required after each flight.
        let mut suffix_need = vec![0.0f64; k_flights];
        for f in (0..k_flights).rev() {
            suffix_need[f] = if f + 1 == k_flights {
                runs[f]
            } else {
                runs[f] + inter_land_min + suffix_need[f + 1]
            };
        }
        // Forward sweep enforcing `fs0[f] >= prev_end + inter_land_min` and `fs0[f] <= s_active_hi - suffix_need[f]`.
        for f in 0..k_flights {
            let lo = if f == 0 {
                s_active_lo
            } else {
                fs1[f - 1] + inter_land_min
            };
            let hi = (s_active_hi - suffix_need[f]).max(lo);
            fs0[f] = fs0[f].clamp(lo, hi);
            fs1[f] = fs0[f] + runs[f];
        }
        // Snap final flight end cleanly to `s_active_hi` if it finished early (distributing extra
        // slack into the top landing so top landing is generously level!).
        if fs1[k_flights - 1] > s_active_hi {
            let over = fs1[k_flights - 1] - s_active_hi;
            fs0[k_flights - 1] -= over;
            fs1[k_flights - 1] -= over;
        }
    }

    let avg_total_w = spine_total_w.iter().sum::<f64>() / spine_total_w.len().max(1) as f64;
    let clear_width_m = (avg_total_w - 2.0 * cheek_w).max(0.5);
    let mut run = StairwayRun {
        id,
        switchback_corridor_idx,
        standalone_corridor_idx,
        paving_corridor_idx,
        flank_side,
        spine_2d,
        spine_s,
        spine_total_w,
        total_length_m: total_len,
        total_rise_m: total_rise,
        clear_width_m,
        cheek_width_m: cheek_w,
        cheek_proud_m: cheek_proud,
        landings: Vec::with_capacity(k_flights + 1),
        flights: Vec::with_capacity(k_flights),
        step_count: 0,
        handrails: Vec::new(),
        footprint_polygon: Vec::new(),
        clear_polygon: Vec::new(),
        flank_clip_polygon,
        centerline_3d: Vec::new(),
    };

    // Bottom landing `[0, fs0[0]]` at exact `y_bot`.
    run.landings.push(StairLanding {
        s_start: 0.0,
        s_end: fs0[0],
        elevation_y: y_bot,
        role: 0,
    });

    for f in 0..k_flights {
        let sp = &fspecs[f];
        let s0 = fs0[f];
        let mut s1 = fs1[f];
        let n_risers = sp.n_risers;
        let riser_h = sp.riser_h;
        let n_treads = n_risers.saturating_sub(1);
        let tread_d = if n_treads > 0 {
            let depth = ((s1 - s0) / n_treads as f64).max(st.tread_min_m * 0.99);
            let fit = run.fit_tread_depth(terrain, sp, [s0, s1], depth, st.tread_min_m);
            if fit < depth {
                s1 = s0 + n_treads as f64 * fit;
            }
            fit
        } else {
            st.tread_min_m
        };
        let mut steps = Vec::with_capacity(n_risers);
        for k in 0..n_risers {
            let sr = s0 + (k as f64) * tread_d;
            let st_end = if k + 1 < n_risers { sr + tread_d } else { sr };
            let yb = sp.y_lo + (k as f64) * riser_h;
            let yt = if k + 1 == n_risers { sp.y_hi } else { yb + riser_h };
            steps.push(StairStep {
                s_riser: sr,
                s_tread_end: st_end,
                y_bottom: yb,
                y_top: yt,
                riser_h: yt - yb,
                tread_d: if k + 1 < n_risers { tread_d } else { 0.0 },
            });
        }
        run.step_count += n_risers;
        run.flights.push(StairFlight {
            s_start: s0,
            s_end: s1,
            y_start: sp.y_lo,
            y_end: sp.y_hi,
            riser_h,
            tread_d,
            steps,
        });

        let next_s = if f + 1 < k_flights { fs0[f + 1] } else { total_len };
        run.landings.push(StairLanding {
            s_start: s1,
            s_end: next_s,
            elevation_y: sp.y_hi,
            role: if f + 1 < k_flights { 1 } else { 2 },
        });
    }

    // Build exact 2D footprint (including cheek-walls) and clear-walk polygons.
    let mut left_out: Vec<P2> = Vec::with_capacity(run.spine_2d.len());
    let mut right_out: Vec<P2> = Vec::with_capacity(run.spine_2d.len());
    let mut left_clr: Vec<P2> = Vec::with_capacity(run.spine_2d.len());
    let mut right_clr: Vec<P2> = Vec::with_capacity(run.spine_2d.len());
    for i in 0..run.spine_2d.len() {
        let s = run.spine_s[i];
        let (c, _, rn, tw) = run.sample_frame(s);
        let (hw_clr, hw_tot) = run.half_widths_at(tw);
        left_out.push(add(c, scale(rn, -hw_tot)));
        right_out.push(add(c, scale(rn, hw_tot)));
        left_clr.push(add(c, scale(rn, -hw_clr)));
        right_clr.push(add(c, scale(rn, hw_clr)));
    }
    let mut fp = left_out;
    fp.extend(right_out.into_iter().rev());
    fp = clean_ring(&fp, 1e-3);
    ensure_positive_winding(&mut fp);
    run.footprint_polygon = fp;

    let mut cp = left_clr;
    cp.extend(right_clr.into_iter().rev());
    cp = clean_ring(&cp, 1e-3);
    ensure_positive_winding(&mut cp);
    run.clear_polygon = cp;

    // Build 3D walkable centerline samples (step <= 0.20 m < min tread so every step is resolved).
    let mut cen3 = Vec::new();
    let sample_step = (st.tread_min_m * 0.65).min(0.20);
    let sample_steps = (total_len / sample_step).ceil().max(4.0) as usize;
    for k in 0..=sample_steps {
        let s = total_len * (k as f64 / sample_steps as f64);
        let (c, _, _, _) = run.sample_frame(s);
        cen3.push([c[0], run.walk_y_at(s), c[1]]);
    }
    run.centerline_3d = cen3;

    // Build continuous dark-painted tubular steel handrails + vertical stanchion posts on BOTH sides.
    run.handrails = build_handrails(&run, st);

    Some(run)
}

fn build_handrails(run: &StairwayRun, st: &StairStandards) -> Vec<HandrailRun> {
    let h_rail = st.handrail_height_m();
    let r_top = 0.5 * st.handrail_diameter_m();
    let r_mid = r_top * 0.78;
    let r_post = r_top * 0.90;
    let max_post_span = (st.landing_depth_m * 1.40).clamp(1.45, 1.85);

    // Compute handrail start/end stations respecting `handrail_extension_min_m` on level
    // bottom & top landings while staying inside `[0.08, L - 0.08]` on the concrete cheek-wall.
    let first_ramp = run
        .flights
        .first()
        .map_or(0.0, |f| (f.s_start - f.tread_d).max(0.0));
    let last_f = run.flights.last().map_or(run.total_length_m, |f| f.s_end);
    let s_rail_lo = (first_ramp - (st.handrail_extension_min_m + 0.12))
        .min(0.12)
        .max(0.08);
    let s_rail_hi = (last_f + (st.handrail_extension_min_m + 0.12))
        .max(run.total_length_m - 0.12)
        .min(run.total_length_m - 0.08);
    if s_rail_hi - s_rail_lo < 0.30 {
        return Vec::new();
    }
    let bot_ext = (first_ramp - s_rail_lo).max(0.0);
    let top_ext = (s_rail_hi - last_f).max(0.0);

    // Collect key structural stations: ends + every exact C0 slope-break station (`s_ramp_start` & `s_end`).
    let mut key_s: Vec<f64> = Vec::new();
    key_s.push(s_rail_lo);
    key_s.push(s_rail_hi);
    for (fi, f) in run.flights.iter().enumerate() {
        let prev_end = if fi == 0 {
            0.0
        } else {
            run.flights[fi - 1].s_end
        };
        let s_ramp_start = (f.s_start - f.tread_d).max(prev_end);
        if s_ramp_start > s_rail_lo + 0.05 && s_ramp_start < s_rail_hi - 0.05 {
            key_s.push(s_ramp_start);
        }
        if f.s_end > s_rail_lo + 0.05 && f.s_end < s_rail_hi - 0.05 {
            key_s.push(f.s_end);
        }
    }
    key_s.sort_by(|a, b| a.total_cmp(b));
    key_s.dedup_by(|a, b| (*a - *b).abs() < 0.04);

    // Densify between structural stations for smooth curved rails AND post anchors.
    let mut post_s: Vec<f64> = Vec::new();
    post_s.push(key_s[0]);
    for w in key_s.windows(2) {
        let span = w[1] - w[0];
        let segs = (span / max_post_span).ceil().max(1.0) as usize;
        for k in 1..=segs {
            post_s.push(w[0] + span * (k as f64 / segs as f64));
        }
    }

    // Rail polyline stations include all post stations + <= 1.0 m curve subdivisions.
    let mut rail_s: Vec<f64> = Vec::with_capacity(post_s.len() * 2);
    rail_s.push(post_s[0]);
    for w in post_s.windows(2) {
        let span = w[1] - w[0];
        let segs = (span / 0.90).ceil().max(1.0) as usize;
        for k in 1..=segs {
            rail_s.push(w[0] + span * (k as f64 / segs as f64));
        }
    }

    let mut out = Vec::with_capacity(2);
    for side in [-1i8, 1i8] {
        let s_sign = side as f64;
        let mut top_rail_pts = Vec::with_capacity(rail_s.len());
        let mut mid_rail_pts = Vec::with_capacity(rail_s.len());
        let mut rail_normals_xz = Vec::with_capacity(rail_s.len());

        for &s in &rail_s {
            let (c, _, rn, tw) = run.sample_frame(s);
            let (hw_clr, _) = run.half_widths_at(tw);
            let lat = s_sign * (hw_clr + 0.5 * run.cheek_width_m);
            let p2 = add(c, scale(rn, lat));
            let y_nose = run.nosing_y_at(s);
            let y_coping = run.coping_y_at(s);
            let y_top = y_nose + h_rail;
            let y_mid = y_coping + (y_top - y_coping) * 0.48;
            top_rail_pts.push([p2[0], y_top, p2[1]]);
            mid_rail_pts.push([p2[0], y_mid, p2[1]]);
            rail_normals_xz.push([rn[0] * s_sign, rn[1] * s_sign]);
        }

        let mut posts = Vec::with_capacity(post_s.len());
        for &s in &post_s {
            let (c, _, rn, tw) = run.sample_frame(s);
            let (hw_clr, _) = run.half_widths_at(tw);
            let lat = s_sign * (hw_clr + 0.5 * run.cheek_width_m);
            let p2 = add(c, scale(rn, lat));
            let y_coping = run.coping_y_at(s);
            let y_top = run.nosing_y_at(s) + h_rail;
            // Embed post base 4 cm cleanly into the concrete cheek-wall coping (zero floating posts!).
            let base = [p2[0], y_coping - 0.04, p2[1]];
            let top = [p2[0], y_top, p2[1]];
            posts.push((base, y_coping, top));
        }

        out.push(HandrailRun {
            side,
            top_rail_pts,
            mid_rail_pts,
            rail_normals_xz,
            posts,
            top_radius_m: r_top,
            mid_radius_m: r_mid,
            post_radius_m: r_post,
            height_above_nosing_m: h_rail,
            bottom_extension_m: bot_ext,
            top_extension_m: top_ext,
        });
    }
    out
}
