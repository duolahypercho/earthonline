//! Deterministic A* pathfinding over `Network` for both pedestrians (`FootwayId`
//! graph with corner continuations and legal street crossings) and vehicles
//! (`LaneId` directed graph obeying one-ways, turn restrictions, and vehicle
//! envelopes). Uses only `std::collections::BinaryHeap`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::geom::{self, Movement, P2, normalize_angle};
use crate::network::{ControlKind, FootNode, FootwayId, LaneId, NONE, Network};
use crate::vehicles::NO_LINK;

/// Default node expansion ceiling so disconnected subgraphs fail fast.
pub const DEFAULT_MAX_EXPANSIONS: usize = 16_384;

/// Conservative upper bound on vehicle speed (m/s) for admissible A* travel-time heuristic.
const MAX_SPEED_HEURISTIC_MPS: f64 = 35.0;

// ---------------------------------------------------------------------------
// Nearest network anchors
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootwayPoint {
    pub footway: FootwayId,
    pub arc: f64,
    pub pos: P2,
    pub dist: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanePoint {
    pub lane: LaneId,
    pub arc: f64,
    pub pos: P2,
    pub dist: f64,
}

/// Clamp `v` into `[lo, hi]` without ever panicking when `lo > hi` or any operand is non-finite.
#[inline]
fn safe_clamp(v: f64, lo: f64, hi: f64) -> f64 {
    let lo = if lo.is_finite() { lo } else { 0.0 };
    let hi = if hi.is_finite() { hi.max(lo) } else { lo };
    if v.is_finite() { v.clamp(lo, hi) } else { lo }
}

/// Safe walkable `[lo, hi]` arc range inside `[0.0, f.length]` after trimming both kerbs.
/// Always satisfies `0.0 <= lo <= hi <= f.length.max(0.0)` with finite endpoints; on short
/// connector footways where `ends[0].kerb_trim + ends[1].kerb_trim > length`, both bounds
/// collapse to the footway midpoint instead of inverting.
#[inline]
fn footway_usable_range(f: &crate::network::Footway) -> (f64, f64) {
    let len = if f.length.is_finite() && f.length > 0.0 { f.length } else { 0.0 };
    let t0 = safe_clamp(f.ends[0].kerb_trim, 0.0, len);
    let t1 = safe_clamp(f.ends[1].kerb_trim, 0.0, len);
    let hi_raw = (len - t1).max(0.0);
    if t0 <= hi_raw {
        (t0, hi_raw)
    } else {
        let mid = 0.5 * len;
        (mid, mid)
    }
}

/// Project `pos` onto polyline `pts`/`cum`, returning `(arc, projected_pos, distance)`.
pub fn project_on_polyline(pts: &[P2], cum: &[f64], pos: P2) -> (f64, P2, f64) {
    if pts.is_empty() {
        return (0.0, pos, f64::INFINITY);
    }
    if pts.len() == 1 {
        let d = geom::hypot(pts[0][0] - pos[0], pts[0][1] - pos[1]);
        return (0.0, pts[0], d);
    }
    let mut best_d = f64::INFINITY;
    let mut best_arc = 0.0;
    let mut best_p = pts[0];
    for i in 0..pts.len() - 1 {
        let (a, b) = (pts[i], pts[i + 1]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dz * dz;
        let t = if len2 > 1e-12 {
            safe_clamp(((pos[0] - a[0]) * dx + (pos[1] - a[1]) * dz) / len2, 0.0, 1.0)
        } else {
            0.0
        };
        let p = [a[0] + dx * t, a[1] + dz * t];
        let d = geom::hypot(p[0] - pos[0], p[1] - pos[1]);
        if d < best_d {
            best_d = d;
            best_p = p;
            best_arc = cum[i] + t * (cum[i + 1] - cum[i]);
        }
    }
    (best_arc, best_p, best_d)
}

/// Find the nearest alive footway point within `max_radius` metres of `pos`.
/// Deterministic: ties break by ascending `FootwayId`.
pub fn nearest_footway(net: &Network, pos: P2, max_radius: f64) -> Option<FootwayPoint> {
    nearest_footway_impl(net, pos, max_radius, true)
}

/// A planner considers several offers per decision. Use the same local
/// tile lookup as resident routes, without scanning the entire city when
/// an entrance lies off the network. Small unindexed networks still work.
pub(crate) fn offer_footway(net: &Network, pos: P2, radius: f64) -> Option<FootwayPoint> {
    nearest_footway_impl(net, pos, radius, net.tiles.is_empty())
}

fn nearest_footway_impl(net: &Network, pos: P2, max_radius: f64, global_fallback: bool) -> Option<FootwayPoint> {
    let mut best: Option<FootwayPoint> = None;
    let consider = |best: &mut Option<FootwayPoint>, fid: FootwayId| {
        let fw = &net.footways[fid as usize];
        if !fw.alive || fw.pts.len() < 2 || fw.length <= 0.1 {
            return;
        }
        let (arc, _proj, dist) = project_on_polyline(&fw.pts, &fw.cum, pos);
        if dist > max_radius {
            return;
        }
        let (lo, hi) = footway_usable_range(fw);
        let clamped_arc = safe_clamp(arc, lo, hi);
        let (px, pz, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, clamped_arc);
        let clamped_dist = geom::hypot(px - pos[0], pz - pos[1]).min(dist + (clamped_arc - arc).abs());
        if clamped_dist > max_radius {
            return;
        }
        let better = match *best {
            None => true,
            Some(b) => clamped_dist < b.dist - 1e-9 || ((clamped_dist - b.dist).abs() <= 1e-9 && fid < b.footway),
        };
        if better {
            *best = Some(FootwayPoint { footway: fid, arc: clamped_arc, pos: [px, pz], dist: clamped_dist });
        }
    };

    if max_radius.is_finite() && !net.tiles.is_empty() {
        for tile in net.tiles_near(pos[0], pos[1], max_radius + 64.0) {
            for &fid in &tile.footways {
                consider(&mut best, fid);
            }
        }
    }
    if best.is_none() && global_fallback {
        for fid in net.alive_footways() {
            consider(&mut best, fid);
        }
    }
    best
}

/// Find the nearest alive at-grade drivable lane point fitting `(vehicle_len, vehicle_wid)`
/// within `max_radius` metres of `pos`. Deterministic: ties break by ascending `LaneId`.
pub fn nearest_lane(
    net: &Network,
    pos: P2,
    max_radius: f64,
    vehicle_len: f64,
    vehicle_wid: f64,
) -> Option<LanePoint> {
    let mut best: Option<LanePoint> = None;
    let consider = |best: &mut Option<LanePoint>, lid: LaneId| {
        let lane = &net.lanes[lid as usize];
        if !lane.alive
            || lane.level != 0
            || lane.pts.len() < 2
            || lane.length < vehicle_len.max(2.0)
            || !lane.fits_vehicle(vehicle_len, vehicle_wid)
        {
            return;
        }
        let (arc, proj, dist) = project_on_polyline(&lane.pts, &lane.cum, pos);
        if dist > max_radius {
            return;
        }
        let len = if lane.length.is_finite() && lane.length > 0.0 { lane.length } else { 0.0 };
        let half = safe_clamp(vehicle_len * 0.5, 0.0, len * 0.45);
        let clamped_arc = safe_clamp(arc, half, (len - half).max(half));
        let better = match *best {
            None => true,
            Some(b) => dist < b.dist - 1e-9 || ((dist - b.dist).abs() <= 1e-9 && lid < b.lane),
        };
        if better {
            *best = Some(LanePoint { lane: lid, arc: clamped_arc, pos: proj, dist });
        }
    };

    if max_radius.is_finite() && !net.tiles.is_empty() {
        for tile in net.tiles_near(pos[0], pos[1], max_radius + 64.0) {
            for &lid in &tile.lanes {
                consider(&mut best, lid);
            }
        }
    }
    if best.is_none() {
        for lid in net.alive_lanes() {
            consider(&mut best, lid);
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Heap element with deterministic total order
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct OpenEntry {
    f: f64,
    g: f64,
    state: u64,
}

impl PartialEq for OpenEntry {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits()
            && self.g.to_bits() == other.g.to_bits()
            && self.state == other.state
    }
}
impl Eq for OpenEntry {}

impl PartialOrd for OpenEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OpenEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: lower f first, then higher g (prefer closer to goal), then lower state id.
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| self.g.total_cmp(&other.g))
            .then_with(|| other.state.cmp(&self.state))
    }
}

// ---------------------------------------------------------------------------
// Footway A* (sidewalks + legal street crossings)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FootTransition {
    Start,
    Corner,
    Cross,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootStep {
    pub footway: FootwayId,
    /// `+1` walking toward end 1 (increasing arc), `-1` walking toward end 0.
    pub dir: i8,
    pub enter_arc: f64,
    pub exit_arc: f64,
    pub transition: FootTransition,
    /// Footway end (`0` or `1`) where the walker entered `footway` (`2` for mid-footway start).
    pub enter_end: u8,
    /// Footway end (`0` or `1`) where the walker leaves `footway` (`2` for mid-footway goal).
    pub exit_end: u8,
}

#[derive(Clone, Debug, Default)]
pub struct FootRoute {
    pub steps: Vec<FootStep>,
    pub total_length_m: f64,
}

impl FootRoute {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

fn foot_kerb_arc(net: &Network, fw: FootwayId, end: u8) -> f64 {
    let f = &net.footways[fw as usize];
    let (lo, hi) = footway_usable_range(f);
    if end == 1 { hi } else { lo }
}

fn foot_kerb_pos(net: &Network, fw: FootwayId, end: u8) -> P2 {
    let f = &net.footways[fw as usize];
    let arc = foot_kerb_arc(net, fw, end);
    let (x, z, _, _, _) = geom::at_arc(&f.pts, &f.cum, arc);
    [x, z]
}

/// Same-corner admissibility test mirroring `pedestrians::same_corner`.
fn same_corner(net: &Network, node: &FootNode, a: (FootwayId, u8), b: (FootwayId, u8)) -> bool {
    let c = node.pos;
    let angle = |p: P2| (p[1] - c[1]).atan2(p[0] - c[0]);
    let ta = angle(foot_kerb_pos(net, a.0, a.1));
    let arc = normalize_angle(angle(foot_kerb_pos(net, b.0, b.1)) - ta);
    for &(fw, e) in &node.ends {
        let f = &net.footways[fw as usize];
        if !f.alive || f.pts.len() < 2 {
            continue;
        }
        let n = f.pts.len();
        let (p, q) = if e == 0 { (f.pts[0], f.pts[1]) } else { (f.pts[n - 1], f.pts[n - 2]) };
        let x = normalize_angle((q[1] - p[1]).atan2(q[0] - p[0]) - ta);
        let inside = if arc >= 0.0 { x > 1e-3 && x < arc - 1e-3 } else { x < -1e-3 && x > arc + 1e-3 };
        if inside {
            return false;
        }
    }
    true
}

/// Whether crossing from `(fw, end)` to `f.cross[end]` is legal under `Network` rules.
pub fn crossing_legal(net: &Network, fw: FootwayId, end: u8) -> Option<FootwayId> {
    let f = &net.footways[fw as usize];
    if !f.alive || !f.routable || f.pts.len() < 2 {
        return None;
    }
    let far = f.cross[end as usize];
    if far == NONE
        || !net.footways.get(far as usize).is_some_and(|ff| ff.alive && ff.pts.len() >= 2)
    {
        return None;
    }
    let node_id = f.ends[end as usize].node;
    if node_id == NONE {
        return None;
    }
    let node = &net.foot_nodes[node_id as usize];
    let signal = node.signal;
    if signal == NONE && node.ends.len() <= 2 {
        return None;
    }
    if f.ends[end as usize].no_crossing && (signal == NONE || f.ends[end as usize].zebra_only) {
        return None;
    }
    Some(far)
}

#[inline]
fn encode_foot_state(fw: FootwayId, end: u8) -> u64 {
    ((fw as u64) << 1) | (end as u64 & 1)
}

#[inline]
fn decode_foot_state(state: u64) -> (FootwayId, u8) {
    ((state >> 1) as FootwayId, (state & 1) as u8)
}

#[derive(Clone, Copy)]
struct FootParent {
    prev_state: u64,
    enter_end: u8,
    enter_arc: f64,
    transition: FootTransition,
}

/// Deterministic A* on the footway network from `(start_fw, start_arc)` to `(goal_fw, goal_arc)`.
/// Transitions honor `contain_walk_corners` / `zebra_only` corner rules and legal street crossings.
pub fn find_footway_route(
    net: &Network,
    start_fw: FootwayId,
    start_arc: f64,
    goal_fw: FootwayId,
    goal_arc: f64,
    max_expansions: usize,
) -> Option<FootRoute> {
    search_footways(net, start_fw, start_arc, goal_fw, goal_arc, max_expansions, None)
}

/// A resident can walk to a reachable boundary while the destination's
/// tile is absent. Do not substitute an unrelated, disconnected sidewalk.
pub(crate) fn resident_footway_route(
    net: &Network,
    from: P2,
    goal: P2,
    max_expansions: usize,
) -> Option<FootRoute> {
    let start = nearest_footway_impl(net, from, 6.0, false)?;
    let (goal_fw, goal_arc) = nearest_footway_impl(net, goal, 48.0, false)
        .map_or((NONE, 0.0), |p| (p.footway, p.arc));
    search_footways(net, start.footway, start.arc, goal_fw, goal_arc, max_expansions, Some(goal))
}

fn search_footways(
    net: &Network,
    start_fw: FootwayId,
    start_arc: f64,
    goal_fw: FootwayId,
    goal_arc: f64,
    max_expansions: usize,
    frontier_goal: Option<P2>,
) -> Option<FootRoute> {
    let sf = net.footways.get(start_fw as usize).filter(|f| f.alive && f.pts.len() >= 2)?;
    let s_arc = safe_clamp(start_arc, 0.0, sf.length.max(0.0));
    let (g_arc, goal_pos) = if goal_fw == NONE {
        (0.0, frontier_goal?)
    } else {
        let gf = net.footways.get(goal_fw as usize).filter(|f| f.alive && f.pts.len() >= 2)?;
        let arc = safe_clamp(goal_arc, 0.0, gf.length.max(0.0));
        let (x, z, _, _, _) = geom::at_arc(&gf.pts, &gf.cum, arc);
        (arc, [x, z])
    };

    // Same-footway trivial route.
    if start_fw == goal_fw {
        let dir = if g_arc >= s_arc { 1 } else { -1 };
        let dist = (g_arc - s_arc).abs();
        return Some(FootRoute {
            steps: vec![FootStep {
                footway: start_fw,
                dir,
                enter_arc: s_arc,
                exit_arc: g_arc,
                transition: FootTransition::Start,
                enter_end: 2,
                exit_end: 2,
            }],
            total_length_m: dist,
        });
    }

    let heuristic = |p: P2| geom::hypot(p[0] - goal_pos[0], p[1] - goal_pos[1]);
    // A partial route must make real progress. This also prevents a
    // disconnected district from repeatedly routing to its current kerb.
    let mut frontier = None;
    let mut frontier_dist = frontier_goal.map_or(0.0, |goal| {
        let (x, z, _, _, _) = geom::at_arc(&sf.pts, &sf.cum, s_arc);
        geom::hypot(x - goal[0], z - goal[1]) - 1.0
    });

    // Signal crossing preference penalty expressed in metres via standards walking speed + buffer.
    let signal_cross_penalty_m = net.timing.ped_buffer_s * net.timing.ped_speed_mps;

    let mut open = BinaryHeap::new();
    let mut g_score: HashMap<u64, f64> = HashMap::new();
    let mut parents: HashMap<u64, FootParent> = HashMap::new();

    // Seed both ends of the starting footway.
    let mut best_goal: Option<(f64, u64, u8, f64, FootTransition)> = None;
    for end in [0u8, 1u8] {
        let kerb_arc = foot_kerb_arc(net, start_fw, end);
        let cost = (kerb_arc - s_arc).abs();
        let st = encode_foot_state(start_fw, end);
        let pos = foot_kerb_pos(net, start_fw, end);
        g_score.insert(st, cost);
        parents.insert(
            st,
            FootParent { prev_state: u64::MAX, enter_end: 2, enter_arc: s_arc, transition: FootTransition::Start },
        );
        open.push(OpenEntry { f: cost + heuristic(pos), g: cost, state: st });
    }

    let mut expansions = 0usize;
    while let Some(cur) = open.pop() {
        if let Some((bg, ..)) = best_goal {
            if cur.f >= bg {
                break;
            }
        }
        if let Some(&known) = g_score.get(&cur.state) {
            if cur.g > known + 1e-9 {
                continue;
            }
        }
        expansions += 1;
        if expansions > max_expansions {
            break;
        }

        let (fw, end) = decode_foot_state(cur.state);
        let f = &net.footways[fw as usize];
        if !f.alive || !f.routable {
            continue;
        }
        let cur_pos = foot_kerb_pos(net, fw, end);
        if let Some(goal) = frontier_goal {
            let dist = geom::hypot(cur_pos[0] - goal[0], cur_pos[1] - goal[1]);
            if dist < frontier_dist {
                frontier_dist = dist;
                frontier = Some((cur.g, cur.state));
            }
        }

        // 1. Corner continuations at `f.ends[end].node`.
        let node_id = f.ends[end as usize].node;
        if node_id != NONE {
            let node = &net.foot_nodes[node_id as usize];
            let corner_only = net.contain_walk_corners || f.ends[end as usize].zebra_only;
            let mut candidates: Vec<(FootwayId, u8)> = node
                .ends
                .iter()
                .copied()
                .filter(|&(nfw, ne)| {
                    nfw != fw
                        && net.footways.get(nfw as usize).is_some_and(|nf| nf.alive && nf.pts.len() >= 2)
                        && (!corner_only
                            || (nfw != f.cross[end as usize] && same_corner(net, node, (fw, end), (nfw, ne))))
                })
                .collect();
            candidates.sort_unstable();

            for (nfw, enter_end) in candidates {
                let enter_pos = foot_kerb_pos(net, nfw, enter_end);
                let corner_len = geom::hypot(enter_pos[0] - cur_pos[0], enter_pos[1] - cur_pos[1]);
                let enter_arc = foot_kerb_arc(net, nfw, enter_end);
                if nfw == goal_fw {
                    let total = cur.g + corner_len + (g_arc - enter_arc).abs();
                    if best_goal.is_none_or(|(bg, ..)| total < bg) {
                        best_goal = Some((total, cur.state, enter_end, enter_arc, FootTransition::Corner));
                    }
                    continue;
                }
                let exit_end = 1 - enter_end;
                let exit_arc = foot_kerb_arc(net, nfw, exit_end);
                let walk_len = (exit_arc - enter_arc).abs();
                let next_g = cur.g + corner_len + walk_len;
                let next_state = encode_foot_state(nfw, exit_end);
                if g_score.get(&next_state).is_none_or(|&prev| next_g + 1e-9 < prev) {
                    g_score.insert(next_state, next_g);
                    parents.insert(
                        next_state,
                        FootParent {
                            prev_state: cur.state,
                            enter_end,
                            enter_arc,
                            transition: FootTransition::Corner,
                        },
                    );
                    let exit_pos = foot_kerb_pos(net, nfw, exit_end);
                    open.push(OpenEntry { f: next_g + heuristic(exit_pos), g: next_g, state: next_state });
                }
            }
        }

        // 2. Legal street crossing to `far = f.cross[end]`.
        if let Some(far) = crossing_legal(net, fw, end) {
            let far_f = &net.footways[far as usize];
            let f_len = if f.length.is_finite() && f.length > 0.0 { f.length } else { 0.0 };
            let band_arc = f.ends[end as usize].crossing_arc;
            let band_s = if end == 1 {
                safe_clamp(f_len - band_arc, 0.0, f_len)
            } else {
                safe_clamp(band_arc, 0.0, f_len)
            };
            let offset = f.original_arc_start.unwrap_or(0.0) - far_f.original_arc_start.unwrap_or(0.0);
            let (far_lo, far_hi) = footway_usable_range(far_f);
            let far_arc = safe_clamp(band_s + offset, far_lo, far_hi);
            let (fx, fz, _, _, _) = geom::at_arc(&f.pts, &f.cum, band_s);
            let (tx, tz, _, _, _) = geom::at_arc(&far_f.pts, &far_f.cum, far_arc);
            let cross_len = geom::hypot(tx - fx, tz - fz) + signal_cross_penalty_m;

            if far == goal_fw {
                let total = cur.g + cross_len + (g_arc - far_arc).abs();
                if best_goal.is_none_or(|(bg, ..)| total < bg) {
                    best_goal = Some((total, cur.state, end, far_arc, FootTransition::Cross));
                }
            } else {
                for exit_end in [0u8, 1u8] {
                    let exit_arc = foot_kerb_arc(net, far, exit_end);
                    let walk_len = (exit_arc - far_arc).abs();
                    let next_g = cur.g + cross_len + walk_len;
                    let next_state = encode_foot_state(far, exit_end);
                    if g_score.get(&next_state).is_none_or(|&prev| next_g + 1e-9 < prev) {
                        g_score.insert(next_state, next_g);
                        parents.insert(
                            next_state,
                            FootParent {
                                prev_state: cur.state,
                                enter_end: end,
                                enter_arc: far_arc,
                                transition: FootTransition::Cross,
                            },
                        );
                        let exit_pos = foot_kerb_pos(net, far, exit_end);
                        open.push(OpenEntry { f: next_g + heuristic(exit_pos), g: next_g, state: next_state });
                    }
                }
            }
        }
    }

    let mut rev_steps = Vec::new();
    let (total_len, last_state) = if let Some((cost, state, enter_end, enter_arc, transition)) = best_goal {
        rev_steps.push(FootStep {
            footway: goal_fw,
            dir: if g_arc >= enter_arc { 1 } else { -1 },
            enter_arc,
            exit_arc: g_arc,
            transition,
            enter_end,
            exit_end: 2,
        });
        (cost, state)
    } else {
        frontier?
    };

    let mut cur = last_state;
    while cur != u64::MAX {
        let (fw, exit_end) = decode_foot_state(cur);
        let p = parents[&cur];
        let exit_arc = foot_kerb_arc(net, fw, exit_end);
        let dir = if exit_arc >= p.enter_arc { 1 } else { -1 };
        rev_steps.push(FootStep {
            footway: fw,
            dir,
            enter_arc: p.enter_arc,
            exit_arc,
            transition: p.transition,
            enter_end: p.enter_end,
            exit_end,
        });
        cur = p.prev_state;
    }
    rev_steps.reverse();
    Some(FootRoute { steps: rev_steps, total_length_m: total_len })
}

/// Convenience wrapper snapping two world positions to their nearest footways and routing.
pub fn find_footway_route_between(
    net: &Network,
    from: P2,
    to: P2,
    snap_radius_m: f64,
) -> Option<FootRoute> {
    let a = nearest_footway(net, from, snap_radius_m)?;
    let b = nearest_footway(net, to, snap_radius_m)?;
    find_footway_route(net, a.footway, a.arc, b.footway, b.arc, DEFAULT_MAX_EXPANSIONS)
}

// ---------------------------------------------------------------------------
// Vehicle Lane A* (obeying one-ways, turn legality & vehicle envelope)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneStep {
    pub lane: LaneId,
    /// Index into `net.lanes[lane].links` (`NO_LINK` on the final lane).
    pub next_link: u16,
}

#[derive(Clone, Debug, Default)]
pub struct LaneRoute {
    pub steps: Vec<LaneStep>,
    pub start_arc: f64,
    pub goal_arc: f64,
    pub total_length_m: f64,
    pub estimated_time_s: f64,
}

impl LaneRoute {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Look up the planned `next_link` for `lane` starting at cursor `step_idx`.
    pub fn next_link_for(&self, lane: LaneId, step_idx: usize) -> Option<(usize, u16)> {
        if let Some(s) = self.steps.get(step_idx) {
            if s.lane == lane {
                return Some((step_idx, s.next_link));
            }
        }
        // Check one ahead in case corner completed cleanly.
        if let Some(s) = self.steps.get(step_idx + 1) {
            if s.lane == lane {
                return Some((step_idx + 1, s.next_link));
            }
        }
        None
    }
}

/// Deterministic A* over `Network` lanes from `(start_lane, start_arc)` to `(goal_lane, goal_arc)`.
/// Strictly obeys lane directionality (one-ways), `link.legal` / `link.drivable`, and vehicle fit.
pub fn find_lane_route(
    net: &Network,
    start_lane: LaneId,
    start_arc: f64,
    goal_lane: LaneId,
    goal_arc: f64,
    vehicle_len: f64,
    vehicle_wid: f64,
    max_expansions: usize,
) -> Option<LaneRoute> {
    let sl = net.lanes.get(start_lane as usize)?;
    let gl = net.lanes.get(goal_lane as usize)?;
    if !sl.alive
        || !gl.alive
        || sl.pts.len() < 2
        || gl.pts.len() < 2
        || !sl.fits_vehicle(vehicle_len, vehicle_wid)
        || !gl.fits_vehicle(vehicle_len, vehicle_wid)
    {
        return None;
    }
    let s_arc = safe_clamp(start_arc, 0.0, sl.length.max(0.0));
    let g_arc = safe_clamp(goal_arc, 0.0, gl.length.max(0.0));

    if start_lane == goal_lane && g_arc >= s_arc {
        let dist = g_arc - s_arc;
        return Some(LaneRoute {
            steps: vec![LaneStep { lane: start_lane, next_link: NO_LINK }],
            start_arc: s_arc,
            goal_arc: g_arc,
            total_length_m: dist,
            estimated_time_s: dist / sl.max_speed.max(2.0),
        });
    }

    let (gx, gz, _, _, _) = geom::at_arc(&gl.pts, &gl.cum, g_arc);
    let goal_pos = [gx, gz];
    let heuristic = |lid: LaneId| -> f64 {
        let end = net.lanes[lid as usize].pts.last().copied().unwrap_or(goal_pos);
        geom::hypot(end[0] - goal_pos[0], end[1] - goal_pos[1]) / MAX_SPEED_HEURISTIC_MPS
    };

    let signal_delay_s = net.timing.yellow_min_s;

    let mut open = BinaryHeap::new();
    let mut g_score: HashMap<LaneId, f64> = HashMap::new();
    let mut parents: HashMap<LaneId, (LaneId, u16)> = HashMap::new();

    let start_rem = (sl.length - s_arc).max(0.0);
    let start_time = start_rem / sl.max_speed.max(2.0);
    g_score.insert(start_lane, start_time);
    open.push(OpenEntry { f: start_time + heuristic(start_lane), g: start_time, state: start_lane as u64 });

    let mut goal_reached: Option<f64> = None;
    let mut expansions = 0usize;

    while let Some(cur) = open.pop() {
        let lid = cur.state as LaneId;
        if lid == goal_lane && parents.contains_key(&goal_lane) {
            goal_reached = Some(cur.g);
            break;
        }
        if let Some(&known) = g_score.get(&lid) {
            if cur.g > known + 1e-9 {
                continue;
            }
        }
        expansions += 1;
        if expansions > max_expansions {
            break;
        }

        let lane = &net.lanes[lid as usize];
        if !lane.alive {
            continue;
        }
        let any_legal = lane.links.iter().any(|k| k.drivable && k.legal);
        let ctrl_delay = match lane.control {
            ControlKind::Signal { .. } => signal_delay_s,
            ControlKind::Stop { enforced: true, hold_s, .. } => hold_s,
            ControlKind::MappedStop { .. } => net.timing.all_red_min_s,
            _ => 0.0,
        };

        for (k, link) in lane.links.iter().enumerate() {
            if !link.drivable {
                continue;
            }
            if any_legal && !link.legal {
                continue;
            }
            if !any_legal && lane.role != geom::LaneRole::Through {
                continue;
            }
            let next_id = link.to;
            let next_lane = &net.lanes[next_id as usize];
            if !next_lane.alive || !next_lane.fits_vehicle(vehicle_len, vehicle_wid) {
                continue;
            }
            let turn_penalty = match link.movement {
                Movement::Through => 0.0,
                Movement::Right => 1.0,
                Movement::Left => 2.5,
                Movement::UTurn => 6.0,
            };
            let arc_len = link.plan.as_ref().map_or(0.0, |p| p.arc_len);
            let next_run = if next_id == goal_lane { g_arc } else { next_lane.length };
            let seg_time = ctrl_delay
                + turn_penalty
                + (arc_len + next_run) / next_lane.max_speed.max(2.0);
            let next_g = cur.g + seg_time;

            if g_score.get(&next_id).is_none_or(|&prev| next_g + 1e-9 < prev) {
                g_score.insert(next_id, next_g);
                parents.insert(next_id, (lid, k as u16));
                let h = if next_id == goal_lane { 0.0 } else { heuristic(next_id) };
                open.push(OpenEntry { f: next_g + h, g: next_g, state: next_id as u64 });
            }
        }
    }

    let est_time = goal_reached?;
    let mut rev: Vec<(LaneId, u16)> = vec![(goal_lane, NO_LINK)];
    let mut cur = goal_lane;
    while let Some(&(prev, link_idx)) = parents.get(&cur) {
        rev.push((prev, link_idx));
        cur = prev;
        if cur == start_lane {
            break;
        }
    }
    if cur != start_lane {
        return None;
    }
    rev.reverse();

    let mut total_length_m = 0.0;
    let steps: Vec<LaneStep> = rev
        .into_iter()
        .enumerate()
        .map(|(idx, (lane, next_link))| {
            let l = &net.lanes[lane as usize];
            if idx == 0 {
                total_length_m += (l.length - s_arc).max(0.0);
            } else if next_link == NO_LINK {
                total_length_m += g_arc;
            } else {
                total_length_m += l.length;
            }
            LaneStep { lane, next_link }
        })
        .collect();

    Some(LaneRoute {
        steps,
        start_arc: s_arc,
        goal_arc: g_arc,
        total_length_m,
        estimated_time_s: est_time,
    })
}

/// Convenience wrapper snapping two world positions to nearest lanes and finding a legal driving route.
pub fn find_lane_route_between(
    net: &Network,
    from: P2,
    to: P2,
    snap_radius_m: f64,
    vehicle_len: f64,
    vehicle_wid: f64,
) -> Option<LaneRoute> {
    let a = nearest_lane(net, from, snap_radius_m, vehicle_len, vehicle_wid)?;
    let b = nearest_lane(net, to, snap_radius_m, vehicle_len, vehicle_wid)?;
    find_lane_route(net, a.lane, a.arc, b.lane, b.arc, vehicle_len, vehicle_wid, DEFAULT_MAX_EXPANSIONS)
}
