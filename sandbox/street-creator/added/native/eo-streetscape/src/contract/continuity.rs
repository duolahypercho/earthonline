//! Lane continuity through a change in cross section, without a crossing road.
//! Never connect every lane to every other lane through the same point.
use super::*;
use crate::network::ClusterLeg;

#[derive(Clone, Copy)]
enum Mode {
    Motor,
    Bike,
    Tram,
}

impl Mode {
    fn includes(self, kind: StripKind) -> bool {
        match self {
            Self::Motor => kind.is_drivable_motor_lane(),
            Self::Bike => kind == StripKind::BikeOnly,
            Self::Tram => kind == StripKind::Tramway,
        }
    }
}

#[derive(Clone, Copy)]
struct End {
    lane: usize,
    p: P2,
    dir: P2,
    offset: f64,
}

fn ends(
    leg: ClusterLeg,
    arrives: bool,
    mode: Mode,
    center: P2,
    right: P2,
    index: &HashMap<usize, Vec<usize>>,
    lanes: &[DrivableLane],
) -> Vec<End> {
    let mut result = Vec::new();
    for &k in index.get(&leg.corridor_idx).into_iter().flatten() {
        let l = &lanes[k];
        if !mode.includes(l.kind)
            || l.direction == 0
            || (leg.at_start == (l.direction < 0)) != arrives
            || l.centerline_3d.len() < 2
        {
            continue;
        }
        let n = l.centerline_3d.len();
        let a = l.centerline_3d[if arrives { n - 2 } else { 0 }];
        let b = l.centerline_3d[if arrives { n - 1 } else { 1 }];
        let p = if arrives { [b[0], b[2]] } else { [a[0], a[2]] };
        let dir = normalize([b[0] - a[0], b[2] - a[2]]);
        result.push(End {
            lane: k,
            p,
            dir,
            offset: dot(sub(p, center), right),
        });
    }
    result.sort_by(|a, b| a.offset.total_cmp(&b.offset).then(a.lane.cmp(&b.lane)));
    result
}

/// Keep a continuous bus lane separate from the general traffic split.
/// In particular, an added right-turn pocket can lie outside the bus lane.
fn match_lanes(a: &[End], b: &[End], lanes: &[DrivableLane]) -> Vec<(usize, usize)> {
    let bus_indices = |ends: &[End]| {
        ends.iter()
            .enumerate()
            .filter_map(|(i, end)| (lanes[end.lane].kind == StripKind::BusOnly).then_some(i))
            .collect::<Vec<_>>()
    };
    let buses_a = bus_indices(a);
    let buses_b = bus_indices(b);
    if buses_a.is_empty()
        || buses_a.len() != buses_b.len()
        || (buses_a.len() == a.len()) != (buses_b.len() == b.len())
    {
        return ordered_pairs(a, b, lanes);
    }
    let general = |ends: &[End]| {
        ends.iter()
            .enumerate()
            .filter_map(|(i, end)| {
                (lanes[end.lane].kind != StripKind::BusOnly).then_some((i, *end))
            })
            .unzip::<_, _, Vec<_>, Vec<_>>()
    };
    let (indices_a, general_a) = general(a);
    let (indices_b, general_b) = general(b);
    let mut pairs: Vec<_> = buses_a.into_iter().zip(buses_b).collect();
    pairs.extend(
        ordered_pairs(&general_a, &general_b, lanes)
            .into_iter()
            .map(|(i, j)| (indices_a[i], indices_b[j])),
    );
    pairs.sort_unstable();
    pairs
}

/// Match the larger ordered cross section to the smaller one, allowing
/// adjacent lanes to share a continuation but never crossing connections.
fn ordered_pairs(a: &[End], b: &[End], lanes: &[DrivableLane]) -> Vec<(usize, usize)> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    if a.len() < b.len() {
        return ordered_pairs(b, a, lanes)
            .into_iter()
            .map(|(j, i)| (i, j))
            .collect();
    }
    let n = a.len();
    let m = b.len();
    let mut cost = vec![vec![f64::INFINITY; m]; n];
    let mut shift = vec![vec![false; m]; n];
    for i in 0..n {
        for j in 0..=i.min(m - 1) {
            let p = &lanes[a[i].lane];
            let q = &lanes[b[j].lane];
            // Prefer preserving exclusive transit and dedicated turn pockets.
            let dx = (a[i].offset - b[j].offset).abs() / p.width_m.max(0.1);
            let penalty = if (p.kind == StripKind::BusOnly) != (q.kind == StripKind::BusOnly) {
                16.
            } else if p.role == q.role {
                0.
            } else {
                0.5
            };
            let prev = if i == 0 {
                0.
            } else if j > 0 && cost[i - 1][j - 1] <= cost[i - 1][j] {
                shift[i][j] = true;
                cost[i - 1][j - 1]
            } else {
                cost[i - 1][j]
            };
            cost[i][j] = prev + dx * dx + penalty;
        }
    }
    let mut j = m - 1;
    let mut out = Vec::with_capacity(n);
    for i in (0..n).rev() {
        out.push((i, j));
        if shift[i][j] {
            j -= 1;
        }
    }
    out.reverse();
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn join(
    net: &CleanedNetwork,
    source: &SourceNetwork,
    index: &HashMap<usize, Vec<usize>>,
    lanes: &[DrivableLane],
    rb: &Rulebook,
    turn_arcs: &mut Vec<TurnArc>,
    tapers: &mut Vec<TaperTransition>,
    merges: &mut Vec<MergeZone>,
    conflicts: &mut Vec<TurnConflict>,
) -> Result<HashSet<(u64, u64)>> {
    let mut handled = HashSet::new();
    for joint in &net.clusters {
        if joint.kind != JunctionKind::ThroughJoint || joint.legs.len() != 2 || joint.signalized {
            continue;
        }
        let a = joint.legs[0];
        let b = joint.legs[1];
        let ca = &net.corridors[a.corridor_idx];
        let cb = &net.corridors[b.corridor_idx];
        if ca.level_id != cb.level_id
            || dot(a.out_dir, b.out_dir) > -0.72
            || ca.roundabout
            || cb.roundabout
        {
            continue;
        }
        let restrictions: Vec<_> = source
            .turn_restrictions
            .iter()
            .filter(|r| dist(r.pos, joint.center) <= 28.0)
            .collect();
        let first_arc = turn_arcs.len();
        for (enter, exit) in [(a, b), (b, a)] {
            let legal = permitted(
                &restrictions,
                &net.corridors[enter.corridor_idx],
                &net.corridors[exit.corridor_idx],
            );
            for mode in [Mode::Motor, Mode::Bike, Mode::Tram] {
                if matches!(mode, Mode::Motor) && (ca.is_nonmotor_path() || cb.is_nonmotor_path()) {
                    continue;
                }
                let right = right_normal(normalize(sub(exit.out_dir, enter.out_dir)));
                let incoming = ends(enter, true, mode, joint.center, right, index, lanes);
                let outgoing = ends(exit, false, mode, joint.center, right, index, lanes);
                let pairs = match_lanes(&incoming, &outgoing, lanes);
                if pairs.is_empty() {
                    continue;
                }
                for &(i, j) in &pairs {
                    let a = &incoming[i];
                    let b = &outgoing[j];
                    let src = &lanes[a.lane];
                    let dst = &lanes[b.lane];
                    handled.insert((joint.id, src.id));
                    // Carry a dedicated pocket to the matching pocket across a
                    // section boundary without granting straight-through access.
                    let movement = match src.role {
                        LaneRole::LeftTurnOnly => TurnMovement::Left,
                        LaneRole::RightTurnOnly => TurnMovement::Right,
                        _ => TurnMovement::Through,
                    };
                    let legal =
                        legal && (movement == TurnMovement::Through || src.role == dst.role);
                    let points_3d = (0..=8)
                        .map(|k| {
                            let p =
                                crate::geom2d::bridge_point(a.p, a.dir, b.p, b.dir, k as f64 / 8.);
                            [p[0], 0., p[1]]
                        })
                        .collect();
                    turn_arcs.push(TurnArc {
                        id: stable_id("arc", &format!("{}:{}:{}", joint.id, src.id, dst.id)),
                        junction_id: joint.id,
                        from_lane_id: src.id,
                        to_lane_id: dst.id,
                        movement,
                        points_3d,
                        envelope: src.envelope,
                        yields_to_crosswalks: Vec::new(),
                        yields_to_crossbikes: Vec::new(),
                        protected_arrow_only: false,
                        legal,
                    });
                }
                if !legal || !matches!(mode, Mode::Motor) {
                    continue;
                }
                for (i, a) in incoming.iter().enumerate() {
                    let src = &lanes[a.lane];
                    let destinations: Vec<_> = pairs
                        .iter()
                        .filter(|(k, _)| *k == i)
                        .map(|&(_, j)| lanes[outgoing[j].lane].id)
                        .collect();
                    let length = src
                        .centerline_3d
                        .windows(2)
                        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][2] - w[0][2]))
                        .sum::<f64>();
                    if length <= 0.01 {
                        continue;
                    }
                    let span = rb
                        .taper_lane_reduction(src.speed_limit_mps, src.width_m)?
                        .min(length);
                    let start = length - span;
                    if destinations.len() > 1 {
                        tapers.push(TaperTransition {
                            from_lane_id: src.id,
                            to_lane_ids: destinations,
                            kind: TaperKind::Split1To2,
                            start_s: start,
                            length_m: span,
                            merge_priority: MergePriority::ZipperAlternate,
                        });
                    } else if let Some(&dest) = destinations.first() {
                        let cont = pairs
                            .iter()
                            .filter(|&&(_, j)| lanes[outgoing[j].lane].id == dest)
                            .min_by(|&&(k, j), &&(l, _)| {
                                (incoming[k].offset - outgoing[j].offset)
                                    .abs()
                                    .total_cmp(&(incoming[l].offset - outgoing[j].offset).abs())
                            })
                            .map(|&(k, _)| k);
                        let Some(k) = cont.filter(|&k| k != i) else {
                            continue;
                        };
                        let keep = lanes[incoming[k].lane].id;
                        tapers.push(TaperTransition {
                            from_lane_id: src.id,
                            to_lane_ids: vec![keep],
                            kind: TaperKind::Drop2To1,
                            start_s: start,
                            length_m: span,
                            merge_priority: MergePriority::ZipperAlternate,
                        });
                        merges.push(MergeZone {
                            id: stable_id("merge-node", &format!("{}:{}", joint.id, src.id)),
                            continuing_lane_id: keep,
                            dropping_lane_id: src.id,
                            start_s: start,
                            end_s: length,
                            priority: MergePriority::ZipperAlternate,
                        });
                    }
                }
            }
        }
        add_turn_conflicts(&turn_arcs[first_arc..], conflicts);
    }
    Ok(handled)
}

// A compressed divided intersection can absorb a short through link joining
// two independently surveyed signal nodes. The general junction builder
// cannot distinguish the corresponding lane ranks from four arbitrary turns.
// Use the original directed way chain, never a shared street name alone.
fn source_end(way: &crate::ingest::SourceWay, start: bool) -> Option<P2> {
    use crate::ingest::SourceOneway;
    if way.points.len() < 2 || way.oneway == SourceOneway::Both {
        return None;
    }
    let first = start == (way.oneway == SourceOneway::Forward);
    Some(if first {
        way.points[0]
    } else {
        *way.points.last()?
    })
}

fn direct_link(
    source: &SourceNetwork,
    link: &crate::ingest::SourceWay,
    from: &crate::network::Corridor,
    to: &crate::network::Corridor,
) -> bool {
    if link.name.trim().is_empty()
        || link.name != from.name
        || link.name != to.name
        || link.layer != 0
        || link.roundabout
        || link.tunnel
        || link.bridge
        || from.level_id != 0
        || to.level_id != 0
        || from.roundabout
        || to.roundabout
        || !matches!(from.oneway, crate::ingest::SourceOneway::Both)
            && !matches!(to.oneway, crate::ingest::SourceOneway::Both)
        || from.source_way_ids.contains(&link.id)
        || to.source_way_ids.contains(&link.id)
    {
        return false;
    }
    let (Some(start), Some(end)) = (source_end(link, true), source_end(link, false)) else {
        return false;
    };
    let matches = |c: &crate::network::Corridor, entering: bool, point: P2| {
        source.ways.iter().any(|way| {
            c.source_way_ids.contains(&way.id)
                && way.name == link.name
                && source_end(way, entering).is_some_and(|p| dist(p, point) < 0.02)
        })
    };
    matches(from, false, start) && matches(to, true, end)
}

// A source link may meet its successor at an actual shared node, without
// being separately absorbed. Require an incoming directed through record
// and equally many source through lanes on the outgoing leg. Dedicated
// turn pockets are outside this count.
fn straight_source(
    source: &SourceNetwork,
    from: &crate::network::Corridor,
    to: &crate::network::Corridor,
) -> Option<P2> {
    use crate::ingest::{LaneRoleHint, SourceOneway};
    if from.name.trim().is_empty()
        || from.name != to.name
        || from.level_id != 0
        || to.level_id != 0
        || from.roundabout
        || to.roundabout
    {
        return None;
    }
    let count = |w: &crate::ingest::SourceWay| {
        let rolls = if w.oneway == SourceOneway::Forward {
            &w.turn_lanes_forward
        } else {
            &w.turn_lanes_backward
        };
        if rolls.is_empty() {
            w.lanes.unwrap_or(0) as usize
        } else {
            rolls
                .iter()
                .filter(|&&role| role == LaneRoleHint::ThroughOnly)
                .count()
        }
    };
    for a in &source.ways {
        if !from.source_way_ids.contains(&a.id) || a.name != from.name {
            continue;
        }
        let Some(end) = source_end(a, false) else {
            continue;
        };
        let Some(start) = source_end(a, true) else {
            continue;
        };
        if count(a) < 2 {
            continue;
        }
        for b in &source.ways {
            if !to.source_way_ids.contains(&b.id)
                || a.id == b.id
                || b.name != to.name
                || count(a) != count(b)
            {
                continue;
            }
            let Some(begin) = source_end(b, true) else {
                continue;
            };
            let Some(finish) = source_end(b, false) else {
                continue;
            };
            if dist(end, begin) > 0.02 {
                continue;
            }
            let first = normalize(sub(end, start));
            let second = normalize(sub(finish, begin));
            if dot(first, second) > 0.90 {
                return Some(normalize(add(first, second)));
            }
        }
    }
    None
}

fn rank_lanes(ends: &mut [(usize, P2)], heading: P2) {
    let normal = right_normal(heading);
    ends.sort_by(|a, b| {
        dot(a.1, normal)
            .total_cmp(&dot(b.1, normal))
            .then(a.0.cmp(&b.0))
    });
}

fn aligned_curve(a: P2, b: P2, va: P2, vb: P2) -> Vec<[f64; 3]> {
    let span = dist(a, b);
    let p = add(a, scale(va, span * 0.35));
    let q = sub(b, scale(vb, span * 0.20));
    (0..=16)
        .map(|k| {
            let t = k as f64 / 16.;
            let s = 1. - t;
            let v = add(
                add(scale(a, s * s * s), scale(p, 3. * s * s * t)),
                add(scale(q, 3. * s * t * t), scale(b, t * t * t)),
            );
            [v[0], 0., v[1]]
        })
        .collect()
}

pub(super) fn rank_absorbed_throughs(
    net: &CleanedNetwork,
    source: &SourceNetwork,
    cluster: &crate::network::JunctionCluster,
    index: &HashMap<usize, Vec<usize>>,
    lanes: &[DrivableLane],
    arcs: &mut Vec<TurnArc>,
    first: usize,
) {
    if cluster.level_id != 0 || cluster.legs.len() < 3 {
        return;
    }
    let mut retain = HashSet::new();
    let mut remove = HashSet::new();
    for in_leg in &cluster.legs {
        for out_leg in &cluster.legs {
            if in_leg.corridor_idx == out_leg.corridor_idx {
                continue;
            }
            let from = &net.corridors[in_leg.corridor_idx];
            let to = &net.corridors[out_leg.corridor_idx];
            let direct = (dot(in_leg.out_dir, out_leg.out_dir) <= -0.70)
                .then(|| straight_source(source, from, to))
                .flatten();
            let heading = direct.or_else(|| {
                source.ways.iter().find_map(|way| {
                    if !cluster.absorbed_way_ids.contains(&way.id)
                        || !direct_link(source, way, from, to)
                    {
                        return None;
                    }
                    Some(normalize(sub(
                        source_end(way, false)?,
                        source_end(way, true)?,
                    )))
                })
            });
            let Some(heading) = heading else {
                continue;
            };
            let collect = |leg: &ClusterLeg, arrival: bool| -> Vec<(usize, P2)> {
                index
                    .get(&leg.corridor_idx)
                    .into_iter()
                    .flatten()
                    .filter_map(|&i| {
                        let lane = &lanes[i];
                        if lane.kind != StripKind::Travel
                            || lane.centerline_3d.len() < 2
                            || (leg.at_start == (lane.direction < 0)) != arrival
                        {
                            return None;
                        }
                        let n = lane.centerline_3d.len();
                        let p = lane.centerline_3d[if arrival { n - 1 } else { 0 }];
                        let q = lane.centerline_3d[if arrival { n - 2 } else { 1 }];
                        let dir = normalize(if arrival {
                            [p[0] - q[0], p[2] - q[2]]
                        } else {
                            [q[0] - p[0], q[2] - p[2]]
                        });
                        (dot(heading, dir) > 0.85).then_some((i, [p[0], p[2]]))
                    })
                    .collect()
            };
            let mut inputs = collect(in_leg, true);
            let mut outputs = collect(out_leg, false);
            inputs.retain(|&(i, _)| lanes[i].role == LaneRole::ThroughOnly);
            if inputs.is_empty()
                || inputs.len() != outputs.len()
                || (direct.is_some() && inputs.len() < 2)
            {
                continue;
            }
            rank_lanes(&mut inputs, heading);
            rank_lanes(&mut outputs, heading);
            let selected: HashSet<_> = inputs
                .iter()
                .zip(&outputs)
                .map(|((i, _), (j, _))| (lanes[*i].id, lanes[*j].id))
                .collect();
            // Keep any surveyed restriction and skip incomplete groups.
            // No new permitted movement is created by rank matching.
            if !selected.iter().all(|&(a, b)| {
                arcs[first..].iter().any(|arc| {
                    arc.from_lane_id == a
                        && arc.to_lane_id == b
                        && arc.legal
                        && arc.movement == TurnMovement::Through
                })
            }) {
                continue;
            }
            for (i, _) in &inputs {
                for (j, _) in &outputs {
                    let key = (lanes[*i].id, lanes[*j].id);
                    if selected.contains(&key) {
                        retain.insert(key);
                    } else {
                        remove.insert(key);
                    }
                }
            }
        }
    }
    if retain.is_empty() {
        return;
    }
    let mut rank = 0;
    arcs.retain_mut(|arc| {
        rank += 1;
        if rank <= first || arc.movement != TurnMovement::Through || !arc.legal {
            return true;
        }
        let key = (arc.from_lane_id, arc.to_lane_id);
        if retain.contains(&key) {
            let a = lanes.iter().find(|l| l.id == key.0).unwrap();
            let b = lanes.iter().find(|l| l.id == key.1).unwrap();
            let n = a.centerline_3d.len();
            let p = a.centerline_3d[n - 1];
            let q = a.centerline_3d[n - 2];
            let u = b.centerline_3d[0];
            let v = b.centerline_3d[1];
            let va = normalize([p[0] - q[0], p[2] - q[2]]);
            let vb = normalize([v[0] - u[0], v[2] - u[2]]);
            arc.points_3d = aligned_curve([p[0], p[2]], [u[0], u[2]], va, vb);
        }
        !remove.contains(&key) || retain.contains(&key)
    });
}

#[cfg(test)]
mod absorbed_tests {
    use super::*;
    use crate::ingest::{SourceOneway, SourceWay};

    #[test]
    fn incoming_and_receiving_mouths_retain_lane_order_and_width() {
        let mut a = [(4, [0., 3.048]), (3, [0., 0.])];
        let mut b = [(2, [38., 1.]), (1, [38., 4.353])];
        rank_lanes(&mut a, [1., 0.]);
        rank_lanes(&mut b, [1., 0.]);
        assert_eq!((a[0].0, b[0].0), (3, 2));
        assert_eq!((a[1].0, b[1].0), (4, 1));
        let u = aligned_curve(a[0].1, b[0].1, [1., 0.], [1., 0.]);
        let v = aligned_curve(a[1].1, b[1].1, [1., 0.], [1., 0.]);
        for (left, right) in u.iter().zip(&v) {
            assert!(right[2] - left[2] >= 3.048 - 1e-9);
        }
        assert_eq!(u[0], [0., 0., 0.]);
        assert_eq!(u[16], [38., 0., 1.]);
    }

    #[test]
    fn source_chain_cannot_run_backwards_or_infer_a_two_way_leg() {
        let mut way = SourceWay::simple("link", "Avenue", "primary", vec![[1., 0.], [4., 0.]]);
        assert!(source_end(&way, true).is_none());
        way.oneway = SourceOneway::Forward;
        assert_eq!(source_end(&way, true), Some([1., 0.]));
        assert_eq!(source_end(&way, false), Some([4., 0.]));
        way.oneway = SourceOneway::Reverse;
        assert_eq!(source_end(&way, true), Some([4., 0.]));
        assert_eq!(source_end(&way, false), Some([1., 0.]));
    }
}
