//! One intersection can have several mapped signal nodes. In particular,
//! folding a divided approach may absorb the link between parallel arms
//! into the first cluster and strand a two-lane straight at the second.
//! Join only if the original directed edges still prove the connection.
use super::*;
use crate::ingest::{SourceNetwork, SourceWay};
use crate::network::{is_motor_highway, merge_clusters_and_fold_corridors};
use std::collections::HashMap;

fn endpoints(w: &SourceWay) -> Option<[P2; 2]> {
    if !is_motor_highway(&w.highway) || w.points.len() < 2 {
        return None;
    }
    let a = *w.points.first()?;
    let b = *w.points.last()?;
    match w.oneway {
        SourceOneway::Forward => Some([a, b]),
        SourceOneway::Reverse => Some([b, a]),
        _ => None,
    }
}

fn directed_chain(
    source: &SourceNetwork,
    ways: &HashMap<&str, &SourceWay>,
    net: &CleanedNetwork,
    a: usize,
    b: usize,
    between: usize,
) -> bool {
    let folded = &net.clusters[a];
    let adjacent = &net.clusters[b];
    let axis = normalize(sub(folded.center, adjacent.center));
    for via in &folded.absorbed_way_ids {
        let Some(link) = ways.get(via.as_str()) else {
            continue;
        };
        let Some([p, q]) = endpoints(link) else {
            continue;
        };
        if link.lanes.unwrap_or(1) < 2
            || dist(p, q) < 0.10
            || dot(normalize(sub(q, p)), axis).abs() > 0.5
        {
            continue;
        }
        if ![p, q]
            .iter()
            .all(|v| source.signals.iter().any(|s| dist(*s, *v) < 0.10))
        {
            continue;
        }
        // The two prior/next ways have to meet the same *ordered* ends,
        // even if one surviving corridor now represents two carriageways.
        let connects = |cluster: &crate::network::JunctionCluster, entry: bool| {
            cluster.legs.iter().any(|l| {
                if l.corridor_idx == between {
                    return false;
                }
                let c = &net.corridors[l.corridor_idx];
                if c.level_id != 0 || c.is_nonmotor_path() || c.is_motorway_or_ramp() {
                    return false;
                }
                c.source_way_ids.iter().any(|k| {
                    if k == via {
                        return false;
                    }
                    let Some(w) = ways.get(k.as_str()) else {
                        return false;
                    };
                    let Some([start, end]) = endpoints(w) else {
                        return false;
                    };
                    if entry {
                        dist(end, p) < 0.10
                    } else {
                        dist(start, q) < 0.10
                    }
                })
            })
        };
        if connects(adjacent, true) && connects(folded, false)
            || connects(folded, true) && connects(adjacent, false)
        {
            return true;
        }
    }
    false
}

pub(crate) fn restore_crossing_links(
    src: &SourceNetwork,
    net: &mut CleanedNetwork,
    sections: &mut Vec<CorridorSection>,
    layout: &JunctionLayout,
    rb: &Rulebook,
) -> Result<bool> {
    let lane = rb.lane_width_urban()?;
    let mut merges = Vec::new();
    let mut ways = None;
    for tc in &layout.trimmed_corridors {
        if tc.level_id != 0 || crate::geom2d::polyline_length(&tc.centerline) > lane {
            continue;
        }
        let i = tc.corridor_idx;
        let c = &net.corridors[i];
        let a = c.start_cluster;
        let b = c.end_cluster;
        if a == b
            || c.oneway != SourceOneway::Both
            || c.divided_median_m <= 0.
            || c.is_motorway_or_ramp()
            || c.is_nonmotor_path()
            || c.end_levels != [0, 0]
            || c.roundabout
            || c.length() > sections[i].carriage_left_m + sections[i].carriage_right_m
        {
            continue;
        }
        if ![a, b].iter().all(|&i| {
            let cl = &net.clusters[i];
            cl.signalized && cl.kind == JunctionKind::Standard && cl.legs.len() >= 3
        }) {
            continue;
        }
        let ways = ways.get_or_insert_with(|| {
            src.ways
                .iter()
                .map(|w| (w.id.as_str(), w))
                .collect::<HashMap<_, _>>()
        });
        if directed_chain(src, ways, net, a, b, i) || directed_chain(src, ways, net, b, a, i) {
            merges.push((a, b));
        }
    }
    Ok(merge_clusters_and_fold_corridors(
        net,
        sections,
        &merges,
        &[],
        &[],
    ))
}
