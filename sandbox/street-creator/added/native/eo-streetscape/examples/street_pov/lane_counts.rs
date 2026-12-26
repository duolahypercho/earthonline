//! Optional evidence for reconciling contradictory traffic-table totals.
//! A source way is assessed independently before any corridor pairing.
use eo_data::way_traffic::{WayRow, WayTraffic};
use eo_streetscape::{
    geom2d::{P2, dist},
    ingest::{ProvenanceKind, SourceNetwork, SourceOneway, SourceWay},
    osm_basis::{Tags, assess},
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

// The traffic table's own endpoint matching tolerance. Reject ambiguous
// orientation even if the legacy import was able to choose a direction.
const END_MATCH_M: f64 = 15.0;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Witness {
    legacy: WayRow,
    tags: Tags,
    source_ends: [P2; 2],
    osm_ends: [P2; 2],
    osm_nodes: [String; 2],
}

#[derive(Serialize)]
struct Review<'a> {
    legacy_total: u32,
    legacy_forward: u32,
    legacy_backward: u32,
    osm_total: u32,
    osm_forward: Option<u32>,
    osm_backward: Option<u32>,
    osm_nodes: &'a [String; 2],
    tags: &'a Tags,
    provenance: String,
}

fn same_orientation(way: &SourceWay, proof: &Witness) -> bool {
    let Some(first) = way.points.first() else {
        return false;
    };
    let Some(last) = way.points.last() else {
        return false;
    };
    if [*first, *last] != proof.source_ends
        || proof.osm_nodes.iter().any(String::is_empty)
        || proof.osm_nodes[0] == proof.osm_nodes[1]
        || way.points.iter().flatten().any(|x| !x.is_finite())
        || proof.osm_ends.iter().flatten().any(|x| !x.is_finite())
    {
        return false;
    }
    let [a, b] = proof.osm_ends;
    let aligned = dist(*first, a) + dist(*last, b);
    let reversed = dist(*first, b) + dist(*last, a);
    aligned <= END_MATCH_M && reversed > END_MATCH_M
}

fn turn_slots(spec: &str, count: u32) -> bool {
    spec.split('|').count() == count as usize
        && spec.split('|').all(|slot| {
            matches!(
                slot.trim(),
                "" | "none"
                    | "through"
                    | "left"
                    | "right"
                    | "left;through"
                    | "through;left"
                    | "right;through"
                    | "through;right"
            )
        })
}

fn supported(tags: &Tags, way: &SourceWay, forward: u32, backward: u32) -> bool {
    for (key, value) in tags {
        let valid = match key.as_str() {
            "lanes" | "lanes:forward" | "lanes:backward" => true,
            "turn:lanes:forward" => forward > 0 && turn_slots(value, forward),
            "turn:lanes:backward" => backward > 0 && turn_slots(value, backward),
            "turn:lanes" => {
                way.oneway != SourceOneway::Both
                    && turn_slots(value, forward + backward)
                    && !tags.contains_key("turn:lanes:forward")
                    && !tags.contains_key("turn:lanes:backward")
            }
            "cycleway:right" => {
                value == "lane"
                    && way.bike_right
                    && !way.bike_left
                    && !way.bike_separated
                    && !way.bike_two_way_right
            }
            "cycleway:left" => {
                value == "lane"
                    && way.bike_left
                    && !way.bike_right
                    && !way.bike_separated
                    && !way.bike_two_way_left
            }
            _ => {
                !key.contains("lanes")
                    && !key.contains("conditional")
                    && !key.starts_with("cycleway")
                    && !key.starts_with("turn:")
                    && !matches!(
                        key.as_str(),
                        "bus"
                            | "busway"
                            | "psv"
                            | "access"
                            | "motorcar"
                            | "motor_vehicle"
                            | "vehicle"
                            | "bicycle"
                            | "oneway:bicycle"
                    )
            }
        };
        if !valid {
            return false;
        }
    }
    true
}

fn reconcile<'a>(
    way: &mut SourceWay,
    tags: &Tags,
    active: &WayRow,
    proof: &'a Witness,
) -> Option<Review<'a>> {
    if active != &proof.legacy
        || active.id != way.id
        || tags != &proof.tags
        || !same_orientation(way, proof)
        || active.bw.is_some()
        || way.provenance == ProvenanceKind::Override
        || way.measured_single_lane.is_some()
        || way.lanes_forward.is_some()
        || way.lanes_backward.is_some()
        || way.lanes_both_ways.is_some()
        || way.bus_lane
        || way.transit_counts != [0, 0]
        || !way.turn_lanes_forward.is_empty()
        || !way.turn_lanes_backward.is_empty()
        || way.shared_plaza
        || way.roundabout
        || way.stairway
        || tags.get("highway") != Some(&way.highway)
    {
        return None;
    }
    let total = active.lanes?;
    let (f, b) = (active.f?, active.b?);
    let old = f.checked_add(b)?;
    if old <= total
        || active.through_lanes()? != old
        || way.lanes != Some(old)
        || tags.get("lanes")?.parse::<u32>().ok()? != total
    {
        return None;
    }
    let mut parsed = SourceWay::simple(&way.id, "", &way.highway, way.points.clone());
    parsed.apply_osm_tags(tags);
    if parsed.oneway != way.oneway
        || parsed.lanes != Some(total)
        || parsed.lanes_both_ways.is_some()
        || parsed.bus_lane
    {
        return None;
    }
    let (forward, backward) = match (
        way.oneway,
        active.dir.as_str(),
        tags.get("oneway")?.as_str(),
    ) {
        (SourceOneway::Both, "both", "no" | "false" | "0") => {
            let (a, b) = (parsed.lanes_forward?, parsed.lanes_backward?);
            if a == 0 || b == 0 || a.checked_add(b)? != total {
                return None;
            }
            (a, b)
        }
        (SourceOneway::Forward, "along", "yes" | "true" | "1") if b == 0 => (total, 0),
        (SourceOneway::Reverse, "against", "-1" | "reverse") if f == 0 => (0, total),
        _ => return None,
    };
    if parsed.lanes_forward.is_some_and(|n| n != forward)
        || parsed.lanes_backward.is_some_and(|n| n != backward)
        || (tags.contains_key("lanes:forward") && parsed.lanes_forward.is_none())
        || (tags.contains_key("lanes:backward") && parsed.lanes_backward.is_none())
        || !supported(tags, way, forward, backward)
    {
        return None;
    }

    // Use the native checker on a candidate. Do not replace the original
    // survey, roles, dimensions, geometry, direction or other observations.
    let mut candidate = way.clone();
    candidate.lanes = Some(total);
    candidate.lanes_forward = parsed.lanes_forward;
    candidate.lanes_backward = parsed.lanes_backward;
    let evidence = assess(&candidate, tags);
    if evidence.direction != "tag"
        || evidence.lane_count != "tag"
        || evidence.mapped_total != Some(total)
        || !evidence.issues.is_empty()
    {
        return None;
    }
    way.lanes = candidate.lanes;
    way.lanes_forward = candidate.lanes_forward;
    way.lanes_backward = candidate.lanes_backward;
    Some(Review {
        legacy_total: old,
        legacy_forward: f,
        legacy_backward: b,
        osm_total: total,
        osm_forward: parsed.lanes_forward,
        osm_backward: parsed.lanes_backward,
        osm_nodes: &proof.osm_nodes,
        tags: &proof.tags,
        provenance: format!("{:?}", way.provenance),
    })
}

pub(super) fn apply(
    observations: Option<&Path>,
    tags: &std::collections::HashMap<String, Tags>,
    source: &mut SourceNetwork,
    output: &Path,
) -> anyhow::Result<()> {
    let Some(path) = observations.map(|p| p.with_extension("lane_counts.json")) else {
        return Ok(());
    };
    if !path.try_exists()? {
        return Ok(());
    }
    let proofs: BTreeMap<String, Witness> = serde_json::from_slice(&std::fs::read(path)?)?;
    let mut reviews = BTreeMap::new();
    let mut rejected = Vec::new();
    let table = WayTraffic::active();
    for (id, proof) in &proofs {
        let mut matches = source.ways.iter_mut().filter(|way| &way.id == id);
        let Some(way) = matches.next() else {
            rejected.push(id);
            continue;
        };
        if matches.next().is_some() {
            rejected.push(id);
            continue;
        }
        let result = table
            .and_then(|t| t.way(id))
            .zip(tags.get(id))
            .and_then(|(row, raw)| reconcile(way, raw, row, proof));
        if let Some(review) = result {
            reviews.insert(id, review);
        } else {
            rejected.push(id);
        }
    }
    let record = serde_json::json!({"applied": reviews, "unresolved": rejected});
    std::fs::write(
        output.join("lane_count_review.json"),
        serde_json::to_vec_pretty(&record)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_streetscape::ingest::LaneRoleHint;

    fn fixture() -> (SourceWay, Witness) {
        let ends = [[0.0, 0.0], [40.0, 0.0]];
        let mut way = SourceWay::simple("test", "", "primary", ends.to_vec());
        way.lanes = Some(4);
        way.provenance = ProvenanceKind::Survey;
        let tags = [
            ("highway", "primary"),
            ("oneway", "no"),
            ("lanes", "3"),
            ("lanes:forward", "2"),
            ("lanes:backward", "1"),
            ("turn:lanes:forward", "|right"),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v.into()))
        .collect();
        let legacy = WayRow {
            id: way.id.clone(),
            dir: "both".into(),
            lanes: Some(3),
            f: Some(2),
            b: Some(2),
            bw: None,
        };
        (
            way,
            Witness {
                legacy,
                tags,
                source_ends: ends,
                osm_ends: ends,
                osm_nodes: ["first".into(), "last".into()],
            },
        )
    }

    fn accept(way: &mut SourceWay, proof: &Witness) -> bool {
        reconcile(way, &proof.tags, &proof.legacy, proof).is_some()
    }

    fn rejected(mut way: SourceWay, proof: &Witness) {
        let before = format!("{way:?}");
        assert!(!accept(&mut way, proof));
        assert_eq!(before, format!("{way:?}"));
    }

    #[test]
    fn full_split_preserves_turn_and_survey_evidence() {
        let (mut way, proof) = fixture();
        let review = reconcile(&mut way, &proof.tags, &proof.legacy, &proof).unwrap();
        assert_eq!((review.legacy_total, review.osm_total), (4, 3));
        assert_eq!((way.lanes_forward, way.lanes_backward), (Some(2), Some(1)));
        assert_eq!(way.provenance, ProvenanceKind::Survey);
        assert_eq!(way.points, proof.source_ends);
        assert!(!accept(&mut way, &proof));
        way.apply_osm_tags(&proof.tags);
        assert_eq!(
            way.turn_lanes_forward,
            [LaneRoleHint::ThroughOnly, LaneRoleHint::RightTurnOnly]
        );
    }

    #[test]
    fn one_way_and_cycle_lane_remain_independent() {
        let (mut way, mut proof) = fixture();
        way.oneway = SourceOneway::Forward;
        way.lanes = Some(3);
        way.bike_right = true;
        proof.legacy.dir = "along".into();
        proof.legacy.lanes = Some(2);
        proof.legacy.f = Some(3);
        proof.legacy.b = Some(0);
        proof.tags = [
            ("highway", "primary"),
            ("oneway", "yes"),
            ("lanes", "2"),
            ("cycleway:right", "lane"),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v.into()))
        .collect();
        assert!(accept(&mut way, &proof));
        assert_eq!(way.lanes, Some(2));
        assert!(way.bike_right);
        assert!(!way.bike_left);
        assert_eq!(way.oneway, SourceOneway::Forward);
    }

    #[test]
    fn reject_ambiguous_orientation_stale_tags_and_legacy_revisions() {
        let (way, mut proof) = fixture();
        proof.osm_ends.reverse();
        rejected(way, &proof);
        let (mut way, proof) = fixture();
        let mut tags = proof.tags.clone();
        tags.insert("lanes:backward".into(), "2".into());
        assert!(reconcile(&mut way, &tags, &proof.legacy, &proof).is_none());
        let mut row = proof.legacy.clone();
        row.b = Some(1);
        assert!(reconcile(&mut way, &proof.tags, &row, &proof).is_none());
        assert_eq!(way.lanes, Some(4));
    }

    #[test]
    fn reject_unresolved_lane_slots_and_modes() {
        for (key, value) in [
            ("turn:lanes:forward", "right"),
            ("turn:lanes:forward", "through|merge_to_left"),
            ("cycleway:right", "track"),
            ("lanes:both_ways", "1"),
            ("motor_vehicle:lanes", "yes|no"),
            ("oneway:conditional", "yes @ (Mo-Fr)"),
            ("lanes:backward", "2"),
            ("lanes:backward", "unknown"),
        ] {
            let (way, mut proof) = fixture();
            proof.tags.insert(key.into(), value.into());
            rejected(way, &proof);
        }
    }

    #[test]
    fn preserve_independent_observations_and_other_conflicts() {
        let (mut way, proof) = fixture();
        way.lanes_forward = Some(2);
        rejected(way, &proof);
        let (mut way, proof) = fixture();
        way.provenance = ProvenanceKind::Override;
        rejected(way, &proof);
        let (mut way, proof) = fixture();
        way.turn_lanes_backward = vec![LaneRoleHint::ThroughLeft];
        rejected(way, &proof);
        let (mut way, mut proof) = fixture();
        proof.legacy.b = Some(1);
        way.lanes = Some(3);
        rejected(way, &proof);
        let (mut way, proof) = fixture();
        way.lanes = Some(5);
        rejected(way, &proof);
    }
}
