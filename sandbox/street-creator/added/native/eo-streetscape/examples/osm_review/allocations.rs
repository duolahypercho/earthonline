//! Check the retained lane arrays against actual OSM observations. The
//! contract can support fewer arrow types than the map. Report losses here,
//! without silently replacing them by a through arrow or reserving a lane.
use eo_data::street_contract::BikeSeparationKind;
use eo_streetscape::{
    ingest::{LaneRoleHint, SourceOneway, SourceWay},
    osm_basis::{Evidence, Finding, Tags},
};
use std::collections::{BTreeMap, BTreeSet};

fn tag<'a>(t: &'a Tags, k: &str) -> Option<&'a str> {
    t.get(k).map(|v| v.trim()).filter(|v| !v.is_empty())
}

fn record(e: &mut Evidence, kind: &'static str, keys: &[&str]) {
    let mut names: Vec<String> = keys.iter().map(|s| s.to_string()).collect();
    names.sort_unstable();
    names.dedup();
    e.issues.push(Finding {
        severity: "review",
        kind,
        keys: names,
    });
}

fn missing_count(e: &mut Evidence, w: &SourceWay, t: &Tags) {
    for (key, current) in [
        ("lanes", w.lanes),
        ("lanes:forward", w.lanes_forward),
        ("lanes:backward", w.lanes_backward),
        ("lanes:both_ways", w.lanes_both_ways),
    ] {
        if current.is_some() {
            continue;
        }
        let Some(n) = tag(t, key)
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|n| *n > 0)
        else {
            continue;
        };
        let known = match key {
            "lanes" => match w.oneway {
                SourceOneway::Both => w
                    .lanes_forward
                    .zip(w.lanes_backward)
                    .and_then(|(a, b)| a.checked_add(b))
                    .and_then(|v| v.checked_add(w.lanes_both_ways.unwrap_or(0))),
                SourceOneway::Forward => w.lanes_forward,
                SourceOneway::Reverse => w.lanes_backward,
            },
            "lanes:forward" if w.oneway == SourceOneway::Forward => w.lanes,
            "lanes:backward" if w.oneway == SourceOneway::Reverse => w.lanes,
            _ => None,
        };
        if known != Some(n) {
            record(e, "lane_count_missing", &[key, "oneway"]);
        }
    }
}

enum Arrow {
    Blank,
    Known(LaneRoleHint),
    Other,
}
fn arrow(slot: &str) -> Arrow {
    use LaneRoleHint::*;
    let mut bits = 0u8;
    for s in slot.split(';').map(str::trim) {
        bits |= match s {
            "" | "none" => 0,
            "left" | "slight_left" | "sharp_left" => 1,
            "through" => 2,
            "right" | "slight_right" | "sharp_right" => 4,
            _ => return Arrow::Other,
        }
    }
    match bits {
        0 => Arrow::Blank,
        1 => Arrow::Known(LeftTurnOnly),
        2 => Arrow::Known(ThroughOnly),
        3 => Arrow::Known(ThroughLeft),
        4 => Arrow::Known(RightTurnOnly),
        6 => Arrow::Known(ThroughRight),
        7 => Arrow::Known(AllMovements),
        _ => Arrow::Other,
    }
}

// OSM lane arrays read from left to right in the direction of travel,
// including :backward and reverse one-ways. No inference from driving side.
fn key_on<'a>(t: &Tags, named: &'a str, base: &'a str, generic: bool) -> Option<&'a str> {
    if tag(t, named).is_some() {
        Some(named)
    } else if generic && tag(t, base).is_some() {
        Some(base)
    } else {
        None
    }
}
fn turns(e: &mut Evidence, roles: &[LaneRoleHint], t: &Tags, suffix: &str, generic: bool) {
    let name = format!("turn:lanes{suffix}");
    let Some(k) = key_on(t, &name, "turn:lanes", generic) else {
        return;
    };
    let mut missing = false;
    let mut different = false;
    for (i, slot) in t[k].split('|').enumerate() {
        match arrow(slot) {
            Arrow::Blank => (),
            Arrow::Other => missing = true,
            Arrow::Known(expected) => match roles.get(i) {
                None | Some(LaneRoleHint::BusOnly | LaneRoleHint::BikeOnly) => missing = true,
                Some(actual) if expected != *actual => different = true,
                _ => (),
            },
        }
    }
    if missing {
        record(e, "turn_role_unrepresented", &[k, "oneway"])
    }
    if different {
        record(e, "turn_role_disagreement", &[k, "oneway"])
    }
}

fn transit(e: &mut Evidence, w: &SourceWay, t: &Tags, i: usize, suffix: &str, generic: bool) {
    let roles = if i == 0 {
        &w.turn_lanes_forward
    } else {
        &w.turn_lanes_backward
    };
    let active: BTreeSet<usize> = roles
        .iter()
        .enumerate()
        .filter_map(|(j, r)| (*r == LaneRoleHint::BusOnly).then_some(j))
        .collect();
    let actual = w.transit_counts[i].max(active.len() as u32);
    for mode in ["bus", "psv"] {
        let count = format!("lanes:{mode}");
        let by_direction = format!("{count}{suffix}");
        if let Some(k) = key_on(t, &by_direction, &count, generic) {
            if let Ok(n) = t[k].trim().parse::<u32>() {
                if n != actual || n > 0 && !w.bus_lane {
                    record(e, "transit_lane_assignment", &[k, "oneway"]);
                }
            }
        }
        let base = format!("{mode}:lanes");
        let directed = format!("{base}{suffix}");
        let Some(k) = key_on(t, &directed, &base, generic) else {
            continue;
        };
        let slots: BTreeSet<usize> = t[k]
            .split('|')
            .enumerate()
            .filter_map(|(j, s)| (s.trim() == "designated").then_some(j))
            .collect();
        if slots.is_empty() {
            continue;
        }
        if !w.bus_lane || !slots.is_subset(&active) {
            record(e, "transit_lane_assignment", &[k, "oneway"]);
        }
        // Designation alone cannot prove exclusion of private vehicles.
        let mut names = vec![k.to_string()];
        // A more specific vehicle class takes precedence per lane.
        // Blank slots inherit the next applicable permission.
        let mut permission = BTreeMap::new();
        for road_user in ["motorcar", "motor_vehicle", "vehicle", "access"] {
            let key = format!("{road_user}:lanes");
            let directed = format!("{key}{suffix}");
            if let Some(name) = key_on(t, &directed, &key, generic) {
                names.push(name.to_owned());
                for (j, s) in t[name].split('|').enumerate() {
                    let rule = s.trim();
                    if !rule.is_empty() {
                        permission.entry(j).or_insert(rule);
                    }
                }
            }
        }
        if active
            .intersection(&slots)
            .any(|j| permission.get(j) != Some(&"no"))
        {
            record(
                e,
                "transit_lane_access",
                &names.iter().map(String::as_str).collect::<Vec<_>>(),
            );
        }
    }
}

pub fn check(e: &mut Evidence, w: &SourceWay, t: &Tags) {
    if tag(t, "tunnel") == Some("building_passage") && !w.tunnel {
        // A roofed passage is neither evidence for a bore nor evidence of a
        // missing portal. Retain the geometry disagreement for inspection.
        for item in &mut e.issues {
            if item.kind == "structure_conflict" && item.keys.iter().any(|s| s == "tunnel") {
                item.kind = "building_passage_check";
                item.severity = "review";
            }
        }
    }
    if e.lane_count == "not_motor" || t.is_empty() {
        return;
    }
    missing_count(e, w, t);
    let mapped_oneway = matches!(e.direction, "tag" | "implicit")
        && w.oneway != SourceOneway::Both
        && !e.issues.iter().any(|v| v.kind == "direction_conflict");
    for (i, suffix) in [":forward", ":backward"].into_iter().enumerate() {
        let generic = mapped_oneway
            && matches!(
                (w.oneway, i),
                (SourceOneway::Forward, 0) | (SourceOneway::Reverse, 1)
            );
        let roles = if i == 0 {
            &w.turn_lanes_forward
        } else {
            &w.turn_lanes_backward
        };
        turns(e, roles, t, suffix, generic);
        transit(e, w, t, i, suffix, generic);
    }
    if !mapped_oneway {
        if tag(t, "turn:lanes").is_some() {
            record(e, "turn_role_unrepresented", &["turn:lanes", "oneway"])
        }
        for k in ["lanes:bus", "lanes:psv", "bus:lanes", "psv:lanes"] {
            if tag(t, k).is_some_and(|s| {
                s.parse::<u32>().is_ok_and(|v| v > 0)
                    || s.split('|').any(|v| v.trim() == "designated")
            }) {
                record(e, "transit_lane_assignment", &[k, "oneway"]);
            }
        }
    }
    // An unsided facility is evidence of a route, never of a specific side.
    if !w.bike_left
        && !w.bike_right
        && w.kerbside_tracks.iter().all(Option::is_none)
        && ["cycleway:left", "cycleway:right", "cycleway:both"]
            .iter()
            .all(|side| tag(t, side).is_none())
        && matches!(
            tag(t, "cycleway"),
            Some("lane" | "track" | "opposite_lane" | "opposite_track")
        )
    {
        record(e, "cycle_alignment", &["cycleway", "oneway:bicycle"]);
    }
    for (i, (key, enabled)) in [
        ("cycleway:right", w.bike_right),
        ("cycleway:left", w.bike_left),
    ]
    .into_iter()
    .enumerate()
    {
        let specific = tag(t, key);
        let raw = specific.or(tag(t, "cycleway:both"));
        let track = matches!(raw, Some("track" | "opposite_track"));
        if specific.is_none()
            && !enabled
            && (track || matches!(raw, Some("lane" | "opposite_lane")))
        {
            record(
                e,
                "cycle_alignment",
                &[key, "cycleway:both", "oneway:bicycle"],
            );
        }
        let specific_sep = if i == 0 {
            w.bike_sep_right
        } else {
            w.bike_sep_left
        };
        let protected = match specific_sep {
            BikeSeparationKind::None => w.bike_separated,
            BikeSeparationKind::Painted | BikeSeparationKind::PaintedBuffer => false,
            BikeSeparationKind::FlexPosts
            | BikeSeparationKind::ConcreteCurb
            | BikeSeparationKind::SidewalkLevel
            | BikeSeparationKind::ParkingProtected => true,
        };
        if track && enabled && !protected && w.kerbside_tracks[i].is_none() {
            record(e, "cycle_separation_review", &[key, "cycleway:both"]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use LaneRoleHint::*;
    use SourceOneway::*;
    fn sample(keys: &[(&str, &str)]) -> (SourceWay, Tags) {
        let mut tags = Tags::from([("highway".into(), "secondary".into())]);
        for (k, v) in keys {
            tags.insert((*k).to_string(), (*v).to_string());
        }
        let mut w = SourceWay::simple("test", "", "secondary", vec![[1., 1.], [5., 2.]]);
        w.apply_osm_tags(&tags);
        (w, tags)
    }
    fn found(w: &SourceWay, t: &Tags, k: &str) -> bool {
        let mut e = eo_streetscape::osm_basis::assess(w, t);
        check(&mut e, w, t);
        e.issues.iter().any(|v| v.kind == k)
    }
    #[test]
    fn equal_total_does_not_hide_a_swap() {
        let (mut w, t) = sample(&[
            ("lanes", "4"),
            ("lanes:forward", "3"),
            ("lanes:backward", "1"),
        ]);
        assert!(!found(&w, &t, "lane_count_missing"));
        w.lanes_forward = Some(1);
        w.lanes_backward = Some(3);
        assert!(found(&w, &t, "lane_count_conflict"));
        w.lanes_forward = None;
        w.lanes_backward = None;
        assert!(found(&w, &t, "lane_count_missing"));
    }
    #[test]
    fn equivalent_counts_survive() {
        let (mut w, t) = sample(&[
            ("lanes", "3"),
            ("lanes:forward", "1"),
            ("lanes:both_ways", "1"),
            ("lanes:backward", "1"),
        ]);
        w.lanes = None;
        assert!(!found(&w, &t, "lane_count_missing"));
        w.lanes_both_ways = None;
        assert!(found(&w, &t, "lane_count_missing"));
    }
    #[test]
    fn reverse_uses_ordered_slots() {
        let (mut w, t) = sample(&[
            ("oneway", "-1"),
            ("lanes", "3"),
            ("turn:lanes", "through;left||right"),
        ]);
        assert_eq!(w.oneway, Reverse);
        assert!(!found(&w, &t, "turn_role_disagreement"));
        w.turn_lanes_backward = vec![RightTurnOnly, ThroughOnly, ThroughLeft];
        assert!(found(&w, &t, "turn_role_disagreement"));
        w.turn_lanes_backward.clear();
        assert!(found(&w, &t, "turn_role_unrepresented"));
    }
    #[test]
    fn no_arrow_is_not_mandatory_through() {
        let (mut w, t) = sample(&[("oneway", "yes"), ("turn:lanes", "none||right")]);
        w.turn_lanes_forward = vec![LeftTurnOnly, ThroughRight, RightTurnOnly];
        assert!(!found(&w, &t, "turn_role_disagreement"));
    }
    #[test]
    fn merge_arrow_keeps_source_for_review() {
        let (w, t) = sample(&[("turn:lanes:forward", "through|merge_to_left")]);
        assert!(found(&w, &t, "turn_role_unrepresented"));
    }
    #[test]
    fn designated_is_not_exclusive() {
        let (mut w, mut t) = sample(&[
            ("oneway", "yes"),
            ("lanes", "2"),
            ("bus:lanes", "|designated"),
        ]);
        assert!(found(&w, &t, "transit_lane_access"));
        assert!(!found(&w, &t, "transit_lane_assignment"));
        t.insert("motor_vehicle:lanes".into(), "yes|no".into());
        assert!(!found(&w, &t, "transit_lane_access"));
        w.turn_lanes_forward = vec![BusOnly, ThroughOnly];
        assert!(found(&w, &t, "transit_lane_assignment"));
    }
    #[test]
    fn backward_bus_count_is_not_forward() {
        let (mut w, t) = sample(&[("lanes:psv:backward", "1")]);
        assert!(!found(&w, &t, "transit_lane_assignment"));
        w.transit_counts = [1, 0];
        assert!(found(&w, &t, "transit_lane_assignment"));
    }
    #[test]
    fn explicit_both_and_side_override() {
        let (mut w, mut t) = sample(&[("cycleway:both", "lane")]);
        w.bike_left = false;
        w.bike_right = true;
        assert!(found(&w, &t, "cycle_alignment"));
        t.insert("cycleway:left".into(), "no".into());
        assert!(!found(&w, &t, "cycle_alignment"));
        t.insert("cycleway:right".into(), "track".into());
        w.bike_separated = false;
        assert!(found(&w, &t, "cycle_separation_review"));
        // Without a side-specific override use the global fallback. A painted
        // override would still require review, as tested separately.
        w.bike_sep_right = BikeSeparationKind::None;
        w.bike_separated = true;
        assert!(!found(&w, &t, "cycle_separation_review"));
    }
    #[test]
    fn opposite_side_protection_is_not_a_track() {
        let (mut w, t) = sample(&[("cycleway:left", "track")]);
        w.bike_left = true;
        w.bike_right = true;
        w.bike_separated = true;
        w.bike_sep_left = BikeSeparationKind::Painted;
        w.bike_sep_right = BikeSeparationKind::ConcreteCurb;
        assert!(found(&w, &t, "cycle_separation_review"));
        w.bike_sep_left = BikeSeparationKind::SidewalkLevel;
        assert!(!found(&w, &t, "cycle_separation_review"));
    }
    #[test]
    fn generic_track_requires_one_imported_facility() {
        let (mut w, t) = sample(&[("cycleway", "track")]);
        w.bike_left = false;
        w.bike_right = false;
        assert!(found(&w, &t, "cycle_alignment"));
        w.bike_right = true;
        assert!(!found(&w, &t, "cycle_alignment"));
    }
    #[test]
    fn prefer_specific_permission_in_its_own_slot() {
        let (w, mut t) = sample(&[
            ("oneway", "yes"),
            ("lanes", "2"),
            ("bus:lanes", "|designated"),
            ("motor_vehicle:lanes", "yes|no"),
            ("motorcar:lanes", "yes|yes"),
        ]);
        assert!(found(&w, &t, "transit_lane_access"));
        t.insert("motorcar:lanes".into(), "no|".into());
        assert!(!found(&w, &t, "transit_lane_access"));
    }
    #[test]
    fn preserve_passage_disagreement_without_implying_a_bore() {
        let (mut w, mut t) = sample(&[("tunnel", "building_passage")]);
        w.tunnel = false;
        assert!(found(&w, &t, "building_passage_check"));
        let mut report = eo_streetscape::osm_basis::assess(&w, &t);
        check(&mut report, &w, &t);
        assert!(
            report
                .issues
                .iter()
                .any(|f| f.kind == "building_passage_check" && f.severity == "review")
        );
        assert!(!found(&w, &t, "structure_conflict"));
        t.insert("tunnel".into(), "yes".into());
        assert!(!found(&w, &t, "building_passage_check"));
        assert!(found(&w, &t, "structure_conflict"));
    }
}
