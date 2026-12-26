//! Classify a source way before generating its surface. An absent field never
//! becomes an observation merely because the traffic model has a fallback.
//! Call per bounded input tile. No network or global maps are needed.
use crate::ingest::{SourceOneway, SourceWay, parse_osm_length_m};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

pub type Tags = HashMap<String, String>;

fn value<'a>(tags: &'a Tags, key: &str) -> Option<&'a str> {
    tags.get(key).map(|s| s.trim()).filter(|s| !s.is_empty())
}

pub(crate) fn lane_count(s: &str) -> Option<u32> {
    s.trim().parse::<u32>().ok().filter(|n| *n > 0)
}

/// True in the second field means the direction is implied by the way class.
/// A circular junction and an ordinary motorway link carry no such implication.
pub(crate) fn direction(tags: &Tags) -> Option<(SourceOneway, bool)> {
    use SourceOneway::*;
    let d = match value(tags, "oneway")
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("yes" | "1" | "true") => Forward,
        Some("-1" | "reverse") => Reverse,
        Some("no" | "0" | "false") => Both,
        None if value(tags, "junction") == Some("roundabout")
            || value(tags, "highway") == Some("motorway") =>
        {
            return Some((Forward, true));
        }
        _ => return None,
    };
    Some((d, false))
}

#[derive(Serialize, Debug, PartialEq)]
pub struct Finding {
    pub severity: &'static str,
    pub kind: &'static str,
    pub keys: Vec<String>,
}
#[derive(Serialize, Debug)]
pub struct Evidence {
    pub direction: &'static str,
    pub lane_count: &'static str,
    pub mapped_total: Option<u32>,
    pub surface: &'static str,
    pub issues: Vec<Finding>,
}

impl Evidence {
    fn flag(&mut self, level: &'static str, code: &'static str, keys: &[&str]) {
        self.issues.push(Finding {
            severity: level,
            kind: code,
            keys: keys.iter().map(|k| k.to_string()).collect(),
        });
    }
}

/// Accept a sum only when both directions are present. `both_ways` contributes
/// once. Blank slots and semicolon choices inside a turn slot are preserved.
pub fn assess(w: &SourceWay, tags: &Tags) -> Evidence {
    let get = |k: &str| value(tags, k);
    let mapped = direction(tags);
    let mut e = Evidence {
        direction: match mapped {
            Some((_, false)) => "tag",
            Some((_, true)) => "implicit",
            None => "unspecified",
        },
        lane_count: "unspecified",
        mapped_total: None,
        surface: if get("surface").is_some() {
            "tag"
        } else {
            "unspecified"
        },
        issues: Vec::new(),
    };
    if tags.is_empty() {
        e.flag("review", "missing_tags", &["highway"]);
        return e;
    }
    if get("highway") != Some(w.highway.as_str()) {
        e.flag("conflict", "way_class", &["highway"]);
    }
    if let Some((d, _)) = mapped {
        if d != w.oneway {
            e.flag(
                "conflict",
                "direction_conflict",
                &["oneway", "junction", "highway"],
            );
        }
    } else if get("oneway").is_some() {
        e.flag(
            "review",
            "variable_direction",
            &["oneway", "oneway:conditional"],
        );
    }
    for (key, enabled) in [("bridge", w.bridge), ("tunnel", w.tunnel)] {
        if let Some(tag) = get(key) {
            let positive = !matches!(tag, "no" | "none" | "false" | "0");
            if positive != enabled {
                e.flag("conflict", "structure_conflict", &[key, "layer"]);
            }
        }
    }
    if w.bridge && w.tunnel {
        e.flag(
            "conflict",
            "structure_overlap",
            &["bridge", "tunnel", "layer"],
        );
    }
    if let Some(layer) = get("layer") {
        if layer.parse::<i8>().ok() != Some(w.layer) {
            e.flag("review", "layer_conflict", &["layer", "bridge", "tunnel"]);
        }
    }
    for key in [
        "width",
        "sidewalk:width",
        "sidewalk:both:width",
        "sidewalk:left:width",
        "sidewalk:right:width",
        "maxheight:physical",
        "cycleway:width",
    ] {
        if let Some(text) = get(key) {
            if !parse_osm_length_m(text).is_some_and(|v| v > 0.) {
                e.flag("review", "invalid_dimension", &[key]);
            }
        }
    }
    let mut conditional: Vec<_> = tags
        .keys()
        .map(String::as_str)
        .filter(|key| {
            key.ends_with(":conditional")
                && matches!(
                    key.split(':').next(),
                    Some(
                        "lanes"
                            | "oneway"
                            | "turn"
                            | "change"
                            | "access"
                            | "motor_vehicle"
                            | "bus"
                            | "psv"
                            | "bicycle"
                            | "foot"
                            | "motorcar"
                    )
                )
        })
        .collect();
    conditional.sort_unstable();
    if !conditional.is_empty() {
        e.flag("review", "conditional_use", &conditional);
    }
    if !matches!(
        w.highway.as_str(),
        "motorway"
            | "trunk"
            | "primary"
            | "secondary"
            | "tertiary"
            | "motorway_link"
            | "trunk_link"
            | "primary_link"
            | "secondary_link"
            | "tertiary_link"
            | "unclassified"
            | "residential"
            | "living_street"
            | "service"
            | "road"
            | "busway"
    ) {
        e.lane_count = "not_motor";
        return e;
    }
    let mut n = [None; 4];
    for (i, key) in [
        "lanes",
        "lanes:forward",
        "lanes:backward",
        "lanes:both_ways",
    ]
    .iter()
    .enumerate()
    {
        if let Some(s) = get(key) {
            n[i] = lane_count(s).or_else(|| if i > 0 && s == "0" { Some(0) } else { None });
            if n[i].is_none() {
                e.flag("review", "invalid_lane_count", &[key]);
            }
        }
    }
    let [total, f, b, c] = n;
    let center = c.unwrap_or_default();
    let sum = match (f, b, mapped) {
        (Some(a), Some(b), _) => a.checked_add(b).and_then(|s| s.checked_add(center)),
        (Some(a), None, Some((SourceOneway::Forward, _))) if center == 0 => Some(a),
        (None, Some(a), Some((SourceOneway::Reverse, _))) if center == 0 => Some(a),
        _ => None,
    };
    e.mapped_total = total.or(sum);
    if total.is_some() {
        e.lane_count = "tag";
    } else if sum.is_some() {
        e.lane_count = "directional_sum";
    }
    if total.zip(sum).is_some_and(|(t, s)| t != s)
        || total.is_some_and(|t| {
            [f, b]
                .iter()
                .flatten()
                .any(|x| x.saturating_add(center) > t)
        })
        || matches!(mapped, Some((SourceOneway::Forward, _))) && (b.unwrap_or(0) > 0 || center > 0)
        || matches!(mapped, Some((SourceOneway::Reverse, _))) && (f.unwrap_or(0) > 0 || center > 0)
    {
        e.flag(
            "conflict",
            "directional_sum",
            &[
                "lanes",
                "lanes:forward",
                "lanes:backward",
                "lanes:both_ways",
                "oneway",
            ],
        );
    }
    let different = |a: Option<u32>, b: Option<u32>| a.zip(b).is_some_and(|(x, y)| x != y);
    if different(e.mapped_total, w.lanes)
        || different(f, w.lanes_forward)
        || different(b, w.lanes_backward)
        || c.is_some_and(|x| x != w.lanes_both_ways.unwrap_or(0))
    {
        e.flag(
            "conflict",
            "lane_count_conflict",
            &[
                "lanes",
                "lanes:forward",
                "lanes:backward",
                "lanes:both_ways",
            ],
        );
    }
    let direct = match mapped.map(|x| x.0) {
        Some(SourceOneway::Forward | SourceOneway::Reverse) => total.or(sum),
        _ => None,
    };
    for prefix in [
        "turn:lanes",
        "change:lanes",
        "access:lanes",
        "bus:lanes",
        "psv:lanes",
        "maxspeed:lanes",
        "width:lanes",
        "vehicle:lanes",
        "motor_vehicle:lanes",
    ] {
        for (suffix, declared) in [
            ("", direct),
            (":forward", f),
            (":backward", b),
            (":both_ways", c),
        ] {
            let k = format!("{prefix}{suffix}");
            let Some(s) = get(&k) else { continue };
            let slots = s.split('|').count() as u32;
            if declared.is_some_and(|x| x != slots) || total.is_some_and(|x| x < slots) {
                e.flag(
                    "review",
                    "lane_slots",
                    &[&k, "lanes", "lanes:forward", "lanes:backward", "oneway"],
                );
            }
        }
    }
    if e.mapped_total.is_none() && w.oneway != SourceOneway::Both && w.lanes.unwrap_or(0) > 1 {
        e.flag(
            "estimate",
            "oneway_width_only",
            &["oneway", "lanes", "lane_markings", "width"],
        );
    }
    if w.oneway == SourceOneway::Both
        && e.mapped_total
            .is_some_and(|t| t.saturating_sub(center) % 2 == 1)
        && f.is_none()
        && b.is_none()
    {
        e.flag(
            "review",
            "shared_or_unsplit",
            &["lanes", "lanes:both_ways", "oneway", "width"],
        );
    }
    for (side, enabled) in [("left", w.bike_left), ("right", w.bike_right)] {
        let k = format!("cycleway:{side}");
        let raw = get(&k).or(get("cycleway:both")).or(get("cycleway"));
        if enabled && matches!(raw, Some("no" | "shared_lane" | "share_busway")) {
            e.flag(
                "review",
                "cycle_space_conflict",
                &[&k, "cycleway:both", "cycleway"],
            );
        }
        if !enabled
            && get(&k)
                .is_some_and(|s| matches!(s, "lane" | "track" | "opposite_track" | "opposite_lane"))
        {
            e.flag(
                "review",
                "cycle_alignment",
                &[&k, "bicycle", "oneway:bicycle"],
            );
        }
    }
    e
}

pub fn assess_tile(ways: &[SourceWay], tags: &HashMap<String, Tags>) -> BTreeMap<String, Evidence> {
    let empty = Tags::new();
    ways.iter()
        .map(|w| (w.id.clone(), assess(w, tags.get(&w.id).unwrap_or(&empty))))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use SourceOneway::*;

    fn sample(extra: &[(&str, &str)]) -> (SourceWay, Tags) {
        let mut tags = Tags::from([("highway".into(), "secondary".into())]);
        for &(key, v) in extra {
            tags.insert(key.to_owned(), v.to_owned());
        }
        let mut w = SourceWay::simple("road", "", "secondary", vec![[10., 1.], [90., 1.]]);
        w.apply_osm_tags(&tags);
        (w, tags)
    }
    fn kinds(input: &[(&str, &str)]) -> Vec<&'static str> {
        let (w, t) = sample(input);
        assess(&w, &t).issues.into_iter().map(|x| x.kind).collect()
    }
    #[test]
    fn distinguishes_reverse_explicit_exceptions_and_roundabouts() {
        assert_eq!(sample(&[("oneway", "-1")]).0.oneway, Reverse);
        assert_eq!(
            sample(&[("junction", "roundabout"), ("oneway", "no")])
                .0
                .oneway,
            Both
        );
        assert_eq!(sample(&[("junction", "roundabout")]).0.oneway, Forward);
        assert_eq!(sample(&[("junction", "circular")]).0.oneway, Both);
        assert_eq!(sample(&[("highway", "motorway")]).0.oneway, Forward);
        assert_eq!(sample(&[("highway", "motorway_link")]).0.oneway, Both);
        assert!(kinds(&[("oneway", "alternating")]).contains(&"variable_direction"));
        assert!(
            kinds(&[("motor_vehicle:conditional", "no @ (Mo-Fr 08:00-09:00)")])
                .contains(&"conditional_use")
        );
    }
    #[test]
    fn counts_center_once_and_keeps_blank_slots_and_multiple_arrow_choices() {
        let (w, t) = sample(&[
            ("lanes:forward", "2"),
            ("lanes:backward", "1"),
            ("lanes:both_ways", "1"),
            ("turn:lanes:forward", "|through;right"),
        ]);
        let check = assess(&w, &t);
        assert_eq!(check.mapped_total, Some(4));
        assert!(check.issues.is_empty(), "{:?}", check.issues);
        assert!(
            kinds(&[
                ("oneway", "-1"),
                ("lanes", "2"),
                ("turn:lanes", "left||right")
            ])
            .contains(&"lane_slots")
        );
        assert!(
            kinds(&[
                ("lanes", "2"),
                ("lanes:forward", "2"),
                ("lanes:backward", "1")
            ])
            .contains(&"directional_sum")
        );
    }
    #[test]
    fn flags_conflicting_measurements_without_replacing_either() {
        let (mut w, t) = sample(&[("oneway", "yes"), ("lanes", "2"), ("lane_markings", "no")]);
        w.lanes = Some(3);
        w.oneway = Both;
        let check = assess(&w, &t);
        assert_eq!(check.mapped_total, Some(2));
        assert_eq!(w.lanes, Some(3));
        for name in ["lane_count_conflict", "direction_conflict"] {
            assert!(check.issues.iter().any(|f| f.kind == name));
        }
        let (mut w, t) = sample(&[("oneway", "yes"), ("lane_markings", "no")]);
        w.lanes = Some(2);
        let check = assess(&w, &t);
        assert_eq!(check.mapped_total, None);
        assert!(check.issues.iter().any(|f| f.kind == "oneway_width_only"));
    }
    #[test]
    fn unsupported_values_never_round_into_lane_counts_or_guessed_feet() {
        for invalid in ["2.5", "1;2", "no", "NaN", "0", "-1"] {
            assert!(kinds(&[("lanes", invalid)]).contains(&"invalid_lane_count"));
            assert_eq!(lane_count(invalid), None);
        }
        for value in ["15' garbage", "10 ft 34 in", "1800mms", "12'16\""] {
            assert!(parse_osm_length_m(value).is_none());
        }
        for (value, metres) in [
            ("8 ft 6 in", 2.5908),
            ("12'6\"", 3.81),
            ("1700 mm", 1.7),
            ("145cm", 1.45),
            ("1.8 m", 1.8),
        ] {
            assert!((parse_osm_length_m(value).unwrap() - metres).abs() < 1e-7);
        }
    }
    #[test]
    fn treats_a_bridge_and_tunnel_as_two_separate_ways() {
        let (mut over, above) = sample(&[("bridge", "yes"), ("layer", "1")]);
        let (mut under, below) = sample(&[("tunnel", "yes"), ("layer", "-1")]);
        over.id = "upper".into();
        under.id = "lower".into();
        let observations =
            HashMap::from([("upper".to_owned(), above), ("lower".to_owned(), below)]);
        let result = assess_tile(&[over.clone(), under], &observations);
        assert!(result["upper"].issues.is_empty() && result["lower"].issues.is_empty());
        over.tunnel = true;
        over.layer = 0;
        let check = assess(&over, &observations["upper"]);
        assert!(check.issues.iter().any(|f| f.kind == "structure_overlap"));
        assert!(check.issues.iter().any(|f| f.kind == "layer_conflict"));
    }
}
