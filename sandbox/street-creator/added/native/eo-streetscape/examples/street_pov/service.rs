//! Bind a checked bus pattern to a blank lane slot. Never infer access for
//! other vehicles from the absence of a turn arrow on that lane.
use super::observations::Observations;
use anyhow::{Context, Result, ensure};
use eo_streetscape::{
    contract::TurnMovement,
    geom2d::{P2, dist, dot, normalize, sub},
    ingest::SourceServiceTurn,
};
use serde_json::Value;
use std::path::Path;

fn direction_matches(shape: &[Value], t: &SourceServiceTurn, via: &Value) -> Result<bool> {
    let lat = via["lat"].as_f64().context("missing via latitude")?;
    let lon = via["lon"].as_f64().context("missing via longitude")?;
    let k = lat.to_radians().cos();
    let mut pts = Vec::new();
    for p in shape {
        ensure!(p["shape_id"] == t.shape_id, "changed service shape id");
        let f = |key: &str| -> Result<f64> {
            Ok(p[key].as_str().context("missing shape point")?.parse()?)
        };
        pts.push([
            (f("shape_pt_lon")? - lon) * k * 111320.,
            (lat - f("shape_pt_lat")?) * 111320.,
        ]);
    }
    let [a, b, c, d] = t.lane_control_xz;
    // Compare the surveyed lane tangents with the two feed segments at
    // the same node, independent of the drivable lane's lateral offset.
    let aligns = |v: P2, w: P2| dot(normalize(v), normalize(w)) > 0.9;
    Ok(pts.windows(3).any(|p| {
        dist(p[1], [0.; 2]) <= dist(a, d)
            && aligns(sub(p[1], p[0]), sub(b, a))
            && aligns(sub(p[2], p[1]), sub(d, c))
    }))
}

pub fn load(path: &Path, data: &Observations) -> Result<Vec<SourceServiceTurn>> {
    if !path.try_exists()? {
        return Ok(vec![]);
    }
    let raw: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let f = &raw["feed"];
    let r = &f["route"];
    let total = f["trip_count"]
        .as_u64()
        .context("missing scheduled service")?;
    let counts = f["service_counts"]
        .as_object()
        .context("missing trip counts")?;
    ensure!(
        raw["schema_version"] == 1
            && total > 0
            && counts
                .values()
                .map(|c| c.as_u64().unwrap_or(0))
                .sum::<u64>()
                == total
            && r["agency_id"] == f["agency"]
            && r["route_type"] == "3",
        "service evidence is not a scheduled bus"
    );
    let shape = f["shape"].as_array().context("missing trip shape")?;
    let mut out = vec![];
    for item in raw["turns"].as_array().context("missing route turns")? {
        let mut entry = item.clone();
        entry["agency"] = f["agency"].clone();
        entry["feed_sha256"] = f["sha256"].clone();
        let t: SourceServiceTurn = serde_json::from_value(entry)?;
        let e = &item["evidence"];
        let source = &e["raw_osm"];
        ensure!(
            item["vehicle"] == "BusOnly"
                && r["route_id"] == t.route_id
                && f["shape_id"] == t.shape_id
                && direction_matches(shape, &t, &source["via"])?
                && e["packed_role"] == "ThroughOnly"
                && e["raw_slot"] == ""
                && e["physical_hull_clearance_m"]
                    .as_f64()
                    .is_some_and(|v| v > 0.)
                && e["peak_steer_deg"]
                    .as_f64()
                    .context("missing steering fit")?
                    <= e["rear_steering_limit_deg"]
                        .as_f64()
                        .context("missing steering bound")?,
            "missing route or swept vehicle evidence for {}",
            t.id
        );
        for (way, dir, arrival) in [
            (&t.from_way, t.from_direction, true),
            (&t.to_way, t.to_direction, false),
        ] {
            let w = &source["ways"][way];
            let tags = data.ways.get(way).context("service way missing")?;
            let nodes = w["nodes"].as_array().context("service nodes missing")?;
            let end = if (dir > 0) == arrival {
                nodes.last()
            } else {
                nodes.first()
            };
            ensure!(
                (dir == 1 || dir == -1)
                    && w["tags"] == serde_json::to_value(tags)?
                    && end.and_then(Value::as_u64) == Some(t.via_id),
                "stale route way {}",
                way
            );
            if arrival {
                let key = if dir > 0 {
                    "turn:lanes:forward"
                } else {
                    "turn:lanes:backward"
                };
                let markings = tags
                    .get(key)
                    .or_else(|| tags.get("turn:lanes"))
                    .context("missing array of turn arrows")?;
                let slots = markings.split('|').map(str::trim).collect::<Vec<_>>();
                let slot = match t.movement {
                    TurnMovement::Right => slots.last(),
                    TurnMovement::Left => slots.first(),
                    _ => None,
                };
                ensure!(
                    slot == Some(&"")
                        && slots.iter().filter(|v| v.is_empty()).count() == 1
                        && slots.len() > 1
                        && slots.len()
                            == tags
                                .get("lanes")
                                .context("missing lane count")?
                                .parse::<usize>()?,
                    "route does not use the unmarked outside slot"
                );
            }
        }
        let intersection = e["lower_junction_cnn"]
            .as_str()
            .context("missing sign inventory junction")?;
        let blocked = if t.movement == TurnMovement::Right {
            "NO RIGHT"
        } else {
            "NO LEFT"
        };
        let mut found = false;
        for s in data
            .survey_signs
            .iter()
            .filter(|s| s["cnn"] == intersection)
        {
            found = true;
            let legend = s["legend"].as_str().unwrap_or("").to_ascii_uppercase();
            ensure!(
                ![blocked, "THROUGH ONLY", "CLOSED"]
                    .iter()
                    .any(|w| legend.contains(w)),
                "conflicting surveyed control at {}",
                t.id
            );
        }
        ensure!(
            found
                && !out.iter().any(|p: &SourceServiceTurn| p.id == t.id
                    || (p.from_lane_id, p.to_lane_id) == (t.from_lane_id, t.to_lane_id)),
            "duplicate or unregistered bus movement"
        );
        out.push(t);
    }
    ensure!(!out.is_empty(), "empty service evidence");
    Ok(out)
}
