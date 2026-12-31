//! Apply explicit lane-level bicycle controls from a reviewed inventory.
//! The physical support and the junction have different positions. The
//! network binds by junction, then verifies the actual cooked lane identity.
use super::observations::Observations;
use anyhow::{Context, Result, ensure};
use eo_streetscape::{
    geom2d::{P2, dist, dot, len},
    ingest::SourceBicycleStop,
};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

#[derive(Deserialize)]
struct Review {
    schema_version: u32,
    frame: String,
    bindings: Vec<Value>,
}

#[derive(Deserialize)]
struct Binding {
    plate_id: String,
    post_id: String,
    source_id: String,
    source_code: String,
    source_status: String,
    source_xz: P2,
    source_way_ids: Vec<String>,
    source_tags: HashMap<String, HashMap<String, String>>,
    corner: String,
    cnn: String,
    loc_spec: String,
    mode: String,
    track_side: String,
    inferred: bool,
    face_ne: P2,
    approach_ne: P2,
    direction: i8,
    junction_xz: P2,
    junction_id: u64,
    corridor_id: u64,
    lane_ids: [u64; 1],
    all_way_plaque_id: Option<String>,
}

impl Binding {
    fn check_sign(&self, inventory: &Observations) -> Result<()> {
        let mut records = inventory
            .survey_signs
            .iter()
            .filter(|r| r["asset_id"] == self.plate_id);
        let source = records.next().context("missing source sign")?;
        ensure!(
            records.next().is_none()
                && self.source_id == self.plate_id
                && self.source_status == "IS"
                && self.source_code.split(".").next() == Some("R1-1")
                && source["status_code"] == self.source_status
                && source["sign_category"] == "STOP"
                && source["legend"] == "STOP"
                && source["sign_code"] == self.source_code
                && source["cnn"] == self.cnn
                && source["corner_side_facing"] == self.corner
                && source["loc_spec"] == self.loc_spec
                && self.loc_spec.to_ascii_uppercase().contains("BIKE LANE")
                && self.all_way_plaque_id.is_none(),
            "missing or conflicting bicycle stop record"
        );
        let raw_point: P2 = serde_json::from_value(source["point"].clone())?;
        ensure!(dist(raw_point, self.source_xz) < 0.001, "source sign moved");

        let mut plates = inventory.posts.iter().flat_map(|post| {
            post.plates
                .iter()
                .filter(|p| p["id"] == self.plate_id)
                .map(move |plate| (post, plate))
        });
        let (post, plate) = plates.next().context("missing installed bicycle stop")?;
        let face: P2 = serde_json::from_value(plate["face"].clone())?;
        ensure!(
            plates.next().is_none()
                && post.id == self.post_id
                && plate["record"] == "SFMTA"
                && plate["category"] == "STOP"
                && plate["label"] == "STOP"
                && plate["code"] == self.source_code
                && plate["corner"] == self.corner
                && dist(post.anchor, raw_point) < 0.001
                && dist(post.point, raw_point) < 5.
                && dist(post.point, self.junction_xz) < 40.
                && (len(face) - 1.).abs() < 0.001
                && (len(self.face_ne) - 1.).abs() < 0.001
                && (len(self.approach_ne) - 1.).abs() < 0.001
                && dot(face, self.face_ne) > 0.95
                && dot(face, self.approach_ne) * f64::from(self.direction) < -0.9,
            "bicycle stop support or approach conflicts with its survey"
        );
        Ok(())
    }

    fn resolve(self, inventory: &Observations) -> Result<SourceBicycleStop> {
        ensure!(
            !self.inferred
                && self.mode == "bicycle"
                && self.track_side == "right"
                && self.direction == -1
                && self.lane_ids[0] > 0
                && self.junction_id > 0
                && self.corridor_id > 0
                && !self.plate_id.is_empty()
                && !self.source_way_ids.is_empty()
                && self.source_tags.len() == self.source_way_ids.len()
                && self.source_way_ids.iter().collect::<HashSet<_>>().len()
                    == self.source_way_ids.len(),
            "invalid single directional bicycle stop"
        );
        self.check_sign(inventory)?;
        for id in &self.source_way_ids {
            let recorded = self.source_tags.get(id).context("missing way evidence")?;
            let tags = inventory.ways.get(id).context("unknown bicycle approach")?;
            ensure!(
                recorded
                    .iter()
                    .all(|(key, value)| tags.get(key) == Some(value))
                    && recorded.get("oneway").is_some_and(|v| v == "yes")
                    && recorded.get("oneway:bicycle").is_some_and(|v| v == "no")
                    && recorded.get("cycleway:right").is_some_and(|v| v == "track")
                    && !tags.contains_key("cycleway:left")
                    && !tags.contains_key("cycleway:right:oneway"),
                "conflicting directional track evidence on {id}"
            );
        }
        Ok(SourceBicycleStop {
            plate_id: self.plate_id,
            pos: self.junction_xz,
            junction_id: self.junction_id,
            corridor_id: self.corridor_id,
            direction: self.direction,
            lane_id: self.lane_ids[0],
            source_way_ids: self.source_way_ids,
        })
    }
}

fn parse(bytes: &[u8], inventory: &Observations) -> Result<Vec<SourceBicycleStop>> {
    let review: Review = serde_json::from_slice(bytes)?;
    ensure!(
        review.schema_version == 1 && review.frame == "world game XZ, face east/north",
        "unknown bicycle stop survey format"
    );
    let mut plates = HashSet::new();
    let mut lanes = HashSet::new();
    let mut result = Vec::new();
    for item in review.bindings {
        let action = item["action"]
            .as_str()
            .context("missing stop review action")?;
        let plate = item["plate_id"]
            .as_str()
            .context("missing reviewed plate")?;
        ensure!(
            plates.insert(plate.to_owned()),
            "duplicate stop review for {plate}"
        );
        match action {
            "match_existing" | "review_scope" => continue,
            "bind_bicycle_when_available" => (),
            _ => anyhow::bail!("unknown stop review action {action}"),
        }
        let binding: Binding = serde_json::from_value(item)?;
        let id = binding.plate_id.clone();
        let stop = binding
            .resolve(inventory)
            .with_context(|| format!("bicycle stop {id}"))?;
        ensure!(
            lanes.insert(stop.lane_id),
            "duplicate bicycle stop lane {}",
            stop.lane_id
        );
        result.push(stop);
    }
    Ok(result)
}

pub fn load(path: &Path, inventory: &Observations) -> Result<Vec<SourceBicycleStop>> {
    if !path.try_exists()? {
        return Ok(Vec::new());
    }
    parse(&std::fs::read(path)?, inventory).with_context(|| format!("reading {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture() -> (Value, Observations) {
        let tags = json!({"oneway":"yes","oneway:bicycle":"no","cycleway:right":"track"});
        let raw = json!({"asset_id":"stop","status_code":"IS","sign_category":"STOP",
            "legend":"STOP","sign_code":"R1-1.0001","cnn":"21","corner_side_facing":"WESTBOUND",
            "loc_spec":"BIKE LANE WESTBOUND","point":[20.,2.]});
        let post = json!({"id":"post","anchor":[20.,2.],"point":[20.2,3.],
            "height_m":2.4,"offset_m":1.,"plates":[{"id":"stop","label":"STOP","category":"STOP",
            "code":"R1-1.0001","corner":"WESTBOUND","face":[1.,0.],"record":"SFMTA"}]});
        let observed = serde_json::from_value(json!({"ways":{"way":tags},"posts":[post],
            "survey_signs":[raw],"curb_profiles":{},"rails":[],"gtfs":[],"osm":[]}))
        .unwrap();
        let reviewed = json!({"schema_version":1,"frame":"world game XZ, face east/north","bindings":[
            {"action":"review_scope","plate_id":"unknown","alternative_bicycle_candidate":{"plate_id":"stop"}},
            {"action":"bind_bicycle_when_available","plate_id":"stop","post_id":"post","source_id":"stop",
             "source_code":"R1-1.0001","source_status":"IS","source_xz":[20.,2.],"source_way_ids":["way"],
             "source_tags":{"way":tags},"corner":"WESTBOUND","cnn":"21","loc_spec":"BIKE LANE WESTBOUND",
             "mode":"bicycle","track_side":"right","inferred":false,"face_ne":[1.,0.],"approach_ne":[1.,0.],
             "direction":-1,"junction_xz":[0.,0.],"junction_id":4,"corridor_id":5,"lane_ids":[6],
             "all_way_plaque_id":null}]});
        (reviewed, observed)
    }

    #[test]
    fn only_direct_bicycle_evidence_binds_at_the_junction() -> Result<()> {
        let (data, inventory) = fixture();
        let stops = parse(&serde_json::to_vec(&data)?, &inventory)?;
        assert_eq!(stops.len(), 1);
        assert_eq!(stops[0].pos, [0., 0.]);
        assert_eq!(stops[0].lane_id, 6);
        assert_eq!(stops[0].direction, -1);
        Ok(())
    }

    #[test]
    fn stale_identity_and_motor_candidates_fail_closed() -> Result<()> {
        let (data, inventory) = fixture();
        for (field, bad) in [
            ("direction", json!(1)),
            ("source_xz", json!([1., 2.])),
            ("mode", json!("motor")),
            ("lane_ids", json!([6, 7])),
            ("inferred", json!(true)),
        ] {
            let mut changed = data.clone();
            changed["bindings"][1][field] = bad;
            assert!(
                parse(&serde_json::to_vec(&changed)?, &inventory).is_err(),
                "{field}"
            );
        }
        Ok(())
    }
}
