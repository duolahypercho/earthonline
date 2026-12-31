//! Mapped signals and direction plates on crossings that straddle the
//! playable boundary. Require a real graph link and a checked sidewalk.
use super::observations::{Observations, Post};
use super::{P2, SpatialTriGrid, SurfaceTag, game_xz_to_blender_xy, halo_support};
use anyhow::{Context, Result, ensure};
use eo_data::street_contract::SignalHeadKind;
use eo_streetscape::contract::{StreetContract, pedestrian_display};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

#[derive(Deserialize, Serialize)]
pub struct Attachment {
    pub signal_id: String,
    pub head_id: u64,
    pub crosswalk_id: u64,
    pub face_offset_m: f64,
}
pub(super) const PED_RADIUS: f64 = 0.05715;

#[derive(Deserialize)]
struct Display {
    #[serde(default)]
    core: bool,
    signal_id: String,
    head_id: u64,
    crosswalk_id: u64,
    point: P2,
    triangle: [[f64; 3]; 3],
}
#[derive(Deserialize)]
struct Blade {
    post_id: String,
    plate_ids: Vec<String>,
    point: P2,
    station_xy: P2,
    junction_id: u64,
    way_id: String,
    approach_lane_ids: Vec<u64>,
    triangle: [[f64; 3]; 3],
}
#[derive(Deserialize, Default)]
struct Input {
    #[serde(default)]
    pedestrian_signals: Vec<Display>,
    #[serde(default)]
    junction_signs: Vec<Blade>,
}

#[derive(Default)]
pub(super) struct Seats {
    pub signs: HashMap<String, (f64, SurfaceTag)>,
    pub signals: HashMap<usize, (f64, P2)>,
}

fn agrees_with_arrow(face: P2, legend: &str, travel: P2) -> bool {
    let side = match legend {
        "ONE WAY (LA)" => -1.,
        "ONE WAY (RA)" => 1.,
        _ => return false,
    };
    let n = travel[0].hypot(travel[1]);
    n > 1e-3 && side * (face[0] * travel[1] - face[1] * travel[0]) > 0.8 * n
}

fn registered_plate<'a>(raw: &Observations, post: &'a Post) -> Result<&'a serde_json::Value> {
    ensure!(
        post.plates.len() == 1,
        "ambiguous crossing sign {}",
        post.id
    );
    let p = &post.plates[0];
    let source = raw
        .survey_signs
        .iter()
        .find(|s| s["asset_id"] == p["id"])
        .context("missing crossing sign")?;
    ensure!(
        p["record"] == "SFMTA"
            && source["status_code"] == "IS"
            && source["point"] == p["point"]
            && source["sign_support"] == p["support"]
            && source["sign_code"] == p["code"]
            && source["corner_side_facing"] == p["corner"]
            && source["legend"].as_str().map(str::trim) == p["label"].as_str(),
        "unverified crossing record {}",
        post.id
    );
    Ok(p)
}

pub(super) fn load(
    observations: Option<&Path>,
    raw: &Observations,
    contract: &StreetContract,
    origin: [f64; 3],
    inner: &SpatialTriGrid,
    outer: &SpatialTriGrid,
    radius: f64,
    context: f64,
) -> Result<Seats> {
    let mut data = Input::default();
    if let Some(path) = observations.map(|p| p.with_extension("halo_supports.json")) {
        if path.try_exists()? {
            data = serde_json::from_slice(&std::fs::read(path)?)?;
        }
    }
    let mut seats = Seats::default();
    let mut mounted = HashSet::new();
    let surface = |p, triangle| {
        halo_support::checked_footprint(
            triangle,
            game_xz_to_blender_xy(p, origin),
            inner,
            outer,
            radius,
            context,
        )
    };
    for s in &data.pedestrian_signals {
        let index = s
            .signal_id
            .strip_prefix("signal_")
            .context("invalid signal key")?
            .parse::<usize>()?;
        let head = contract
            .signal_heads
            .get(index)
            .context("missing pedestrian signal")?;
        ensure!(
            head.id == s.head_id
                && head.kind == SignalHeadKind::PedCountdown
                && head.arm_length_m.abs() < 1e-5
                && s.point == [head.pole_pos_3d[0], head.pole_pos_3d[2]]
                && pedestrian_display(head.id, s.crosswalk_id)
                && contract
                    .pedestrian_graph
                    .crosswalks
                    .iter()
                    .any(|c| c.id == s.crosswalk_id && c.level_id == head.level_id),
            "stale crossing receiver {}",
            s.signal_id
        );
        let at = game_xz_to_blender_xy(s.point, origin);
        let ground = if s.core {
            halo_support::checked_core(&s.triangle, at, inner, radius)?
        } else {
            surface(s.point, &s.triangle)?
        };
        ensure!(
            seats.signals.insert(index, (ground.0, at)).is_none(),
            "duplicate crossing signal"
        );
        for post in &raw.posts {
            let Some(a) = &post.ped_attachment else {
                continue;
            };
            if a.signal_id != s.signal_id {
                continue;
            }
            let p = registered_plate(raw, post)?;
            let face: P2 = serde_json::from_value(p["face"].clone())?;
            let size: P2 = serde_json::from_value(p["size"].clone())?;
            let height = p["center_m"].as_f64().context("missing plate height")?;
            let top = head.head_pos_3d[1] - head.pole_pos_3d[1] + 0.261;
            let normal = [head.face_yaw_rad.sin(), -head.face_yaw_rad.cos()];
            ensure!(
                a.head_id == head.id
                    && a.crosswalk_id == s.crosswalk_id
                    && (a.face_offset_m - PED_RADIUS - 0.034).abs() < 1e-6
                    && post.point == s.point
                    && (post.height_m - 3.8).abs() < 1e-6
                    && (face[0] - normal[0]).hypot(face[1] - normal[1]) < 1e-5
                    && height - size[1] / 2. >= top + 0.049
                    && height + size[1] / 2. < 3.259
                    && matches!(p["support"].as_str(), Some("LIGHT POLE" | "SIGNAL POLE"))
                    && mounted.insert(index)
                    && seats.signs.insert(post.id.clone(), ground).is_none(),
                "inconsistent crossing plate {}",
                post.id
            );
        }
    }
    for p in &raw.posts {
        ensure!(
            p.ped_attachment.is_none() || seats.signs.contains_key(&p.id),
            "orphan pedestrian support {}",
            p.id
        );
    }
    let network = &contract.traffic_graph;
    for s in &data.junction_signs {
        let post = raw
            .posts
            .iter()
            .find(|p| p.id == s.post_id)
            .context("missing direction sign")?;
        let p = registered_plate(raw, post)?;
        let [x, y] = game_xz_to_blender_xy(post.point, origin);
        let [u, v] = s.station_xy;
        let corner = p["corner"]
            .as_str()
            .context("missing corner")?
            .split(',')
            .next()
            .unwrap_or("");
        ensure!(
            s.point == post.point
                && s.plate_ids.len() == 1
                && p["id"] == s.plate_ids[0]
                && post.ped_attachment.is_none()
                && (x - u).hypot(y - v) < 25.
                && (!corner.contains("NORTH") || y > v)
                && (!corner.contains("SOUTH") || y < v)
                && (!corner.contains("WEST") || x < u)
                && (!corner.contains("EAST") || x > u),
            "wrong direction sign corner {}",
            s.post_id
        );
        let face: P2 = serde_json::from_value(p["face"].clone())?;
        let label = p["label"].as_str().context("missing direction")?;
        ensure!(!s.approach_lane_ids.is_empty(), "empty sign approach");
        for id in &s.approach_lane_ids {
            let lane = network
                .lanes
                .iter()
                .find(|l| l.id == *id)
                .context("missing sign lane")?;
            let ends = lane
                .centerline_3d
                .windows(2)
                .last()
                .context("short approach")?;
            let [e, n] = [ends[1][0] - ends[0][0], ends[0][2] - ends[1][2]];
            ensure!(
                contract
                    .signal_heads
                    .iter()
                    .any(|h| h.junction_id == s.junction_id && h.lane_ids.contains(id))
                    && e.hypot(n) > 0.001
                    && e * face[0] + n * face[1] < -0.8 * e.hypot(n),
                "wrong approach for {}",
                s.post_id
            );
        }
        let mut found = false;
        for a in &network.turn_arcs {
            if a.junction_id != s.junction_id || !s.approach_lane_ids.contains(&a.from_lane_id) {
                continue;
            }
            let Some(lane) = network
                .lanes
                .iter()
                .find(|l| l.id == a.to_lane_id && l.way_id == s.way_id)
            else {
                continue;
            };
            let q = lane.centerline_3d.get(..2).context("short sign exit")?;
            ensure!(
                agrees_with_arrow(face, label, [q[1][0] - q[0][0], q[0][2] - q[1][2]]),
                "arrow contradicts travel"
            );
            found = true;
        }
        ensure!(
            found
                && seats
                    .signs
                    .insert(post.id.clone(), surface(post.point, &s.triangle)?)
                    .is_none(),
            "unregistered direction at {}",
            s.post_id
        );
    }
    Ok(seats)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eastbound_exit_is_left_when_viewed_from_north() {
        assert!(agrees_with_arrow([0., 1.], "ONE WAY (LA)", [10., 0.]));
        assert!(agrees_with_arrow([0., -1.], "ONE WAY (RA)", [10., 0.]));
        assert!(!agrees_with_arrow([0., 1.], "ONE WAY (RA)", [10., 0.]));
        assert!(!agrees_with_arrow([0., 1.], "ONE WAY (LA)", [-10., 0.]));
    }
}
