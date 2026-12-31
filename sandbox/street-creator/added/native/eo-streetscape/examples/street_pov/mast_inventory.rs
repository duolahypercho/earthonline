//! Attach measured overhead inventory faces to registered vehicle signal arms.
//! Junction, support and station are inferred from the recorded approach.
use super::{GlbMeshBucket, P2, append_oriented_box, game_xz_to_blender_xy};
use anyhow::{Context, Result, ensure};
use eo_streetscape::contract::StreetContract;
use serde_json::{Value, json};

const STATION: f64 = 1.55;
const FRONT: f64 = 0.180;

fn xyz(value: &Value) -> Result<[f64; 3]> {
    Ok(serde_json::from_value(value.clone())?)
}

fn matches_approach(contract: &StreetContract, index: usize, face: P2) -> bool {
    let Some(head) = contract.signal_heads.get(index) else {
        return false;
    };
    head.lane_ids.iter().any(|id| {
        let Some(lane) = contract
            .traffic_graph
            .lanes
            .iter()
            .find(|lane| lane.id == *id)
        else {
            return false;
        };
        let Some(pair) = lane.centerline_3d.windows(2).last() else {
            return false;
        };
        let east = pair[1][0] - pair[0][0];
        let north = pair[0][2] - pair[1][2];
        let length = east.hypot(north);
        length > 0.001 && (face[0] * east + face[1] * north) / length < -0.80
    })
}

fn matches_corner(corner: &str, at: P2, seat: [f64; 3]) -> bool {
    let delta = [seat[0] - at[0], seat[1] - at[1]];
    let side = corner.split(',').next().unwrap_or_default();
    (!side.contains("NORTH") || delta[1] >= -1.0)
        && (!side.contains("SOUTH") || delta[1] <= 1.0)
        && (!side.contains("EAST") || delta[0] >= -1.0)
        && (!side.contains("WEST") || delta[0] <= 1.0)
}

pub(super) fn attach(
    props: &mut [Value],
    contract: &StreetContract,
    origin: [f64; 3],
    proxy: &mut GlbMeshBucket,
) -> Result<()> {
    let heads: Vec<_> = props
        .iter()
        .filter(|p| p["kind"] == "signal_mast_arm")
        .cloned()
        .collect();
    for post in props
        .iter_mut()
        .filter(|p| p["kind"] == "sign" && p["plates"][0]["support"] == "OVERHEAD MAST ARM")
    {
        ensure!(
            post["plates"].as_array().is_some_and(|p| p.len() == 1),
            "ambiguous overhead sign stack {}",
            post["id"]
        );
        let plate = &post["plates"][0];
        let face: P2 = serde_json::from_value(plate["face"].clone())?;
        let [width, height]: P2 = serde_json::from_value(plate["size"].clone())?;
        let source: P2 = serde_json::from_value(plate["point"].clone())?;
        let at = game_xz_to_blender_xy(source, origin);
        let corner = plate["corner"].as_str().context("missing sign corner")?;
        let mut candidates = Vec::new();
        for head in &heads {
            let seat = xyz(&head["pos_xyz"])?;
            let distance = (seat[0] - at[0]).hypot(seat[1] - at[1]);
            if distance > 35. || !matches_corner(corner, at, seat) {
                continue;
            }
            let index = head["id"]
                .as_str()
                .context("missing signal id")?
                .strip_prefix("signal_")
                .context("invalid signal id")?
                .parse::<usize>()?;
            if !matches_approach(contract, index, face) {
                continue;
            }
            let offset = xyz(&head["head_offset_xyz"])?;
            let length = offset[0].hypot(offset[1]);
            if length < STATION + width * 0.5 + 0.25 {
                continue;
            }
            let axis = [offset[0] / length, offset[1] / length];
            if (axis[0] * face[0] + axis[1] * face[1]).abs() > 0.20 {
                continue;
            }
            candidates.push((distance, length, head, seat, axis));
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        let (_, _, primary, seat, axis) = candidates
            .first()
            .copied()
            .with_context(|| format!("no compatible vehicle arm for {}", post["id"]))?;
        let group: Vec<_> = heads
            .iter()
            .filter(|h| h["pos_xyz"] == primary["pos_xyz"])
            .collect();
        let mut beam_z: f64 = 0.;
        for head in group {
            let position = xyz(&head["head_xyz"])?;
            let top = if head["subtype"] == "ProtectedArrow4" {
                0.792
            } else {
                0.617
            };
            beam_z = beam_z.max(position[2] + top + 0.18);
            let station = (position[0] - seat[0]) * axis[0] + (position[1] - seat[1]) * axis[1];
            ensure!(
                station > STATION + width * 0.5 + 0.35,
                "overhead sign overlaps signal head {}",
                head["id"]
            );
        }
        let beam = [
            seat[0] + axis[0] * STATION,
            seat[1] + axis[1] * STATION,
            beam_z,
        ];
        let center = beam_z - seat[2];
        let placed = [seat[0] + origin[0], origin[2] - seat[1]];
        let source_anchor: P2 = serde_json::from_value(post["source_xz"].clone())?;
        let offset = (placed[0] - source_anchor[0]).hypot(placed[1] - source_anchor[1]);
        post["pos_xyz"] = json!(seat);
        post["placed_xz"] = json!(placed);
        post["offset_m"] = json!(offset);
        post["height_m"] = json!(center + height * 0.5);
        post["radius_m"] = json!(0.11);
        post["plates"][0]["center_m"] = json!(center);
        post["plates"][0]["support_offset_m"] =
            json!((placed[0] - source[0]).hypot(placed[1] - source[1]));
        post["measurement_status"] = json!("recorded_plate_inferred_mast_attachment");
        post["mast_attachment"] = json!({
            "signal_id": primary["id"], "station_m": STATION, "axis_xy": axis,
            "beam_xyz": beam, "face_offset_m": FRONT, "inferred": true,
        });
        let angle = (-face[1]).atan2(face[0]) as f32;
        let color = [148, 152, 158, 255];
        let at_face = |distance: f64| {
            [
                (beam[0] + face[0] * distance) as f32,
                beam_z as f32,
                -(beam[1] + face[1] * distance) as f32,
            ]
        };
        append_oriented_box(
            proxy,
            at_face(FRONT - 0.002),
            [0.002, (height * 0.5) as f32, (width * 0.5) as f32],
            angle,
            color,
        );
        for side in [-1., 1.] {
            let mut point = at_face(0.132);
            point[0] += (-face[1] * side * width * 0.28) as f32;
            point[2] -= (face[0] * side * width * 0.28) as f32;
            append_oriented_box(proxy, point, [0.046, 0.04, 0.026], angle, color);
        }
    }
    Ok(())
}
