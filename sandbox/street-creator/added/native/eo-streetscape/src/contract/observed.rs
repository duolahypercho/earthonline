//! Controls that apply to a specific mode, at one end of one lane.
use super::*;
use crate::ingest::{SourceBicycleStop, SourceServiceTurn};
use crate::network::Corridor;

/// A route shape rather than a blanket permission for all buses. The
/// fitted rear-axle guide is distinct from the lane-centre connector.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ServiceMovement {
    pub arc_id: u64,
    pub agency: String,
    pub route_id: String,
    pub shape_id: String,
    pub feed_sha256: String,
    pub rear_control_xz: [P2; 4],
    pub rear_stations_m: [f64; 2],
}

impl TrafficGraph {
    pub fn available_to_service(
        &self,
        id: u64,
        agency: &str,
        route: &str,
        shape: &str,
        feed_sha256: &str,
    ) -> bool {
        self.turn_arcs.iter().any(|arc| {
            arc.id == id
                && (arc.legal
                    || self.service_movements.iter().any(|s| {
                        s.arc_id == id
                            && s.agency == agency
                            && s.route_id == route
                            && s.shape_id == shape
                            && s.feed_sha256 == feed_sha256
                    }))
        })
    }
}

impl ServiceMovement {
    pub(super) fn from_turn(arc_id: u64, t: &SourceServiceTurn) -> Self {
        Self {
            arc_id,
            agency: t.agency.clone(),
            route_id: t.route_id.clone(),
            shape_id: t.shape_id.clone(),
            feed_sha256: t.feed_sha256.clone(),
            rear_control_xz: t.rear_control_xz,
            rear_stations_m: t.rear_stations_m,
        }
    }
}

pub(super) fn bike_stop(
    s: &SourceBicycleStop,
    junction: u64,
    center: P2,
    lane: &DrivableLane,
    road: &Corridor,
) -> bool {
    s.junction_id == junction
        && dist(s.pos, center) < 0.02
        && !s.plate_id.is_empty()
        && s.lane_id == lane.id
        && s.corridor_id == road.id
        && lane.direction == s.direction
        && lane.kind == StripKind::BikeOnly
        && lane.role == LaneRole::BikeOnly
        && lane.corridor_id == road.id
        && !s.source_way_ids.is_empty()
        && s.source_way_ids
            .iter()
            .all(|w| road.source_way_ids.contains(w))
        && matches!(lane.approach_control, ApproachControl::Uncontrolled)
}

/// Return a connector only when the measured anchor points and tangents
/// still coincide with the actual graph. No trajectory can be transplanted
/// to a different junction, road level or lane of a similar-looking arm.
pub(super) fn service_curve(
    turn: &SourceServiceTurn,
    junction: u64,
    center: P2,
    movement: TurnMovement,
    input: (&DrivableLane, &Corridor, P2, P2),
    output: (&DrivableLane, &Corridor, P2, P2),
) -> Option<Vec<[f64; 3]>> {
    let (a, road_a, p, d) = input;
    let (b, road_b, q, e) = output;
    let [h0, h1] = turn.handles_m;
    if junction != turn.junction_id
        || dist(turn.pos, center) >= 0.02
        || a.level_id != b.level_id
        || a.role != LaneRole::ThroughOnly
        || movement != turn.movement
        || !matches!(movement, TurnMovement::Left | TurnMovement::Right)
        || a.kind != StripKind::Travel
        || b.kind != StripKind::Travel
        || (a.id, b.id) != (turn.from_lane_id, turn.to_lane_id)
        || (a.direction, b.direction) != (turn.from_direction, turn.to_direction)
        || (a.corridor_id, b.corridor_id) != (turn.from_corridor_id, turn.to_corridor_id)
        || (road_a.id, road_b.id) != (a.corridor_id, b.corridor_id)
        || !road_a.source_way_ids.contains(&turn.from_way)
        || !road_b.source_way_ids.contains(&turn.to_way)
        || !turn.handles_m.iter().all(|h| *h > 0. && *h <= dist(p, q))
        || !turn
            .rear_stations_m
            .iter()
            .all(|v| *v >= 0. && *v <= dist(p, q))
        || turn.agency.is_empty()
        || turn.shape_id.is_empty()
        || turn.route_id.is_empty()
        || turn.feed_sha256.len() != 64
        || !turn.feed_sha256.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return None;
    }
    let controls = [p, add(p, scale(d, h0)), sub(q, scale(e, h1)), q];
    let [inset, outset] = turn.rear_stations_m;
    let rear = [
        sub(controls[0], scale(d, inset)),
        sub(controls[1], scale(d, inset)),
        add(controls[2], scale(e, outset)),
        add(controls[3], scale(e, outset)),
    ];
    if !controls
        .iter()
        .zip(turn.lane_control_xz)
        .chain(rear.iter().zip(turn.rear_control_xz))
        .all(|(&x, y)| dist(x, y) < 0.02)
    {
        return None;
    }
    let [p, u, v, q] = controls;
    let steps = (dist(p, u) + dist(u, v) + dist(v, q)).ceil().max(8.) as usize;
    Some(
        (0..=steps)
            .map(|i| {
                let t = i as f64 / steps as f64;
                let s = 1. - t;
                let [x, z] = add(
                    add(scale(p, s * s * s), scale(u, 3. * s * s * t)),
                    add(scale(v, 3. * s * t * t), scale(q, t * t * t)),
                );
                [x, 0., z]
            })
            .collect(),
    )
}
