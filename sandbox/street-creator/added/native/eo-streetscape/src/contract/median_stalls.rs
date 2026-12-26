//! Mark the reserved row using the measured stop stations. The inventory
//! provides fixtures, not stripe ends. Keep this infill out of travel lanes
//! and out of pedestrian and transit exclusion polygons.
use super::*;
use crate::ingest::MedianParking;
use crate::junction::TrimmedCorridor;
use anyhow::{Context, ensure};

struct Footprint {
    station: f64,
    number: u32,
    head: P2,
    tangent: P2,
    outward: P2,
    depth: f64,
    width: f64,
}

impl Footprint {
    fn point(&self, station_offset: f64, depth: f64) -> P2 {
        add(
            self.head,
            add(
                scale(self.tangent, station_offset),
                scale(self.outward, depth),
            ),
        )
    }
    fn corners(&self) -> [P2; 4] {
        let half = self.width * 0.5;
        [
            self.point(-half, 0.),
            self.point(-half, self.depth),
            self.point(half, self.depth),
            self.point(half, 0.),
        ]
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn register(
    row: &MedianParking,
    section: &CorridorSection,
    road: &TrimmedCorridor,
    lanes: &[DrivableLane],
    masks: &[NoParkMask],
    rb: &Rulebook,
    bays: &mut Vec<ParkingBay>,
    marks: &mut Vec<MarkingSpec>,
    blue: [u8; 3],
) -> Result<()> {
    ensure!(
        road.level_id == 0 && matches!(row.side, -1 | 1),
        "unresolved divider row"
    );
    let side = row.side as f64;
    let band = section
        .strips
        .iter()
        .find(|b| b.kind == StripKind::Median)
        .context("missing island")?;
    let edge = if row.side > 0 { band.u_hi } else { band.u_lo };
    let line = rb.line_width_local_min()?;
    let dims = rb.parking_accessible_space()?;
    let aisle = rb.parking_accessible_aisle()?;
    let area = section
        .strips
        .iter()
        .find(|b| {
            b.kind == StripKind::Parking
                && b.parking_hint == ParkingSideHint::None
                && ((if row.side > 0 { b.u_lo } else { b.u_hi }) - edge).abs() < 1e-5
        })
        .context("no reserved band at the island")?;
    ensure!(
        area.width() >= dims.length + line
            && (road.left_scale - 1.).abs() < 1e-6
            && (road.right_scale - 1.).abs() < 1e-6,
        "unverified compressed parking row"
    );
    let cum = arc_lengths(&road.centerline);
    let length = *cum.last().context("empty road")?;
    let mut route = vec![];
    for item in &row.fixtures {
        let (s, _, _, _) = project_point_to_polyline(item.stop.point, &road.centerline)
            .context("no curb at stall")?;
        let (pt, tan) = sample_polyline(&road.centerline, &cum, s);
        let normal = right_normal(tan);
        let fp = Footprint {
            station: s,
            number: item.number,
            head: add(pt, scale(normal, edge + side * line * 0.5)),
            tangent: tan,
            outward: scale(normal, side),
            depth: dims.length,
            width: dims.car_width,
        };
        let half = fp.width * 0.5;
        ensure!(
            s >= half && s + half <= length,
            "stall {} outside trimmed road {:.2}/{:.2} m, ends {:?} to {:?}, trim {:.2}/{:.2}",
            fp.number,
            s,
            length,
            road.centerline.first(),
            road.centerline.last(),
            road.trim_start_m,
            road.trim_end_m
        );
        ensure!(
            dot(sub(item.stop.point, fp.head), fp.outward).abs() < fp.depth * 0.5,
            "stop far from stall head"
        );
        let poly = fp.corners();
        ensure!(
            masks.iter().all(|m| m.level_id != road.level_id
                || !polygons_strictly_overlap(&poly, &m.polygon_2d, 0.02)),
            "signed stall {} intrudes on a protected area",
            fp.number
        );
        ensure!(
            bays.iter().all(|b| b.level_id != road.level_id
                || !polygons_strictly_overlap(&poly, &b.polygon_2d, 0.02)),
            "overlapping parking footprints"
        );
        let center = fp.point(0., fp.depth * 0.5);
        let lane = lanes
            .iter()
            .filter(|l| {
                l.corridor_id == road.corridor_id
                    && l.kind.is_drivable_motor_lane()
                    && l.direction == area.direction
            })
            .filter_map(|l| {
                let pts = l
                    .centerline_3d
                    .iter()
                    .map(|p| [p[0], p[2]])
                    .collect::<Vec<_>>();
                project_point_to_polyline(center, &pts).map(|(_, _, d, _)| (d, l))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, l)| l)
            .context("no adjacent access lane")?;
        let nose = scale(fp.outward, -1.);
        let mut polygon = poly.to_vec();
        ensure_positive_winding(&mut polygon);
        bays.push(ParkingBay {
            id: stable_id("median-stall", &format!("{}:{}", row.zone, item.stop.asset)),
            corridor_id: road.corridor_id,
            level_id: road.level_id,
            kind: ParkingBayKind::AccessibleStall,
            origin_3d: [center[0], 0., center[1]],
            heading_rad: nose[0].atan2(nose[1]),
            length_m: fp.depth,
            width_m: fp.width,
            curb_side: -row.side * lane.direction,
            envelope: VehicleEnvelope {
                max_length_m: fp.depth - line,
                max_width_m: (fp.width - line).min(rb.vehicle_width_max()?),
                max_height_m: rb.headroom_local()?,
                min_turn_radius_m: rb.corner_radius_max()?,
            },
            adjacent_lane_id: lane.id,
            entry_s: s - half,
            exit_s: s + half,
            polygon_2d: polygon,
            back_in: false,
        });
        route.push(fp);
    }
    route.sort_by(|a, b| a.station.total_cmp(&b.station));
    let mut stripe = |number: u32, key: &str, a: P2, b: P2| {
        marks.push(MarkingSpec {
            id: stable_id("median-stall-line", &format!("{}:{number}:{key}", row.zone)),
            kind: MarkingKind::ParkingStallTick,
            color_rgb: blue,
            width_m: line,
            dashed: false,
            points: vec![a, b],
            level_id: road.level_id,
        });
    };
    // Only hatch a full, clear gap between two verified stalls. The
    // inventory doesn't identify van bays, aisle ends or stripe angles.
    for fp in &route {
        let [a, b, c, d] = fp.corners();
        stripe(fp.number, "left", a, b);
        stripe(fp.number, "right", c, d);
    }
    for pair in route.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let w = (b.station - a.station) - (a.width + b.width) * 0.5;
        if w < aisle.width || dot(a.tangent, b.tangent) < 0.999 {
            continue;
        }
        let x = a.width * 0.5;
        let strip = [
            a.point(x, 0.),
            a.point(x, a.depth),
            b.point(-b.width * 0.5, b.depth),
            b.point(-b.width * 0.5, 0.),
        ];
        if masks.iter().any(|m| {
            m.level_id == road.level_id && polygons_strictly_overlap(&strip, &m.polygon_2d, 0.02)
        }) {
            continue;
        }
        let count =
            ((a.depth + w) / (aisle.hatch_spacing_max * std::f64::consts::SQRT_2)).ceil() as usize;
        for k in 1..count {
            let t = k as f64 * (a.depth + w) / count as f64;
            let begin = (t - a.depth).max(0.);
            let end = t.min(w);
            if end - begin > line {
                stripe(
                    a.number,
                    &format!("hatch-{k}"),
                    a.point(x + begin, t - begin),
                    a.point(x + end, t - end),
                );
            }
        }
    }
    Ok(())
}
