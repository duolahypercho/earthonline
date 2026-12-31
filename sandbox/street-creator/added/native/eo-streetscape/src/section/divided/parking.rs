//! Reserve pavement beside a surveyed narrow divider with signed parking.
//! The space between stall ends and live lanes stays open for manoeuvring.
use super::*;
use crate::geom2d::project_point_to_polyline;
use crate::ingest::MedianParking;
use anyhow::ensure;
use std::collections::HashSet;

pub(super) fn reserve(
    sec: &mut CorridorSection,
    road: &Corridor,
    obs: &ObservedDivider,
    row: &MedianParking,
    lane_floor: f64,
    rb: &Rulebook,
) -> Result<()> {
    ensure!(
        matches!(row.side, -1 | 1) && row.zone != 0 && !row.fixtures.is_empty(),
        "empty median parking survey"
    );
    let owner = usize::from(row.side > 0);
    let inner = obs.offsets_m[1 + owner];
    let space = rb.parking_accessible_space()?;
    let stall_w = space.car_width;
    let stall_l = space.length + rb.line_width_local_min()?;
    let par = rb.parking_parallel_width()?;
    let mut ids = HashSet::new();
    let mut numbers = HashSet::new();
    let mut stations = vec![];
    for pair in &row.fixtures {
        ensure!(
            pair.number > 0 && numbers.insert(pair.number),
            "duplicate median stall number"
        );
        let mut station = [0.; 2];
        for (i, part) in [&pair.post, &pair.stop].iter().enumerate() {
            ensure!(
                !part.asset.is_empty()
                    && ids.insert(&part.asset)
                    && part.size_m.iter().all(|&w| w.is_finite() && w > 0.)
                    && part.point.iter().all(|v| v.is_finite()),
                "bad median asset"
            );
            let Some((s, u, _, _)) = project_point_to_polyline(part.point, &road.points) else {
                anyhow::bail!("no road at observed median asset");
            };
            ensure!((u - inner).abs() <= par, "fixture off the measured island");
            station[i] = s;
        }
        ensure!(
            (station[0] - station[1]).abs() <= stall_w,
            "separated sign and stop"
        );
        stations.push(station[1]);
    }
    stations.sort_by(f64::total_cmp);
    ensure!(
        stations.windows(2).all(|p| p[1] - p[0] >= stall_w),
        "overlapping stall centres"
    );

    ensure!(
        row.outer
            .iter()
            .all(|edge| edge.zone != 0 && edge.zone != row.zone),
        "missing outer curb policy"
    );
    arrange(
        sec,
        obs,
        owner,
        [!row.outer[0].loading, !row.outer[1].loading],
        stall_l,
        lane_floor,
        rb,
    )
}

pub(super) fn continuation(
    sec: &mut CorridorSection,
    obs: &ObservedDivider,
    lane_floor: f64,
    rb: &Rulebook,
) -> Result<()> {
    let Some(area) = &obs.curb_reserve else {
        return Ok(());
    };
    let ids = [area.zone, area.outer[0], area.outer[1]];
    ensure!(
        obs.median_parking.is_none()
            && !ids.contains(&0)
            && ids.iter().collect::<HashSet<_>>().len() == 3,
        "unresolved median and outer zones"
    );
    let [_, a, b, _] = obs.blockfaces;
    ensure!(
        a != b && (area.edge == a || area.edge == b),
        "reserve references the wrong curb"
    );
    let depth = rb.parking_offstreet_stall()?.1;
    arrange(
        sec,
        obs,
        usize::from(area.edge == b),
        [false; 2],
        depth,
        lane_floor,
        rb,
    )
}

fn arrange(
    sec: &mut CorridorSection,
    obs: &ObservedDivider,
    owner: usize,
    parallel: [bool; 2],
    stall_l: f64,
    lane_floor: f64,
    rb: &Rulebook,
) -> Result<()> {
    let par = rb.parking_parallel_width()?;
    let mut strips = sec
        .strips
        .iter()
        .filter(|s| s.kind.is_carriageway() && s.kind != StripKind::Parking)
        .cloned()
        .collect::<Vec<_>>();
    strips.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));
    let mid = strips
        .iter()
        .position(|s| s.kind == StripKind::Median)
        .expect("one measured divider");
    let mut packed = Vec::new();
    for (i, src) in [&strips[..mid], &strips[mid + 1..]].into_iter().enumerate() {
        let dir = src
            .iter()
            .find(|s| s.kind.is_drivable_motor_lane())
            .map(|s| s.direction)
            .ok_or_else(|| anyhow::anyhow!("no motor access to reserved curb"))?;
        let mut bands = src.to_vec();
        // Work from outer curb to divider, independent of digitizing direction.
        if i == 1 {
            bands.reverse();
        }
        let gutter = bands.iter().position(|s| s.kind == StripKind::Gutter);
        ensure!(
            gutter == Some(0),
            "unresolved gutter at measured loading zone"
        );
        let width = obs.offsets_m[2 * i + 1] - obs.offsets_m[2 * i];
        let fixed = bands
            .iter()
            .filter(|s| !s.kind.is_drivable_motor_lane())
            .map(StripSpec::width)
            .sum::<f64>();
        let n = bands
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane())
            .count();
        ensure!(n > 0, "no travel lanes beside signed parking");
        let need = if i == owner { stall_l } else { 0. };
        let lane = rb
            .lane_width_arterial()?
            .min((width - fixed - par - need) / n as f64);
        ensure!(lane >= lane_floor, "no safe width left for survey lanes");
        let extra = (width - fixed - n as f64 * lane - par - need).max(0.);
        let reserved = |w: f64, parking_hint| StripSpec {
            ordinal: 0,
            kind: StripKind::Parking,
            role: None,
            direction: dir,
            u_lo: 0.,
            u_hi: w,
            parking_hint,
            parking_back_in: false,
        };
        // A protected cycle track stays at the sidewalk with its buffer.
        // A loading zone is paved but may not create ordinary parking.
        let protected = bands.iter().any(|s| s.kind == StripKind::BikeBuffer);
        let k = if protected {
            bands
                .iter()
                .position(|s| s.kind.is_drivable_motor_lane())
                .unwrap()
        } else {
            1
        };
        let hint = if !parallel[i] {
            ParkingSideHint::None
        } else {
            ParkingSideHint::Parallel
        };
        bands.insert(k, reserved(par + if i == owner { 0. } else { extra }, hint));
        if i == owner {
            // These are signed, individually surveyed spaces. Never generate
            // a second row of default parallel bays over them.
            bands.push(reserved(stall_l + extra, ParkingSideHint::None));
        }
        if i == 1 {
            bands.reverse();
        }
        let mut u = obs.offsets_m[2 * i];
        for mut band in bands {
            let w = if band.kind.is_drivable_motor_lane() {
                lane
            } else {
                band.width()
            };
            band.u_lo = u;
            u += w;
            band.u_hi = u;
            packed.push(band);
        }
        ensure!(
            (u - obs.offsets_m[2 * i + 1]).abs() < 1e-5,
            "misclosed measured curb"
        );
        if i == 0 {
            let mut median = strips[mid].clone();
            median.u_lo = obs.offsets_m[1];
            median.u_hi = obs.offsets_m[2];
            packed.push(median);
        }
    }
    sec.strips.retain(|s| !s.kind.is_carriageway());
    sec.strips.extend(packed);
    Ok(())
}
