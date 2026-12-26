//! Fit each side of a physically divided road independently. A turn pocket
//! can displace the divider substantially from the average OSM centre line.
use super::*;
use crate::ingest::ObservedDivider;
mod parking;

pub(super) fn fit(
    section: &mut CorridorSection,
    road: &Corridor,
    width_m: f64,
    obs: &ObservedDivider,
    rb: &Rulebook,
) -> Result<bool> {
    let [left, lo, hi, right] = obs.offsets_m;
    if obs.samples < 4
        || obs.blockfaces.contains(&0)
        || obs.blockfaces[0] == obs.blockfaces[3]
        || obs.blockfaces[1..3].iter().any(|&k| k == obs.blockfaces[0] || k == obs.blockfaces[3])
        || obs.offsets_m.iter().any(|x| !x.is_finite())
        || left >= 0.
        || right <= 0.
        || !(left < lo && lo < hi && hi < right)
        || (right - left - width_m).abs() > 0.005
        || road.level_id != 0
        || road.oneway != SourceOneway::Both
        || road.divided_median_m <= 0.
        || road.railway.is_some()
        || section.tapers.iter().any(|t| t.kind != TaperKind::WidthChange || t.is_bulbout)
        || section.walk_tapers.iter().any(|t| t.is_bulbout)
        || section.strips.iter().filter(|s| s.kind == StripKind::Median).count() != 1
    {
        return Ok(false);
    }
    let lane_floor = rb.vehicle_width_max()?.max(crate::validate::BUS_MIN_LANE_M);
    if let Some(row) = &obs.median_parking {
        anyhow::ensure!(obs.curb_reserve.is_none(),"conflicting median uses");
        parking::reserve(section, road, obs, row, lane_floor, rb)?;
    } else if obs.curb_reserve.is_some() {
        parking::continuation(section,obs,lane_floor,rb)?;
    }
    let mut inside: Vec<_> = section.strips.iter_mut()
        .filter(|s| s.kind.is_carriageway()).collect();
    inside.sort_by(|a,b| a.u_lo.total_cmp(&b.u_lo));
    let Some(center) = inside.iter().position(|s| s.kind == StripKind::Median) else {
        return Ok(false);
    };
    let (left_half, right_half) = inside.split_at_mut(center);
    let (divider, right_half) = right_half.split_first_mut().unwrap();
    divider.u_lo = lo;
    divider.u_hi = hi;
    for (carriage, start, end) in [(left_half, left, lo), (right_half, hi, right)] {
        let fixed = carriage.iter().filter(|s| !s.kind.is_drivable_motor_lane())
            .map(|s| s.width()).sum::<f64>();
        let lanes = carriage.iter().filter(|s| s.kind.is_drivable_motor_lane()).count();
        if lanes == 0 { return Ok(false); }
        let width = (end - start - fixed) / lanes as f64;
        if width < lane_floor { return Ok(false); }
        let mut u = start;
        for s in carriage {
            let w = if s.kind.is_drivable_motor_lane() { width } else { s.width() };
            s.u_lo = u;
            u += w;
            s.u_hi = u;
        }
    }
    // Ordinary joint tapers are solved again after the intersection trims
    // are known. A different section invalidates the old offsets.
    section.tapers.clear();
    section.walk_tapers.clear();
    section.strip_warps.clear();
    section.repack_strips();
    let shift = (right + left) * 0.5;
    for s in &mut section.strips {
        s.u_lo += shift;
        s.u_hi += shift;
    }
    section.carriage_left_m = -left;
    section.carriage_right_m = right;
    Ok(true)
}
