//! Reconcile a surveyed pair of ordinary curb faces with a full street section.
//! A parking policy describes legal use along a curb, not an extra band of
//! asphalt beyond that curb. Keep turn lanes and travel directions intact.
use super::*;
use crate::ingest::{ObservedCurbSpan, ObservedSection};

pub(super) fn fit(
    sec: &mut CorridorSection,
    profile: &ObservedSection,
    side: &ObservedCurbSpan,
    rb: &Rulebook,
    max_lane: f64,
) -> Result<bool> {
    let [left, right] = side.offsets_m;
    let width = right - left;
    if !left.is_finite()
        || !right.is_finite()
        || left >= 0.
        || right <= 0.
        || (profile.width_m - width).abs() > 1e-5
        || side.curb_ids.contains(&0)
        || side.curb_ids[0] == side.curb_ids[1]
        || side.parking_samples.iter().any(|&n| n > profile.samples)
        || !sec.strip_warps.is_empty()
        || sec
            .tapers
            .iter()
            .any(|t| t.kind != TaperKind::WidthChange || t.is_bulbout)
        || sec.strips.iter().any(|s| match s.kind {
            StripKind::Travel
            | StripKind::TurnOnly
            | StripKind::TwoWayLeftTurn
            | StripKind::Gutter => false,
            StripKind::Parking => !matches!(
                s.parking_hint,
                ParkingSideHint::None | ParkingSideHint::Parallel | ParkingSideHint::LoadingZone
            ),
            _ => s.kind.is_carriageway(),
        })
    {
        return Ok(false);
    }
    let mut through: Vec<_> = sec
        .strips
        .iter()
        .filter(|s| s.kind.is_drivable_motor_lane())
        .cloned()
        .collect();
    through.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));
    let n = through.len() as f64;
    if n < 2. {
        return Ok(false);
    }
    let min = rb.vehicle_width_max()?.max(crate::validate::BUS_MIN_LANE_M);
    let bay = rb.parking_parallel_width()?;
    let gutter = rb.gutter_width()?;
    let nominal = through
        .iter()
        .map(StripSpec::width)
        .sum::<f64>()
        .clamp(n * min, n * max_lane);
    let hint = |i: usize| {
        let current = sec
            .strips
            .iter()
            .find(|s| s.kind == StripKind::Parking && (s.center_u() > 0.) == (i > 0))
            .map_or(ParkingSideHint::None, |s| s.parking_hint);
        match (profile.parking[i], current) {
            (Some(false), _) => ParkingSideHint::None,
            (Some(true), ParkingSideHint::None) => ParkingSideHint::Parallel,
            _ => current,
        }
    };
    let mut uses = [hint(0), hint(1)];
    if width - 2. * gutter < n * min || bay <= gutter {
        return Ok(false);
    }
    // An ordinary curb can allow loading at some stations and still lack
    // enough room for a continuous row of bays along both sides. Assign
    // the row to the side supported by more measured loading/parking rays.
    let priority = |i: usize| {
        (
            side.parking_samples[i],
            profile.parking[i] == Some(true),
            if i == 0 { -left } else { right },
        )
    };
    let count =
        |m: [ParkingSideHint; 2]| m.iter().filter(|&&s| s != ParkingSideHint::None).count() as f64;
    while width - 2. * gutter - count(uses) * (bay - gutter) < n * min {
        let i = if uses[1] == ParkingSideHint::None
            || (uses[0] != ParkingSideHint::None && priority(0) < priority(1))
        {
            0
        } else {
            1
        };
        uses[i] = ParkingSideHint::None;
    }
    let bays = count(uses);
    // Keep both drainage pans at their standard width. A parking row
    // measured from the curb includes the adjacent pan if space is tight.
    // The parking contract recovers the full bay from the two strips.
    let pans = gutter;
    let coast = width - 2. * gutter;
    let paved_bay = if bays > 0. {
        ((coast - nominal) / bays).clamp(bay - gutter, bay)
    } else {
        0.
    };
    let spare = coast - bays * paved_bay;
    let through_width = spare.min(n * (max_lane - 1e-7));
    let extra = (spare - through_width).max(0.);
    let lane = through_width / n;
    if lane < min - 1e-8 || extra > 2. * (bay + gutter) {
        return Ok(false);
    }
    let mut packed = vec![];
    let edge = |side: usize, dir: i8, inner: &mut Vec<StripSpec>| {
        let mut push = |kind, w, hint| {
            if w > 1e-6 {
                inner.push(StripSpec {
                    ordinal: 0,
                    kind,
                    role: None,
                    direction: dir,
                    u_lo: 0.,
                    u_hi: w,
                    parking_hint: hint,
                    parking_back_in: false,
                });
            }
        };
        let space = if uses[side] == ParkingSideHint::None {
            0.
        } else {
            paved_bay
        };
        if side == 0 {
            push(StripKind::Gutter, pans, ParkingSideHint::None);
        }
        // A clear kerb at a corner or a loading restriction is still paved.
        // A None hint is expressly non-parkable in the traffic contract.
        push(StripKind::Parking, space + extra / 2., uses[side]);
        if side == 1 {
            push(StripKind::Gutter, pans, ParkingSideHint::None);
        }
    };
    edge(0, through.first().unwrap().direction, &mut packed);
    for mut strip in through {
        strip.u_lo = 0.;
        strip.u_hi = lane;
        packed.push(strip);
    }
    edge(1, packed.last().unwrap().direction, &mut packed);
    let mut u = -width / 2.;
    for s in &mut packed {
        let width = s.width();
        s.u_lo = u;
        u += width;
        s.u_hi = u;
    }
    sec.strips.retain(|s| !s.kind.is_carriageway());
    sec.strips.extend(packed);
    sec.repack_strips();
    let shift = (right + left) / 2.;
    for s in &mut sec.strips {
        s.u_lo += shift;
        s.u_hi += shift;
    }
    sec.carriage_left_m -= shift;
    sec.carriage_right_m += shift;
    Ok(true)
}
