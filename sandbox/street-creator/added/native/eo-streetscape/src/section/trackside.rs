//! Curb-to-curb surveys can include a much wider transit right of way than
//! the mapped traffic lanes alone. Keep the two measurements independent.
use super::*;
use crate::geom2d::{
    add, arc_lengths, project_point_to_polyline, right_normal, sample_polyline, scale,
};
use crate::ingest::{ObservedSection, SourceRailTrack};

pub(super) fn fit(
    section: &mut CorridorSection,
    road: &Corridor,
    profile: &ObservedSection,
    rails: &[SourceRailTrack],
    transit_width: f64,
) -> bool {
    let Some(obs) = &profile.trackside else {
        return false;
    };
    let direction = match road.oneway {
        SourceOneway::Forward => 1,
        SourceOneway::Reverse => -1,
        SourceOneway::Both => return false,
    };
    let right = obs.axis_m > 0.0;
    if ![obs.left_m, obs.right_m, obs.axis_m]
        .iter()
        .all(|x| x.is_finite())
        || obs.left_m <= 0.
        || obs.right_m <= 0.
        || (obs.left_m + obs.right_m - profile.width_m).abs() > 0.05
        || obs.track_ids.is_empty()
        || obs.samples < 4
        || obs.samples > profile.samples
        || (obs.samples as f64) < 0.65 * profile.samples as f64
        || road.level_id != 0
        || road.points.len() < 2
        || road.railway.is_some()
        || !section.walk_tapers.is_empty()
        || !section.strip_warps.is_empty()
        || section.strips.iter().any(|s| {
            matches!(s.kind, StripKind::Tramway | StripKind::TransitPlatform)
                || (s.kind == StripKind::Parking && (s.center_u() > 0.) == right)
        })
    {
        return false;
    }
    // A curb loading policy or a crossing alone does not establish a trackway.
    // Reject stale/grade-separated rails even if a caller reuses a survey.
    let tracks = rails
        .iter()
        .filter(|r| {
            r.level_id == 0
                && obs.track_ids.contains(&r.id)
                && matches!(r.railway, RailwayKind::LightRail | RailwayKind::Tram)
        })
        .collect::<Vec<_>>();
    if tracks.len() != obs.track_ids.len() {
        return false;
    }
    let stations = arc_lengths(&road.points);
    let len = *stations.last().unwrap();
    let aligned = (1..10)
        .filter(|i| {
            let (p, t) = sample_polyline(&road.points, &stations, len * *i as f64 / 10.0);
            let pt = add(p, scale(right_normal(t), obs.axis_m));
            tracks.iter().any(|r| {
                project_point_to_polyline(pt, &r.points).is_some_and(|(_, _, d, _)| d <= 0.5)
            })
        })
        .count();
    if aligned < 6 {
        return false;
    }

    let mut inside: Vec<_> = section
        .strips
        .iter()
        .filter(|s| s.kind.is_carriageway())
        .cloned()
        .collect();
    inside.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));
    let edge = if right { inside.last() } else { inside.first() };
    let Some(edge) = edge.filter(|s| s.kind == StripKind::Gutter) else {
        return false;
    };
    let total = inside.iter().map(StripSpec::width).sum::<f64>();
    let begin = if right {
        -obs.left_m + total - edge.width()
    } else {
        -obs.left_m + edge.width()
    };
    let end = begin + profile.width_m - total;
    let a = obs.axis_m - transit_width * 0.5;
    let b = obs.axis_m + transit_width * 0.5;
    if a < begin || b > end {
        return false;
    }
    let insert = if right { inside.len() - 1 } else { 1 };
    let strips = [
        (StripKind::TransitClearance, begin, a),
        (StripKind::Tramway, a, b),
        (StripKind::TransitClearance, b, end),
    ]
    .into_iter()
    .filter(|(_, a, b)| b > a)
    .map(|(kind, u_lo, u_hi)| {
        let track = kind == StripKind::Tramway;
        StripSpec {
            ordinal: 0,
            kind,
            u_lo,
            u_hi,
            direction: if track { direction } else { 0 },
            role: track.then_some(LaneRole::TramOnly),
            parking_hint: ParkingSideHint::None,
            parking_back_in: false,
        }
    });
    inside.splice(insert..insert, strips);
    let mut u = -profile.width_m * 0.5;
    for s in &mut inside {
        let w = s.width();
        s.u_lo = u;
        u += w;
        s.u_hi = u;
    }
    section.strips.retain(|s| !s.kind.is_carriageway());
    section.strips.extend(inside);
    section.repack_strips();
    let shift = 0.5 * (obs.right_m - obs.left_m);
    for s in &mut section.strips {
        s.u_lo += shift;
        s.u_hi += shift;
    }
    section.carriage_left_m -= shift;
    section.carriage_right_m += shift;
    true
}
