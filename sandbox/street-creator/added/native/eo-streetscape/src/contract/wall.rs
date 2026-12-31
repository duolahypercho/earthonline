//! A short paved lip terminating at a retaining wall is not a landing.
use crate::geom2d::{P2, add, normalize, project_point_to_polyline, scale, sub};
use crate::ingest::{BarrierKind, SourceBarrier};

pub(super) fn closed_landing(
    a: P2,
    b: P2,
    depth: f64,
    width: f64,
    barriers: &[SourceBarrier],
) -> bool {
    if barriers.is_empty() {
        return false;
    }
    [(a, b), (b, a)].into_iter().any(|(rim, other)| {
        let direction = normalize(sub(rim, other));
        let back = add(rim, scale(direction, depth));
        barriers
            .iter()
            .filter(|item| matches!(item.kind, BarrierKind::RetainingWall))
            .any(|item| {
                if item.points.len() < 2 {
                    return false;
                }
                let contact = |u: P2, line: &[P2]| {
                    project_point_to_polyline(u, line).is_some_and(|(_, _, d, _)| d <= width * 0.5)
                };
                contact(rim, &item.points)
                    || contact(back, &item.points)
                    || item.points.iter().any(|&p| contact(p, &[rim, back]))
                    || item.points.windows(2).any(|edge| {
                        let side = |p: P2, l: P2, r: P2| {
                            (p[0] - l[0]) * (r[1] - l[1]) - (p[1] - l[1]) * (r[0] - l[0])
                        };
                        side(edge[0], rim, back) * side(edge[1], rim, back) < 0.
                            && side(rim, edge[0], edge[1]) * side(back, edge[0], edge[1]) < 0.
                    })
            })
    })
}
/// Maximum height the available run can recover, generously allowing
/// another full curb reveal. Only used for a missing walk and no survey.
pub(super) fn bank_at_landing(
    a: P2,
    b: P2,
    depth: f64,
    rise: f64,
    slope: f64,
    terrain: &dyn crate::heights::ElevationSampler,
) -> bool {
    let datum = |p: P2| terrain.sample_street_datum(p[0], p[1]);
    [(a, b), (b, a)].into_iter().any(|(rim, other)| {
        let out = normalize(sub(rim, other));
        let base = datum(rim);
        let run = depth - rise / slope;
        [run, depth].into_iter().any(|d| {
            let h = datum(add(rim, scale(out, d)));
            (h - base).abs() > rise + slope * d
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn steep_bank_across_a_divided_street_cannot_take_an_unmapped_ramp() {
        struct Road(f64);
        impl crate::heights::ElevationSampler for Road {
            fn sample_ground(&self, x: f64, z: f64) -> f64 {
                (x - 5.).max(0.) * self.0 + z * 0.19
            }
        }
        let bay = |grade| bank_at_landing([0., 1.], [5., 1.], 3.2, 0.15, 0.075, &Road(grade));
        assert!(!bay(0.075));
        assert!(bay(0.61));
        assert!(bay(-0.61));
    }
    #[test]
    fn raised_median_stops_an_inferred_ramp_but_not_a_parallel_walk() {
        let wall = |points| SourceBarrier {
            id: "check".into(),
            kind: BarrierKind::RetainingWall,
            height_m: 0.,
            points,
        };
        let clips = |line| closed_landing([0., 0.], [6., 0.], 3.2, 1.22, &[wall(line)]);
        assert!(clips(vec![[-1.9, -6.], [-1.9, 4.]]));
        assert!(clips(vec![[8., 0.2], [8., 2.5]]));
        assert!(!clips(vec![[10., -2.], [10., 2.]]));
        assert!(!clips(vec![[6., 0.85], [12., 0.85]]));
    }
}
