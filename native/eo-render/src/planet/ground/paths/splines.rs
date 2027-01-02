//! Interpolate measured, smoothly turning runs in the package frame. The
//! existing capsule rasterizer and ray lookup consume the same bounded chords.
//! No points are extrapolated past a path end or across a survey gap.
use super::{MAX_SEGMENTS, Paths, SurveyedPath};
use glam::DVec2;
use serde_json::{Value, json};

#[derive(Default)]
pub(super) struct Report {
    requested: Option<bool>,
    fallback: Option<&'static str>,
    spans: Vec<Span>,
}

struct Span {
    way: u64,
    segment: u16,
    first: u16,
    count: u16,
    finish: usize,
    bezier: [DVec2; 4],
}

impl Report {
    pub(super) fn bytes(&self) -> usize {
        self.spans.capacity() * size_of::<Span>()
    }

    pub(super) fn status(&self, bound: [i32; 4]) -> Value {
        let ready = self.spans.iter().filter(|s| bound[s.finish] >= 0).count();
        let reason = self
            .fallback
            .or_else(|| (ready < self.spans.len()).then_some("finish layer unavailable"));
        json!({
            "requested": self.requested, "active": ready > 0, "bound_spans": ready,
            "spans": self.spans.len(), "fallback_reason": reason,
            "chords": self.spans.iter().map(|s| usize::from(s.count)).sum::<usize>(),
            "scope": "On-grade survey curves with a bound finish. Camera selection and visible pixels are separate."
        })
    }

    // Path keys and cooked chords are already in source order. Recover
    // the original segment even on a straight stretch after a curve.
    fn source(&self, way: u64, chord: u16) -> (u16, Option<&Span>) {
        let i = self
            .spans
            .partition_point(|s| (s.way, s.first) <= (way, chord));
        let Some(span) = self.spans[..i].last().filter(|s| s.way == way) else {
            return (chord, None);
        };
        let offset = chord - span.first;
        if offset < span.count {
            (span.segment, Some(span))
        } else {
            (span.segment + 1 + (offset - span.count), None)
        }
    }

    pub(super) fn sample(&self, way: u64, chord: u16) -> (u16, Option<Value>) {
        let (segment, span) = self.source(way, chord);
        (
            segment,
            span.map(|s| {
                json!({
                    "control_xz_m": s.bezier.map(|p| p.to_array()),
                    "chord": chord - s.first, "chords": s.count, "scan": super::SCANS[s.finish]
                })
            }),
        )
    }

    pub(super) fn curved(&self, way: u64, chord: u16) -> bool {
        self.source(way, chord).1.is_some()
    }
}

// Match the existing stroke admission floor. A single turn, a reversal,
// an abrupt corner or an unresolved leg must remain a surveyed corner.
const MIN_LEG: f64 = 0.01;

fn turn(points: &[DVec2], i: usize) -> Option<f64> {
    let before = points[i] - points[i.checked_sub(1)?];
    let after = *points.get(i + 1)? - points[i];
    let short = before.length().min(after.length());
    if short < MIN_LEG {
        return None;
    }
    let (a, b) = (before.normalize(), after.normalize());
    let sine = a.perp_dot(b);
    (a.dot(b) >= std::f64::consts::FRAC_PI_8.cos() && short * sine.abs() >= MIN_LEG).then_some(sine)
}

fn handle(points: &[DVec2], i: usize, width: f64) -> Option<DVec2> {
    let sign = turn(points, i)?;
    if ![i - 1, i + 1]
        .into_iter()
        .any(|j| turn(points, j).is_some_and(|s| s * sign > 0.))
    {
        return None;
    }
    let a = points[i] - points[i - 1];
    let b = points[i + 1] - points[i];
    let tangent = (a.normalize() + b.normalize()).normalize();
    // Equal incoming and outgoing handles give the same derivative at
    // a shared knot. Keep both in the first third of their own leg and
    // inside one eighth of the width. The convex hull bounds the curve.
    let across = tangent.perp_dot(a.normalize()).abs();
    let length = (a.length().min(b.length()) / 3.).min(width / (8. * across));
    Some(tangent * length)
}

fn eval([a, b, c, d]: [DVec2; 4], t: f64) -> (DVec2, DVec2) {
    // Point and one third of its derivative, in survey metres.
    let u = 1. - t;
    let left = a * (u * u) + b * (2. * u * t) + c * (t * t);
    let right = b * (u * u) + c * (2. * u * t) + d * (t * t);
    (left * u + right * t, right - left)
}

fn chords(curve: [DVec2; 4], width: f64) -> Option<usize> {
    // Test both interior controls of each subcurve against its chord.
    // The entire subcurve then lies inside that capsule, including
    // off-centre extrema. The same dyadic intervals identify camera spans.
    let tolerance = MIN_LEG.min(width / 64.);
    [1, 2, 4, 8, 16, 32].into_iter().find(|&count| {
        let dt = 1. / count as f64;
        (0..count).all(|j| {
            let (a, first) = eval(curve, j as f64 * dt);
            let (b, last) = eval(curve, (j + 1) as f64 * dt);
            let delta = b - a;
            let len = delta.length_squared();
            // The admitted float chord must also survive Paths::pack's
            // degenerate-stroke rejection after rounding in the survey frame.
            (b.as_vec2() - a.as_vec2()).length_squared() >= 0.0001
                && len >= MIN_LEG * MIN_LEG
                && [a + first * dt, b - last * dt].into_iter().all(|p| {
                    let t = ((p - a).dot(delta) / len).clamp(0., 1.);
                    p.distance(a + delta * t) <= tolerance
                })
        })
    })
}

fn expand(paths: &[SurveyedPath<'_>]) -> Option<(Vec<Vec<[f64; 2]>>, Vec<Span>)> {
    if paths.len() > MAX_SEGMENTS {
        return None;
    }
    let mut room = MAX_SEGMENTS;
    let mut rows = Vec::with_capacity(paths.len());
    let mut spans = Vec::new();
    for path in paths {
        let width = path.width_m;
        if path.points.len() < 2 || !(0.1..=32.).contains(&width) {
            return None;
        }
        room = room.checked_sub(path.points.len() - 1)?;
        let points: Vec<_> = path.points.iter().copied().map(DVec2::from_array).collect();
        if points
            .iter()
            .any(|p| !p.is_finite() || p.abs().max_element() > 4096.)
        {
            return None;
        }
        let mut row = vec![path.points[0]];
        let mut incoming = None;
        for (i, pair) in points.windows(2).enumerate() {
            let outgoing = handle(&points, i + 1, width);
            if incoming.is_some() || outgoing.is_some() {
                let (a, b) = (pair[0], pair[1]);
                let line = (b - a) / 3.;
                let bezier = [
                    a,
                    a + incoming.unwrap_or(line),
                    b - outgoing.unwrap_or(line),
                    b,
                ];
                let count = chords(bezier, width)?;
                if count > 1 {
                    room = room.checked_sub(count - 1)?;
                    spans.push(Span {
                        way: path.key,
                        segment: i as u16,
                        first: (row.len() - 1) as u16,
                        count: count as u16,
                        finish: path.finish as usize,
                        bezier,
                    });
                    for j in 1..count {
                        row.push(eval(bezier, j as f64 / count as f64).0.to_array());
                    }
                }
            }
            row.push(path.points[i + 1]);
            incoming = outgoing;
        }
        rows.push(row);
    }
    Some((rows, spans))
}

pub(super) fn cook(
    paths: &[SurveyedPath<'_>],
    requested: Option<bool>,
    pack: impl Fn(&[SurveyedPath<'_>]) -> Option<Paths>,
    complete: impl Fn(&Paths) -> bool,
) -> Option<Paths> {
    // Do not displace an existing path, asphalt ring, parking area or
    // exclusion. On any grid or reference overflow pack the original input.
    let fallback = match requested {
        None => "setting unavailable",
        Some(false) => "straight chords selected",
        Some(true) => match expand(paths) {
            None => "unsupported curve or segment limit",
            Some((_, spans)) if spans.is_empty() => "no smooth surveyed run",
            Some((rows, spans)) => {
                let smooth: Vec<_> = paths
                    .iter()
                    .zip(&rows)
                    .map(|(p, points)| SurveyedPath {
                        key: p.key,
                        width_m: p.width_m,
                        finish: p.finish,
                        points,
                    })
                    .collect();
                if let Some(mut grid) = pack(&smooth).filter(|g| complete(g)) {
                    grid.splines = Report {
                        requested,
                        spans,
                        fallback: None,
                    };
                    return Some(grid);
                }
                "curve grid capacity or incomplete support"
            }
        },
    };
    let mut grid = pack(paths)?;
    grid.splines.requested = requested;
    grid.splines.fallback = Some(fallback);
    Some(grid)
}

#[cfg(test)]
mod tests {
    use super::super::{MAX_PER_CELL, PathFinish, SIDE, Stroke};
    use super::*;
    use eo_data::planet::{GeoPos, LocalFrame};

    fn path(key: u64, points: &[[f64; 2]]) -> SurveyedPath<'_> {
        SurveyedPath {
            key,
            points,
            width_m: 2.,
            finish: PathFinish::Gravel,
        }
    }

    fn pack(lines: &[SurveyedPath<'_>]) -> Option<Paths> {
        let frame = LocalFrame::at(GeoPos::new(0., 179.999, 0.).unwrap());
        Paths::with_areas(frame, frame, lines, &[])
    }

    #[test]
    fn nanite_surveyed_spline_table_hits_knots_at_width_and_preserves_corners() {
        let points = [[0., 0.], [10., 0.], [20., 2.], [30., 6.], [30., 16.]];
        let inputs = [path(51, &points)];
        let direct = pack(&inputs).unwrap();
        let original = cook(&inputs, Some(false), pack, |_| true).unwrap();
        assert_eq!(original.bytes, direct.bytes);
        assert_eq!(original.splines.status([0; 4])["active"], false);
        let curved = cook(&inputs, Some(true), pack, |_| true).unwrap();
        assert_eq!(curved.ways, direct.ways);
        assert_ne!(curved.bytes, direct.bytes);
        assert_eq!(curved.splines.spans.len(), 3);
        assert_eq!(curved.splines.status([0, 1, 2, -1])["active"], false);
        assert_eq!(curved.splines.status([-1, -1, -1, 3])["bound_spans"], 3);
        let mut last = DVec2::ZERO;
        let mut worst = 0f64;
        for ctrl in &curved.controls {
            let offset = 48 + ctrl.cell as usize * 8;
            let start = u32::from_le_bytes(curved.bytes[offset..offset + 4].try_into().unwrap());
            let index = start as usize + ctrl.row as usize;
            let start = 48 + SIDE * SIDE * 8 + index * size_of::<Stroke>();
            let stroke: Stroke =
                bytemuck::pod_read_unaligned(&curved.bytes[start..start + size_of::<Stroke>()]);
            let [x, y, u, v] = stroke.ends.map(f64::from);
            let a = DVec2::new(x, y);
            let b = a + DVec2::new(u, v);
            assert!(last.distance(a) < 1e-5);
            assert_eq!(stroke.data[0], 1.);
            assert_eq!(stroke.data[2], PathFinish::Gravel as u32 as f32);
            let (segment, span) = curved.splines.source(51, ctrl.segment);
            let from = DVec2::from_array(points[segment as usize]);
            let to = DVec2::from_array(points[segment as usize + 1]);
            if let Some(s) = span {
                assert_eq!([s.bezier[0], s.bezier[3]], [from, to]);
                let chord = f64::from(ctrl.segment - s.first);
                for step in 0..=8 {
                    let t = (chord + f64::from(step) / 8.) / f64::from(s.count);
                    let p = eval(s.bezier, t).0;
                    let gap = (p - a).perp_dot((b - a).normalize()).abs();
                    assert!(gap <= MIN_LEG + 1e-5);
                    let drift = (p - from).perp_dot((to - from).normalize()).abs();
                    assert!(drift <= inputs[0].width_m / 8.);
                    worst = worst.max(drift);
                }
            } else {
                assert_eq!(segment, 3, "source segment after several curves");
                assert_eq!((a, b), (from, to), "right angle kept");
            }
            last = b;
        }
        assert!(worst > MIN_LEG);
        assert_eq!(last, DVec2::new(30., 16.));
    }

    #[test]
    fn nanite_surveyed_spline_capacity_or_discontinuity_keeps_original_grid() {
        let small = [[0., 0.], [1., 0.], [2., 0.2], [3., 0.6]];
        let crowded: Vec<_> = (0..MAX_PER_CELL / 3)
            .map(|i| path(i as u64 + 1, &small))
            .collect();
        let direct = pack(&crowded).unwrap();
        let fallback = cook(&crowded, Some(true), pack, |_| true).unwrap();
        assert_eq!(fallback.bytes, direct.bytes);
        assert!(fallback.splines.spans.is_empty());
        assert_eq!(
            fallback.splines.fallback,
            Some("curve grid capacity or incomplete support")
        );
        let gap = [[0., 0.], [10., 0.], [10., 0.0001], [20., 2.], [30., 6.]];
        let inputs = [path(1, &gap), path(2, &[[30., 6.], [40., 12.]])];
        let grid = cook(&inputs, Some(true), pack, |_| true).unwrap();
        assert_eq!(grid.bytes, pack(&inputs).unwrap().bytes);
        assert!(grid.splines.spans.is_empty());
        let incomplete = cook(&[path(1, &small)], Some(true), pack, |_| false).unwrap();
        assert_eq!(incomplete.bytes, pack(&[path(1, &small)]).unwrap().bytes);
        assert_eq!(incomplete.splines.status([0; 4])["active"], false);
    }
}
