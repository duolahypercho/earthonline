//! Keep a complete walking strip between the two ends of a marked crossing.
//! A ramp can still be walked on its own centreline when the shortest
//! low-step line between both landings goes too close to the traffic.
use super::{P2, PlannedWalk, add, dist, normalize, scale, sub};

/// Restrict the chord to a single marked crossing. Bent and multi-stage
/// crossings have intermediate island waypoints which must be retained.
pub(super) fn align(walk: &mut PlannedWalk, ends: Option<[P2; 2]>) -> bool {
    let Some([start, end]) = ends else {
        return true;
    };
    let pts = &walk.waypoints_xy;
    let length = dist(start, end);
    let u = normalize(sub(end, start));
    let axis = |p: P2| (p[0] - start[0]) * u[0] + (p[1] - start[1]) * u[1];
    let lateral = |p: P2| (p[1] - start[1]) * u[0] - (p[0] - start[0]) * u[1];
    // Keep both edges of a 60 cm body's route inside the crosswalk.
    let limit = walk.crosswalk_width_m / 2. - 0.30;
    let mut entry = None;
    let mut exit = None;
    let mut s = 0.;
    for (i, pair) in pts.windows(2).enumerate() {
        let d = dist(pair[0], pair[1]);
        if s + d >= walk.crosswalk_start_s && s <= walk.crosswalk_end_s {
            let a = axis(pair[0]);
            let b = axis(pair[1]);
            if b > a {
                let at = |x| {
                    let t = (x - a) / (b - a);
                    (i, s + t * d, add(pair[0], scale(sub(pair[1], pair[0]), t)))
                };
                if a <= 0. && b > 0. {
                    entry = Some(at(0.));
                }
                if a < length && b >= length {
                    exit = Some(at(length));
                    break;
                }
            }
        }
        s += d;
    }
    let (Some((i, lo, p)), Some((j, hi, q))) = (entry, exit) else {
        return false;
    };
    if lo >= hi || i > j || lateral(p).abs() > limit || lateral(q).abs() > limit {
        return false;
    }
    if pts[i + 1..=j].iter().all(|&z| lateral(z).abs() <= limit) {
        return true;
    }
    // Keep the exact ramp edges and all off-street bends. The straight
    // line between the two corrected toes lies in this convex band.
    let mut chord = Vec::with_capacity(2);
    if dist(pts[i], p) > 1.0e-6 {
        chord.push(p);
    }
    if dist(pts[j + 1], q) > 1.0e-6 {
        chord.push(q);
    }
    walk.waypoints_xy.splice(i + 1..=j, chord);
    walk.crosswalk_end_s -= hi - lo - dist(p, q);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route() -> PlannedWalk {
        PlannedWalk {
            waypoints_xy: vec![
                [-4., -0.5],
                [-2., -0.5],
                [0., -0.5],
                [2., -0.9],
                [25., -0.9],
                [27., -0.5],
                [29., -0.5],
                [42., 0.],
            ],
            doorway_xy: [-4., -0.5],
            doorway_out_xy: [1., 0.],
            doorway_building_id: None,
            corner_s: 1.,
            crosswalk_start_s: 2.,
            crosswalk_end_s: 33.1,
            crosswalk_width_m: 1.829,
            crosswalk_length_m: 27.,
        }
    }

    #[test]
    fn connects_ramps_without_straying_along_the_outer_paint() {
        let mut w = route();
        let ends = Some([[0., 0.], [27., 0.]]);
        assert!(align(&mut w, ends));
        assert_eq!(
            w.waypoints_xy,
            [
                [-4., -0.5],
                [-2., -0.5],
                [0., -0.5],
                [27., -0.5],
                [29., -0.5],
                [42., 0.]
            ]
        );
        assert!(w.crosswalk_end_s < 33.1);
        let first = w.waypoints_xy.clone();
        assert!(align(&mut w, ends));
        assert_eq!(first, w.waypoints_xy);
        let mut bad = route();
        bad.waypoints_xy[2][1] = -0.89;
        assert!(!align(&mut bad, ends));
    }

    #[test]
    fn keeps_refuge_waypoints_and_existing_safe_paths() {
        let mut w = route();
        let pts = w.waypoints_xy.clone();
        assert!(align(&mut w, None));
        assert_eq!(pts, w.waypoints_xy);
        w.crosswalk_width_m = 3.;
        assert!(align(&mut w, Some([[0., 0.], [27., 0.]])));
        assert_eq!(pts, w.waypoints_xy);
    }
}
