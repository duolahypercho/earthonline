//! The city block that holds a point: the smallest ring of streets around it, from the road map
//! alone, so a point names the same block after any rebuild. The ring runs along the streets'
//! centre lines: a street's near side belongs to the block it faces.
//!
//! It is here, not in eo-street, because every edit of that crate cooks the city's tiles again.

use eo_data::Road;
use eo_streetscape::geom2d::{P2, PlanarDcel, point_in_polygon, signed_area};

/// How far around the point the streets are read, metres; doubled while none enclose it, to the last.
const REACH_M: [f64; 5] = [200.0, 400.0, 800.0, 1600.0, 3200.0];
/// Two streets' ends this near meet.
const WELD_M: f64 = 0.5;

/// Whether a way bounds a block: a street on the ground, not a path, a service lane or a ramp
/// over or under the others.
fn bounds(r: &Road) -> bool {
    !r.bridge && !r.tunnel && r.layer == 0
        && matches!(r.highway.as_str(), "trunk" | "primary" | "secondary" | "tertiary" | "unclassified" | "residential" | "living_street" | "pedestrian")
}

/// The streets that bound blocks, for [`find`].
pub struct Streets(Vec<Vec<P2>>);

impl Streets {
    pub fn new(roads: &[Road]) -> Self {
        Self(roads.iter().filter(|r| bounds(r)).map(|r| r.points64.clone()).filter(|p| p.len() > 1).collect())
    }

    /// The block's outline around `at`, on the roads' own plan. None where no streets enclose it.
    pub fn block(&self, at: P2) -> Option<Vec<P2>> {
        REACH_M.iter().find_map(|&reach| {
            let near = |a: P2, b: P2| (0..2).all(|k| a[k].min(b[k]) <= at[k] + reach && a[k].max(b[k]) >= at[k] - reach);
            let segments: Vec<(P2, P2)> = self.0.iter().flat_map(|p| p.windows(2).map(|w| (w[0], w[1]))).filter(|&(a, b)| near(a, b)).collect();
            let faces = PlanarDcel::from_segments(&segments, WELD_M).extract_bounded_faces(1.0, f64::MAX);
            faces.into_iter().filter(|f| point_in_polygon(at, f)).min_by(|a, b| signed_area(a).total_cmp(&signed_area(b)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn road(highway: &str, layer: i32, points: &[P2]) -> Road {
        Road {
            id: String::new(),
            name: String::new(),
            highway: highway.into(),
            lanes: 2,
            maxspeed: String::new(),
            bridge: layer > 0,
            tunnel: layer < 0,
            layer,
            points: points.iter().map(|p| [p[0] as f32, p[1] as f32]).collect(),
            points64: points.to_vec(),
        }
    }

    /// Four streets a side, 100 by 60 m blocks, with a path, a dead end and a viaduct across one.
    fn grid() -> Vec<Road> {
        let mut out = vec![];
        for i in 0..4 {
            let (x, z) = (f64::from(i) * 100.0, f64::from(i) * 60.0);
            out.push(road("residential", 0, &[[x, -10.0], [x, 190.0]]));
            out.push(road("tertiary", 0, &[[-10.0, z], [310.0, z]]));
        }
        out.push(road("footway", 0, &[[150.0, 60.0], [150.0, 120.0]]));
        out.push(road("residential", 0, &[[100.0, 90.0], [130.0, 90.0]]));
        out.push(road("primary", 1, &[[-10.0, 100.0], [310.0, 100.0]]));
        out
    }

    #[test]
    fn a_point_names_the_streets_around_it_whatever_the_list_order() {
        let mut roads = grid();
        let ring = Streets::new(&roads).block([170.0, 80.0]).unwrap();
        assert!((signed_area(&ring) - 6000.0).abs() < 1.0, "{ring:?}");
        for corner in [[100.0, 60.0], [200.0, 60.0], [200.0, 120.0], [100.0, 120.0]] {
            assert!(ring.iter().any(|p| (p[0] - corner[0]).hypot(p[1] - corner[1]) < 1.0), "{corner:?} in {ring:?}");
        }
        roads.reverse();
        let again = Streets::new(&roads).block([110.0, 115.0]).unwrap();
        assert!((signed_area(&again) - signed_area(&ring)).abs() < 1.0 && point_in_polygon([170.0, 80.0], &again));
        assert!(!point_in_polygon([210.0, 80.0], &again), "across the street is another block");
        assert!(Streets::new(&roads).block([1000.0, 80.0]).is_none(), "no streets around it");
    }
}
