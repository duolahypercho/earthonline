//! An open trail is an obstacle to paving, not an urban block perimeter.
//! Its adjoining real road edges retain their own exterior walk ribbons.
use crate::geom2d::{P2, dist, distance_to_ring_boundary};
use crate::network::Corridor;
use crate::paving_material::{PavingMaterial, parse_osm_surface};
use crate::section::CorridorSection;

pub(super) fn natural(c: &Corridor, section: &CorridorSection) -> bool {
    c.is_pedestrian_only()
        && !c.shared_plaza
        && !c.stairway
        && !section.has_kerb
        && matches!(
            c.surface
                .as_deref()
                .and_then(|s| parse_osm_surface(s, None)),
            Some(PavingMaterial::Gravel | PavingMaterial::Compacted)
        )
}

/// Count only shared edge length. A footpath touching the back of a
/// corner at a single point does not open up the surrounding block.
pub(super) fn abuts(face: &[P2], trail: &[P2], minimum: f64) -> bool {
    let mut shared = 0.;
    for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
        let d = dist(a, b);
        if d < 1e-5 {
            continue;
        }
        let on_edge = |t: f64| {
            let q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            distance_to_ring_boundary(q, trail) < 0.002
        };
        if on_edge(0.5) && on_edge(0.1) && on_edge(0.9) {
            shared += d;
            if shared >= minimum {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_flank_ignores_point_contacts_and_parallel_gaps() {
        let park = [[0., 0.], [8., 0.], [8., 6.], [0., 6.]];
        let path = [[8., 0.], [10., 0.], [10., 6.], [8., 6.], [8., 3.]];
        assert!(abuts(&park, &path, 1.2));
        assert!(abuts(&path, &park, 1.2));
        assert!(!abuts(&park, &path.map(|[x, z]| [x, z + 6.]), 1.2));
        assert!(!abuts(&park, &path.map(|[x, z]| [x + 0.20, z]), 1.2));
    }
}
