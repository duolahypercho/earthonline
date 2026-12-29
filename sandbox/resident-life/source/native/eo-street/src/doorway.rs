//! Optional near-mesh repair for a sidewalk strip protruding from a facade.
//! Build openings before installing them, using the same street as the door.
use crate::{Layer, StreetWorld, road_openings::RoadOpenings};
use eo_data::places::DoorAnchor;

/// Fresh per delivery, independent of tunnels and any active shop landings.
#[derive(Default, Debug)]
pub struct DoorwayCuts {
    pub(crate) passages: Vec<crate::passage::Passage>,
    walks: RoadOpenings,
    faces: RoadOpenings,
}

impl DoorwayCuts {
    pub(crate) fn apply(&self, mesh: &mut crate::TileMesh) {
        if self.walks.is_empty() || mesh.indices.is_empty() { return; }
        let (lo, hi) = mesh.bounds();
        if self.walks.intersects_bounds(lo, hi) {
            mesh.clip_faces(0, &self.walks, |l| l == Layer::Sidewalk);
        }
        if self.faces.intersects_bounds(lo, hi) {
            mesh.clip_faces(0, &self.faces, |l| l == Layer::CurbFace);
        }
    }
}

impl StreetWorld {
    /// Install only after streets and nearby entrances have been surveyed.
    /// Replacing cuts invalidates caches derived from the old mesh.
    pub fn set_doorway_cuts(&mut self, cuts: DoorwayCuts) {
        self.doorway_cuts = std::sync::Arc::new(cuts);
        self.paving_cache.clear();
        self.surface_cache.clear();
        self.mesh_cache.clear();
        self.drawn_cache.clear();
        self.overlay_cache.clear();
        self.streetscape_cache.clear();
        self.switchback_tile_candidates.lock().unwrap().clear();
    }

    /// Add a shallow clearance volume to the caller's pending openings.
    /// No floor is fabricated. Require an existing continuous lower walk
    /// beneath the overhang, a matching facade and a clear outer apron.
    /// The caller must install the openings before deriving pedestrian paths.
    pub fn doorway_overlap(&self, door: DoorAnchor, cuts: &mut DoorwayCuts) -> bool {
        let [x, z] = door.pos;
        let [nx, nz] = door.normal;
        if !x.is_finite() || !z.is_finite() || !(0.999..=1.001).contains(&nx.hypot(nz)) {
            return false;
        }
        let at = |d: f64, s: f64| [x + d * nx - s * nz, z + d * nz + s * nx];
        let [bx, bz] = at(-0.03, 0.);
        let Some(owner) = self.buildings.at(bx, bz) else { return false };
        let Some(top) = self.paved_at(x, z) else { return false };
        let lower = self.surface_at(x, z, Some(door.normal));
        if !(0.25..=1.2).contains(&(top - lower)) {
            return false;
        }
        let floor = |side| {
            let [a, b] = at(0.1, side);
            self.paved_at(a, b)
        };
        let (Some(left), Some(right)) = (floor(-0.6), floor(0.6)) else { return false };
        // Protect grade-separated walks. The upper strip must end right
        // outside the wall, across the entire width of this one opening.
        for i in -12..=12 {
            let side = i as f64 * 0.05;
            let mut previous = None;
            let mut ended = false;
            for d in [-0.05, -0.03, -0.01, 0., 0.001, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.12, 0.2, 0.3, 0.4] {
                let [a, b] = at(d, side);
                if (d < 0. && self.buildings.at(a, b) != Some(owner))
                    || (d > 0. && self.buildings.contains(a, b))
                {
                    return false;
                }
                let mut through = None;
                let mut high = false;
                for (y, layer) in self.paved_layers(a, b) {
                    if layer != Layer::Sidewalk || !y.is_finite() {
                        return false;
                    }
                    if (y - lower).abs() <= 0.11 {
                        if through.is_some_and(|old: f64| (old - y).abs() > 0.003) {
                            return false;
                        }
                        through = Some(y);
                    } else if (y - top).abs() <= 0.05 {
                        high = true;
                    } else {
                        return false;
                    }
                }
                let Some(y) = through else { return false };
                let plane = left + (right - left) * (side + 0.6) / 1.2;
                if !plane.is_finite() || (d <= 0.08 && (plane - y).abs() > 0.01) {
                    return false;
                }
                if previous.is_some_and(|prev: f64| (prev - y).abs() > 0.025)
                    || (high && (ended || d >= 0.08)) || (!high && d <= -0.01)
                {
                    return false;
                }
                previous = Some(y);
                ended |= !high;
            }
        }
        let cross = |d| [-0.60, 0.60].map(|s| {
            let [a, b] = at(d, s);
            [a, top, b]
        });
        // The +/- 6 cm elevation band cannot touch the lower street.
        cuts.walks.add(owner, cross(-0.05), cross(0.08), 0.06, 0.06);
        // Curb faces are not walkable, but can form a vertical wall under
        // a clipped sidewalk. Follow the verified lower cross slope to
        // within 1 cm. This volume applies only to the vertical face layer.
        let edge = |side, height| [-0.05, 0.08].map(|d| {
            let [a, b] = at(d, side);
            [a, height, b]
        });
        cuts.faces.add(owner, edge(-0.60, left), edge(0.60, right), 0.011, top - left.min(right) + 0.06);
        true
    }
}
