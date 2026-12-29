//! Explicit side entrances. A fitted walk adds real paving to the street
//! surface, so road rendering and resident foot probes use the same faces.
use crate::{Layer, StreetWorld, TileMesh, doorway::DoorwayCuts, tile_key};
use eo_data::places::DoorAnchor;

#[derive(Debug)]
pub struct Passage {
    tile: (i32, i32),
    slabs: Vec<[[f64; 3]; 4]>,
}

impl Passage {
    pub(crate) fn draw(&self, key: (i32, i32), mesh: &mut TileMesh) {
        if key != self.tile {
            return;
        }
        for &quad in &self.slabs {
            mesh.quad(Layer::Sidewalk, quad, [[167, 161, 149]; 4], None);
        }
    }
    pub fn slabs(&self) -> &[[[f64; 3]; 4]] {
        &self.slabs
    }
}

impl StreetWorld {
    /// Install only for a known open entrance, on the right when looking
    /// out of the building. Never infer an entrance from a blank wall.
    /// Returns the actual geometry for the caller's site inspection.
    pub fn fit_side_passage<'a>(
        &self,
        door: DoorAnchor,
        run: f64,
        floor: f64,
        into: &'a mut DoorwayCuts,
    ) -> Result<&'a Passage, &'static str> {
        let [x, z] = door.pos;
        let [nx, nz] = door.normal;
        if !x.is_finite()
            || !z.is_finite()
            || !(0.999..=1.001).contains(&nx.hypot(nz))
            || !(2.0..=6.0).contains(&run)
            || !floor.is_finite()
        {
            return Err("invalid entrance");
        }
        let p = |d: f64, t: f64| [x + d * nx + t * nz, z + d * nz - t * nx];
        let tile = tile_key(x, z);
        for t in [-0.67, 0., 0.67] {
            let [u, v] = p(-0.05, t);
            if !self.buildings.contains(u, v) {
                return Err("door not in wall");
            }
        }
        // An exterior slab supported by the building plinth is suitable
        // here only if the existing walk meets it across its full width.
        let joint = |d| {
            let [u, v] = p(d, run);
            if !matches!(self.paved_layer_at(u, v), Some(Layer::Sidewalk)) {
                return Err("no receiving sidewalk");
            }
            let h = self.walker_surface_at(u, v);
            if !h.is_finite() || (h - floor).abs() > 0.045 {
                return Err("mismatched sidewalk grade");
            }
            Ok(h)
        };
        let edge = |t: f64| 0.001 + 0.039 * ((t - 3.7) / 0.3).clamp(0., 1.);
        let n = ((run + 0.68) / 0.05).ceil() as usize;
        for i in 0..=n {
            let t = -0.68 + (run + 0.68) * i as f64 / n as f64;
            for j in 0..=27 {
                let d = edge(t) + (1.36 - edge(t)) * f64::from(j) / 27.;
                let [u, v] = p(d, t);
                if tile_key(u, v) != tile || self.buildings.contains(u, v) {
                    return Err("passage leaves tile or intersects building");
                }
                if matches!(
                    self.paved_layer_at(u, v),
                    Some(Layer::CurbFace | Layer::Carriageway | Layer::Marking | Layer::CurbTop)
                ) {
                    return Err("passage intercepts road");
                }
                let height = self.walker_surface_at(u, v);
                if !height.is_finite() || !(-0.65..=0.055).contains(&(height - floor)) {
                    return Err("site outside plinth height range");
                }
            }
        }
        let mut slabs = Vec::new();
        let at = |d, t, y| {
            let [a, b] = p(d, t);
            [a, y, b]
        };
        let mut last = -0.68;
        for next in [0.68, 3.70_f64.min(run), 4.0_f64.min(run), run] {
            if next <= last {
                continue;
            }
            let left = edge(next);
            let (l, r) = if next == run {
                (joint(left)?, joint(1.36)?)
            } else {
                (floor, floor)
            };
            slabs.push([
                at(edge(last), last, floor),
                at(1.36, last, floor),
                at(1.36, next, r),
                at(left, next, l),
            ]);
            last = next;
        }
        // Return the threshold through the open jamb to the room floor.
        slabs.push([
            at(-0.90, -0.68, floor),
            at(0.001, -0.68, floor),
            at(0.001, 0.68, floor),
            at(-0.90, 0.68, floor),
        ]);
        into.passages.push(Passage { tile, slabs });
        Ok(into.passages.last().unwrap())
    }
}
