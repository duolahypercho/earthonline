//! Geography owns membership. Producers own resource and material identity,
//! local bounds (including animated excursions) and final placement. An
//! object crossing a cell retains its source-qualified identity.
use super::{Bounds, CellId, DETAIL_LEVEL, GeoPos, LocalFrame};
use std::sync::Arc;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ObjectId {
    pub source: Arc<str>,
    pub key: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Resource {
    pub family: Arc<str>,
    pub revision: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct Placement {
    pub object: ObjectId,
    pub resource: Resource,
    /// Surveyed position before placement adjustments, if any.
    pub survey: Option<GeoPos>,
    /// Final position, including any street/grade correction exactly once.
    pub anchor: GeoPos,
    /// Producer-supplied rotation and scale columns in anchor east/up/south.
    pub basis: [[f64; 3]; 3],
    pub local_bounds: Bounds,
}

pub struct Instance {
    pub translation: [f64; 3],
    pub basis: [[f64; 3]; 3],
    pub bounds: Bounds,
}

impl Placement {
    /// Only this leaf may emit the object. Overlap of motion bounds with
    /// other cells must not duplicate its placement.
    pub fn owner(&self) -> CellId {
        CellId::at(self.anchor, DETAIL_LEVEL).unwrap()
    }

    /// Recompute from the canonical anchor for each consuming frame,
    /// including the previous frame. No change to the producer's resource.
    pub fn in_frame(&self, frame: LocalFrame) -> Instance {
        let src = LocalFrame::at(self.anchor);
        let translation = frame.local(self.anchor.ecef());
        let basis = self.basis.map(|axis| src.rotate_into(frame, axis));
        let corners = (0..8).map(|mask| {
            let mut p = translation;
            for (i, axis) in basis.iter().enumerate() {
                let t = if mask & (1 << i) == 0 {
                    self.local_bounds.min[i]
                } else {
                    self.local_bounds.max[i]
                };
                for k in 0..3 {
                    p[k] += axis[k] * t;
                }
            }
            p
        });
        Instance {
            translation,
            basis,
            bounds: Bounds::from_points(corners).unwrap(),
        }
    }
}
