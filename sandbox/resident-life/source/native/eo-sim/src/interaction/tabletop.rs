//! Register the actual slab at a seat. The contact is optional and independent
//! of orders or meals. A free hand may rest on a thigh only with known clearance.
use super::{Slot, SlotId, fixture};
use crate::{life::LifeSim, venues::VenueId};
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableTarget {
    pub center: [f32; 3],
    pub radius: f32,
    pub underside: f32,
    pub top: f32,
}
impl TableTarget {
    pub fn valid(&self) -> bool {
        self.center.iter().all(|x| x.is_finite())
            && self.underside.is_finite()
            && self.top.is_finite()
            && (0.18..=2.5).contains(&self.radius)
            && (0.005..=0.35).contains(&(self.top - self.underside))
            && (self.underside..=self.top).contains(&self.center[1])
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Slab {
    center: [f64; 2],
    radius: f32,
    underside: f32,
    top: f32,
}
impl Slab {
    pub(super) fn local(self, origin: [f64; 2]) -> Option<TableTarget> {
        let local = TableTarget {
            center: [
                (self.center[0] - origin[0]) as f32,
                (self.underside + self.top) * 0.5,
                (self.center[1] - origin[1]) as f32,
            ],
            radius: self.radius,
            underside: self.underside,
            top: self.top,
        };
        local.valid().then_some(local)
    }
}
impl LifeSim {
    /// World-space XZ center and world-space surface heights. Refuse a mismatched
    /// chair, an unloaded venue or a duplicate. Register each chair separately.
    pub fn register_round_table(
        &mut self,
        venue: VenueId,
        seat: SlotId,
        center: [f64; 2],
        radius: f32,
        underside: f32,
        top: f32,
    ) -> Result<()> {
        let room = self.venues.get(venue).context("unknown table venue")?;
        let slot = room.slots.get(seat as usize).context("missing chair")?;
        let slab = Slab {
            center,
            radius,
            underside,
            top,
        };
        let dx = center[0] - slot.pos[0];
        let dz = center[1] - slot.pos[2];
        let d = dx.hypot(dz);
        let front = dx * slot.heading.sin() + dz * slot.heading.cos();
        ensure!(
            slot.id == seat
                && slot.kind == Slot::CafeSeat
                && slab.local(center).is_some()
                && (0.52..=1.3).contains(&(f64::from(underside) - room.floor_y))
                && (0.08..=0.85).contains(&(d - f64::from(radius)))
                && front >= 0.70 * d,
            "table slab does not match the chair"
        );
        let key = fixture(venue, seat);
        ensure!(
            !self.interactions.tabletops.contains_key(&key),
            "table already registered"
        );
        self.interactions.tabletops.insert(key, slab);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seated_slab_keeps_its_height_and_relative_horizontal_coordinates() {
        let slab = Slab {
            center: [100_104., -3.8],
            radius: 0.54,
            underside: 0.672,
            top: 0.74,
        };
        let t = slab.local([100_000., 0.]).unwrap();
        assert_eq!(t.center, [104., 0.706, -3.8]);
        assert_eq!((t.underside, t.top), (0.672, 0.74));
        assert!(slab.local([f64::INFINITY, 0.]).is_none());
        assert!(
            !TableTarget {
                radius: f32::NAN,
                ..t
            }
            .valid()
        );
        assert!(!TableTarget { top: 0.66, ..t }.valid());
    }
    #[test]
    fn a_table_is_bound_only_to_an_existing_facing_chair() {
        let (_, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let room = life.venues.get(vid).unwrap();
        let seat = room
            .slots
            .iter()
            .find(|s| s.kind == Slot::CafeSeat)
            .unwrap();
        let id = seat.id;
        let pos = seat.pos;
        let floor = room.floor_y as f32;
        let (s, c) = seat.heading.sin_cos();
        let point = |d: f64| [pos[0] + d * s, pos[2] + d * c];
        let put = |l: &mut LifeSim, n, dir| {
            l.register_round_table(vid, n, point(dir), 0.54, floor + 0.672, floor + 0.74)
        };
        assert!(put(&mut life, id, -1.).is_err());
        assert!(put(&mut life, id, 0.35).is_err());
        assert!(put(&mut life, id, 1.08).is_ok());
        assert!(put(&mut life, id, 1.08).is_err());
        assert!(put(&mut life, SlotId::MAX, 1.08).is_err());
        assert_eq!(life.interactions.tabletops.len(), 1);
    }
}
