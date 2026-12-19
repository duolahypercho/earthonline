//! Optional reliable cell entry message, orthogonal to the legacy SF
//! snapshot and prediction coordinates. Arrival is authoritative. Leaving
//! the old cell and applying the new membership is one ordered operation.
use crate::{bits::ByteReader, proto::msg};
pub use eo_assets::region::Package;
use eo_data::planet::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Visit {
    pub tick: u32,
    pub player: u32,
    pub cell: CellId,
    pub position: GeoPos,
    pub package: Option<[u8; 32]>,
}

impl Visit {
    pub fn at(tick: u32, player: u32, position: GeoPos, package: Option<&Package>) -> Self {
        Self {
            tick,
            player,
            cell: CellId::at(position, DETAIL_LEVEL).unwrap(),
            position,
            package: package.map(|p| p.revision),
        }
    }

    pub fn members(&self, local: Option<&Package>) -> Option<Vec<ObjectId>> {
        match (self.package, local) {
            (None, _) => Some(Vec::new()),
            (Some(rev), Some(p)) if rev == p.revision => {
                Some(p.members(self.cell).cloned().collect())
            }
            _ => None, // missing or mismatched packages cannot spawn objects
        }
    }

    pub fn write(&self) -> Vec<u8> {
        let mut b = vec![msg::PLANET_VISIT, 1];
        b.extend(self.tick.to_le_bytes());
        b.extend(self.player.to_le_bytes());
        b.extend(self.cell.raw().to_le_bytes());
        for v in [
            self.position.lat(),
            self.position.lon(),
            self.position.height(),
        ] {
            b.extend(v.to_le_bytes());
        }
        if let Some(rev) = self.package {
            b.extend(rev);
        }
        b
    }

    pub fn read(bytes: &[u8]) -> Option<Self> {
        let mut r = ByteReader::new(bytes);
        if r.u8().ok()? != msg::PLANET_VISIT || r.u8().ok()? != 1 {
            return None;
        }
        let tick = r.u32().ok()?;
        let player = r.u32().ok()?;
        let cell = CellId::from_raw(r.u64().ok()?)?;
        let position = GeoPos::new(r.f64().ok()?, r.f64().ok()?, r.f64().ok()?)?;
        if CellId::at(position, DETAIL_LEVEL)? != cell {
            return None;
        }
        let package = match r.remaining() {
            0 => None,
            32 => Some(r.take(32).ok()?.try_into().ok()?),
            _ => return None,
        };
        Some(Self {
            tick,
            player,
            cell,
            position,
            package,
        })
    }
}

#[test]
fn planet_visits_cross_faces_and_preserve_entity_identity() {
    for (lat, lon) in [
        (90., 30.),
        (-90., -90.),
        (0., 180.),
        (0., -179.999),
        (37.8, -122.4),
    ] {
        let mut v = Visit::at(77, 42, GeoPos::new(lat, lon, 18.2).unwrap(), None);
        v.package = Some([7; 32]);
        let mut b = v.write();
        assert_eq!(Visit::read(&b), Some(v));
        assert!(v.members(None).is_none());
        assert!(Visit::read(&b[..b.len() - 1]).is_none());
        b[10] ^= 4;
        assert!(Visit::read(&b).is_none());
    }
}
