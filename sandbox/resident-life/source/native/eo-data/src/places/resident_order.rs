//! Stable place numbers for an opt-in, append-only map. Capture the original
//! catalog before local door alignment. The caller owns map/frame namespacing,
//! file locking and committing an extended order before saving new references.
use super::{Place, PlaceId, PlaceIndex};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

const MAGIC: &[u8; 8] = b"EOADDR01";
const HEADER: usize = MAGIC.len() + 4;
const WIDTH: usize = 32;
const MAX_PLACES: usize = 1 << 22;
/// Upper bound for a caller reading the manifest from disk.
pub const MAX_BYTES: usize = HEADER + MAX_PLACES * WIDTH + WIDTH;
type Address = [u8; WIDTH];

/// One fixed-width address witness per original PlaceId. The source catalog
/// remains authoritative. A digest cannot reconstruct a missing place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentOrder {
    addresses: Vec<Address>,
}

fn check_count(count: usize) -> Result<()> {
    ensure!((1..=MAX_PLACES).contains(&count), "invalid resident address count");
    Ok(())
}

fn address(place: &Place) -> Result<Address> {
    let building = &place.building_id;
    ensure!(
        !building.is_empty() && building.trim() == building,
        "invalid resident address building"
    );
    // A mixed-use building can have several places, even two of the same
    // kind. The catalog has no separate tenant ID. Preserve the actual name
    // and entrance, and reject indistinguishable rows rather than numbering
    // them by their arrival order. Opening hours are live service policy.
    let mut hash = Sha256::new();
    hash.update(MAGIC);
    for text in [building, &place.name] {
        hash.update((text.len() as u64).to_le_bytes());
        hash.update(text.as_bytes());
    }
    hash.update([place.kind as u8]);
    for value in place.door.pos.into_iter().chain(place.door.normal).chain(place.centroid) {
        ensure!(value.is_finite(), "non-finite address in {building}");
        // Signed zero describes the same point and direction.
        let bits = if value == 0. { 0 } else { value.to_bits() };
        hash.update(bits.to_le_bytes());
    }
    hash.update(place.residential_units.to_le_bytes());
    hash.update(place.storeys.to_le_bytes());
    Ok(hash.finalize().into())
}

fn index(addresses: &[Address]) -> Result<HashMap<&Address, PlaceId>> {
    let mut by_address = HashMap::with_capacity(addresses.len());
    for (id, key) in addresses.iter().enumerate() {
        ensure!(
            by_address.insert(key, id as PlaceId).is_none(),
            "ambiguous resident address at place {id}"
        );
    }
    Ok(by_address)
}

fn witnesses(catalog: &PlaceIndex) -> Result<Vec<Address>> {
    check_count(catalog.len())?;
    let mut addresses = Vec::with_capacity(catalog.len());
    for (id, place) in catalog.all().iter().enumerate() {
        ensure!(place.id as usize == id, "inconsistent place number {id}");
        if let Some(bare) = place.building_id.strip_prefix("sf-building-") {
            ensure!(
                !bare.is_empty() && !bare.starts_with("sf-building-")
                    && catalog.by_building(bare).is_empty(),
                "ambiguous building alias at place {id}"
            );
        }
        addresses.push(address(place)?);
    }
    Ok(addresses)
}

impl ResidentOrder {
    /// Capture the exact order, including non-residential places that can
    /// appear in a schedule, a visit or a historical reference.
    pub fn capture(catalog: &PlaceIndex) -> Result<Self> {
        let addresses = witnesses(catalog)?;
        index(&addresses)?;
        Ok(Self { addresses })
    }

    pub fn len(&self) -> usize {
        self.addresses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.addresses.is_empty()
    }

    /// Check a historical revision after later addresses were appended.
    pub fn prefix(&self, len: usize) -> Option<Self> {
        self.addresses.get(..len).filter(|a| !a.is_empty())
            .map(|a| Self { addresses: a.to_vec() })
    }

    /// Keep the original prefix and append new addresses in incoming order.
    /// Return the incoming index intact on a no-op. On a change, move the
    /// existing rows and rebuild all indexes through the normal constructor.
    pub fn reorder(&self, incoming: PlaceIndex) -> Result<PlaceIndex> {
        let current = witnesses(&incoming)?;
        ensure!(current.len() >= self.len(), "resident catalog lost places");
        let by_address = index(&current)?;
        if current.starts_with(&self.addresses) {
            return Ok(incoming);
        }

        let mut target = vec![usize::MAX; current.len()];
        for (id, key) in self.addresses.iter().enumerate() {
            let &source = by_address.get(key)
                .with_context(|| format!("missing or changed resident address at place {id}"))?;
            target[source as usize] = id;
        }
        let mut next = self.len();
        for id in &mut target {
            if *id == usize::MAX {
                *id = next;
                next += 1;
            }
        }

        let PlaceIndex { mut places, .. } = incoming;
        for i in 0..places.len() {
            while target[i] != i {
                let j = target[i];
                places.swap(i, j);
                target.swap(i, j);
            }
        }
        Ok(PlaceIndex::from_places(places))
    }

    /// Versioned little-endian count, ordered witnesses and a checksum over
    /// the entire prefix. This detects corruption, not a switched map file.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEADER + self.len() * WIDTH + WIDTH);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(self.len() as u32).to_le_bytes());
        for address in &self.addresses {
            bytes.extend_from_slice(address);
        }
        let checksum = Sha256::digest(&bytes);
        bytes.extend_from_slice(&checksum);
        bytes
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= HEADER && bytes.starts_with(MAGIC), "invalid resident order header");
        let count = u32::from_le_bytes(bytes[MAGIC.len()..HEADER].try_into()?) as usize;
        check_count(count)?;
        let end = HEADER + count * WIDTH;
        ensure!(bytes.len() == end + WIDTH, "invalid resident order length");
        let checksum: Address = Sha256::digest(&bytes[..end]).into();
        ensure!(bytes[end..] == checksum, "invalid resident order checksum");
        let mut addresses = Vec::with_capacity(count);
        for chunk in bytes[HEADER..end].chunks_exact(WIDTH) {
            addresses.push(Address::try_from(chunk)?);
        }
        index(&addresses)?;
        Ok(Self { addresses })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::places::{DoorAnchor, PlaceKind};

    fn place(building: &str, kind: PlaceKind, x: f64) -> Place {
        Place {
            id: 0,
            building_id: building.into(),
            name: "Market Street".into(),
            kind,
            door: DoorAnchor { pos: [x, -4.], normal: [0., 1.] },
            centroid: [x, -10.],
            residential_units: u32::from(kind == PlaceKind::Home),
            storeys: 3,
            open_hours: kind.default_open_hours(),
        }
    }

    fn district() -> PlaceIndex {
        let mut second = place("20", PlaceKind::Cafe, 12.);
        second.centroid = [8., -10.];
        PlaceIndex::from_places(vec![
            place("20", PlaceKind::Home, 8.),
            place("20", PlaceKind::Cafe, 8.),
            second,
            place("30", PlaceKind::Workplace, 150.),
            place("park-4", PlaceKind::ParkPlaza, -18.),
        ])
    }

    #[test]
    fn lower_buildings_append_without_shifting_tenants_or_spatial_queries() {
        let original = district();
        let order = ResidentOrder::capture(&original).unwrap();
        let mut rows = original.all().to_vec();
        rows.swap(1, 2);
        rows.insert(0, place("10", PlaceKind::Home, -280.));
        rows.insert(2, place("15", PlaceKind::Restaurant, -25.));
        let incoming = PlaceIndex::from_places(rows);
        assert_eq!(incoming.by_building("20"), &[1, 3, 4]);
        let restored = order.reorder(incoming).unwrap();
        assert_eq!(restored.by_building("20"), &[0, 1, 2]);
        assert_eq!(restored.by_building("10"), &[5]);
        assert_eq!(restored.by_building("15"), &[6]);
        assert_eq!(restored.places_of_kind(PlaceKind::Home), &[0, 5]);
        assert_eq!(restored.places_in_radius(-280., -4., 1.), vec![5]);
        assert_eq!(restored.nearest_of_kind(PlaceKind::Cafe, 12., -4., 1.), Some(2));
        assert_eq!(restored.counts().total_residential_units, 2);
        assert_eq!(restored.counts().by_kind[PlaceKind::Cafe.as_index()], 2);
        for p in original.all() {
            let found = restored.get(p.id).unwrap();
            assert_eq!(found.building_id, p.building_id);
            assert_eq!(found.kind, p.kind);
            assert_eq!(found.door, p.door);
        }
        // The next restart must also retain IDs allocated in this revision.
        let extended = ResidentOrder::capture(&restored).unwrap();
        let next = ResidentOrder::from_bytes(&extended.to_bytes()).unwrap();
        let mut rows = restored.all().to_vec();
        rows.insert(0, place("01", PlaceKind::Workplace, 50.));
        let again = next.reorder(PlaceIndex::from_places(rows)).unwrap();
        assert_eq!(again.by_building("10"), &[5]);
        assert_eq!(again.by_building("15"), &[6]);
        assert_eq!(again.by_building("01"), &[7]);
    }

    #[test]
    fn mixed_use_frontages_from_the_native_catalog_keep_their_roles() {
        // Unit types and frontage offsets from SF tile -1,-10, building
        // 206662291, on a small synthetic shell. No city load is needed.
        let building = crate::Building {
            id: "206662291".into(),
            source: crate::BuildingSource::Extract,
            height: 12.,
            ring: vec![[0., 0.], [20., 0.], [20., 30.], [0., 30.]],
            closed: false,
            points: vec![0., 0., 20., 0., 20., 30., 0., 30.],
            tags: Default::default(),
        };
        let record = serde_json::from_value(serde_json::json!({
            "use": "mixed-use", "storeys": 4, "residentialUnits": 12,
            "groundFloor": { "units": [
                {"category":"cafe","edge":0,"alongM":4.4},
                {"category":"bar","edge":1,"alongM":3.5},
                {"category":"restaurant","edge":1,"alongM":10.4},
                {"category":"retail","edge":1,"alongM":17.3}
            ]}
        })).unwrap();
        let meta = super::super::parse_meta_record(record);
        let mut rows = Vec::new();
        super::super::emit_building_places(&building, Some(&meta), 1., &mut rows);
        rows.sort_by_key(|p| p.kind);
        let original = PlaceIndex::from_places(rows);
        assert_eq!(original.len(), 5);
        assert_eq!(original.counts().total_residential_units, 12);
        let order = ResidentOrder::capture(&original).unwrap();
        let mut rows = original.all().to_vec();
        rows.insert(0, place("1", PlaceKind::Home, -20.));
        let restored = order.reorder(PlaceIndex::from_places(rows)).unwrap();
        assert_eq!(restored.by_building(&building.id), &[0, 1, 2, 3, 4]);
        assert_eq!(restored.places_of_kind(PlaceKind::Home), &[0, 5]);
        assert_eq!(restored.places_of_kind(PlaceKind::Workplace), &[1]);
        assert_eq!(restored.places_of_kind(PlaceKind::Cafe), &[2]);
        assert_eq!(restored.places_of_kind(PlaceKind::Restaurant), &[3]);
        assert_eq!(restored.places_of_kind(PlaceKind::Bar), &[4]);
    }

    #[test]
    fn missing_reused_swapped_or_ambiguous_addresses_fail_closed() {
        let original = district();
        let order = ResidentOrder::capture(&original).unwrap();
        let mut rows = original.all().to_vec();
        rows.remove(1);
        rows.push(place("40", PlaceKind::Cafe, 8.));
        assert!(order.reorder(PlaceIndex::from_places(rows)).is_err());
        let mut rows = original.all().to_vec();
        rows[0].building_id = "30".into();
        rows[3].building_id = "20".into();
        assert!(order.reorder(PlaceIndex::from_places(rows)).is_err());
        let mut rows = original.all().to_vec();
        rows[1].door = rows[2].door;
        let ambiguous = PlaceIndex::from_places(rows);
        assert!(ResidentOrder::capture(&ambiguous).is_err());
        assert!(order.reorder(ambiguous).is_err());
        let mut rows = original.all().to_vec();
        rows.push(place("sf-building-20", PlaceKind::Home, 4.));
        assert!(order.reorder(PlaceIndex::from_places(rows)).is_err());
        let mut rows = original.all().to_vec();
        rows[0].door.normal[0] = f64::NAN;
        assert!(order.reorder(PlaceIndex::from_places(rows)).is_err());
    }

    #[test]
    fn a_service_schedule_change_keeps_the_address_and_current_hours() {
        let original = district();
        let order = ResidentOrder::capture(&original).unwrap();
        let mut rows = original.all().to_vec();
        rows[1].open_hours = [7., 21.];
        rows[1].door.normal[0] = -0.;
        let updated = order.reorder(PlaceIndex::from_places(rows)).unwrap();
        assert_eq!(updated.get(1).unwrap().open_hours, [7., 21.]);
        assert_eq!(ResidentOrder::capture(&updated).unwrap(), order);
    }

    #[test]
    fn manifest_rejects_bad_headers_lengths_checksums_and_duplicate_keys() {
        let order = ResidentOrder::capture(&district()).unwrap();
        let bytes = order.to_bytes();
        assert_eq!(ResidentOrder::from_bytes(&bytes).unwrap(), order);
        assert!(ResidentOrder::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(ResidentOrder::from_bytes(&bad).is_err());
        for offset in [0, MAGIC.len(), HEADER, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[offset] ^= 1;
            assert!(ResidentOrder::from_bytes(&bad).is_err());
        }
        let mut repeated = order.clone();
        repeated.addresses[1] = repeated.addresses[0];
        assert!(ResidentOrder::from_bytes(&repeated.to_bytes()).is_err());
        assert!(ResidentOrder::capture(&PlaceIndex::default()).is_err());
    }
}
