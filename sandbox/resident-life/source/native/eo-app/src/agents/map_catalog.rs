//! Private map startup. Hold the lease until the native archive is open and
//! the verified population has been published. These files never replace a
//! resident snapshot. A failed startup can leave an unused, valid prefix.
use super::planning;
use anyhow::{Context, Result, ensure};
use eo_data::{
    Frame,
    places::{PlaceIndex, resident_order::{self, ResidentOrder}},
    tables::sha256,
};
use eo_sim::life::assignments::Assignments;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const SAVE_LIMIT: usize = 128 * 1024;
const PINS_LIMIT: usize = 4 * 1024 * 1024;
const ORDER_LIMIT: usize = resident_order::MAX_BYTES + 32;

fn regular(path: &Path) -> Result<Option<u64>> {
    match fs::symlink_metadata(path) {
        Ok(info) => {
            ensure!(info.file_type().is_file(), "not a regular file: {}", path.display());
            Ok(Some(info.len()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn directory(path: &Path) -> Result<()> {
    fs::create_dir_all(path)?;
    ensure!(fs::symlink_metadata(path)?.file_type().is_dir(), "invalid map directory");
    Ok(())
}

fn lock(path: &Path) -> Result<File> {
    regular(path)?;
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
    file.try_lock().context("another session is preparing this map or population")?;
    Ok(file)
}

fn read(path: &Path, limit: usize) -> Result<Option<Vec<u8>>> {
    let Some(size) = regular(path)? else { return Ok(None) };
    ensure!(size <= limit as u64, "oversized map file: {}", path.display());
    let mut bytes = Vec::with_capacity(size as usize);
    File::open(path)?.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 == size, "map file changed while reading");
    Ok(Some(bytes))
}

fn fingerprint(path: &Path, limit: usize) -> Result<Option<[u8; 32]>> {
    Ok(read(path, limit)?.map(|bytes| sha256(&bytes)))
}

/// Same exclusive sibling, flush and rename protocol as the archive writer.
/// Compare again after staging so an external replacement is never adopted.
fn replace(path: &Path, limit: usize, expected: Option<[u8; 32]>, bytes: &[u8]) -> Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    ensure!(bytes.len() <= limit, "map sidecar is too large");
    let tmp = path.with_extension(format!(
        "{}.{}.tmp", std::process::id(), SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = File::create_new(&tmp)?;
    let result = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        ensure!(fingerprint(path, limit)? == expected, "map sidecar changed during setup");
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn has_saves(dir: &Path) -> Result<bool> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if matches!(path.extension().and_then(|s| s.to_str()), Some("json" | "assignments")) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The SF default slot sits directly in the map root. Other slots live in
/// world directories. Inspect only the current survey frame, never a sibling.
fn ensure_fresh(root: &Path, frame: Frame, stamp: &str) -> Result<()> {
    let direct = planning::map_archive(root, frame, 0, 0, &[0])?;
    if direct.parent() == Some(root) {
        ensure!(!has_saves(root)?, "resident order missing beside an existing save");
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.starts_with("world-v1-") && name.ends_with(stamp) {
            ensure!(entry.file_type()?.is_dir(), "invalid resident world directory");
            ensure!(!has_saves(&entry.path())?, "resident order missing beside an existing save");
        }
    }
    Ok(())
}

fn scoped_order(scope: &str, order: &ResidentOrder) -> Vec<u8> {
    let mut bytes = order.to_bytes();
    bytes.extend_from_slice(&sha256(scope.as_bytes()));
    bytes
}

pub(super) struct Lease {
    root: PathBuf,
    frame: Frame,
    scope: String,
    order: ResidentOrder,
    manifest: PathBuf,
    revision: [u8; 32],
    pending: Option<Pending>,
    _lock: File,
}

struct Pending {
    path: PathBuf,
    seed: u32,
    ids: Vec<u32>,
    archive: Option<[u8; 32]>,
    previous: Option<[u8; 32]>,
    pins: Option<Assignments>,
    _lock: File,
}

/// Use the same frame normalization as the archive, independent of world
/// slot, seed and cohort. Capture before aligning any local kit entrances.
pub(super) fn prepare(
    catalog: &PlaceIndex,
    root: &Path,
    map_id: &str,
    frame: Frame,
) -> Result<(PlaceIndex, Lease)> {
    let parent = root.parent().context("missing map parent")?;
    ensure!(planning::map_root(parent, Some(map_id))? == root, "invalid private resident map root");
    let sample = planning::map_archive(root, frame, 1, 0, &[0])?;
    let stamp = sample.parent().and_then(Path::file_name).and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix("world-v1-1-")).context("invalid resident map frame")?;
    let scope = format!("{map_id}/{stamp}");
    directory(root)?;
    let guard = lock(&root.join("catalog.lock"))?;
    let manifest = root.join(format!("order-v1-{stamp}.bin"));
    let previous = read(&manifest, ORDER_LIMIT)?;
    let reordered = if let Some(bytes) = &previous {
        let end = bytes.len().checked_sub(32).context("short resident order")?;
        ensure!(bytes[end..] == sha256(scope.as_bytes()), "resident order belongs to another map");
        ResidentOrder::from_bytes(&bytes[..end])?.reorder(catalog.clone())?
    } else {
        ensure_fresh(root, frame, stamp)?;
        catalog.clone()
    };
    let order = ResidentOrder::capture(&reordered)?;
    let bytes = scoped_order(&scope, &order);
    let revision = sha256(&bytes);
    if previous.as_deref() != Some(bytes.as_slice()) {
        replace(&manifest, ORDER_LIMIT, previous.as_deref().map(sha256), &bytes)?;
    }
    Ok((reordered, Lease {
        root: root.to_owned(), frame, scope, order, manifest, revision,
        pending: None, _lock: guard,
    }))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AssignmentFile {
    version: u8,
    scope: String,
    archive: String,
    seed: u32,
    count: usize,
    prefix: [u8; 32],
    pins: Assignments,
}

/// Recover the selected IDs only from the canonical planning filename.
/// Round-trip through the actual path builder to reject aliases, traversal,
/// a different city/slot, or a filename inconsistent with the requested seed.
fn archive_ids(root: &Path, frame: Frame, path: &Path, seed: u32) -> Result<Vec<u32>> {
    let parent = path.parent().context("missing archive parent")?;
    let world = if parent == root { 0 } else {
        parent.file_name().and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("world-v1-"))
            .and_then(|s| s.split_once('-')).context("invalid resident world")?.0.parse()?
    };
    let stem = path.file_name().and_then(|s| s.to_str())
        .and_then(|s| s.strip_suffix(".json")).context("invalid resident filename")?;
    ensure!(stem.len() <= 240, "oversized resident filename");
    let (_, rest) = stem.split_once('-').context("missing resident seed")?;
    let (_, roster) = rest.split_once('-').context("missing resident roster")?;
    let ids = if let Some(sparse) = roster.strip_prefix("ids-v1-") {
        sparse.split('-').map(str::parse).collect::<std::result::Result<Vec<u32>, _>>()?
    } else {
        let (first, count) = roster.split_once('-').context("missing resident range")?;
        let first = first.parse::<u32>()?;
        let count = count.parse::<u32>()?;
        ensure!((1..=16).contains(&count), "invalid resident range count");
        let end = first.checked_add(count).context("invalid resident range")?;
        (first..end).collect()
    };
    ensure!(!ids.is_empty() && ids.len() <= 16 && ids.windows(2).all(|w| w[0] < w[1]),
        "invalid resident roster");
    ensure!(planning::map_archive(root, frame, world, seed, &ids)? == path, "wrong resident archive");
    Ok(ids)
}

fn check_pins(
    pins: &Assignments, seed: u32, catalog: &PlaceIndex, ids: &[u32], count: usize,
) -> Result<()> {
    pins.validate(seed, catalog)?;
    ensure!(ids.iter().all(|&id| pins.choices(id).is_some()), "assignment prefix omits a resident");
    // An old assignment may only reference places that existed in its
    // recorded order. The current map can contain newer places as well.
    for id in 0..pins.len() as u32 {
        let a = pins.choices(id).context("missing assignment row")?;
        let places = [a.home, a.work, a.supermarket, a.cafe, a.restaurant];
        ensure!(
            places.into_iter().chain(a.school).chain(a.park).chain(a.bay_market)
                .all(|place| place == eo_sim::output::ID_NONE || (place as usize) < count),
            "assignment refers to a later catalog revision"
        );
    }
    Ok(())
}

impl Lease {
    fn verify(&self, catalog: &PlaceIndex) -> Result<()> {
        ensure!(fingerprint(&self.manifest, ORDER_LIMIT)? == Some(self.revision),
            "resident order changed during setup");
        ensure!(ResidentOrder::capture(catalog)? == self.order, "changed population catalog");
        Ok(())
    }

    fn prefix(&self, count: usize) -> Result<[u8; 32]> {
        let order = self.order.prefix(count).context("missing assignment catalog prefix")?;
        Ok(sha256(&order.to_bytes()))
    }

    fn name(&self, path: &Path) -> Result<String> {
        let relative = path.strip_prefix(&self.root)?;
        Ok(relative.to_str().context("invalid archive name")?.replace('\\', "/"))
    }

    pub(super) fn read_assignments(
        &mut self, path: &Path, seed: u32, catalog: &PlaceIndex,
    ) -> Result<Option<Assignments>> {
        ensure!(self.pending.is_none(), "assignment already opened");
        self.verify(catalog)?;
        let ids = archive_ids(&self.root, self.frame, path, seed)?;
        directory(path.parent().context("missing assignment directory")?)?;
        let guard = lock(&path.with_extension("assignments.lock"))?;
        let archive = fingerprint(path, SAVE_LIMIT)?;
        let saved = read(&path.with_extension("assignments"), PINS_LIMIT)?;
        let pins = if let Some(bytes) = &saved {
            ensure!(bytes.len() > 32 && bytes[..32] == sha256(&bytes[32..]),
                "invalid assignment checksum");
            let file: AssignmentFile = serde_json::from_slice(&bytes[32..])?;
            ensure!(
                file.version == 1 && file.scope == self.scope
                    && file.archive == self.name(path)? && file.seed == seed
                    && file.prefix == self.prefix(file.count)?,
                "assignment belongs to another map, revision or save"
            );
            check_pins(&file.pins, seed, catalog, &ids, file.count)?;
            Some(file.pins)
        } else {
            ensure!(archive.is_none(), "resident archive lacks its original assignments");
            None
        };
        self.pending = Some(Pending {
            path: path.to_owned(), seed, ids, archive, previous: saved.as_deref().map(sha256),
            pins: pins.clone(), _lock: guard,
        });
        Ok(pins)
    }

    /// Publish after the world has confirmed the generated prefix. A later
    /// population may append residents, but cannot rewrite old assignments.
    pub(super) fn publish(
        &mut self, path: &Path, seed: u32, catalog: &PlaceIndex, pins: &Assignments,
    ) -> Result<()> {
        let pending = self.pending.as_ref().context("open assignments before publication")?;
        ensure!(pending.path == path && pending.seed == seed, "different assignment destination");
        self.verify(catalog)?;
        check_pins(pins, seed, catalog, &pending.ids, self.order.len())?;
        let sidecar = path.with_extension("assignments");
        ensure!(
            fingerprint(path, SAVE_LIMIT)? == pending.archive
                && fingerprint(&sidecar, PINS_LIMIT)? == pending.previous,
            "resident archive or assignment changed during setup"
        );
        if let Some(old) = &pending.pins {
            if old == pins {
                self.pending = None;
                return Ok(());
            }
            let previous = serde_json::to_value(old)?;
            let current = serde_json::to_value(pins)?;
            let rows = previous["rows"].as_array().context("missing original assignment rows")?;
            ensure!(current["rows"].as_array().is_some_and(|v| v.starts_with(rows)),
                "cannot replace an existing assignment");
        }
        let file = AssignmentFile {
            version: 1, scope: self.scope.clone(), archive: self.name(path)?, seed,
            count: self.order.len(), prefix: self.prefix(self.order.len())?, pins: pins.clone(),
        };
        let payload = serde_json::to_vec(&file)?;
        let mut bytes = Vec::with_capacity(payload.len() + 32);
        bytes.extend_from_slice(&sha256(&payload));
        bytes.extend_from_slice(&payload);
        replace(&sidecar, PINS_LIMIT, pending.previous, &bytes)?;
        self.pending = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::places::{DoorAnchor, Place, PlaceKind};
    use eo_sim::{life::RESIDENT_WALKER_ID_BASE, output::ID_NONE};
    use serde_json::json;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static SERIAL: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "eo-catalog-{}-{}", std::process::id(), SERIAL.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn root(&self) -> PathBuf {
            self.0.join("map-v1-test")
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn place(name: &str, kind: PlaceKind, x: f64) -> Place {
        Place {
            id: 0, building_id: name.into(), name: String::new(), kind,
            door: DoorAnchor { pos: [x, 0.], normal: [0., 1.] },
            centroid: [x, -4.], residential_units: u32::from(kind == PlaceKind::Home),
            storeys: 2, open_hours: kind.default_open_hours(),
        }
    }

    fn district() -> PlaceIndex {
        PlaceIndex::from_places(vec![
            place("20", PlaceKind::Home, 2.),
            place("30", PlaceKind::Workplace, 5.),
        ])
    }

    fn pins(count: u32) -> Assignments {
        let rows = (0..count).map(|id| json!({
            "i":id, "w":RESIDENT_WALKER_ID_BASE + id,
            "p":{"w":"MiddleClass","j":"OfficeWorker","a":"Adult","h":id,
                 "p":null,"c":null,"s":null,"f":null,"d":false,"u":false},
            "a":{"h":0,"w":1,"m":ID_NONE,"c":ID_NONE,"r":ID_NONE,
                 "s":null,"p":null,"b":null},
            "s":null
        })).collect::<Vec<_>>();
        serde_json::from_value(json!({"version":1,"seed":5,"count":count,"rows":rows})).unwrap()
    }

    #[test]
    fn resident_map_catalog_keeps_order_across_growth_and_separate_worlds() {
        let tmp = Scratch::new();
        let root = tmp.root();
        let frame = Frame::sf();
        let path = planning::map_archive(&root, frame, 0, 5, &[0]).unwrap();
        let other = planning::map_archive(&root, frame, 2, 5, &[0, 2]).unwrap();
        let original = district();
        let (catalog, mut lease) = prepare(&original, &root, "test", frame).unwrap();
        assert!(prepare(&original, &root, "test", frame).is_err());
        assert!(lease.read_assignments(&path, 5, &catalog).unwrap().is_none());
        lease.publish(&path, 5, &catalog, &pins(1)).unwrap();
        let saved = fs::read(path.with_extension("assignments")).unwrap();
        drop(lease);
        let mut rows = original.all().to_vec();
        rows.insert(0, place("10", PlaceKind::Home, -6.));
        let expanded = PlaceIndex::from_places(rows);
        let (catalog, mut lease) = prepare(&expanded, &root, "test", frame).unwrap();
        assert_eq!(catalog.by_building("20"), &[0]);
        assert_eq!(catalog.by_building("10"), &[2]);
        assert!(lease.read_assignments(&path, 5, &expanded).is_err());
        assert_eq!(lease.read_assignments(&path, 5, &catalog).unwrap(), Some(pins(1)));
        lease.publish(&path, 5, &catalog, &pins(1)).unwrap();
        assert_eq!(fs::read(path.with_extension("assignments")).unwrap(), saved);
        assert!(lease.read_assignments(&other, 5, &catalog).unwrap().is_none());
        assert!(lease.publish(&other, 5, &catalog, &pins(1)).is_err());
        lease.publish(&other, 5, &catalog, &pins(3)).unwrap();
        drop(lease);
        assert!(prepare(&original, &root, "test", frame).is_err());
        let (catalog, mut lease) = prepare(&expanded, &root, "test", frame).unwrap();
        assert_eq!(lease.read_assignments(&other, 5, &catalog).unwrap(), Some(pins(3)));
        assert!(lease.publish(&other, 5, &catalog, &pins(1)).is_err());
        drop(lease);
        let mut shifted = frame;
        shifted.center_lat += 0.01;
        let (catalog, mut lease) = prepare(&expanded, &root, "test", shifted).unwrap();
        assert_eq!(catalog.by_building("10"), &[0]);
        assert!(lease.read_assignments(&path, 5, &catalog).is_err());
    }

    #[test]
    fn resident_map_catalog_refuses_unbound_saves_and_external_replacement() {
        let tmp = Scratch::new();
        let root = tmp.root();
        let frame = Frame::sf();
        let path = planning::map_archive(&root, frame, 4, 5, &[0]).unwrap();
        let original = district();
        let (catalog, mut lease) = prepare(&original, &root, "test", frame).unwrap();
        let manifest = lease.manifest.clone();
        assert!(lease.read_assignments(&path, 5, &catalog).unwrap().is_none());
        fs::write(&path, b"existing save").unwrap();
        assert!(lease.publish(&path, 5, &catalog, &pins(1)).is_err());
        drop(lease);
        let (_, mut lease) = prepare(&original, &root, "test", frame).unwrap();
        assert!(lease.read_assignments(&path, 5, &catalog).is_err());
        drop(lease);
        fs::write(&manifest, b"damaged").unwrap();
        assert!(prepare(&original, &root, "test", frame).is_err());
        assert_eq!(fs::read(&manifest).unwrap(), b"damaged");
        fs::remove_file(&manifest).unwrap();
        assert!(prepare(&original, &root, "test", frame).is_err());
        assert!(!manifest.exists());
        assert_eq!(fs::read(&path).unwrap(), b"existing save");
    }

    #[test]
    fn resident_map_catalog_rejects_moved_or_changed_pins() {
        let tmp = Scratch::new();
        let root = tmp.root();
        let frame = Frame::sf();
        let path = planning::map_archive(&root, frame, 0, 5, &[0]).unwrap();
        let other = planning::map_archive(&root, frame, 0, 5, &[1]).unwrap();
        let (catalog, mut lease) = prepare(&district(), &root, "test", frame).unwrap();
        assert!(lease.read_assignments(&path, 6, &catalog).is_err());
        assert!(lease.read_assignments(&path, 5, &catalog).unwrap().is_none());
        lease.publish(&path, 5, &catalog, &pins(2)).unwrap();
        let sidecar = path.with_extension("assignments");
        fs::copy(&sidecar, other.with_extension("assignments")).unwrap();
        assert!(lease.read_assignments(&other, 5, &catalog).is_err());
        assert_eq!(lease.read_assignments(&path, 5, &catalog).unwrap(), Some(pins(2)));
        let mut changed = serde_json::to_value(pins(2)).unwrap();
        changed["rows"][0]["p"]["w"] = json!("Affluent");
        let changed = serde_json::from_value(changed).unwrap();
        assert!(lease.publish(&path, 5, &catalog, &changed).is_err());
        fs::write(&sidecar, b"replaced").unwrap();
        assert!(lease.publish(&path, 5, &catalog, &pins(2)).is_err());
        assert_eq!(fs::read(&sidecar).unwrap(), b"replaced");
    }
}
