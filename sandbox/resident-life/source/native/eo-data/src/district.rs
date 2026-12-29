//! Explicit, one-directory district preflight. No repository discovery, SF
//! overrides, landmarks, lot surveys, or ambient building metadata.
use crate::places::PlaceIndex;
use crate::{City, CityMeta, LatLon, Projection, RawBuilding, RawCity, RawPack};
use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use serde::{Deserialize, de::DeserializeOwned};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::Path;

const CITY: &str = "sf-city.json.gz";
const PACK: &str = "sf-footprints.json.gz";
const SUPPLEMENT: &str = "sf-footprint-supplement.json";
const MAX_BYTES: u64 = 512 * 1024 * 1024;
const AXES: &str = "x east, z south, metres";

/// City and building-derived places from one validated authored package.
/// A place anchor is not proof of a loaded door, tenure, or a usable venue.
pub struct District {
    pub city: City,
    pub places: PlaceIndex,
    id: String,
}

impl District {
    pub fn map_id(&self) -> &str {
        &self.id
    }
}

/// Keep the same spelling rules as the native resident archive namespace.
pub fn valid_map_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && !id.starts_with('-')
        && !id.ends_with('-')
        && !id.contains("--")
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

#[derive(Deserialize)]
struct Header {
    #[serde(rename = "residentMapId")]
    id: String,
    center: Option<LatLon>,
    projection: Option<Projection>,
}

#[derive(Deserialize)]
struct Footprints {
    meta: Header,
    #[serde(rename = "detailBuildings")]
    detail_buildings: Vec<RawBuilding>,
}

#[derive(Deserialize)]
struct Supplement {
    meta: Header,
    buildings: Vec<RawBuilding>,
}

// A missing optional file is the only permissible absence. Directory entries
// that point outside the package, including dangling links, must fail.
fn local<T: DeserializeOwned>(root: &Path, name: &str) -> Result<Option<T>> {
    let path = root.join(name);
    let meta = match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        other => other.with_context(|| format!("stat {}", path.display()))?,
    };
    ensure!(
        meta.is_file() && meta.len() <= MAX_BYTES && path.canonicalize()?.parent() == Some(root),
        "invalid local district file {}",
        path.display()
    );
    let mut bytes = Vec::new();
    let file = File::open(&path).with_context(|| format!("reading {}", path.display()))?;
    if name.ends_with(".gz") {
        MultiGzDecoder::new(file)
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("gzip {}", path.display()))?;
    } else {
        file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    }
    ensure!(
        bytes.len() as u64 <= MAX_BYTES,
        "district document too large: {name}"
    );
    Ok(Some(
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?,
    ))
}

fn frame(meta: &CityMeta) -> Result<&str> {
    let id = meta
        .resident_map_id
        .as_deref()
        .context("missing meta.residentMapId")?;
    ensure!(valid_map_id(id), "invalid meta.residentMapId");
    let p = &meta.projection;
    ensure!(
        meta.center.lat.is_finite()
            && meta.center.lat.abs() < 90.0
            && meta.center.lon.is_finite()
            && meta.center.lon.abs() <= 180.0
            && p.axes == AXES
            && [p.meters_per_degree_lat, p.meters_per_degree_lon]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
            && p.meters_per_degree_lon <= 1.01 * p.meters_per_degree_lat,
        "invalid district projection"
    );
    Ok(id)
}

fn matches(meta: &CityMeta, other: &Header, name: &str) -> Result<()> {
    ensure!(
        meta.resident_map_id.as_deref() == Some(other.id.as_str()),
        "{name}: mixed residentMapId"
    );
    if let Some(center) = &other.center {
        ensure!(
            center.lat == meta.center.lat && center.lon == meta.center.lon,
            "{name}: mixed center"
        );
    }
    if let Some(p) = &other.projection {
        ensure!(
            p.axes == meta.projection.axes
                && p.meters_per_degree_lat == meta.projection.meters_per_degree_lat
                && p.meters_per_degree_lon == meta.projection.meters_per_degree_lon,
            "{name}: mixed projection"
        );
    }
    Ok(())
}

fn key(id: &str) -> Result<&str> {
    let bare = id.strip_prefix("sf-building-").unwrap_or(id);
    ensure!(
        !bare.is_empty()
            && bare != "0"
            && !bare.starts_with("sf-building-")
            && bare.trim() == bare
            && !bare
                .chars()
                .any(|c| c.is_control() || c == '/' || c == '\\')
            && !matches!(bare, "." | ".."),
        "invalid district record ID {id:?}"
    );
    Ok(bare)
}

fn points(values: &[f64], minimum: usize, id: &str) -> Result<()> {
    ensure!(
        values.len() % 2 == 0
            && values.len() / 2 >= minimum
            && values
                .iter()
                .all(|v| v.is_finite() && (*v as f32).is_finite()),
        "{id}: invalid projected points"
    );
    Ok(())
}

// Reject self-intersecting and self-touching footprints, including a crossing
// with nonzero net shoelace area. The decoder and door anchors use f32 rings.
fn crosses(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> bool {
    if (0..2).any(|i| a[i].max(b[i]) < c[i].min(d[i]) || c[i].max(d[i]) < a[i].min(b[i])) {
        return false;
    }
    let side = |start: [f32; 2], end: [f32; 2], p: [f32; 2]| {
        let [x, z] = start.map(f64::from);
        let [u, v] = end.map(f64::from);
        let [s, t] = p.map(f64::from);
        (u - x) * (t - z) - (v - z) * (s - x)
    };
    side(a, b, c) * side(a, b, d) <= 0.0 && side(c, d, a) * side(c, d, b) <= 0.0
}

fn ring(b: &RawBuilding, id: &str) -> Result<()> {
    points(&b.points, 3, id)?;
    let (ring, closed) = crate::flat_to_ring(&b.points);
    let n = ring.len();
    let area = crate::ring_area(&ring);
    ensure!(
        (3..=4096).contains(&n) && area > 0.0,
        "{id}: degenerate ring"
    );
    if closed {
        ensure!(
            b.points[..2] == b.points[b.points.len() - 2..],
            "{id}: closing edge collapses at runtime precision"
        );
    }
    ensure!(
        b.centroid
            .is_none_or(|c| c.iter().all(|v| v.is_finite() && (*v as f32).is_finite()))
            && (crate::resolve_height(b, area) as f32).is_finite(),
        "{id}: invalid building geometry"
    );
    let mut vertices = HashSet::with_capacity(n);
    for (i, point) in ring.iter().enumerate() {
        let bits = point.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        ensure!(vertices.insert(bits), "{id}: repeated vertex");
        let next = ring[(i + 1) % n];
        let dx = f64::from(next[0]) - f64::from(point[0]);
        let dz = f64::from(next[1]) - f64::from(point[1]);
        ensure!(dx.hypot(dz) > 1e-6, "{id}: collapsed edge");
        for j in 0..i.saturating_sub(1) {
            if i == n - 1 && j == 0 {
                continue;
            }
            ensure!(
                !crosses(*point, next, ring[j], ring[j + 1]),
                "{id}: crossing edges"
            );
        }
    }
    Ok(())
}

fn validate(raw: &RawCity, pack: &RawPack, supplement: &[RawBuilding]) -> Result<()> {
    let mut ids = HashSet::new();
    for b in raw
        .detail_buildings
        .iter()
        .chain(&pack.detail_buildings)
        .chain(supplement)
    {
        let id = b.id.key();
        ensure!(
            ids.insert(key(&id)?.to_owned()),
            "duplicate district building {id}"
        );
        ring(b, &id)?;
    }
    let extract: HashSet<_> = raw.detail_buildings.iter().map(|b| b.id.key()).collect();
    let mut replaced = HashSet::new();
    for b in &pack.detail_buildings {
        for record in &b.supersedes {
            let id = record.key();
            ensure!(
                extract.contains(&id) && replaced.insert(id.clone()),
                "invalid supersession {id}"
            );
        }
    }
    let mut roads = HashSet::new();
    for road in &raw.roads {
        let id = road.id.key();
        ensure!(
            roads.insert(key(&id)?.to_owned()),
            "duplicate district road {id}"
        );
        points(&road.points, 2, &id)?;
        ensure!(
            road.points
                .chunks_exact(2)
                .any(|p| p[0] as f32 != road.points[0] as f32
                    || p[1] as f32 != road.points[1] as f32),
            "{id}: collapsed road"
        );
    }
    ensure!(
        raw.signals
            .iter()
            .flatten()
            .all(|v| v.is_finite() && (*v as f32).is_finite()),
        "invalid projected signals"
    );
    Ok(())
}

/// Load one explicitly supplied directory. The two compressed files and an
/// optional plain JSON supplement each carry their own meta.residentMapId.
/// The city owns the frame; any repeated projection or center must agree.
pub fn load(dir: &Path) -> Result<District> {
    ensure!(
        !dir.as_os_str().is_empty() && fs::symlink_metadata(dir)?.is_dir(),
        "expected an explicit local district directory"
    );
    let root = dir.canonicalize()?;
    let raw: RawCity = local(&root, CITY)?.context("missing sf-city.json.gz")?;
    let id = frame(&raw.meta)?.to_owned();
    let footprints: Footprints = local(&root, PACK)?.context("missing sf-footprints.json.gz")?;
    matches(&raw.meta, &footprints.meta, PACK)?;
    let pack = RawPack {
        detail_buildings: footprints.detail_buildings,
    };
    let supplement = match local::<Supplement>(&root, SUPPLEMENT)? {
        Some(file) => {
            matches(&raw.meta, &file.meta, SUPPLEMENT)?;
            file.buildings
        }
        None => Vec::new(),
    };
    validate(&raw, &pack, &supplement)?;
    let city = City::decode_sources(raw, pack, supplement, 1.0, None)?;
    ensure!(
        !city.buildings.is_empty() && city.merge.dropped_degenerate == 0,
        "empty or degenerate district"
    );
    let places = PlaceIndex::district_buildings(&city);
    for place in places.all() {
        ensure!(
            place
                .centroid
                .iter()
                .chain(&place.door.pos)
                .chain(&place.door.normal)
                .all(|v| v.is_finite())
                && (place.door.normal[0].hypot(place.door.normal[1]) - 1.0).abs() < 1e-6,
            "invalid place anchor for {}",
            place.building_id
        );
    }
    Ok(District { city, places, id })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::places::PlaceKind;
    use flate2::{Compression, write::GzEncoder};
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Package(PathBuf);

    impl Drop for Package {
        fn drop(&mut self) {
            for name in [CITY, PACK, SUPPLEMENT, "sf-lots-parks.json.gz"] {
                let _ = fs::remove_file(self.0.join(name));
            }
            let _ = fs::remove_dir(&self.0);
        }
    }

    fn building(id: &str, kind: &str, x: i32) -> Value {
        json!({"id":id, "building":kind,
            "points":[x,0, x+8,0, x+8,4, x,4, x,0]})
    }

    fn metadata(id: &str) -> Value {
        json!({
            "residentMapId":id,
            "center":{"lat":37.5,"lon":-122.0},
            "projection":{"axes":AXES,"metersPerDegreeLat":111000,"metersPerDegreeLon":88000},
            "counts":{"roads":1,"detailBuildings":1,"coarseBuildings":0,"signals":0}
        })
    }

    impl Package {
        fn new(id: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "eo-district-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            let package = Self(path);
            package.put(
                CITY,
                &json!({
                    "meta":metadata(id),
                    "roads":[{"id":31,"highway":"residential","points":[0,6,40,6]}],
                    "detailBuildings":[building("ds182","office",0)]
                }),
            );
            package.put(
                PACK,
                &json!({
                    "meta":{"residentMapId":id},
                    "detailBuildings":[building("ds9087","yes",12),building("unknown","yes",24)]
                }),
            );
            package
        }

        fn put(&self, name: &str, value: &Value) {
            let file = File::create(self.0.join(name)).unwrap();
            if name.ends_with(".gz") {
                let mut gzip = GzEncoder::new(file, Compression::fast());
                serde_json::to_writer(&mut gzip, value).unwrap();
                gzip.finish().unwrap();
            } else {
                serde_json::to_writer(file, value).unwrap();
            }
        }

        fn read(&self, name: &str) -> Value {
            local(&self.0.canonicalize().unwrap(), name)
                .unwrap()
                .unwrap()
        }
    }

    #[test]
    fn equal_frames_do_not_alias_and_only_authored_roles_are_indexed() {
        let a = Package::new("harbor-east");
        let b = Package::new("harbor-west");
        for (package, id) in [(&a, "harbor-east"), (&b, "harbor-west")] {
            let mut pack = package.read(PACK);
            pack["detailBuildings"][0]["amenity"] = json!("cafe");
            package.put(PACK, &pack);
            // A broken unrelated survey must be irrelevant even when present.
            fs::write(package.0.join("sf-lots-parks.json.gz"), b"foreign").unwrap();
            let district = load(&package.0).unwrap();
            assert_eq!(district.map_id(), id);
            assert_eq!(district.city.meta.resident_map_id.as_deref(), Some(id));
            assert_eq!(district.city.roads.len(), 1);
            assert_eq!(district.city.buildings.len(), 3);
            assert!(district.city.ground_plan.is_none());
            assert_eq!(district.places.len(), 2);
            for (building, kind, x) in [
                ("ds182", PlaceKind::Workplace, 4.),
                ("ds9087", PlaceKind::Cafe, 16.),
            ] {
                let ids = district.places.by_building(building);
                assert_eq!(ids.len(), 1);
                let place = district.places.get(ids[0]).unwrap();
                assert_eq!(place.building_id, building);
                assert_eq!(place.kind, kind);
                assert_eq!(place.door.pos, [x, 0.]);
                assert_eq!(place.door.normal, [0., -1.]);
            }
            assert!(district.places.by_building("unknown").is_empty());
        }
        let a = load(&a.0).unwrap();
        let b = load(&b.0).unwrap();
        assert_eq!(a.city.meta.center.lat, b.city.meta.center.lat);
        assert_eq!(a.city.meta.center.lon, b.city.meta.center.lon);
        assert_ne!(a.map_id(), b.map_id());
    }

    #[test]
    fn missing_documents_and_mixed_frames_or_ids_are_errors() {
        for name in [CITY, PACK] {
            let package = Package::new("east");
            fs::remove_file(package.0.join(name)).unwrap();
            assert!(load(&package.0).is_err());
        }
        let package = Package::new("east");
        let original = package.read(PACK);
        for meta in [
            json!({}),
            json!({"residentMapId":"west"}),
            json!({"residentMapId":"east","center":{"lat":37.6,"lon":-122.0}}),
            json!({"residentMapId":"east","projection":{
                "axes":AXES,"metersPerDegreeLat":111000,"metersPerDegreeLon":87000}}),
        ] {
            let mut mixed = original.clone();
            mixed["meta"] = meta;
            package.put(PACK, &mixed);
            assert!(load(&package.0).is_err());
        }
        package.put(PACK, &original);
        let mut city = package.read(CITY);
        city["meta"]
            .as_object_mut()
            .unwrap()
            .remove("residentMapId");
        package.put(CITY, &city);
        assert!(load(&package.0).is_err());
    }

    #[test]
    fn supplement_is_optional_but_a_present_file_is_strict() {
        let package = Package::new("east");
        assert!(load(&package.0).is_ok());
        let mut supplement = json!({"meta":{"residentMapId":"east"},
            "buildings":[building("ds1311","house",36)]});
        package.put(SUPPLEMENT, &supplement);
        let district = load(&package.0).unwrap();
        assert_eq!(district.city.merge.supplement_records, 1);
        assert_eq!(district.places.by_building("ds1311").len(), 1);
        supplement["meta"]["residentMapId"] = json!("west");
        package.put(SUPPLEMENT, &supplement);
        assert!(load(&package.0).is_err());
        fs::write(package.0.join(SUPPLEMENT), b"{").unwrap();
        assert!(load(&package.0).is_err());
        fs::remove_file(package.0.join(SUPPLEMENT)).unwrap();
        fs::write(package.0.join(PACK), b"{}").unwrap();
        assert!(load(&package.0).is_err());
    }

    #[test]
    fn rejects_unsafe_names_invalid_frames_and_degenerate_geometry_before_merge() {
        for id in [
            "", "../sf", "SF", "a--b", "east-", "x/y", "-x", "x ", "x\\y",
        ] {
            assert!(!valid_map_id(id));
        }
        assert!(!valid_map_id(&"a".repeat(65)));
        let package = Package::new("east");
        let original = package.read(CITY);
        for (field, value) in [
            ("metersPerDegreeLat", json!(0)),
            ("metersPerDegreeLon", json!(-4)),
            ("axes", json!("north")),
            ("metersPerDegreeLat", json!(1)),
        ] {
            let mut city = original.clone();
            city["meta"]["projection"][field] = value;
            package.put(CITY, &city);
            assert!(load(&package.0).is_err());
        }
        package.put(CITY, &original);
        let original = package.read(PACK);
        for (field, value) in [
            ("id", json!("")),
            ("id", json!("sf-building-ds182")),
            ("id", json!("unknown")),
            ("points", json!([0, 0, 1, 1, 2, 2])),
            ("points", json!([0, 0, 2, 0, 2, 2, 0])),
            ("points", json!([0, 0, 2, 0, 2, 0, 0, 2])),
            ("points", json!([0, 0, 3, 3, 0, 3, 2, 0])),
            ("points", json!([1e20, 0, 1e20, 2, 1e20, 4])),
            ("supersedes", json!(["missing"])),
        ] {
            let mut pack = original.clone();
            pack["detailBuildings"][0][field] = value;
            package.put(PACK, &pack);
            assert!(load(&package.0).is_err());
        }
    }
}
