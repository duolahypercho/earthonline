//! Loaders for the San Francisco data the browser game ships under
//! `public/data/sf/`. Plain structs, no rendering. Each decoder mirrors the
//! JavaScript reader named in its doc comment; `native/README.md` documents
//! the formats.

use anyhow::{Context, Result, anyhow, bail};
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

mod bridge_readings;
mod toll_readings;
pub mod toll_plaza;
pub mod bridge_survey;
pub mod skyway_readings;
pub mod parking_junctions;
pub mod movable_spans;
pub mod shelf;
pub mod decks; // roof decks the bare-earth survey keeps as ground, brought down to the streets' grade (--no-deck-ground)
pub mod drive_next; // (`--drive-next`) the DRIVE team's switches
pub mod detail_ground; // a finer drawn ground than the 8 m grid, when a provider is set (none yet)
pub mod one_ground; // (`--one-ground`) one ground height for the streets, the terrain, the seats and collision (TE1)
pub mod external; // where the optional open assets are read from (<repo>/external/<set>, or the set's variable)
pub mod planet;
pub mod geo; // latitude, longitude and height above mean sea level to game coordinates
pub mod osm_buildings;
pub mod stature; // the drawn adults at the mean US adult height of their sex (`--no-real-stature`)
pub mod groundscale; // the street size (1:1 since 2026-12-03; the withdrawn 1.25 plan for A/B)
pub mod lidar_buildings; // per-building 3D roof, setback and penthouse massing from external/lidar
pub mod building_record; // the building record (BU2): footprint, lidar height, assessor roll, ground floor, per field with its confidence
pub mod bikeways; // each street segment's bike facility: class, two-way, barrier, green paint (DataSF / SFMTA)
pub mod lithology; // the city's bedrock map (USGS geologic map units as rock classes)
pub mod pavement; // each street segment's pavement condition and last resurfacing (DataSF PCI)
pub mod places; // semantic SF place index (homes, workplaces, supermarkets, cafes, landmarks) for `--npc-life`
pub mod parking_census; // (parking plan P10) kerbside parking supply: census, meters, blue zones (DataSF / SFMTA)
pub mod street_survey; // kerbside parking (regulations, meters) and mid-block signalised crossings (DataSF / SFMTA)
pub mod roof_colours; // measured roof colours (aerial imagery)
pub mod sf_surveys; // single-owner bundle of SF street, bikeway, parking, garage, lot, stop & turn surveys
pub mod sim_source;
pub mod standards;
pub mod material_record; // one sourced record per material, or per car's driving settings: value, bounds, unit, source
pub mod material_live; // the records a running game may change, and their save
pub mod optics;
pub mod scoped; // a setting's value for one thing, one asset or material, one place or the world
pub mod tables; // the crates' data/ tables read at run time, the binaries' built-in copies as fallback (--no-live-data)
pub mod street_contract; // single-owner shared wire contract types (signs, signals, controls, multimodal)
pub mod tree_sizes; // the street trees' trunk sizes (DataSF) and the Urban Tree Database allometry
pub mod vehicle_profile; // one file a car (data/vehicle-profiles/): what its model cannot say
pub mod veg_cells; // (V0) vegetation per 100 m cell from the data on disk: cover, heights, stems (structural tools)
pub mod way_traffic; // each drivable way's direction and lanes per direction from a pinned OSM snapshot (--no-osm-way-tags)
pub use standards::{CaStandards, Rulebook};

/// Where the repository's data lives.
#[derive(Clone, Debug)]
pub struct DataPaths {
    /// Repository root (holds `public/` and `scripts/`).
    pub repo_root: PathBuf,
}

impl DataPaths {
    /// `EO_REPO_ROOT` if set, else the first ancestor of the current directory
    /// or of this crate's manifest directory that holds `public/data/sf/sf-city.json.gz`.
    pub fn discover() -> Result<Self> {
        if let Ok(root) = std::env::var("EO_REPO_ROOT") {
            let p = PathBuf::from(root);
            if p.join("public/data/sf/sf-city.json.gz").is_file() {
                return Ok(Self { repo_root: p });
            }
            bail!("EO_REPO_ROOT={} has no public/data/sf/sf-city.json.gz", p.display());
        }
        let mut starts = vec![];
        if let Ok(cwd) = std::env::current_dir() {
            starts.push(cwd);
        }
        if let Ok(exe) = std::env::current_exe() {
            starts.push(exe);
        }
        starts.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
        for start in starts {
            for dir in start.ancestors() {
                if dir.join("public/data/sf/sf-city.json.gz").is_file() {
                    return Ok(Self { repo_root: dir.to_path_buf() });
                }
            }
        }
        bail!("could not find public/data/sf/sf-city.json.gz above the working directory; set EO_REPO_ROOT")
    }

    pub fn sf(&self, name: &str) -> PathBuf {
        self.repo_root.join("public/data/sf").join(name)
    }
}

/// The cooked-data folder of the builders that write beside the model
/// cache (the hill builder, `eo_hills::cache_dir`; the vegetation cells,
/// `veg_cells::lidar_path`): `EO_NATIVE_CACHE` as set (even when empty, as
/// `eo_assets::default_cache_dir` reads it), else `native/cache`. One rule,
/// so a cook and its reader find the same file.
pub fn native_cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("EO_NATIVE_CACHE") {
        return p.into();
    }
    native_dir().join("cache")
}

/// The workspace's `native/` folder: each crate's `data/` tables,
/// `native/assets/` and the model cache.
///
/// The folder this binary was built in, while it is still there (any
/// checkout, so a build reads its own tables as before). Otherwise, for a
/// packaged build moved to another computer (scripts/release/package.sh keeps
/// the repository's layout), the `native/` folder under the root
/// [`DataPaths::discover`] finds from the working directory or the executable.
pub fn native_dir() -> PathBuf {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let built = Path::new(env!("CARGO_MANIFEST_DIR")).parent().map(Path::to_path_buf).unwrap_or_default();
        pick_native_dir(built, || DataPaths::discover().ok().map(|p| p.repo_root))
    })
    .clone()
}

/// [`native_dir`]'s choice: `built` while it holds this workspace, else
/// `native/` under the discovered root when there is one, else `built`
/// (whose reads then fail and name the path).
fn pick_native_dir(built: PathBuf, repo_root: impl FnOnce() -> Option<PathBuf>) -> PathBuf {
    if built.join("eo-data").is_dir() {
        return built;
    }
    repo_root().map(|r| r.join("native")).filter(|n| n.is_dir()).unwrap_or(built)
}

/// Read a file, gunzipping it when it starts with the gzip magic.
pub fn read_maybe_gzip(path: &Path) -> Result<Vec<u8>> {
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut out = Vec::with_capacity(raw.len() * 6);
        GzDecoder::new(&raw[..])
            .read_to_end(&mut out)
            .with_context(|| format!("gunzip {}", path.display()))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

// ---------------------------------------------------------------------------
// sf-city.json(.gz), sf-footprints.json.gz, sf-footprint-supplement.json
// ---------------------------------------------------------------------------

/// A record id: OSM ids are numbers, DataSF pack ids are strings ("ds10").
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Hash)]
#[serde(untagged)]
pub enum RecordId {
    Num(u64),
    Str(String),
}

impl RecordId {
    pub fn key(&self) -> String {
        match self {
            RecordId::Num(n) => n.to_string(),
            RecordId::Str(s) => s.clone(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct RawBuilding {
    pub id: RecordId,
    #[serde(default)]
    pub building: Option<String>,
    #[serde(default)]
    pub levels: Option<f64>,
    #[serde(default)]
    pub height: Option<f64>,
    #[serde(default)]
    pub area: Option<f64>,
    #[serde(default)]
    pub centroid: Option<[f64; 2]>,
    #[serde(default)]
    pub points: Vec<f64>,
    #[serde(default)]
    pub location: Option<String>,
    #[serde(default)]
    pub supersedes: Vec<RecordId>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub amenity: Option<String>,
    /// `tradeSource` (an OSM POI embedded in the footprint), e.g. "osm-poi".
    #[serde(rename = "tradeSource", default)]
    pub trade_source: Option<String>,
    /// The OSM address (`addr:housenumber` and `addr:street`), e.g.
    /// "427 Stockton Street" or "600;604 Bush Street".
    #[serde(default)]
    pub addr: Option<String>,
}

/// The source record's tags the kit classifier reads (slice 3), exactly as
/// the file carries them.
#[derive(Clone, Debug, Default)]
pub struct BuildingTags {
    /// OSM `building` (pack records: "yes").
    pub building: String,
    pub amenity: String,
    pub name: String,
    pub levels: Option<f64>,
    /// The file's own `height` and `area` (before `resolveSourceHeight`).
    pub height: Option<f64>,
    pub area: Option<f64>,
    pub trade_source: Option<String>,
    /// The OSM address as the file carries it (empty: none recorded).
    pub addr: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RawRoad {
    pub id: RecordId,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub highway: String,
    /// `true`, `false`, or `-1` (one-way against the way's direction).
    #[serde(default)]
    pub oneway: serde_json::Value,
    #[serde(default)]
    pub lanes: Option<f64>,
    #[serde(default)]
    pub maxspeed: String,
    #[serde(default)]
    pub sidewalk: String,
    #[serde(default)]
    pub layer: serde_json::Value,
    #[serde(default)]
    pub bridge: bool,
    #[serde(default)]
    pub tunnel: bool,
    #[serde(default)]
    pub points: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Projection {
    #[serde(rename = "metersPerDegreeLat")]
    pub meters_per_degree_lat: f64,
    #[serde(rename = "metersPerDegreeLon")]
    pub meters_per_degree_lon: f64,
    pub axes: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct LatLon {
    pub lat: f64,
    pub lon: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct StreetDesign {
    #[serde(rename = "roadSurfaceLift", default)]
    pub road_surface_lift: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CityCounts {
    pub roads: usize,
    #[serde(rename = "detailBuildings")]
    pub detail_buildings: usize,
    #[serde(rename = "coarseBuildings")]
    pub coarse_buildings: usize,
    pub signals: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CityMeta {
    pub center: LatLon,
    pub projection: Projection,
    pub counts: CityCounts,
    #[serde(rename = "streetDesign")]
    pub street_design: Option<StreetDesign>,
}

#[derive(Debug, Deserialize)]
struct RawCity {
    meta: CityMeta,
    #[serde(default)]
    roads: Vec<RawRoad>,
    #[serde(rename = "detailBuildings", default)]
    detail_buildings: Vec<RawBuilding>,
    #[serde(default)]
    signals: Vec<[f64; 2]>,
}

#[derive(Debug, Deserialize)]
struct RawPack {
    #[serde(rename = "detailBuildings")]
    detail_buildings: Vec<RawBuilding>,
}

#[derive(Debug, Deserialize)]
struct RawSupplement {
    buildings: Vec<RawBuilding>,
}

/// Which file a building came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildingSource {
    /// `sf-city.json` `detailBuildings` (OpenStreetMap extract).
    Extract,
    /// `sf-footprint-supplement.json` (records keyed to authored buildings).
    Supplement,
    /// `sf-footprints.json.gz` (DataSF footprint pack).
    Pack,
}

/// One building as this slice draws it: a footprint ring extruded to `height`.
#[derive(Clone, Debug)]
pub struct Building {
    pub id: String,
    pub source: BuildingSource,
    /// Resolved height in metres (`resolveSourceHeight`, then the 3 m floor).
    pub height: f32,
    /// Footprint ring, world metres (x east, z south), as the file lists it
    /// minus a closing duplicate of the first point.
    pub ring: Vec<[f32; 2]>,
    /// The file repeated the first point at the end (`ring` dropped it).
    pub closed: bool,
    /// The flat `points` array as the file lists it (f64, closing duplicate
    /// kept): what `flatToPoints` gives the JS record.
    pub points: Vec<f64>,
    /// The tags the kit classifier reads.
    pub tags: BuildingTags,
}

impl Building {
    /// The polygon exactly as the JS record carries it (`flatToPoints`, which
    /// keeps a closing duplicate): what index-based code such as a front edge
    /// number refers to.
    pub fn record_polygon(&self) -> Vec<[f32; 2]> {
        let mut p = self.ring.clone();
        if self.closed {
            p.push(self.ring[0]);
        }
        p
    }
}

/// A road way. Only geometry and the tags this slice reads.
#[derive(Clone, Debug)]
pub struct Road {
    pub id: String,
    pub name: String,
    pub highway: String,
    pub lanes: u32,
    pub maxspeed: String,
    pub bridge: bool,
    pub tunnel: bool,
    /// The OSM `layer` tag (`layer_of`): 0 at grade or untagged, positive
    /// above, negative below.
    pub layer: i32,
    pub points: Vec<[f32; 2]>,
    /// The same points at the file's f64 precision (slice 3: the kit's street index).
    pub points64: Vec<[f64; 2]>,
}

/// A way's OSM `layer` tag as the city file writes it: a number, a numeric
/// string (`"-1"`), or absent. Absent, empty or not a whole number is 0
/// (at grade).
pub fn layer_of(v: &serde_json::Value) -> i32 {
    match v {
        serde_json::Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64)).map_or(0, |l| l.clamp(i32::MIN as i64, i32::MAX as i64) as i32),
        serde_json::Value::String(s) => s.trim().parse::<i32>().unwrap_or(0),
        _ => 0,
    }
}

/// Counts that explain how the building set was merged.
#[derive(Clone, Debug, Default)]
pub struct MergeReport {
    pub extract_records: usize,
    pub pack_records: usize,
    pub supplement_records: usize,
    pub pack_dropped_for_supplement: usize,
    pub superseded_ids: usize,
    pub extract_dropped_superseded: usize,
    pub dropped_not_at_grade: usize,
    pub dropped_landmark_excluded: usize,
    pub dropped_degenerate: usize,
}

#[derive(Debug)]
pub struct City {
    pub meta: CityMeta,
    pub buildings: Vec<Building>,
    pub roads: Vec<Road>,
    pub signals: usize,
    pub merge: MergeReport,
    /// what the ground plan did (None at scale 1).
    pub ground_plan: Option<groundscale::PlanReport>,
}

/// Centroid distance under which a supplement record replaces its pack copy
/// (`SUPPLEMENT_PACK_MATCH_M` in src/citygen/sf-data.js).
pub const SUPPLEMENT_PACK_MATCH_M: f64 = 1.2;

/// Footprint-pack rings a surveyed street has replaced
/// (`SUPERSEDED_FOOTPRINTS` in src/world/buildings/surface-footprints.js).
pub const SUPERSEDED_FOOTPRINTS: &[&str] = &["ds182", "ds1311"];

/// Records a landmark excludes as not-a-building
/// (`landmark.excludes` in src/world/landmarks/landmark-registry.js).
pub const LANDMARK_EXCLUDED_RECORDS: &[&str] = &["ds9087", "ds62170", "432712476"];

/// `defaultLevels` in src/citygen/sf-data.js.
fn default_levels(area: f64) -> f64 {
    if area > 2600.0 {
        8.0
    } else if area > 1200.0 {
        5.0
    } else if area > 450.0 {
        3.0
    } else {
        2.0
    }
}

/// The ground plan's one start-up line (once a process).
fn plan_report(r: &groundscale::PlanReport, s: f64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "groundscale: ground plan x{s} ({}): {} hand-built records moved whole ({} groups of touching buildings, largest {}; {} touching pairs left apart, {} seams between them filled, widest {:.1} m), {} facade edges held on their scaled street line (fronts within {:.2} m, other street faces within {:.2} m), {} vertices of {} neighbouring records pulled to them (largest pull {:.2} m)",
            groundscale::source(),
            r.moved,
            r.clusters.len(),
            r.clusters.first().copied().unwrap_or(1),
            r.open_seams,
            r.seams_filled,
            r.widest_seam_m,
            r.street_edges,
            r.worst_front_m,
            r.worst_street_edge_m,
            r.pulled_vertices,
            r.pulled_records,
            r.worst_pull_m
        )
    });
}

/// Shoelace area of a flat ring, square metres.
pub fn ring_area(ring: &[[f32; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0f64;
    for i in 0..n {
        let p = ring[i];
        let q = ring[(i + 1) % n];
        a += p[0] as f64 * q[1] as f64 - q[0] as f64 * p[1] as f64;
    }
    (a * 0.5).abs()
}

/// `--tower-heights` (off by default, last form wins): a record that the
/// researched tower table (`assets/sf-tower-records.json`) matches surely, and
/// whose footprint is one tower's, takes the published height.
pub fn tower_heights() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::args().fold(false, |v, a| match a.as_str() {
            "--tower-heights" => true,
            "--no-tower-heights" => false,
            _ => v,
        })
    })
}

/// The tag in the kit tile cache key (empty off).
pub fn tower_heights_tag() -> &'static str {
    if tower_heights() { "tower-heights-v2" } else { "" }
}

/// Past this a footprint is a podium or a block, not one tower, m2.
const TOWER_FOOTPRINT_MAX_M2: f64 = 4500.0;

/// The published height of the tower at record `key`, where the table is sure
/// of the match and the footprint (`area`, m2) can carry one tower.
pub fn published_height(key: &str, area: f64) -> Option<f64> {
    static TABLE: std::sync::OnceLock<std::collections::HashMap<String, f64>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let json: serde_json::Value = serde_json::from_str(include_str!("../../assets/sf-tower-records.json")).expect("sf-tower-records.json");
        let rows = json["towers"].as_array().cloned().unwrap_or_default();
        rows.iter()
            .filter(|r| r["height_sure"] == true)
            .filter_map(|r| Some((r["key"].as_str()?.to_string(), r["height_m"].as_f64()?)))
            .collect()
    });
    let h = table.get(key.strip_prefix("sf-building-").unwrap_or(key))?;
    (area <= TOWER_FOOTPRINT_MAX_M2).then_some(*h)
}

/// The outline file's towers, as footprint records with their published height.
fn tower_outlines() -> Vec<RawBuilding> {
    let json: serde_json::Value = serde_json::from_str(include_str!("../../assets/sf-tower-outlines.json")).expect("sf-tower-outlines.json");
    let rows = json["towers"].as_array().cloned().unwrap_or_default();
    rows.iter()
        .filter_map(|r| {
            let row = serde_json::json!({ "id": r["id"].as_str()?.parse::<u64>().ok()?, "building": "yes", "name": r["name"], "height": r["height_m"], "points": r["points"] });
            serde_json::from_value(row).ok()
        })
        .collect()
}

#[cfg(test)]
mod tower_height_tests {
    #[test]
    fn every_outline_in_the_file_reads_as_a_footprint_record() {
        let towers = super::tower_outlines();
        assert_eq!(towers.len(), 11);
        assert!(towers.iter().all(|t| t.height.is_some_and(|h| h > 60.0) && t.points.len() >= 6));
    }

    #[test]
    fn only_sure_matches_on_a_tower_sized_footprint_take_the_published_height() {
        assert!(super::published_height("sf-building-288511106", 3442.0).is_some_and(|h| h > 230.0), "555 California");
        assert!(super::published_height("288511106", 9000.0).is_none(), "a block is not a tower");
        assert!(super::published_height("260320982", 4000.0).is_none(), "one record, two towers");
    }
}

/// `resolveSourceHeight` in src/citygen/sf-data.js, then the `Math.max(3, h)`
/// floor its callers apply. The civic LiDAR override (`civicHeightOr`) is not
/// applied by this slice.
pub fn resolve_height(b: &RawBuilding, area: f64) -> f64 {
    if let Some(h) = b.height {
        if h > 0.0 {
            return h.max(3.0);
        }
    }
    let declared = b.levels.unwrap_or(0.0);
    let levels = if declared > 1.0 { declared } else { default_levels(area) };
    (levels * 3.2).max(3.0)
}

fn flat_to_ring(points: &[f64]) -> (Vec<[f32; 2]>, bool) {
    let mut ring: Vec<[f32; 2]> = points.chunks_exact(2).map(|c| [c[0] as f32, c[1] as f32]).collect();
    // Drop a closing duplicate if present.
    let closed = ring.len() > 1 && ring.first() == ring.last();
    if closed {
        ring.pop();
    }
    (ring, closed)
}

fn parse_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let bytes = read_maybe_gzip(path)?;
    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))
}

impl City {
    /// Load the extract, the footprint pack and the supplement, and merge them
    /// the way `fetchSfSources` in src/citygen/sf-data.js does when the
    /// footprint pack is enabled (the stream worker and the boot window).
    /// on this process's ground plan (`groundscale::scale()`).
    pub fn load(paths: &DataPaths) -> Result<City> {
        Self::load_at(paths, groundscale::scale())
    }

    /// the city on the ground plan of scale `s` (1.0: as surveyed),
    /// whatever this process's own scale is (the ground-plan test compares both).
    pub fn load_at(paths: &DataPaths, s: f64) -> Result<City> {
        let mut raw: RawCity = parse_json(&paths.sf("sf-city.json.gz"))?;
        if raw.meta.projection.axes != "x east, z south, metres" {
            bail!("sf-city.json: unexpected frame '{}'", raw.meta.projection.axes);
        }
        let pack: RawPack = parse_json(&paths.sf("sf-footprints.json.gz"))?;
        let supplement: Vec<RawBuilding> = match parse_json::<RawSupplement>(&paths.sf("sf-footprint-supplement.json")) {
            Ok(s) => s.buildings,
            Err(_) => vec![],
        };
        let mut merge = MergeReport {
            extract_records: raw.detail_buildings.len(),
            pack_records: pack.detail_buildings.len(),
            supplement_records: supplement.len(),
            ..Default::default()
        };

        // Pack records within 1.2 m of a supplement centroid give way to it.
        // Bucket supplement centroids on a 4 m grid so this stays linear.
        let mut grid: std::collections::HashMap<(i64, i64), Vec<[f64; 2]>> = Default::default();
        for s in &supplement {
            if let Some(c) = s.centroid {
                grid.entry(((c[0] / 4.0).floor() as i64, (c[1] / 4.0).floor() as i64)).or_default().push(c);
            }
        }
        let near_supplement = |c: [f64; 2]| -> bool {
            let (gx, gz) = ((c[0] / 4.0).floor() as i64, (c[1] / 4.0).floor() as i64);
            for dx in -1..=1 {
                for dz in -1..=1 {
                    if let Some(v) = grid.get(&(gx + dx, gz + dz)) {
                        if v.iter().any(|s| (s[0] - c[0]).hypot(s[1] - c[1]) <= SUPPLEMENT_PACK_MATCH_M) {
                            return true;
                        }
                    }
                }
            }
            false
        };
        let pack_kept: Vec<RawBuilding> = pack
            .detail_buildings
            .into_iter()
            .filter(|b| !b.centroid.map(near_supplement).unwrap_or(false))
            .collect();
        merge.pack_dropped_for_supplement = merge.pack_records - pack_kept.len();

        let superseded: HashSet<String> = pack_kept.iter().flat_map(|b| b.supersedes.iter().map(|i| i.key())).collect();
        merge.superseded_ids = superseded.len();
        let extract_kept: Vec<RawBuilding> =
            raw.detail_buildings.into_iter().filter(|b| !superseded.contains(&b.id.key())).collect();
        merge.extract_dropped_superseded = merge.extract_records - extract_kept.len();

        let mut buildings = Vec::with_capacity(extract_kept.len() + supplement.len() + pack_kept.len());
        let tagged = extract_kept
            .into_iter()
            .map(|b| (b, BuildingSource::Extract))
            .chain(supplement.into_iter().map(|b| (b, BuildingSource::Supplement)))
            .chain(pack_kept.into_iter().map(|b| (b, BuildingSource::Pack)));
        // (`--tower-heights`) towers the city file has no outline of (tools/tower_outlines.py)
        let tagged: Vec<(RawBuilding, BuildingSource)> = tagged.collect();
        let outlines = if tower_heights() {
            let have: std::collections::HashSet<String> = tagged.iter().map(|(b, _)| b.id.key()).collect();
            tower_outlines().into_iter().filter(|b| !have.contains(&b.id.key())).collect()
        } else {
            vec![]
        };
        let tagged = tagged.into_iter().chain(outlines.into_iter().map(|b| (b, BuildingSource::Pack)));
        for (b, source) in tagged {
            let key = b.id.key();
            if b.location.as_deref() == Some("underground") || SUPERSEDED_FOOTPRINTS.contains(&key.as_str()) {
                merge.dropped_not_at_grade += 1;
                continue;
            }
            if LANDMARK_EXCLUDED_RECORDS.contains(&key.as_str()) {
                merge.dropped_landmark_excluded += 1;
                continue;
            }
            let (ring, closed) = flat_to_ring(&b.points);
            let area = ring_area(&ring);
            if ring.len() < 3 || area <= 0.0 {
                merge.dropped_degenerate += 1;
                continue;
            }
            let mut height = resolve_height(&b, area) as f32; // on the unscaled area (heights stay real)
            let published = tower_heights().then(|| published_height(&key, area)).flatten();
            let mut recorded = b.height;
            if let Some(h) = published {
                height = h as f32; // (`--tower-heights`) the one place a record's height is read
                recorded = Some(h);
            }
            let tags = BuildingTags {
                building: b.building.clone().unwrap_or_default(),
                amenity: b.amenity.clone().unwrap_or_default(),
                name: b.name.clone().unwrap_or_default(),
                levels: b.levels,
                height: recorded,
                area: b.area,
                trade_source: b.trade_source.clone(),
                addr: b.addr.clone().unwrap_or_default(),
            };
            buildings.push(Building { id: key, source, height, ring, closed, points: b.points, tags });
        }

        // the records on the scaled ground plan (`groundscale::GroundPlan`):
        // the hand-built ones moved whole, real size; every other one scaled, its
        // vertices beside a hand-built one pulled to that one's real-size walls.
        let plan_report_of = if s != 1.0 {
            let moved = groundscale::hand_built_records(&paths.repo_root)?;
            let ways: Vec<Vec<[f64; 2]>> = raw.roads.iter().filter(|r| standards::is_vehicle_way(&r.highway)).map(|r| r.points.chunks_exact(2).map(|c| [c[0], c[1]]).collect()).collect();
            let records: Vec<(&str, &[f64])> = buildings.iter().map(|b| (b.id.as_str(), b.points.as_slice())).collect();
            let mut plan = groundscale::GroundPlan::build(s, &moved, &records, &ways);
            for b in buildings.iter_mut() {
                plan.place(&b.id, &mut b.points);
                b.ring = flat_to_ring(&b.points).0;
            }
            // each seam that opens between two back-to-back hand-built
            // buildings is built up by an infill record (a pack record `seam-A-B`,
            // as tall as the lower of the two, so its roof stays under both).
            for (a, b, ring) in &plan.seams {
                let h = |k: &str| buildings.iter().find(|r| r.id == k).map(|r| r.height).unwrap_or(0.0);
                let height = h(a).min(h(b));
                if height <= 0.0 {
                    continue;
                }
                let mut points: Vec<f64> = ring.iter().flat_map(|p| [p[0], p[1]]).collect();
                points.extend_from_slice(&[ring[0][0], ring[0][1]]);
                let tags = BuildingTags { building: "yes".into(), height: Some(height as f64), ..Default::default() };
                buildings.push(Building { id: format!("seam-{a}-{b}"), source: BuildingSource::Pack, height, ring: flat_to_ring(&points).0, closed: true, points, tags });
            }
            if s == groundscale::scale() {
                groundscale::set_record_shifts(plan.shifts.clone());
                plan_report(&plan.report, s);
            }
            Some(plan.report)
        } else {
            None
        };

        let gs = s;
        movable_spans::add_to(&mut raw.roads);
        toll_plaza::register_roads(&mut raw.roads);
        let roads = raw
            .roads
            .into_iter()
            .map(|r| Road {
                id: r.id.key(),
                name: r.name,
                highway: r.highway,
                lanes: r.lanes.map(|l| l.max(1.0) as u32).unwrap_or(1),
                maxspeed: r.maxspeed,
                bridge: r.bridge,
                tunnel: r.tunnel,
                layer: layer_of(&r.layer),
                points: r.points.chunks_exact(2).map(|c| [(c[0] * gs) as f32, (c[1] * gs) as f32]).collect(), // * gs
                points64: r.points.chunks_exact(2).map(|c| [c[0] * gs, c[1] * gs]).collect(),                 // * gs
            })
            .collect();

        Ok(City { signals: raw.signals.len(), meta: raw.meta, buildings, roads, merge, ground_plan: plan_report_of })
    }
}

// ---------------------------------------------------------------------------
// sf-elevation.bin.gz  (src/world/terrain/sf-elevation-grid.js)
// ---------------------------------------------------------------------------

pub const SF_ELEVATION_GRID_VERSION: &str = "sf-elevation-3dep-cudem-v2";
/// Game y of NAVD88 zero (`SF_ELEVATION_NAVD88_TO_GAME_Y`).
pub const NAVD88_TO_GAME_Y: f64 = -(0.969 + 0.55);
/// `SF_ELEVATION_SEA_FLOOR_Y`.
pub const SEA_FLOOR_Y: f64 = -0.55 - 2.5;
/// Mean sea level in game y (`SEA_LEVEL_Y` in src/citygen/shoreline.js).
pub const SEA_LEVEL_Y: f64 = -0.55;

#[derive(Clone, Debug, Deserialize)]
pub struct ElevationMeta {
    pub version: String,
    #[serde(rename = "originX")]
    pub origin_x: f64,
    #[serde(rename = "originZ")]
    pub origin_z: f64,
    #[serde(rename = "cellSize")]
    pub cell_size: f64,
    pub width: usize,
    pub height: usize,
    pub nodata: i32,
}

#[derive(Clone)]
pub struct ElevationGrid {
    pub meta: ElevationMeta,
    /// Lidar plane in game y; NaN where the lidar has nothing.
    pub lidar: Vec<f32>,
    /// Topobathy plane, NAVD88 centimetres; `meta.nodata` where absent.
    pub topobathy: Vec<i16>,
    /// the height scale `sample` applies about mean sea level
    /// (`groundscale::lift_by`; 1.0 from `decode`, the process's
    /// `groundscale::height_scale()` from `load`).
    pub height_scale: f64,
}

impl ElevationGrid {
    pub fn load(paths: &DataPaths) -> Result<Self> {
        let mut g = Self::decode(&read_maybe_gzip(&paths.sf("sf-elevation.bin.gz"))?)?;
        // (`--no-deck-ground`) the roof decks the survey keeps as ground, down to the streets' grade
        if let Some(t) = decks::table() {
            if let Err(e) = decks::apply(t, &mut g) {
                eprintln!("deck ground: {e:#}; the ground as surveyed");
            }
        }
        // the grid's horizontal frame scaled (origin and cell), its heights not:
        // the ground under a scaled street is the ground that was under the real one.
        let gs = groundscale::scale();
        if gs != 1.0 {
            g.meta.origin_x *= gs;
            g.meta.origin_z *= gs;
            g.meta.cell_size *= gs;
        }
        // and the heights above sea level follow the plan (every grade the surveyed one).
        g.height_scale = groundscale::height_scale();
        Ok(g)
    }

    /// `decodeSfElevation(bytes, { approachFills: false })`.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 || &bytes[0..4] != b"EOEL" {
            bail!("sf-elevation: bad magic");
        }
        let header_bytes = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let meta: ElevationMeta = serde_json::from_slice(&bytes[8..8 + header_bytes])?;
        if meta.version != SF_ELEVATION_GRID_VERSION {
            bail!("sf-elevation: expected {SF_ELEVATION_GRID_VERSION}, got {}", meta.version);
        }
        let count = meta.width * meta.height;
        let body = 8 + header_bytes;
        if bytes.len() != body + count * 4 {
            bail!("sf-elevation: {} bytes, expected {}", bytes.len(), body + count * 4);
        }
        let nodata = meta.nodata as i16;
        let rd = |i: usize| i16::from_le_bytes([bytes[i], bytes[i + 1]]);
        let mut lidar = vec![0f32; count];
        let mut topobathy = vec![0i16; count];
        for z in 0..meta.height {
            let row = z * meta.width;
            let mut prev: i32 = 0;
            for x in 0..meta.width {
                let d = rd(body + (row + x) * 2);
                if d == nodata {
                    lidar[row + x] = f32::NAN;
                    continue;
                }
                prev += d as i32;
                lidar[row + x] = (prev as f64 / 100.0 + NAVD88_TO_GAME_Y) as f32;
            }
        }
        let fill = body + count * 2;
        for z in 0..meta.height {
            let row = z * meta.width;
            let mut prev: i32 = 0;
            for x in 0..meta.width {
                let d = rd(fill + (row + x) * 2);
                if d == nodata {
                    topobathy[row + x] = nodata;
                    continue;
                }
                prev += d as i32;
                topobathy[row + x] = prev as i16;
            }
        }
        Ok(Self { meta, lidar, topobathy, height_scale: 1.0 })
    }

    pub fn max_x(&self) -> f64 {
        self.meta.origin_x + self.meta.width as f64 * self.meta.cell_size
    }
    pub fn max_z(&self) -> f64 {
        self.meta.origin_z + self.meta.height as f64 * self.meta.cell_size
    }

    /// The bilinear sampler of `createGridSampler` (no bridge-approach profile).
    /// None outside the grid. hills: on this grid's heights (`height_scale`
    /// about mean sea level; the surveyed height at 1.0).
    pub fn sample(&self, x: f64, z: f64) -> Option<f64> {
        let y = self.sample_surveyed(x, z)?;
        Some(groundscale::lift_by(y, self.height_scale))
    }

    /// `sample` on the surveyed heights (before `height_scale`).
    pub fn sample_surveyed(&self, x: f64, z: f64) -> Option<f64> {
        let m = &self.meta;
        if !(x >= m.origin_x && x <= self.max_x() && z >= m.origin_z && z <= self.max_z()) {
            return None;
        }
        let (w, h) = (m.width as i64, m.height as i64);
        let inv = 1.0 / m.cell_size;
        let fx = (x - m.origin_x) * inv - 0.5;
        let fz = (z - m.origin_z) * inv - 0.5;
        let mut x0 = fx.floor() as i64;
        let mut z0 = fz.floor() as i64;
        let tx = fx - x0 as f64;
        let tz = fz - z0 as f64;
        let mut x1 = x0 + 1;
        let mut z1 = z0 + 1;
        if x0 < 0 {
            x0 = 0;
        }
        if x1 >= w {
            x1 = w - 1;
        }
        if z0 < 0 {
            z0 = 0;
        }
        if z1 >= h {
            z1 = h - 1;
        }
        if x0 >= w {
            x0 = w - 1;
        }
        if z0 >= h {
            z0 = h - 1;
        }
        let idx = |xx: i64, zz: i64| (zz * w + xx) as usize;
        let hs = [
            self.lidar[idx(x0, z0)] as f64,
            self.lidar[idx(x1, z0)] as f64,
            self.lidar[idx(x0, z1)] as f64,
            self.lidar[idx(x1, z1)] as f64,
        ];
        let ws = [(1.0 - tx) * (1.0 - tz), tx * (1.0 - tz), (1.0 - tx) * tz, tx * tz];
        let nd = m.nodata as i16;
        let ts = [
            self.topobathy[idx(x0, z0)],
            self.topobathy[idx(x1, z0)],
            self.topobathy[idx(x0, z1)],
            self.topobathy[idx(x1, z1)],
        ];
        let lidar_ground = (0..4).any(|i| !hs[i].is_nan() && ts[i] == nd);
        if lidar_ground {
            if hs.iter().all(|v| !v.is_nan()) {
                return Some(hs[0] * ws[0] + hs[1] * ws[1] + hs[2] * ws[2] + hs[3] * ws[3]);
            }
            let (mut acc, mut wsum) = (0.0, 0.0);
            for i in 0..4 {
                if !hs[i].is_nan() {
                    acc += hs[i] * ws[i];
                    wsum += ws[i];
                }
            }
            if wsum > 1e-6 {
                return Some(acc / wsum);
            }
        }
        let (mut acc, mut wsum) = (0.0, 0.0);
        for i in 0..4 {
            if ts[i] != nd {
                acc += ts[i] as f64 * ws[i];
                wsum += ws[i];
            }
        }
        if wsum > 1e-6 {
            return Some(acc / wsum / 100.0 + NAVD88_TO_GAME_Y);
        }
        Some(SEA_FLOOR_Y)
    }

    /// Ground y, or the sea floor outside the grid.
    pub fn ground(&self, x: f64, z: f64) -> f64 {
        self.sample(x, z).unwrap_or(SEA_FLOOR_Y)
    }

    /// True when `(x, z)` lies inside the grid and at least one corner of its
    /// bilinear cell holds surveyed LiDAR or topobathy data (not a nodata hole
    /// that falls through to `SEA_FLOOR_Y`).
    pub fn has_data(&self, x: f64, z: f64) -> bool {
        let m = &self.meta;
        if !(x >= m.origin_x && x <= self.max_x() && z >= m.origin_z && z <= self.max_z()) {
            return false;
        }
        let (w, h) = (m.width as i64, m.height as i64);
        let inv = 1.0 / m.cell_size;
        let fx = (x - m.origin_x) * inv - 0.5;
        let fz = (z - m.origin_z) * inv - 0.5;
        let x0 = (fx.floor() as i64).clamp(0, w - 1);
        let z0 = (fz.floor() as i64).clamp(0, h - 1);
        let x1 = (x0 + 1).min(w - 1);
        let z1 = (z0 + 1).min(h - 1);
        let nd = m.nodata as i16;
        let idx = |xx: i64, zz: i64| (zz * w + xx) as usize;
        [(x0, z0), (x1, z0), (x0, z1), (x1, z1)].into_iter().any(|(xx, zz)| {
            let i = idx(xx, zz);
            !self.lidar[i].is_nan() || self.topobathy[i] != nd
        })
    }

    /// True where the cell holds lidar ground (not water, not topobathy only).
    pub fn is_lidar_ground_cell(&self, cx: usize, cz: usize) -> bool {
        let i = cz * self.meta.width + cx;
        !self.lidar[i].is_nan() && self.topobathy[i] == self.meta.nodata as i16
    }
}

// ---------------------------------------------------------------------------
// sf-land-cover.bin.gz  (src/world/stream/land-cover.js)
// ---------------------------------------------------------------------------

pub const LAND_COVER_MAGIC: u32 = 0x564f_434c; // 'LCOV'
pub const LAND_COVER_VERSION: u32 = 1;

/// Legacy survey projection used by city data, geodetic poses and rasters.
/// The regional plane preserves stored coordinates. Use `planet::LocalFrame`
/// for metric offsets in the curved world.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub center_lat: f64,
    pub center_lon: f64,
    pub m_per_deg_lat: f64,
    pub m_per_deg_lon: f64,
}

impl Frame {
    pub fn from_meta(meta: &CityMeta) -> Self {
        Self {
            center_lat: meta.center.lat,
            center_lon: meta.center.lon,
            m_per_deg_lat: meta.projection.meters_per_degree_lat,
            m_per_deg_lon: meta.projection.meters_per_degree_lon,
        }
    }
    /// `SF_FRAME`: centre 37.778, -122.4194; 110574 m/deg lat; 111320*cos(lat) m/deg lon.
    pub fn sf() -> Self {
        Self {
            center_lat: 37.778,
            center_lon: -122.4194,
            m_per_deg_lat: 110574.0,
            m_per_deg_lon: 111320.0 * (37.778f64).to_radians().cos(),
        }
    }
    /// Surveyed plan metres (x east, z south) to (lon, lat).
    pub fn to_lonlat(&self, x: f64, z: f64) -> (f64, f64) {
        (self.center_lon + x / self.m_per_deg_lon, self.center_lat - z / self.m_per_deg_lat)
    }
    /// (lon, lat) to surveyed plan metres.
    pub fn to_plan(&self, lon: f64, lat: f64) -> (f64, f64) {
        ((lon - self.center_lon) * self.m_per_deg_lon, (self.center_lat - lat) * self.m_per_deg_lat)
    }
    /// A point of the drawn (scaled) ground plan to (lon, lat).
    pub fn drawn_to_lonlat(&self, x: f64, z: f64, scale: f64) -> (f64, f64) {
        self.to_lonlat(x / scale, z / scale)
    }
    /// `unprojectXZ` (z is south, so north = -z).
    pub fn unproject(&self, x: f64, z: f64) -> (f64, f64) {
        let (lon, lat) = self.to_lonlat(x, z);
        (lat, lon)
    }
}

pub struct LandCover {
    pub width: usize,
    pub height: usize,
    pub west: f64,
    pub north: f64,
    pub d_lon: f64,
    pub d_lat: f64,
    pub classes: Vec<u8>,
    pub frame: Frame,
}

impl LandCover {
    pub fn load(paths: &DataPaths) -> Result<Self> {
        // a scaled world point unprojects to the lat/lon it had unscaled.
        let mut frame = Frame::sf();
        frame.m_per_deg_lat *= groundscale::scale();
        frame.m_per_deg_lon *= groundscale::scale();
        Self::decode(&read_maybe_gzip(&paths.sf("sf-land-cover.bin.gz"))?, frame)
    }

    /// `decodeLandCover`: Uint32 header [magic, version, width, height, 0,0,0,0],
    /// Float64 [west, north, dLon, dLat], Uint8 classes row 0 north.
    pub fn decode(bytes: &[u8], frame: Frame) -> Result<Self> {
        let u32_at = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let f64_at = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        if bytes.len() < 64 || u32_at(0) != LAND_COVER_MAGIC || u32_at(1) != LAND_COVER_VERSION {
            bail!("land cover pack: bad header");
        }
        let (width, height) = (u32_at(2) as usize, u32_at(3) as usize);
        if bytes.len() < 64 + width * height {
            return Err(anyhow!("land cover pack: truncated"));
        }
        Ok(Self {
            width,
            height,
            west: f64_at(32),
            north: f64_at(40),
            d_lon: f64_at(48),
            d_lat: f64_at(56),
            classes: bytes[64..64 + width * height].to_vec(),
            frame,
        })
    }

    /// `classAt`: bilinear class vote of the four pixel centres; 0 off the raster.
    pub fn class_at(&self, x: f64, z: f64) -> u8 {
        let (lat, lon) = self.frame.unproject(x, z);
        let fx = (lon - self.west) / self.d_lon - 0.5;
        let fz = (self.north - lat) / self.d_lat - 0.5;
        let c0 = fx.floor() as i64;
        let r0 = fz.floor() as i64;
        if c0 < 0 || r0 < 0 || c0 + 1 >= self.width as i64 || r0 + 1 >= self.height as i64 {
            return 0;
        }
        let (u, v) = (fx - c0 as f64, fz - r0 as f64);
        let (c0, r0) = (c0 as usize, r0 as usize);
        let votes = [
            (self.classes[r0 * self.width + c0], (1.0 - u) * (1.0 - v)),
            (self.classes[r0 * self.width + c0 + 1], u * (1.0 - v)),
            (self.classes[(r0 + 1) * self.width + c0], (1.0 - u) * v),
            (self.classes[(r0 + 1) * self.width + c0 + 1], u * v),
        ];
        // Accumulate in first-seen order; the first class to reach the max wins,
        // matching the JS `seen` iteration with a strict `>`.
        let mut seen: Vec<(u8, f64)> = Vec::with_capacity(4);
        for (k, w) in votes {
            if let Some(e) = seen.iter_mut().find(|e| e.0 == k) {
                e.1 += w;
            } else {
                seen.push((k, w));
            }
        }
        let mut best = 0u8;
        let mut best_w = -1.0;
        for (k, w) in seen {
            if w > best_w {
                best_w = w;
                best = k;
            }
        }
        best
    }
}

#[cfg(test)]
mod layer_tests {
    use super::layer_of;
    use serde_json::json;

    #[test]
    fn layer_reads_numbers_numeric_strings_and_absence() {
        for (v, want) in [(json!(1), 1), (json!(-2), -2), (json!(3.0), 3), (json!("1"), 1), (json!("-1"), -1), (json!(" 2 "), 2), (json!("0"), 0)] {
            assert_eq!(layer_of(&v), want, "{v}");
        }
        // absent (serde's default Null), empty, not a whole number, not a number: at grade.
        for v in [json!(null), json!(""), json!("1;2"), json!("bridge"), json!(1.5), json!(true), json!([1])] {
            assert_eq!(layer_of(&v), 0, "{v}");
        }
    }
}

#[cfg(test)]
mod native_dir_tests {
    use super::{native_dir, pick_native_dir};
    use std::path::{Path, PathBuf};

    #[test]
    fn a_checkout_reads_the_workspace_it_was_built_in() {
        let built = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        assert_eq!(native_dir(), built);
        assert!(native_dir().join("eo-street/data/street-city.json.gz").is_file());
        // the build folder wins even where a root elsewhere would be found.
        assert_eq!(pick_native_dir(built.clone(), || Some(PathBuf::from("/elsewhere"))), built);
    }

    #[test]
    fn a_moved_build_reads_native_beside_the_found_root() {
        let gone = std::env::temp_dir().join("eo-native-dir-test-no-such-build/native");
        let root = std::env::temp_dir().join(format!("eo-native-dir-test-{}", std::process::id()));
        std::fs::create_dir_all(root.join("native")).unwrap();
        assert_eq!(pick_native_dir(gone.clone(), || Some(root.clone())), root.join("native"));
        // no root found, or a root without native/: the build path, so a read names it.
        assert_eq!(pick_native_dir(gone.clone(), || None), gone);
        assert_eq!(pick_native_dir(gone.clone(), || Some(root.join("public"))), gone);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
