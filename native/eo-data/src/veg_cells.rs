//! (V0, structural tools) Vegetation per 100 m cell from the data on disk: canopy cover, canopy
//! height quantiles and stem counts, one layer per source, so the drawn trees can be held against
//! each (Docs/VEGETATION-PLAN.md section 2.2, "Structure against data": signals that can fail a
//! step, never pass one; section 8.3, step V0).
//!
//! Every layer is on the city's surveyed plan (x east, z south, metres at 1:1; the sf-city.json
//! frame), cut into square cells of [`CELL_M`] from the plan's origin ([`CellKey`]). A drawn
//! position under the ground-plan scale goes through [`CellKey::of_drawn`].
//!
//! The layers ([`Layer`]; each with its sources' SHA-256, licence and method):
//!
//! * `inventory`: the DataSF Street Tree List as shipped (`sf-tree-sizes.json.gz`, `TreeSizes`):
//!   every record a stem; the heights of the records with a measured trunk (not the list's
//!   placeholder DBH, `Young::placeholder_dbh_in`) from the Urban Tree Database allometry
//!   (`TreeSizes::size`). Quantiles per stem; no cover (the list holds stems, not crowns).
//! * `worldcover`: ESA WorldCover 10 m 2021 v200 as shipped (`sf-land-cover.bin.gz`; its pixels
//!   unchanged): the share of the cell's pixels in class 10, "Tree cover" (the product's legend;
//!   [`WORLDCOVER_TREE`]). No heights, no stems.
//! * `ggp-crowns`: the Golden Gate Park crowns segmented from the 2 m height map
//!   (`golden-gate-park-canopy.bin.gz`, EOC2, 6,651 crowns): each crown's ellipse on a 1 m grid.
//!   The layer observes the park's outline, the builder's own (`sf-lots-parks.json.gz` green
//!   [`GGP_GREEN_ID`], `native/tools/build-park-canopy.py`): every cell the outline meets is in
//!   the layer (cover 0 where no crown is), `observed` its share inside the outline; cover the
//!   share of those samples under a crown, heights over them (the tallest crown over each),
//!   stems the crowns centred in the cell.
//! * `lidar`: the USGS 3DEP point cloud of the hill-park areas in `external/lidar`, cooked by
//!   eo-hills (`cargo run --release -p eo-hills --example cook -- cells`, the trees cook's 1 m
//!   vegetation grid) into `<cache>/hills/veg-cells-lidar-v1.json` ([`LIDAR_FILE`]). Read by
//!   [`lidar`]; while that file is not cooked the layer is [`Status::Pending`].
//!
//! Heights are metres above the ground. Quantiles take the nearest rank, `(n - 1) p` rounded
//! ([`quantile`]: the rule of `eo_hills::trees::Spread`).

use crate::{DataPaths, LandCover, read_maybe_gzip, tables::sha256_hex, tree_sizes::TreeSizes};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The cell's side (surveyed metres): the plan's 100 m cell (VEGETATION-PLAN.md section 2.2).
pub const CELL_M: f64 = 100.0;
/// The layer files' version.
pub const VERSION: u32 = 1;
/// ESA WorldCover's class code for "Tree cover" (WorldCover 2021 v200 Product User Manual,
/// legend; the shipped pack keeps the source's codes: sf-land-cover.NOTICE.txt).
pub const WORLDCOVER_TREE: u8 = 10;
/// The grid the crown layer draws its ellipses on (m).
pub const CROWN_SAMPLE_M: f64 = 1.0;
/// Golden Gate Park's green in `sf-lots-parks.json.gz` (OSM way 158602261): the boundary the
/// crown builder segments within (`native/tools/build-park-canopy.py`, `boundary`), so the
/// crown layer's observed area.
pub const GGP_GREEN_ID: &str = "w158602261";
/// The lidar layer's file in the hill builder's cache (`<cache>/hills/`).
pub const LIDAR_FILE: &str = "veg-cells-lidar-v1.json";
/// A lidar layer file to read instead of `<cache>/hills/veg-cells-lidar-v1.json`.
pub const LIDAR_ENV: &str = "EO_VEG_CELLS_LIDAR";
/// The frame the layers are on.
pub const PLAN: &str = "surveyed 1:1 plan metres (x east, z south), the city's own frame (sf-city.json.gz meta); cells of 100 m from the origin";

/// A 100 m cell of the surveyed plan: `i` east, `j` south, cell (0, 0) from the origin to
/// (100, 100).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CellKey {
    pub i: i32,
    pub j: i32,
}

impl CellKey {
    /// The cell holding a surveyed plan point.
    pub fn of(x: f64, z: f64) -> Self {
        CellKey { i: (x / CELL_M).floor() as i32, j: (z / CELL_M).floor() as i32 }
    }
    /// The cell holding a drawn point under the ground-plan scale `scale` (`groundscale::scale()`).
    pub fn of_drawn(x: f64, z: f64, scale: f64) -> Self {
        Self::of(x / scale, z / scale)
    }
    /// The cell's north-west corner (smallest x and z), surveyed metres.
    pub fn origin(self) -> [f64; 2] {
        [self.i as f64 * CELL_M, self.j as f64 * CELL_M]
    }
    pub fn centre(self) -> [f64; 2] {
        let o = self.origin();
        [o[0] + 0.5 * CELL_M, o[1] + 0.5 * CELL_M]
    }
}

/// One cell of a layer. A field a layer does not measure is None.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct CellStats {
    /// The share of the cell's observed area under canopy (0-1).
    pub cover: Option<f64>,
    /// Canopy height quantiles (m above ground): per area sample or per stem ([`Layer::height_basis`]).
    pub h_p50: Option<f64>,
    pub h_p95: Option<f64>,
    pub h_max: Option<f64>,
    /// Stems (records, crowns) whose position is in the cell.
    pub stems: Option<u32>,
    /// The samples the cover and heights are measured from: area samples (pixels, 1 m cells)
    /// where the layer measures area, else the stems with a height.
    pub n_obs: u32,
    /// The share of the cell's area the layer observed (area layers only).
    pub observed: Option<f64>,
    /// The share of the observed samples inside the layer's own outline (the lidar areas' mapped
    /// greens; None where a layer has none).
    pub inside: Option<f64>,
}

impl CellStats {
    /// Stems per hectare over the whole cell.
    pub fn stems_per_ha(&self) -> Option<f64> {
        self.stems.map(|s| s as f64 / (CELL_M * CELL_M / 10_000.0))
    }
}

/// A layer's state: its cells are measured, or it waits on data not yet on disk or not cooked.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum Status {
    Ready,
    Pending { reason: String },
}

/// One cell's row in a layer file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellRow {
    pub i: i32,
    pub j: i32,
    #[serde(flatten)]
    pub stats: CellStats,
}

/// One source's cells, with where they came from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub name: String,
    pub version: u32,
    pub cell_m: f64,
    pub plan: String,
    pub source: String,
    pub licence: String,
    /// The input files (repository- or cache-relative) and their SHA-256.
    pub inputs: BTreeMap<String, String>,
    pub method: String,
    /// "area" (quantiles over the canopy's area samples) or "stems" (one value a stem).
    pub height_basis: String,
    pub status: Status,
    /// Sorted by cell (i, then j).
    pub cells: Vec<CellRow>,
}

impl Layer {
    fn new(name: &str, source: &str, licence: &str, method: &str, height_basis: &str) -> Self {
        Layer {
            name: name.into(),
            version: VERSION,
            cell_m: CELL_M,
            plan: PLAN.into(),
            source: source.into(),
            licence: licence.into(),
            inputs: BTreeMap::new(),
            method: method.into(),
            height_basis: height_basis.into(),
            status: Status::Ready,
            cells: vec![],
        }
    }
    /// A layer waiting on `reason` (no cells).
    pub fn pending(name: &str, source: &str, licence: &str, reason: &str) -> Self {
        Layer { status: Status::Pending { reason: reason.into() }, ..Self::new(name, source, licence, "", "") }
    }
    pub fn is_ready(&self) -> bool {
        self.status == Status::Ready
    }
    /// The cell's statistics, where the layer has the cell.
    pub fn cell(&self, k: CellKey) -> Option<&CellStats> {
        self.cells.binary_search_by(|r| (r.i, r.j).cmp(&(k.i, k.j))).ok().map(|i| &self.cells[i].stats)
    }
    fn with_cells(mut self, cells: BTreeMap<CellKey, CellStats>) -> Self {
        self.cells = cells.into_iter().map(|(k, stats)| CellRow { i: k.i, j: k.j, stats }).collect();
        self
    }
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
    pub fn from_json(text: &str) -> Result<Self> {
        let l: Layer = serde_json::from_str(text).context("vegetation cell layer")?;
        ensure!(l.version == VERSION, "layer {}: version {} (this build reads {VERSION})", l.name, l.version);
        ensure!(l.cell_m == CELL_M, "layer {}: cells of {} m (this build uses {CELL_M} m)", l.name, l.cell_m);
        ensure!(l.cells.windows(2).all(|w| (w[0].i, w[0].j) < (w[1].i, w[1].j)), "layer {}: cells not sorted", l.name);
        Ok(l)
    }
}

/// The nearest-rank quantile of sorted `v`: `v[round((n - 1) p)]`; None when empty.
pub fn quantile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    Some(sorted[((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize])
}

#[derive(Default)]
struct Acc {
    obs: u32,
    canopy: u32,
    inside: u32,
    area_h: Vec<f64>,
    stems: u32,
    stem_h: Vec<f64>,
}

/// Gathers a layer's samples and stems into cells.
#[derive(Default)]
pub struct Accum {
    cells: BTreeMap<CellKey, Acc>,
    /// The area each sample stands for (m²); 0 while the layer has given no area sample.
    sample_m2: f64,
    has_inside: bool,
}

impl Accum {
    /// A layer whose area samples each stand for `sample_m2` square metres.
    pub fn new(sample_m2: f64) -> Self {
        Accum { sample_m2, ..Default::default() }
    }
    /// An observed area sample at (x, z): under canopy `canopy_h` high (Some, m; NaN for canopy
    /// of no known height), or open (None).
    pub fn sample(&mut self, x: f64, z: f64, canopy_h: Option<f64>) {
        let a = self.cells.entry(CellKey::of(x, z)).or_default();
        a.obs += 1;
        if let Some(h) = canopy_h {
            a.canopy += 1;
            if h.is_finite() {
                a.area_h.push(h);
            }
        }
    }
    /// [`Accum::sample`], counted inside the layer's outline when `inside`.
    pub fn sample_in(&mut self, x: f64, z: f64, canopy_h: Option<f64>, inside: bool) {
        self.has_inside = true;
        self.sample(x, z, canopy_h);
        if inside {
            self.cells.get_mut(&CellKey::of(x, z)).expect("sampled").inside += 1;
        }
    }
    /// A stem at (x, z), `height` m tall where known.
    pub fn stem(&mut self, x: f64, z: f64, height: Option<f64>) {
        let a = self.cells.entry(CellKey::of(x, z)).or_default();
        a.stems += 1;
        if let Some(h) = height.filter(|h| h.is_finite()) {
            a.stem_h.push(h);
        }
    }
    /// The cells: cover (area layers: `sample_m2` > 0), heights by `basis` ("area" or "stems"),
    /// stems where `stems`.
    pub fn finish(self, basis: &str, stems: bool) -> BTreeMap<CellKey, CellStats> {
        let area = self.sample_m2 > 0.0;
        let cell_m2 = CELL_M * CELL_M;
        self.cells
            .into_iter()
            .map(|(k, mut a)| {
                let h = if basis == "area" { &mut a.area_h } else { &mut a.stem_h };
                h.sort_by(f64::total_cmp);
                let n_obs = if area { a.obs } else { h.len() as u32 };
                let s = CellStats {
                    cover: (area && a.obs > 0).then(|| a.canopy as f64 / a.obs as f64),
                    h_p50: quantile(h, 0.5),
                    h_p95: quantile(h, 0.95),
                    h_max: h.last().copied(),
                    stems: stems.then_some(a.stems),
                    n_obs,
                    observed: area.then(|| (a.obs as f64 * self.sample_m2 / cell_m2).min(1.0)),
                    inside: (self.has_inside && a.obs > 0).then(|| a.inside as f64 / a.obs as f64),
                };
                (k, s)
            })
            .collect()
    }
}

/// Several overlapping areas' fine samples into one layer (the lidar cook's areas: their boxes
/// overlap), each fine cell of `fine_m` (cells floored from the plan's origin) counted once: the
/// first area to sample it owns it, later areas' samples there are left out. A stem counts only
/// for the area that owns the fine cell it stands in (one crown two areas found counts once; a
/// stem over none of its area's samples is left out).
pub struct AreaMerge {
    acc: Accum,
    fine_m: f64,
    owner: std::collections::HashMap<(i64, i64), u16>,
}

impl AreaMerge {
    /// Fine cells of `fine_m` metres, each sample standing for `fine_m`² of area.
    pub fn new(fine_m: f64) -> Self {
        AreaMerge { acc: Accum::new(fine_m * fine_m), fine_m, owner: Default::default() }
    }
    fn fine(&self, x: f64, z: f64) -> (i64, i64) {
        ((x / self.fine_m).floor() as i64, (z / self.fine_m).floor() as i64)
    }
    /// Area `area`'s observed sample at (x, z) ([`Accum::sample_in`]); false (left out) when an
    /// earlier area owns its fine cell.
    pub fn sample_in(&mut self, area: u16, x: f64, z: f64, canopy_h: Option<f64>, inside: bool) -> bool {
        let k = self.fine(x, z);
        if *self.owner.entry(k).or_insert(area) != area {
            return false;
        }
        self.acc.sample_in(x, z, canopy_h, inside);
        true
    }
    /// Area `area`'s stem at (x, z) ([`Accum::stem`]); false (left out) unless `area` owns the
    /// fine cell it stands in.
    pub fn stem(&mut self, area: u16, x: f64, z: f64, height: Option<f64>) -> bool {
        if self.owner.get(&self.fine(x, z)) != Some(&area) {
            return false;
        }
        self.acc.stem(x, z, height);
        true
    }
    /// [`Accum::finish`].
    pub fn finish(self, basis: &str, stems: bool) -> BTreeMap<CellKey, CellStats> {
        self.acc.finish(basis, stems)
    }
}

/// The plan columns of row `z` inside `rings` (even-odd: an outer ring and its holes), as
/// half-open spans `[x0, x1)` sorted west to east.
fn row_spans(rings: &[Vec<[f64; 2]>], z: f64) -> Vec<(f64, f64)> {
    let mut xs: Vec<f64> = vec![];
    for r in rings {
        for (k, a) in r.iter().enumerate() {
            let b = r[(k + 1) % r.len()];
            if (a[1] <= z) != (b[1] <= z) {
                xs.push(a[0] + (z - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
            }
        }
    }
    xs.sort_by(f64::total_cmp);
    xs.chunks_exact(2).map(|p| (p[0], p[1])).collect()
}

fn file_digest(paths: &DataPaths, name: &str) -> Result<(String, String, Vec<u8>)> {
    let p = paths.sf(name);
    let raw = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    Ok((format!("public/data/sf/{name}"), sha256_hex(&raw), raw))
}

/// The `inventory` layer from records (x, z surveyed metres; height m where measured).
pub fn stems_layer(stems: impl IntoIterator<Item = (f64, f64, Option<f64>)>) -> BTreeMap<CellKey, CellStats> {
    let mut acc = Accum::default();
    for (x, z, h) in stems {
        acc.stem(x, z, h);
    }
    acc.finish("stems", true)
}

/// The DataSF inventory's cells (`TreeSizes` as shipped).
pub fn inventory(paths: &DataPaths) -> Result<Layer> {
    let t = TreeSizes::load(paths)?;
    let placeholder = t.young.as_ref().map(|y| y.placeholder_dbh_in);
    let stems = (0..t.trees.len()).map(|i| {
        let r = &t.trees[i];
        // the placeholder within tree_sizes' own tolerance (`young_dbh`)
        let measured = r.dbh_in.is_some_and(|d| placeholder.is_none_or(|p| (d - p).abs() >= 1e-9));
        (r.x, r.z, if measured { t.size(i).map(|s| s.1) } else { None })
    });
    let cells = stems_layer(stems);
    let mut l = Layer::new(
        "inventory",
        "DataSF Street Tree List (tkzw-k3nq) as shipped in sf-tree-sizes.json.gz; heights from the USDA Forest Service Urban Tree Database allometry (McPherson, van Doorn and Peper 2016) in sf-tree-allometry.json",
        "as recorded in sf-tree-sizes.NOTICE.txt and sf-tree-allometry.NOTICE.txt",
        "stems: every list record in the cell; heights: TreeSizes::size (recorded DBH, the species' record) of the records with a measured DBH (not the list's placeholder DBH, sf-tree-allometry.json young.placeholderDbhIn), one value a stem; n_obs: those records; no cover",
        "stems",
    )
    .with_cells(cells);
    for name in ["sf-tree-sizes.json.gz", "sf-tree-allometry.json"] {
        let (k, d, _) = file_digest(paths, name)?;
        l.inputs.insert(k, d);
    }
    Ok(l)
}

/// The `worldcover` layer from a land-cover pack: every pixel's centre on the plan (`lc.frame`
/// unprojected the other way), the share of each cell's pixels in `class`.
pub fn class_share(lc: &LandCover, class: u8) -> BTreeMap<CellKey, CellStats> {
    let f = &lc.frame;
    let px_m2 = (lc.d_lon * f.m_per_deg_lon) * (lc.d_lat * f.m_per_deg_lat);
    let mut acc = Accum::new(px_m2);
    for r in 0..lc.height {
        let lat = lc.north - (r as f64 + 0.5) * lc.d_lat;
        let z = (f.center_lat - lat) * f.m_per_deg_lat;
        for c in 0..lc.width {
            let lon = lc.west + (c as f64 + 0.5) * lc.d_lon;
            let x = (lon - f.center_lon) * f.m_per_deg_lon;
            acc.sample(x, z, (lc.classes[r * lc.width + c] == class).then_some(f64::NAN));
        }
    }
    acc.finish("area", false)
}

/// ESA WorldCover's cells (`sf-land-cover.bin.gz`, on the surveyed plan: the 1:1 frame).
pub fn worldcover(paths: &DataPaths) -> Result<Layer> {
    let (k, d, _) = file_digest(paths, "sf-land-cover.bin.gz")?;
    // the 1:1 frame (`LandCover::load` scales it to the drawn plan)
    let lc = LandCover::decode(&read_maybe_gzip(&paths.sf("sf-land-cover.bin.gz"))?, crate::Frame::sf())?;
    let mut l = Layer::new(
        "worldcover",
        "ESA WorldCover 10 m 2021 v200, tile N36W123 (Zanaga et al. 2022, doi:10.5281/zenodo.7254221), as shipped in sf-land-cover.bin.gz",
        "CC BY 4.0: (c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium",
        "cover: the share of the pixels whose centre lies in the cell that are class 10 (Tree cover); n_obs: those pixels; no heights, no stems",
        "none",
    )
    .with_cells(class_share(&lc, WORLDCOVER_TREE));
    l.inputs.insert(k, d);
    Ok(l)
}

/// A crown ellipse: centre (surveyed metres), height (m), the major and minor radii (m), the
/// major axis's heading from east toward south (radians).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrownEllipse {
    pub x: f64,
    pub z: f64,
    pub height: f64,
    pub major: f64,
    pub minor: f64,
    pub heading: f64,
}

impl CrownEllipse {
    fn covers(&self, x: f64, z: f64) -> bool {
        let (s, c) = self.heading.sin_cos();
        let (dx, dz) = (x - self.x, z - self.z);
        let (a, b) = (dx * c + dz * s, -dx * s + dz * c);
        (a / self.major).powi(2) + (b / self.minor).powi(2) <= 1.0
    }
}

/// The `ggp-crowns` layer from crowns: each ellipse on a [`CROWN_SAMPLE_M`] grid (sample centres
/// at half metres), each sample under a crown taking the tallest one's height.
///
/// With an `outline` (rings, even-odd: the source's own boundary) the observed samples are those
/// whose centre is inside it: every cell the outline meets is in the layer (cover 0 where no
/// crown is), crown samples outside it are left out. With none, every cell a crown touches is
/// observed whole (all 10,000 samples).
pub fn crowns_layer(crowns: &[CrownEllipse], outline: Option<&[Vec<[f64; 2]>]>) -> BTreeMap<CellKey, CellStats> {
    use std::collections::HashMap;
    let s = CROWN_SAMPLE_M;
    let mut top: HashMap<(i64, i64), f64> = HashMap::new();
    for c in crowns {
        let r = c.major.max(c.minor);
        let (i0, i1) = (((c.x - r) / s).floor() as i64, ((c.x + r) / s).ceil() as i64);
        let (j0, j1) = (((c.z - r) / s).floor() as i64, ((c.z + r) / s).ceil() as i64);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (x, z) = ((i as f64 + 0.5) * s, (j as f64 + 0.5) * s);
                if c.covers(x, z) {
                    let h = top.entry((i, j)).or_insert(0.0);
                    *h = h.max(c.height);
                }
            }
        }
    }
    let mut acc = Accum::new(s * s);
    if let Some(rings) = outline.filter(|r| r.iter().any(|r| r.len() >= 3)) {
        // the outline's rows, each sample whose centre is inside it
        let zs = rings.iter().flatten().map(|p| p[1]);
        let (z0, z1) = zs.fold((f64::INFINITY, f64::NEG_INFINITY), |a, z| (a.0.min(z), a.1.max(z)));
        for j in (z0 / s).floor() as i64..=(z1 / s).floor() as i64 {
            let z = (j as f64 + 0.5) * s;
            for (xa, xb) in row_spans(rings, z) {
                // centres (i + 0.5) s in [xa, xb)
                for i in (xa / s - 0.5).ceil() as i64..(xb / s - 0.5).ceil() as i64 {
                    acc.sample((i as f64 + 0.5) * s, z, top.get(&(i, j)).copied());
                }
            }
        }
    } else {
        let mut touched: std::collections::BTreeSet<CellKey> = top.keys().map(|&(i, j)| CellKey::of((i as f64 + 0.5) * s, (j as f64 + 0.5) * s)).collect();
        touched.extend(crowns.iter().map(|c| CellKey::of(c.x, c.z)));
        let per = (CELL_M / s).round() as i64;
        for k in touched {
            let (i0, j0) = (k.i as i64 * per, k.j as i64 * per);
            for j in j0..j0 + per {
                for i in i0..i0 + per {
                    acc.sample((i as f64 + 0.5) * s, (j as f64 + 0.5) * s, top.get(&(i, j)).copied());
                }
            }
        }
    }
    for c in crowns {
        acc.stem(c.x, c.z, Some(c.height));
    }
    acc.finish("area", true)
}

/// The EOC2 records of `golden-gate-park-canopy.bin.gz` (its NOTICE: `EOC2`, u32 count, then per
/// crown i16 east m, i16 south m, u16 height dm, u16 major radius dm, u16 minor radius dm, u16
/// major-axis heading from east toward south in tenths of a degree, u8 form source), on the
/// surveyed plan (the stored metres, unscaled; eo-landmarks `park_canopy` reads the same file).
pub fn decode_eoc2(bytes: &[u8]) -> Result<Vec<CrownEllipse>> {
    ensure!(bytes.len() >= 8 && &bytes[..4] == b"EOC2", "park canopy: not EOC2");
    let n = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    ensure!(bytes.len() == 8 + 13 * n, "park canopy: {} bytes for {n} crowns", bytes.len());
    bytes[8..]
        .chunks_exact(13)
        .map(|p| {
            let i16_at = |i: usize| i16::from_le_bytes([p[i], p[i + 1]]) as f64;
            let u16_at = |i: usize| u16::from_le_bytes([p[i], p[i + 1]]) as f64;
            let c = CrownEllipse { x: i16_at(0), z: i16_at(2), height: u16_at(4) * 0.1, major: u16_at(6) * 0.1, minor: u16_at(8) * 0.1, heading: (u16_at(10) * 0.1).to_radians() };
            if !(c.height > 0.0 && c.minor > 0.0 && c.major >= c.minor && u16_at(10) < 1800.0 && p[12] <= 2) {
                bail!("park canopy: an invalid crown");
            }
            Ok(c)
        })
        .collect()
}

/// A green's rings (its polygon, then its holes; surveyed plan metres) from the bytes of
/// `sf-lots-parks.json.gz`.
pub fn green_rings(lots_parks: &[u8], id: &str) -> Result<Vec<Vec<[f64; 2]>>> {
    #[derive(Deserialize)]
    struct Green {
        id: String,
        #[serde(default)]
        polygon: Vec<f64>,
        #[serde(default)]
        holes: Vec<Vec<f64>>,
    }
    #[derive(Deserialize)]
    struct LotsParks {
        #[serde(default)]
        greens: Vec<Green>,
    }
    let lp: LotsParks = serde_json::from_slice(lots_parks).context("sf-lots-parks")?;
    let g = lp.greens.into_iter().find(|g| g.id == id).with_context(|| format!("sf-lots-parks: no green {id}"))?;
    let ring = |f: &[f64]| f.chunks_exact(2).map(|p| [p[0], p[1]]).collect::<Vec<_>>();
    let rings: Vec<Vec<[f64; 2]>> = std::iter::once(ring(&g.polygon)).chain(g.holes.iter().map(|h| ring(h))).collect();
    ensure!(rings[0].len() >= 3, "sf-lots-parks: green {id} has no polygon");
    Ok(rings)
}

/// Golden Gate Park's measured crowns' cells, observed over the park's outline.
pub fn ggp_crowns(paths: &DataPaths) -> Result<Layer> {
    let (k, d, _) = file_digest(paths, "golden-gate-park-canopy.bin.gz")?;
    let (pk, pd, _) = file_digest(paths, "sf-lots-parks.json.gz")?;
    let crowns = decode_eoc2(&read_maybe_gzip(&paths.sf("golden-gate-park-canopy.bin.gz"))?)?;
    let outline = green_rings(&read_maybe_gzip(&paths.sf("sf-lots-parks.json.gz"))?, GGP_GREEN_ID)?;
    let mut l = Layer::new(
        "ggp-crowns",
        "Golden Gate Park crown estimates (golden-gate-park-canopy.bin.gz): crowns segmented from Kabasares (2025), 2 m height above ground map of San Francisco from USGS 3DEP lidar (doi:10.5281/zenodo.15443630), within the city's Urban Tree Canopy polygons (DataSF ni2e-vpbg) inside the park's outline (sf-lots-parks.json.gz green w158602261, OpenStreetMap)",
        "ODbL 1.0 (derived database) with CC BY 4.0 (height map) attribution: golden-gate-park-canopy.NOTICE.txt; the outline (c) OpenStreetMap contributors, ODbL 1.0",
        "each crown ellipse rasterised at 1 m (sample centres on half metres); observed: the samples whose centre is inside the park's outline (sf-lots-parks.json.gz green w158602261, the crown builder's boundary), every cell the outline meets (cover 0 where no crown is); cover: observed samples under a crown over the observed samples; heights: over those samples, each the tallest crown over it (a crown's whole ellipse at its top height); stems: crowns centred in the cell; n_obs: the observed samples",
        "area",
    )
    .with_cells(crowns_layer(&crowns, Some(&outline)));
    l.inputs.insert(k, d);
    l.inputs.insert(pk, pd);
    Ok(l)
}

/// The lidar layer's file: [`LIDAR_ENV`] when set, else `<cache>/hills/veg-cells-lidar-v1.json`
/// (the cache by `crate::native_cache_dir`, the rule the hill builder writes by).
pub fn lidar_path() -> PathBuf {
    match std::env::var_os(LIDAR_ENV).filter(|v| !v.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => crate::native_cache_dir().join("hills").join(LIDAR_FILE),
    }
}

/// The lidar layer from `path`: pending (with the reason) when it is not cooked (absent), cannot
/// be read (the error) or does not parse.
pub fn lidar(path: &Path) -> Layer {
    const SOURCE: &str = "USGS 3D Elevation Program, CA_SanFrancisco_B23, Entwine Point Tiles (external/lidar)";
    const LICENCE: &str = "Public domain (U.S. Government work)";
    let pending = |why: String| Layer::pending("lidar", SOURCE, LICENCE, &why);
    match std::fs::read_to_string(path) {
        Ok(t) => Layer::from_json(&t).unwrap_or_else(|e| pending(format!("{} unreadable: {e:#}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => pending(format!("not cooked: {} is absent (cargo run --release -p eo-hills --example cook -- cells, with the areas in external/lidar)", path.display())),
        Err(e) => pending(format!("{} could not be read: {e}", path.display())),
    }
}

/// Every layer this crate reads from the repository, and the lidar layer from the cache.
pub fn local_layers(paths: &DataPaths) -> Result<Vec<Layer>> {
    Ok(vec![inventory(paths)?, worldcover(paths)?, ggp_crowns(paths)?, lidar(&lidar_path())])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_keys_floor_on_the_plan_and_undo_the_ground_scale() {
        assert_eq!(CellKey::of(0.0, 0.0), CellKey { i: 0, j: 0 });
        assert_eq!(CellKey::of(99.999, 0.0), CellKey { i: 0, j: 0 });
        assert_eq!(CellKey::of(100.0, -0.001), CellKey { i: 1, j: -1 });
        assert_eq!(CellKey::of(-250.0, 250.0), CellKey { i: -3, j: 2 });
        for (x, z) in [(12.5, -3.0), (-4321.0, 987.6), (5000.2, 5000.2)] {
            let k = CellKey::of(x, z);
            let o = k.origin();
            assert!(o[0] <= x && x < o[0] + CELL_M && o[1] <= z && z < o[1] + CELL_M);
            assert_eq!(CellKey::of(k.centre()[0], k.centre()[1]), k);
            for s in [1.0, 1.25] {
                assert_eq!(CellKey::of_drawn(x * s, z * s, s), k, "scale {s}");
            }
        }
    }

    #[test]
    fn quantiles_take_the_nearest_rank() {
        let v: Vec<f64> = (1..=20).map(f64::from).collect();
        assert_eq!(quantile(&v, 0.5), Some(11.0)); // (19 x 0.5).round() = 10
        assert_eq!(quantile(&v, 0.95), Some(19.0)); // 18.05 -> 18
        assert_eq!(quantile(&v, 1.0), Some(20.0));
        assert_eq!(quantile(&[7.0], 0.95), Some(7.0));
        assert_eq!(quantile(&[], 0.5), None);
    }

    #[test]
    fn stems_count_every_record_and_heights_only_the_measured() {
        let cells = stems_layer([(10.0, 10.0, Some(5.0)), (20.0, 30.0, Some(9.0)), (50.0, 50.0, None), (150.0, 10.0, Some(12.0))]);
        let a = &cells[&CellKey { i: 0, j: 0 }];
        assert_eq!((a.stems, a.n_obs, a.cover, a.observed), (Some(3), 2, None, None));
        assert_eq!((a.h_p50, a.h_p95, a.h_max), (Some(9.0), Some(9.0), Some(9.0))); // [5, 9]: round(0.5) = 1
        assert_eq!(a.stems_per_ha(), Some(3.0));
        assert_eq!(cells[&CellKey { i: 1, j: 0 }].stems, Some(1));
        assert_eq!(cells.len(), 2);
    }

    /// A disc of known area gives its cover within a point; a crown across a cell edge splits; an
    /// ellipse turned to the south covers along z, not x; samples take the tallest crown over them.
    #[test]
    fn crowns_cover_their_area_and_heights_are_per_sample() {
        let disc = CrownEllipse { x: 50.0, z: 50.0, height: 12.0, major: 10.0, minor: 10.0, heading: 0.0 };
        let c = crowns_layer(&[disc], None);
        let s = &c[&CellKey { i: 0, j: 0 }];
        let want = std::f64::consts::PI * 100.0 / 10_000.0;
        assert!((s.cover.unwrap() - want).abs() < 0.01, "cover {:?} for {want:.4}", s.cover);
        assert_eq!((s.stems, s.n_obs, s.observed, s.h_p50, s.h_max), (Some(1), 10_000, Some(1.0), Some(12.0), Some(12.0)));
        // across the edge at x = 100: half each side, one stem (its centre's cell)
        let edge = crowns_layer(&[CrownEllipse { x: 100.0, ..disc }], None);
        let (l, r) = (&edge[&CellKey { i: 0, j: 0 }], &edge[&CellKey { i: 1, j: 0 }]);
        assert!((l.cover.unwrap() - r.cover.unwrap()).abs() < 0.002 && (l.cover.unwrap() + r.cover.unwrap() - want).abs() < 0.01);
        assert_eq!((l.stems, r.stems), (Some(0), Some(1)));
        // turned 90 degrees toward the south: 30 m along z, 4 m along x
        let e = CrownEllipse { x: 50.0, z: 50.0, height: 8.0, major: 15.0, minor: 2.0, heading: std::f64::consts::FRAC_PI_2 };
        assert!(e.covers(50.5, 64.0) && !e.covers(64.0, 50.5));
        // a short crown under a tall one: the shared samples take the tall one's height
        let two = crowns_layer(&[disc, CrownEllipse { height: 20.0, major: 5.0, minor: 5.0, ..disc }], None);
        let t = &two[&CellKey { i: 0, j: 0 }];
        assert_eq!((t.h_max, t.stems), (Some(20.0), Some(2)));
        assert!((t.cover.unwrap() - want).abs() < 0.01, "the union, not the sum");
        assert!(t.h_p50 == Some(12.0) && t.h_p95 == Some(20.0), "{:?} {:?}", t.h_p50, t.h_p95);
    }

    /// With an outline the layer observes only inside it: a cell the outline meets with no crown
    /// is in the layer at cover 0; a crown across the outline counts its inside half; a hole is
    /// not observed.
    #[test]
    fn crowns_observe_their_outline() {
        let outline = vec![vec![[0.0, 0.0], [150.0, 0.0], [150.0, 50.0], [0.0, 50.0]]];
        let disc = CrownEllipse { x: 50.0, z: 50.0, height: 12.0, major: 10.0, minor: 10.0, heading: 0.0 };
        let c = crowns_layer(&[disc], Some(&outline));
        assert_eq!(c.len(), 2);
        let (a, b) = (&c[&CellKey { i: 0, j: 0 }], &c[&CellKey { i: 1, j: 0 }]);
        assert_eq!((a.n_obs, a.observed, a.stems, a.h_max), (5000, Some(0.5), Some(1), Some(12.0)));
        let half = std::f64::consts::PI * 100.0 / 2.0 / 5000.0;
        assert!((a.cover.unwrap() - half).abs() < 0.005, "{:?} for {half:.4}", a.cover);
        assert_eq!((b.n_obs, b.observed, b.cover, b.stems, b.h_p50), (2500, Some(0.25), Some(0.0), Some(0), None));
        // a 20 x 20 m hole in cell (1, 0) is not observed
        let holed = vec![outline[0].clone(), vec![[110.0, 10.0], [130.0, 10.0], [130.0, 30.0], [110.0, 30.0]]];
        assert_eq!(crowns_layer(&[disc], Some(&holed))[&CellKey { i: 1, j: 0 }].n_obs, 2500 - 400);
    }

    /// Overlapping areas (the lidar cook's boxes): each 1 m cell counted once, the first area's;
    /// a crown two areas found counted once; a stem over none of its area's samples left out.
    #[test]
    fn overlapping_areas_count_each_fine_cell_once() {
        let mut m = AreaMerge::new(1.0);
        let (mut kept, mut left) = (0, 0);
        for (area, x0, x1) in [(0u16, 0, 60), (1u16, 40, 100)] {
            for j in 0..10 {
                for i in x0..x1 {
                    // area 0 sees canopy everywhere, area 1 none: the overlap keeps area 0's
                    if m.sample_in(area, i as f64 + 0.5, j as f64 + 0.5, (area == 0).then_some(5.0), true) {
                        kept += 1;
                    } else {
                        left += 1;
                    }
                }
            }
        }
        assert_eq!((kept, left), (1000, 200));
        assert!(m.stem(0, 50.5, 5.5, None), "area 0's crown in the overlap");
        assert!(!m.stem(1, 50.7, 5.2, None), "the same crown found by area 1, in area 0's cell");
        assert!(m.stem(1, 80.5, 5.5, None));
        assert!(!m.stem(1, 20.5, 5.5, None), "in area 0's cells only");
        assert!(!m.stem(0, 300.0, 5.0, None), "over no sample");
        let c = m.finish("area", true);
        assert_eq!(c.len(), 1);
        let s = &c[&CellKey { i: 0, j: 0 }];
        assert_eq!((s.n_obs, s.stems, s.observed, s.cover, s.inside), (1000, Some(2), Some(0.1), Some(0.6), Some(1.0)));
    }

    #[test]
    fn eoc2_decodes_its_records_and_refuses_bad_ones() {
        let mut b = b"EOC2".to_vec();
        b.extend(1u32.to_le_bytes());
        for v in [-120i16 as u16, 340, 185, 62, 41, 900] {
            b.extend(v.to_le_bytes());
        }
        b.push(0);
        let c = decode_eoc2(&b).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].x, c[0].z), (-120.0, 340.0));
        assert!((c[0].height - 18.5).abs() < 1e-9 && (c[0].major - 6.2).abs() < 1e-9 && (c[0].minor - 4.1).abs() < 1e-9);
        assert!((c[0].heading - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
        let mut bad = b.clone();
        (bad[8 + 6], bad[8 + 7]) = (0, 0); // the major radius 0, under the minor

        assert!(decode_eoc2(&bad).is_err());
        assert!(decode_eoc2(&b[..b.len() - 1]).is_err());
    }

    /// A small land-cover raster on a frame of 1,000 m a degree: 20 x 20 pixels of 0.01 degree
    /// (10 m) from the frame's centre east and south, the west half trees: cell (0, 0) half
    /// trees, cell (1, 0) none, each from its 100 pixels.
    #[test]
    fn worldcover_cells_are_the_tree_class_share_of_their_pixels() {
        let frame = crate::Frame { center_lat: 0.0, center_lon: 0.0, m_per_deg_lat: 1000.0, m_per_deg_lon: 1000.0 };
        let (w, h) = (20usize, 10usize);
        let classes: Vec<u8> = (0..w * h).map(|k| if k % w < 5 { WORLDCOVER_TREE } else { 50 }).collect();
        let lc = LandCover { width: w, height: h, west: 0.0, north: 0.0, d_lon: 0.01, d_lat: 0.01, classes, frame };
        let cells = class_share(&lc, WORLDCOVER_TREE);
        let (a, b) = (&cells[&CellKey { i: 0, j: 0 }], &cells[&CellKey { i: 1, j: 0 }]);
        assert_eq!((a.cover, a.n_obs, a.observed, a.stems, a.h_p50), (Some(0.5), 100, Some(1.0), None, None));
        assert_eq!((b.cover, b.n_obs), (Some(0.0), 100));
        assert_eq!(cells.len(), 2);
    }

    /// The lidar layer's accumulator: a cell half observed, a quarter of its observed samples
    /// under canopy; the share inside the outline.
    #[test]
    fn area_samples_give_cover_over_what_was_observed() {
        let mut acc = Accum::new(1.0);
        for j in 0..50 {
            for i in 0..100 {
                let (x, z) = (i as f64 + 0.5, j as f64 + 0.5);
                let h = (i < 50 && j < 25).then(|| 1.0 + (i + 50 * j) as f64 * 0.01);
                acc.sample_in(x, z, h, i < 25);
            }
        }
        acc.stem(10.0, 10.0, Some(9.0));
        let c = acc.finish("area", true);
        let s = &c[&CellKey { i: 0, j: 0 }];
        assert_eq!((s.cover, s.observed, s.inside, s.n_obs, s.stems), (Some(0.25), Some(0.5), Some(0.25), 5000, Some(1)));
        assert_eq!(s.h_max, Some(1.0 + 1249.0 * 0.01));
        assert!((s.h_p50.unwrap() - (1.0 + 624.0 * 0.01)).abs() < 0.011);
    }

    #[test]
    fn a_layer_round_trips_and_a_pending_one_says_why() {
        let mut l = Layer::new("t", "src", "lic", "m", "area").with_cells(stems_layer([(5.0, 5.0, Some(3.0)), (-5.0, 5.0, None)]));
        l.inputs.insert("public/data/sf/x".into(), "00".into());
        assert_eq!(l.cells.iter().map(|r| (r.i, r.j)).collect::<Vec<_>>(), vec![(-1, 0), (0, 0)]);
        let back = Layer::from_json(&l.to_json().unwrap()).unwrap();
        assert_eq!(back, l);
        assert_eq!(back.cell(CellKey { i: 0, j: 0 }).and_then(|s| s.stems), Some(1));
        assert!(back.cell(CellKey { i: 3, j: 3 }).is_none());
        let p = lidar(Path::new("/nonexistent/veg-cells-lidar-v1.json"));
        assert!(!p.is_ready() && p.cells.is_empty());
        assert!(matches!(&p.status, Status::Pending { reason } if reason.contains("not cooked")));
        // a file that is there but cannot be read (a folder) says so, not "absent"
        let d = lidar(Path::new(env!("CARGO_MANIFEST_DIR")));
        assert!(matches!(&d.status, Status::Pending { reason } if reason.contains("could not be read") && !reason.contains("not cooked")), "{:?}", d.status);
        let json = l.to_json().unwrap().replace("\"version\": 1", "\"version\": 9");
        assert!(Layer::from_json(&json).is_err());
    }
}
