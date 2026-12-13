//! The street-to-house frontage data, baked from open survey data into
//! `public/data/sf/` (frontage design v2, section 4): small derived tables
//! with a NOTICE each, so the game's cache keys hold only their digests and
//! no `external/` file is read at run time.
//!
//!   cargo run --release -p eo-kit --example frontage_survey -- parcels
//!
//!   cargo run --release -p eo-kit --example frontage_survey -- areas
//!
//! `areas` writes `public/data/sf/sf-frontage-areas-v1.json.gz` and
//! `sf-frontage-areas-v1.NOTICE.txt` (design 4.3): every DataSF Historic District
//! (63x5-g3m4, public domain) with its period, status and the dataset's own
//! description, and the areas of the documents in
//! `scripts/world-data/sources/sf-frontage-area-traits.json` with the traits
//! each states, quoted with its printed page. The Sunset context statement's
//! own survey area is only drawn on a map, so its polygon is the Analysis
//! Neighborhoods `Sunset/Parkside` (j2bu-swwd, PDDL), marked approximate
//! (frontage decision 12). Both tables come from `native/tools/fetch-datasf.py`
//! into `<repo>/external/areas/` (or `EO_AREAS_DIR`), digests checked.
//!
//!   cargo run --release -p eo-kit --example frontage_survey -- survey
//!
//! `survey` writes `public/data/sf/sf-frontage-survey-v1.bin.gz` and
//! `sf-frontage-survey-v1.NOTICE.txt` (design 4.2): one record per kit building
//! with a street or service front, its front edge, and at every `SURVEY_STEP_M`
//! along it, from the USGS 3DEP 1 m bare-earth DEM (`<repo>/external/dem/1m`
//! or `EO_DEM1M_DIR`, every tile checked against its PROVENANCE.json): the
//! setback to the lot's property line (`sf-parcel-fronts-v1`), the yard over
//! the walk at the property line (a DEM cell inside against one outside,
//! measured only where the setback holds `MIN_SETBACK_CELLS`), the yard's
//! profile out of the wall, and the facade foot over the walk; the ground
//! class of the setback (the Liberty Hill yard survey's 0.5 m classes where
//! it reaches, else ESA WorldCover 10 m, coarse). Heights are differences in
//! centimetres within the one DEM, never absolute. What is not measured
//! carries a held code. The lidar fields of the design (warps, stair fits,
//! lidar driveway profiles) are held in this version.
//!
//! `parcels` writes `public/data/sf/sf-parcel-fronts-v1.bin.gz` and
//! `sf-parcel-fronts-v1.NOTICE.txt` from DataSF "Parcels - Active and Retired"
//! (acdm-wktn, PDDL 1.0), fetched citywide by `native/tools/fetch-datasf.py
//! --set parcels-citywide` into `<repo>/external/parcels/citywide/` (or
//! `EO_PARCELS_DIR/citywide`), its digest checked against the manifest.
//!
//! Method (`parcels`): one lot per map block-lot (`mapblklot`: a condominium's
//! unit lots repeat their map lot's outline, so the outline is kept once), its
//! largest polygon's outer ring on the surveyed 1:1 plan (the city's own frame,
//! `PlanFrame`, x east, z south). A lot's outline is sampled every `SAMPLE_M`;
//! a sample within `SHARED_M` of another lot's outline lies on a lot line (a
//! side or rear line shared with a neighbour, the yard survey's rule); the runs
//! of samples on no other lot's outline, at least `MIN_RUN_M` long, are the
//! lot's open lines: its street (or alley, or park) property lines. Each open
//! run records the plan distance from its middle to the nearest city road
//! centre line (`City.roads`), so a reader can tell a street front from a lot
//! that backs onto a park. Nothing is invented where the map has no lot: no
//! lot, no property line.

use flate2::Compression;
use flate2::write::GzEncoder;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Outline samples this far apart (m): the yard survey's lot-line station.
const SAMPLE_M: f64 = 0.5;
/// A sample this close (m) to another lot's outline lies on their shared lot
/// line: the yard survey's `SHARED_M`, a little over the parcel map's own
/// drawing tolerance between neighbouring outlines.
const SHARED_M: f64 = 0.3;
/// An open run shorter than this (m) is a corner sliver between two shared
/// lines, not a property line: the yard survey's `MIN_LINE_M`.
const MIN_RUN_M: f64 = 1.0;
/// The farthest road centre line looked for from an open run (m); beyond it
/// the run records none.
const ROAD_SEARCH_M: f64 = 100.0;
/// Plan coordinates are stored in whole centimetres.
const CM: f64 = 100.0;

pub const PARCEL_FRONTS_MAGIC: &[u8; 8] = b"EOPFRNT1";

fn repo_root() -> PathBuf {
    eo_kit::repo_root().expect("repo root (EO_REPO_ROOT)")
}

fn external_dir(env: &str, sub: &str) -> PathBuf {
    std::env::var_os(env).filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| repo_root().join("external").join(sub))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// The file a fetch manifest lists, read and checked against its digest.
fn verified(dir: &Path, file: &str) -> (Vec<u8>, serde_json::Value) {
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap_or_else(|e| panic!("{}/manifest.json: {e}", dir.display()))).expect("manifest json");
    let rec = manifest["files"].as_array().and_then(|fs| fs.iter().find(|f| f["file"].as_str() == Some(file))).unwrap_or_else(|| panic!("{file} is not in {}/manifest.json", dir.display())).clone();
    let bytes = std::fs::read(dir.join(file)).unwrap_or_else(|e| panic!("{}/{file}: {e}", dir.display()));
    let sum = sha256_hex(&bytes);
    assert_eq!(Some(sum.as_str()), rec["sha256"].as_str(), "{}/{file} does not match its manifest digest", dir.display());
    (bytes, manifest)
}

fn gz(bytes: &[u8]) -> Vec<u8> {
    let mut e = GzEncoder::new(Vec::new(), Compression::best());
    e.write_all(bytes).unwrap();
    e.finish().unwrap()
}

/// Writes `bytes` gzipped to `public/data/sf/<name>` and returns (gz bytes, sha256 of the gz).
fn write_public(name: &str, bytes: &[u8]) -> (usize, String) {
    let out = repo_root().join("public/data/sf").join(name);
    let z = gz(bytes);
    std::fs::write(&out, &z).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    (z.len(), sha256_hex(&z))
}

fn write_notice(name: &str, text: &str) {
    let out = repo_root().join("public/data/sf").join(name);
    std::fs::write(&out, text).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
}

/// The city at 1:1 and its plan frame (lon/lat to the surveyed plan).
fn city_and_frame() -> (eo_data::City, eo_data::roof_colours::PlanFrame) {
    let paths = eo_data::DataPaths { repo_root: repo_root() };
    let city = eo_data::City::load_at(&paths, 1.0).expect("city at 1:1");
    let frame = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    (city, frame)
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (x, z) = (a[0] + t * dx - p[0], a[1] + t * dz - p[1]);
    (x * x + z * z).sqrt()
}

fn ring_area(r: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    for i in 0..r.len() {
        let (p, q) = (r[i], r[(i + 1) % r.len()]);
        a += p[0] * q[1] - q[0] * p[1];
    }
    0.5 * a
}

/// A uniform grid of segments (owner, a, b) for "anything within r of p".
struct SegGrid {
    cell: f64,
    map: HashMap<(i32, i32), Vec<u32>>,
    segs: Vec<(u32, [f64; 2], [f64; 2])>,
}

impl SegGrid {
    fn new(cell: f64) -> Self {
        SegGrid { cell, map: HashMap::new(), segs: vec![] }
    }
    fn key(&self, x: f64, z: f64) -> (i32, i32) {
        ((x / self.cell).floor() as i32, (z / self.cell).floor() as i32)
    }
    fn add(&mut self, owner: u32, a: [f64; 2], b: [f64; 2]) {
        let i = self.segs.len() as u32;
        self.segs.push((owner, a, b));
        let (k0, k1) = (self.key(a[0].min(b[0]), a[1].min(b[1])), self.key(a[0].max(b[0]), a[1].max(b[1])));
        for gx in k0.0..=k1.0 {
            for gz in k0.1..=k1.1 {
                self.map.entry((gx, gz)).or_default().push(i);
            }
        }
    }
    /// The nearest segment not owned by `skip` within `r` of `p`: (distance, owner).
    fn nearest(&self, p: [f64; 2], r: f64, skip: Option<u32>) -> Option<(f64, u32)> {
        let (k0, k1) = (self.key(p[0] - r, p[1] - r), self.key(p[0] + r, p[1] + r));
        let mut best: Option<(f64, u32)> = None;
        for gx in k0.0..=k1.0 {
            for gz in k0.1..=k1.1 {
                for &i in self.map.get(&(gx, gz)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let (o, a, b) = self.segs[i as usize];
                    if Some(o) == skip {
                        continue;
                    }
                    let d = seg_dist(p, a, b);
                    if d <= r && best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, o));
                    }
                }
            }
        }
        best
    }
}

/// One lot of the parcel map.
struct Lot {
    mapblklot: String,
    ring: Vec<[f64; 2]>,
    /// open runs: polyline, nearest road centre line (m) if within `ROAD_SEARCH_M`
    runs: Vec<(Vec<[f64; 2]>, Option<f64>)>,
}

fn parcels() {
    let dir = external_dir("EO_PARCELS_DIR", "parcels").join("citywide");
    let (bytes, manifest) = verified(&dir, "parcels.geojson");
    let source_sha = sha256_hex(&bytes);
    let gj: serde_json::Value = serde_json::from_slice(&bytes).expect("parcels geojson");
    drop(bytes);
    let (city, frame) = city_and_frame();
    let feats = gj["features"].as_array().expect("features");
    // one outline per map lot (condominium unit lots repeat it)
    let mut lots: Vec<Lot> = vec![];
    let mut seen: HashMap<String, usize> = HashMap::new();
    let (mut no_geom, mut dup) = (0usize, 0usize);
    for f in feats {
        let p = &f["properties"];
        let key = p["mapblklot"].as_str().or(p["blklot"].as_str()).unwrap_or("").trim().to_string();
        if key.is_empty() {
            no_geom += 1;
            continue;
        }
        if seen.contains_key(&key) {
            dup += 1;
            continue;
        }
        let g = &f["geometry"];
        let polys: Vec<&serde_json::Value> = match g["type"].as_str() {
            Some("MultiPolygon") => g["coordinates"].as_array().map(|a| a.iter().collect()).unwrap_or_default(),
            Some("Polygon") => vec![&g["coordinates"]],
            _ => vec![],
        };
        let mut best: Option<Vec<[f64; 2]>> = None;
        for poly in polys {
            let Some(outer) = poly.get(0).and_then(|r| r.as_array()) else { continue };
            let mut ring: Vec<[f64; 2]> = outer
                .iter()
                .filter_map(|c| {
                    let (lon, lat) = (c.get(0)?.as_f64()?, c.get(1)?.as_f64()?);
                    let (x, z) = frame.to_plan(lon, lat);
                    Some([(x * CM).round() / CM, (z * CM).round() / CM])
                })
                .collect();
            if ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            ring.dedup();
            if ring.len() < 3 {
                continue;
            }
            if best.as_ref().is_none_or(|b| ring_area(&ring).abs() > ring_area(b).abs()) {
                best = Some(ring);
            }
        }
        let Some(ring) = best else {
            no_geom += 1;
            continue;
        };
        seen.insert(key.clone(), lots.len());
        lots.push(Lot { mapblklot: key, ring, runs: vec![] });
    }
    eprintln!("{} features, {} map lots, {} condominium copies, {} without an outline", feats.len(), lots.len(), dup, no_geom);

    // every lot's outline in one grid
    let mut grid = SegGrid::new(4.0);
    for (i, l) in lots.iter().enumerate() {
        for k in 0..l.ring.len() {
            grid.add(i as u32, l.ring[k], l.ring[(k + 1) % l.ring.len()]);
        }
    }
    // road centre lines (any OSM way in the city's road table)
    let mut roads = SegGrid::new(25.0);
    for (i, r) in city.roads.iter().enumerate() {
        for w in r.points64.windows(2) {
            roads.add(i as u32, w[0], w[1]);
        }
    }
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let chunk = lots.len().div_ceil(threads);
    let runs: Vec<Vec<(Vec<[f64; 2]>, Option<f64>)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = lots
            .chunks(chunk)
            .enumerate()
            .map(|(ci, ls)| {
                let (grid, roads) = (&grid, &roads);
                sc.spawn(move || {
                    ls.iter()
                        .enumerate()
                        .map(|(j, l)| {
                            let me = (ci * chunk + j) as u32;
                            // samples along the outline: (point, open?) with the ring vertices kept
                            let mut pts: Vec<([f64; 2], bool)> = vec![];
                            for k in 0..l.ring.len() {
                                let (a, b) = (l.ring[k], l.ring[(k + 1) % l.ring.len()]);
                                let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
                                let n = ((len / SAMPLE_M).ceil() as usize).max(1);
                                for t in 0..n {
                                    let f = t as f64 / n as f64;
                                    let p = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
                                    pts.push((p, grid.nearest(p, SHARED_M, Some(me)).is_none()));
                                }
                            }
                            // open runs, the ring treated as closed (a run may wrap past the first sample)
                            let n = pts.len();
                            let Some(start) = (0..n).find(|&i| !pts[i].1) else {
                                // no shared sample at all: a lot standing alone (a whole block)
                                let mut ring: Vec<[f64; 2]> = l.ring.clone();
                                ring.push(l.ring[0]);
                                let mid = ring[ring.len() / 2];
                                return vec![(ring, roads.nearest(mid, ROAD_SEARCH_M, None).map(|r| r.0))];
                            };
                            let mut out = vec![];
                            let mut cur: Vec<[f64; 2]> = vec![];
                            for s in 0..=n {
                                let i = (start + s) % n;
                                let (p, open) = pts[i];
                                if open && s < n {
                                    if cur.is_empty() {
                                        // begin at the last shared sample, so the run meets its lot line
                                        cur.push(pts[(i + n - 1) % n].0);
                                    }
                                    cur.push(p);
                                } else if !cur.is_empty() {
                                    cur.push(p);
                                    let len: f64 = cur.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).sum();
                                    if len >= MIN_RUN_M {
                                        // keep the outline's own vertices: drop collinear samples
                                        let simple = simplify(&cur);
                                        let mid = cur[cur.len() / 2];
                                        out.push((simple, roads.nearest(mid, ROAD_SEARCH_M, None).map(|r| r.0)));
                                    }
                                    cur.clear();
                                }
                            }
                            out
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    for (l, r) in lots.iter_mut().zip(runs) {
        l.runs = r;
    }

    // the file
    let mut b: Vec<u8> = vec![];
    b.extend_from_slice(PARCEL_FRONTS_MAGIC);
    b.extend_from_slice(&(lots.len() as u32).to_le_bytes());
    let cm = |v: f64| ((v * CM).round() as i32).to_le_bytes();
    let (mut n_runs, mut open_m, mut near_road) = (0usize, 0.0f64, 0usize);
    for l in &lots {
        b.push(l.mapblklot.len() as u8);
        b.extend_from_slice(l.mapblklot.as_bytes());
        b.extend_from_slice(&(l.ring.len() as u16).to_le_bytes());
        for p in &l.ring {
            b.extend_from_slice(&cm(p[0]));
            b.extend_from_slice(&cm(p[1]));
        }
        b.push(l.runs.len().min(255) as u8);
        for (run, road) in l.runs.iter().take(255) {
            b.extend_from_slice(&(run.len() as u16).to_le_bytes());
            for p in run {
                b.extend_from_slice(&cm(p[0]));
                b.extend_from_slice(&cm(p[1]));
            }
            let dm = road.map(|d| (d * 10.0).round().min(65534.0) as u16).unwrap_or(u16::MAX);
            b.extend_from_slice(&dm.to_le_bytes());
            n_runs += 1;
            open_m += run.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).sum::<f64>();
            if road.is_some_and(|d| d <= 30.0) {
                near_road += 1;
            }
        }
    }
    let raw_len = b.len();
    let (gz_len, gz_sha) = write_public("sf-parcel-fronts-v1.bin.gz", &b);
    eprintln!("{} lots, {n_runs} open runs ({:.0} km), {near_road} within 30 m of a road centre line; {raw_len} bytes, {gz_len} gzipped", lots.len(), open_m / 1000.0);
    let fetched = manifest["fetched"].as_str().unwrap_or("?");
    write_notice(
        "sf-parcel-fronts-v1.NOTICE.txt",
        &format!(
            "sf-parcel-fronts-v1.bin.gz - San Francisco lots and their property lines for the frontage

Source dataset: DataSF \"Parcels - Active and Retired\" (acdm-wktn), active rows,
City and County of San Francisco (recorded parcel geography from the San
Francisco Public Works basemap with the Assessor's block and lot), published
under the Open Data Commons Public Domain Dedication and License (PDDL) 1.0:
http://opendatacommons.org/licenses/pddl/1.0/
Dataset page:   https://data.sfgov.org/d/acdm-wktn
Fetched:        {fetched}, by native/tools/fetch-datasf.py --set parcels-citywide
Source file:    parcels.geojson ({} features)
Source sha256:  {source_sha}
Produced by:    native/eo-kit/examples/frontage_survey.rs parcels
Output sha256:  {gz_sha} (sf-parcel-fronts-v1.bin.gz)

Contents: one record per map lot ({} lots; a condominium's unit lots share
their map lot's outline and are kept once), its largest polygon's outer ring
on the surveyed 1:1 plan of sf-city.json (x east, z south, metres), and its
open runs: the stretches of its outline that lie on no other lot's outline
(more than {SHARED_M} m from every other outline, sampled every {SAMPLE_M} m, at
least {MIN_RUN_M} m long), which are its street, alley or park property lines
({n_runs} runs, {:.0} km), each with the plan distance from its middle to the
nearest road centre line of sf-city.json. No addresses or owners are carried.

The road distances are measured to the road centre lines of sf-city.json,
which come from OpenStreetMap (c) OpenStreetMap contributors, Open Database
License (ODbL) 1.0, https://www.openstreetmap.org/copyright: this file is a
Derivative Database of OpenStreetMap and is offered under the ODbL 1.0.

Format (little endian, gzipped): magic \"EOPFRNT1\"; u32 lot count; per lot:
u8 length + ASCII map block-lot; u16 ring vertex count, then per vertex i32 x,
i32 z in centimetres; u8 open run count, per run: u16 point count, per point
i32 x, i32 z in centimetres, then u16 distance to the nearest road centre line
in decimetres (65535: none within {ROAD_SEARCH_M} m).
",
            feats.len(),
            lots.len(),
            open_m / 1000.0
        ),
    );
}

/// GeoJSON (Multi)Polygon rings on the plan, metres to the centimetre:
/// polygons of rings, the first ring of each its outline.
fn plan_polygons(g: &serde_json::Value, frame: &eo_data::roof_colours::PlanFrame) -> Vec<Vec<Vec<[f64; 2]>>> {
    let polys: Vec<&serde_json::Value> = match g["type"].as_str() {
        Some("MultiPolygon") => g["coordinates"].as_array().map(|a| a.iter().collect()).unwrap_or_default(),
        Some("Polygon") => vec![&g["coordinates"]],
        _ => vec![],
    };
    polys
        .into_iter()
        .filter_map(|poly| {
            let rings: Vec<Vec<[f64; 2]>> = poly
                .as_array()?
                .iter()
                .filter_map(|r| {
                    let mut ring: Vec<[f64; 2]> = r
                        .as_array()?
                        .iter()
                        .filter_map(|c| {
                            let (x, z) = frame.to_plan(c.get(0)?.as_f64()?, c.get(1)?.as_f64()?);
                            Some([(x * CM).round() / CM, (z * CM).round() / CM])
                        })
                        .collect();
                    if ring.len() > 1 && ring.first() == ring.last() {
                        ring.pop();
                    }
                    ring.dedup();
                    (ring.len() >= 3).then_some(ring)
                })
                .collect();
            (!rings.is_empty()).then_some(rings)
        })
        .collect()
}

fn areas() {
    let dir = external_dir("EO_AREAS_DIR", "areas");
    let (hd_bytes, hd_manifest) = verified(&dir.join("historic-districts"), "historic-districts.geojson");
    let (an_bytes, an_manifest) = verified(&dir.join("analysis-neighborhoods"), "analysis-neighborhoods.geojson");
    let traits_path = repo_root().join("scripts/world-data/sources/sf-frontage-area-traits.json");
    let traits_bytes = std::fs::read(&traits_path).expect("sf-frontage-area-traits.json");
    let traits: serde_json::Value = serde_json::from_slice(&traits_bytes).expect("traits json");
    let hd: serde_json::Value = serde_json::from_slice(&hd_bytes).expect("historic districts geojson");
    let an: serde_json::Value = serde_json::from_slice(&an_bytes).expect("analysis neighbourhoods geojson");
    let (_, frame) = city_and_frame();
    let docs = traits["documents"].as_array().expect("documents");
    let mut used = vec![false; docs.len()];
    let doc_for = |props: &serde_json::Value, dataset: &str| -> Option<usize> {
        docs.iter().position(|d| {
            let m = &d["match"];
            m["dataset"].as_str() == Some(dataset)
                && m.as_object().is_some_and(|o| {
                    o.iter().filter(|(k, _)| !matches!(k.as_str(), "dataset" | "approximate" | "why")).all(|(k, v)| props.get(k) == Some(v))
                })
        })
    };
    let txt = |v: &serde_json::Value| v.as_str().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let mut out_areas = vec![];
    for (i, f) in hd["features"].as_array().expect("features").iter().enumerate() {
        let p = &f["properties"];
        let polys = plan_polygons(&f["geometry"], &frame);
        if polys.is_empty() {
            continue;
        }
        let doc = doc_for(p, "63x5-g3m4");
        let mut rec = serde_json::json!({
            "id": format!("hd-{i:03}"),
            "source": "DataSF Historic Districts (63x5-g3m4)",
            "name": txt(&p["name_1"]),
            "document": txt(&p["docname"]),
            "case": txt(&p["origin"]),
            "documentUrl": p["link"]["url"].as_str(),
            "period": txt(&p["pos_1"]),
            "adopted": txt(&p["dateadop"]),
            "status": {"article10": txt(&p["a10"]), "article11": txt(&p["a11"]), "nationalRegister": txt(&p["nr"]), "californiaRegister": txt(&p["cr"])},
            "description": txt(&p["description"]),
            "approximate": false,
            "polygons": polys,
        });
        if let Some(d) = doc {
            used[d] = true;
            rec["traitDocument"] = docs[d].clone();
            rec["traitDocument"].as_object_mut().unwrap().remove("match");
        }
        out_areas.push(rec);
    }
    for f in an["features"].as_array().expect("features") {
        let p = &f["properties"];
        let Some(d) = doc_for(p, "j2bu-swwd") else { continue };
        used[d] = true;
        let mut doc = docs[d].clone();
        let why = doc["match"]["why"].clone();
        doc.as_object_mut().unwrap().remove("match");
        out_areas.push(serde_json::json!({
            "id": format!("an-{}", docs[d]["id"].as_str().unwrap_or("?")),
            "source": "DataSF Analysis Neighborhoods (j2bu-swwd)",
            "name": txt(&p["nhood"]),
            "approximate": true,
            "approximateWhy": why,
            "polygons": plan_polygons(&f["geometry"], &frame),
            "traitDocument": doc,
        }));
    }
    for (d, u) in docs.iter().zip(&used) {
        assert!(*u, "trait document {} matched no area", d["id"]);
    }
    let n_traits: usize = docs.iter().map(|d| d["traits"].as_array().map_or(0, |t| t.len())).sum();
    let file = serde_json::json!({
        "version": 1,
        "frame": "surveyed 1:1 plan metres of sf-city.json (x east, z south), to the centimetre",
        "rule": "a trait applies only inside its area's polygons (frontage design v2, 4.3); outside every polygon the typology falls to the assessor and archetype rule",
        "sources": {
            "historicDistricts": {"dataset": "https://data.sfgov.org/d/63x5-g3m4", "license": hd_manifest["license"], "fetched": hd_manifest["fetched"], "sha256": sha256_hex(&hd_bytes)},
            "analysisNeighborhoods": {"dataset": "https://data.sfgov.org/d/j2bu-swwd", "license": an_manifest["license"], "fetched": an_manifest["fetched"], "sha256": sha256_hex(&an_bytes)},
            "traits": {"file": "scripts/world-data/sources/sf-frontage-area-traits.json", "sha256": sha256_hex(&traits_bytes)},
        },
        "areas": out_areas,
    });
    let bytes = serde_json::to_vec(&file).unwrap();
    let (gz_len, gz_sha) = write_public("sf-frontage-areas-v1.json.gz", &bytes);
    let n_areas = file["areas"].as_array().unwrap().len();
    eprintln!("{n_areas} areas, {} trait documents, {n_traits} traits; {} bytes, {gz_len} gzipped", docs.len(), bytes.len());
    write_notice(
        "sf-frontage-areas-v1.NOTICE.txt",
        &format!(
            "sf-frontage-areas-v1.json.gz - the areas whose documents state frontage traits

Sources:
- DataSF \"Historic Districts\" (63x5-g3m4): Article 10 and 11, California and
  National Register historic districts, City and County of San Francisco,
  Planning Department. Licence per the dataset's metadata: {}.
  https://data.sfgov.org/d/63x5-g3m4  fetched {}  sha256 {}
- DataSF \"Analysis Neighborhoods\" (j2bu-swwd), City and County of San
  Francisco. Licence: {}. https://data.sfgov.org/d/j2bu-swwd
  fetched {}  sha256 {}
- The traits each source document states, quoted with the page printed on
  the cited page: scripts/world-data/sources/sf-frontage-area-traits.json
  (sha256 {}): the Duboce Park Landmark District case report (2011.0683L)
  and the Sunset District Residential Builders, 1925-1950 Historic Context
  Statement (2013), San Francisco Planning Department; short quotations
  cited for their facts.
Produced by: native/eo-kit/examples/frontage_survey.rs areas
Output sha256: {gz_sha} (sf-frontage-areas-v1.json.gz)

Contents: {n_areas} areas: every historic district with its polygons on the
surveyed 1:1 plan (x east, z south, metres to the centimetre), name, source
document and its link, period of significance, adoption date and register
status, and the dataset's own description, verbatim; the Sunset/Parkside
analysis neighbourhood as the interim, approximate area of the Sunset context
statement (its own survey area is drawn only on a map in the document,
frontage decision 12). {n_traits} traits from {} documents, each with its page
and quotation. A trait is a prior inside its area only: no dimension is drawn
from it without a survey or standards row.
",
            hd_manifest["license"].as_str().unwrap_or("?"),
            hd_manifest["fetched"].as_str().unwrap_or("?"),
            sha256_hex(&hd_bytes),
            an_manifest["license"].as_str().unwrap_or("?"),
            an_manifest["fetched"].as_str().unwrap_or("?"),
            sha256_hex(&an_bytes),
            sha256_hex(&traits_bytes),
            docs.len(),
        ),
    );
}

// ---------------------------------------------------------------- survey

/// Stations along a front (m): the DEM's own cell.
const SURVEY_STEP_M: f64 = 1.0;
/// A property line is measured only with this many DEM cells (1 m) between
/// the wall and it: one clean cell each side of the line (design 8.4,
/// `MIN_SETBACK_CELLS`).
const MIN_SETBACK_CELLS: f64 = 2.0;
/// The walk is read this far outside the property line and the yard this
/// far inside it (m): one DEM cell, so neither cell straddles the line.
const PL_CELL_M: f64 = 1.0;
/// The facade foot is read one DEM cell out of the wall (m): the bare-earth
/// DEM interpolates under the building, so the first cell out is the
/// nearest that is ground.
const FOOT_M: f64 = 1.0;
/// The property line is looked for this far out of the wall (m).
const PL_SEARCH_M: f64 = 30.0;
/// A wall is looked for this far past its property line (m): a search reach,
/// not a drawn value, wide enough for the footprints' bays over the walk and
/// the footprint survey's own error.
const PAST_PL_M: f64 = 2.0;
/// A run's ends are put back this far toward the lot's corners for the rays
/// (m): the parcels step samples every `SAMPLE_M` and calls a sample shared
/// within `SHARED_M` of a neighbour, so a run stops up to their sum short of
/// the corner where the street line meets the side line.
const RUN_END_SLACK_M: f64 = SAMPLE_M + SHARED_M;
/// The yard profile's samples at most (the first `MAX_YARD` metres out of the wall).
const MAX_YARD: usize = 12;
/// USGS Lidar Base Specification QL1/QL2 non-vegetated vertical accuracy,
/// 95 % (m): a yard step over it is a measured level break (wall or terrace).
const T_MEAS: f64 = 0.196;
pub const SURVEY_MAGIC: &[u8; 8] = b"EOFRSV01";
/// "not measured" in a centimetre field.
const HELD_CM: i16 = i16::MIN;

// held codes (one byte a station)
const MEASURED: u8 = 0;
const HELD_NO_LOT: u8 = 1;
const HELD_NO_PL: u8 = 2;
const HELD_SETBACK_UNDER_MIN: u8 = 3;
const HELD_NO_DEM: u8 = 4;
/// the lot has no open line at all (every side shared with another lot)
const HELD_LOT_CLOSED: u8 = 5;

struct DemTile {
    r: eo_farshore::survey::TiledRaster,
    primary: bool,
}

struct Dem {
    tiles: Vec<DemTile>,
    frame: eo_data::roof_colours::PlanFrame,
}

impl Dem {
    fn at(&self, x: f64, z: f64) -> Option<f64> {
        let (lon, lat) = self.frame.to_lonlat(x, z);
        let (e, n) = eo_farshore::survey::dem1m::UTM10N_NAD83.forward(lon, lat);
        // primaries first, then the gap-fill tiles
        self.tiles.iter().filter(|t| t.primary).chain(self.tiles.iter().filter(|t| !t.primary)).find_map(|t| t.r.at(e, n)).map(f64::from)
    }
}

/// The DEM folder's tiles, each checked against PROVENANCE.json: (dem, provenance sha256, its json).
fn load_dem(frame: eo_data::roof_colours::PlanFrame) -> (Dem, String, serde_json::Value) {
    let dir = external_dir("EO_DEM1M_DIR", "dem/1m");
    let prov_bytes = std::fs::read(dir.join("PROVENANCE.json")).expect("dem/1m/PROVENANCE.json");
    let prov: serde_json::Value = serde_json::from_slice(&prov_bytes).unwrap();
    let files = prov["files"].as_array().expect("files").clone();
    let tiles: Vec<DemTile> = std::thread::scope(|sc| {
        let hs: Vec<_> = files
            .iter()
            .map(|f| {
                let dir = dir.clone();
                sc.spawn(move || {
                    let path = dir.join(f["path"].as_str().unwrap());
                    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                    assert_eq!(Some(sha256_hex(&bytes).as_str()), f["sha256"].as_str(), "{} does not match PROVENANCE.json", path.display());
                    drop(bytes);
                    let r = eo_farshore::survey::TiledRaster::open(&path).unwrap();
                    assert!((r.dx - 1.0).abs() < 1e-6 && (r.dy - 1.0).abs() < 1e-6, "{}: not 1 m", r.name);
                    DemTile { r, primary: f["role"].as_str() == Some("primary") }
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (Dem { tiles, frame }, sha256_hex(&prov_bytes), prov)
}

/// The Liberty Hill yard survey's ground classes (0.5 m; 0 not yard, 1 lawn,
/// 2 planting, 3 paving, 4 deck), when its folder holds them.
struct YardGround {
    nx: usize,
    nz: usize,
    x0: f64,
    z0: f64,
    cell: f64,
    class: Vec<u8>,
    sha: String,
}

impl YardGround {
    fn load() -> Option<YardGround> {
        let p = external_dir("EO_PARCELS_DIR", "parcels").join("liberty-hill").join("yard-ground.bin.gz");
        let z = std::fs::read(&p).ok()?;
        let sha = sha256_hex(&z);
        let mut b = vec![];
        std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(&z[..]), &mut b).ok()?;
        if &b[..8] != b"EOYARDG1" {
            return None;
        }
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as f64;
        let (nx, nz, x0, z0, cell) = (u(8), u(12), f(16), f(20), f(24));
        let class = b[28..].to_vec();
        (class.len() == nx * nz).then_some(YardGround { nx, nz, x0, z0, cell, class, sha })
    }
    fn at(&self, x: f64, z: f64) -> Option<u8> {
        let (i, j) = (((x - self.x0) / self.cell).floor(), ((z - self.z0) / self.cell).floor());
        if i < 0.0 || j < 0.0 || i as usize >= self.nx || j as usize >= self.nz {
            return None;
        }
        Some(self.class[j as usize * self.nx + i as usize])
    }
}

/// The lots as `sf-parcel-fronts-v1` stores them (rings and open runs), with a lookup grid.
struct Lots {
    rings: Vec<Vec<[f64; 2]>>,
    runs: Vec<Vec<Vec<[f64; 2]>>>,
    grid: HashMap<(i32, i32), Vec<u32>>,
}

impl Lots {
    fn load(bytes: &[u8]) -> Lots {
        let b = bytes;
        assert_eq!(&b[..8], PARCEL_FRONTS_MAGIC);
        let n = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let mut o = 12;
        let u16_at = |o: &mut usize| {
            let v = u16::from_le_bytes([b[*o], b[*o + 1]]) as usize;
            *o += 2;
            v
        };
        let pt = |o: &mut usize| {
            let x = i32::from_le_bytes(b[*o..*o + 4].try_into().unwrap()) as f64 / CM;
            let z = i32::from_le_bytes(b[*o + 4..*o + 8].try_into().unwrap()) as f64 / CM;
            *o += 8;
            [x, z]
        };
        let (mut rings, mut runs) = (vec![], vec![]);
        for _ in 0..n {
            o += 1 + b[o] as usize;
            let nv = u16_at(&mut o);
            rings.push((0..nv).map(|_| pt(&mut o)).collect::<Vec<_>>());
            let nr = b[o] as usize;
            o += 1;
            runs.push((0..nr).map(|_| {
                let np = u16_at(&mut o);
                let mut r = (0..np).map(|_| pt(&mut o)).collect::<Vec<_>>();
                o += 2;
                // a run's ends stop short of the lot's corners by up to the parcels step's
                // sample and shared-line tolerance: put that back for the rays
                let ext = |a: [f64; 2], b: [f64; 2]| {
                    let (dx, dz) = (a[0] - b[0], a[1] - b[1]);
                    let l = (dx * dx + dz * dz).sqrt().max(1e-9);
                    [a[0] + dx / l * RUN_END_SLACK_M, a[1] + dz / l * RUN_END_SLACK_M]
                };
                if r.len() >= 2 {
                    let k = r.len();
                    r[0] = ext(r[0], r[1]);
                    r[k - 1] = ext(r[k - 1], r[k - 2]);
                }
                r
            }).collect::<Vec<_>>());
        }
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, r) in rings.iter().enumerate() {
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
            for p in r {
                lo = [lo[0].min(p[0]), lo[1].min(p[1])];
                hi = [hi[0].max(p[0]), hi[1].max(p[1])];
            }
            for gx in (lo[0] / 32.0).floor() as i32..=(hi[0] / 32.0).floor() as i32 {
                for gz in (lo[1] / 32.0).floor() as i32..=(hi[1] / 32.0).floor() as i32 {
                    grid.entry((gx, gz)).or_default().push(i as u32);
                }
            }
        }
        Lots { rings, runs, grid }
    }
    fn at(&self, x: f64, z: f64) -> Option<usize> {
        self.grid.get(&((x / 32.0).floor() as i32, (z / 32.0).floor() as i32))?.iter().map(|&i| i as usize).find(|&i| inside(&self.rings[i], x, z))
    }
}

fn inside(r: &[[f64; 2]], x: f64, z: f64) -> bool {
    let mut c = false;
    let mut j = r.len() - 1;
    for i in 0..r.len() {
        let (a, b) = (r[i], r[j]);
        if (a[1] > z) != (b[1] > z) && x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

/// Where the ray from `p` along unit `d` first crosses one of `runs` (its distance), within `max`.
fn ray_hit(runs: &[Vec<[f64; 2]>], p: [f64; 2], d: [f64; 2], max: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for run in runs {
        for w in run.windows(2) {
            let (a, b) = (w[0], w[1]);
            let e = [b[0] - a[0], b[1] - a[1]];
            let den = d[0] * e[1] - d[1] * e[0];
            if den.abs() < 1e-12 {
                continue;
            }
            let ap = [a[0] - p[0], a[1] - p[1]];
            let t = (ap[0] * e[1] - ap[1] * e[0]) / den;
            let u = (ap[0] * d[1] - ap[1] * d[0]) / den;
            if t > 0.0 && t <= max && (-1e-9..=1.0 + 1e-9).contains(&u) && best.is_none_or(|b| t < b) {
                best = Some(t);
            }
        }
    }
    best
}

fn cm(v: f64) -> i16 {
    (v * CM).round().clamp(i16::MIN as f64 + 1.0, i16::MAX as f64) as i16
}

/// One front's survey record.
struct Front {
    key: String,
    start: [f64; 2],
    end: [f64; 2],
    lot: bool,
    lidar_box: bool,
    stations: Vec<Station>,
}

struct Station {
    held: u8,
    setback: i16,
    delta_pl: i16,
    foot: i16,
    walls: u8,
    class_src: u8,
    class: u8,
    yard: Vec<i16>,
}

fn survey() {
    let t0 = std::time::Instant::now();
    let (city, frame) = city_and_frame();
    let (dem, dem_prov_sha, dem_prov) = load_dem(frame.clone());
    eprintln!("DEM: {} tiles checked ({:.1} s)", dem.tiles.len(), t0.elapsed().as_secs_f64());
    let fronts_bytes = eo_data::read_maybe_gzip(&repo_root().join("public/data/sf/sf-parcel-fronts-v1.bin.gz")).expect("sf-parcel-fronts-v1");
    let fronts_sha = sha256_hex(&std::fs::read(repo_root().join("public/data/sf/sf-parcel-fronts-v1.bin.gz")).unwrap());
    let lots = Lots::load(&fronts_bytes);
    let yard = YardGround::load();
    let paths = eo_data::DataPaths { repo_root: repo_root() };
    let cover = eo_data::LandCover::load(&paths).ok();
    // the lidar boxes on disk (their manifests): the centre and half side, on the plan
    let lidar_dir = external_dir("EO_LIDAR_DIR", "lidar");
    let mut boxes: Vec<(String, [f64; 2], f64)> = vec![];
    for e in std::fs::read_dir(&lidar_dir).into_iter().flatten().flatten() {
        let Ok(b) = std::fs::read(e.path().join("manifest.json")) else { continue };
        let Ok(m) = serde_json::from_slice::<serde_json::Value>(&b) else { continue };
        let a = &m["area"];
        if let (Some(lat), Some(lon), Some(h)) = (a["lat"].as_f64(), a["lon"].as_f64(), a["half_m"].as_f64()) {
            let (x, z) = frame.to_plan(lon, lat);
            boxes.push((e.file_name().to_string_lossy().to_string(), [x, z], h));
        }
    }
    boxes.sort_by(|a, b| a.0.cmp(&b.0));
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    eprintln!("city, lots, kit ({:.1} s); lidar boxes {:?}; yard ground {}", t0.elapsed().as_secs_f64(), boxes.iter().map(|b| &b.0).collect::<Vec<_>>(), yard.is_some());
    // every kit record with a street or service front, in kit-tile order (the DEM's chunks stay warm)
    let mut order: Vec<usize> = (0..kc.records.len()).filter(|b| !kc.excluded.contains(b)).collect();
    let tile = |b: usize| {
        let p = &kc.records[b].polygon;
        let n = p.len().max(1) as f64;
        let (x, z) = p.iter().fold((0.0, 0.0), |a, q| (a.0 + q.x, a.1 + q.z));
        (((z / n) / 128.0).floor() as i64, ((x / n) / 128.0).floor() as i64)
    };
    order.sort_by_key(|&b| (tile(b), b));
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    let chunk = order.len().div_ceil(threads);
    let fronts: Vec<Front> = std::thread::scope(|sc| {
        let hs: Vec<_> = order
            .chunks(chunk)
            .map(|bs| {
                let (kc, dem, lots, yard, cover, boxes) = (&kc, &dem, &lots, &yard, &cover, &boxes);
                sc.spawn(move || bs.iter().filter_map(|&b| survey_front(kc, b, dem, lots, yard.as_ref(), cover.as_ref(), boxes)).collect::<Vec<_>>())
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    // the file, in building order
    let mut fronts = fronts;
    fronts.sort_by(|a, b| a.key.cmp(&b.key));
    let mut out: Vec<u8> = vec![];
    out.extend_from_slice(SURVEY_MAGIC);
    out.extend_from_slice(&(fronts.len() as u32).to_le_bytes());
    let mut held = [0usize; 6];
    let (mut n_st, mut measured_pl, mut walls, mut in_box, mut cls) = (0usize, 0usize, 0usize, 0usize, [0usize; 3]);
    let mut deltas: Vec<f64> = vec![];
    for f in &fronts {
        out.push(f.key.len() as u8);
        out.extend_from_slice(f.key.as_bytes());
        for p in [f.start, f.end] {
            out.extend_from_slice(&((p[0] * CM).round() as i32).to_le_bytes());
            out.extend_from_slice(&((p[1] * CM).round() as i32).to_le_bytes());
        }
        out.push(f.lot as u8 | (f.lidar_box as u8) << 1);
        in_box += f.lidar_box as usize;
        out.extend_from_slice(&(f.stations.len() as u16).to_le_bytes());
        for s in &f.stations {
            out.push(s.held);
            out.extend_from_slice(&s.setback.to_le_bytes());
            out.extend_from_slice(&s.delta_pl.to_le_bytes());
            out.extend_from_slice(&s.foot.to_le_bytes());
            out.push(s.walls);
            out.push(s.class_src);
            out.push(s.class);
            out.push(s.yard.len() as u8);
            for y in &s.yard {
                out.extend_from_slice(&y.to_le_bytes());
            }
            held[s.held as usize] += 1;
            n_st += 1;
            if s.held == MEASURED {
                measured_pl += 1;
                deltas.push(s.delta_pl as f64 / CM);
            }
            walls += (s.walls > 0) as usize;
            cls[s.class_src as usize] += 1;
        }
    }
    let raw = out.len();
    let (gz_len, gz_sha) = write_public("sf-frontage-survey-v1.bin.gz", &out);
    deltas.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| deltas.get(((deltas.len().max(1) - 1) as f64 * p) as usize).copied().unwrap_or(f64::NAN);
    let stats = format!(
        "{} fronts ({} in a lidar box), {n_st} stations: property line measured at {measured_pl} ({:.1} %); held: no lot {}, no open line on the lot {}, no property line within {PL_SEARCH_M} m along the normal {}, setback under {MIN_SETBACK_CELLS} cells {}, no DEM {}; yard minus walk at the line p5 {:.2} p50 {:.2} p95 {:.2} m; level breaks over {T_MEAS} m at {walls} stations; ground class from the yard survey at {}, from ESA WorldCover (coarse) at {}, none at {}",
        fronts.len(), in_box, 100.0 * measured_pl as f64 / n_st.max(1) as f64, held[1], held[5], held[2], held[3], held[4], q(0.05), q(0.5), q(0.95), cls[1], cls[2], cls[0]
    );
    eprintln!("{stats}; {raw} bytes, {gz_len} gzipped ({:.1} s)", t0.elapsed().as_secs_f64());
    let dem_list: Vec<String> = dem_prov["files"].as_array().unwrap().iter().map(|f| format!("  {} ({}) sha256 {}", f["path"].as_str().unwrap_or("?"), f["role"].as_str().unwrap_or("?"), f["sha256"].as_str().unwrap_or("?"))).collect();
    write_notice(
        "sf-frontage-survey-v1.NOTICE.txt",
        &format!(
            "sf-frontage-survey-v1.bin.gz - the ground where each house meets its street, measured

Sources:
- U.S. Geological Survey, 3D Elevation Program, 1 m DEM (bare earth), projects
  CA_SanFrancisco_B23 and CA_CaliforniaGaps_B23 (NAD83 / UTM 10N, NAVD88 m).
  Public domain (U.S. Government work). Credit: U.S. Geological Survey.
  PROVENANCE.json sha256 {dem_prov_sha}; tiles (each checked before use):
{}
- The lots and their property lines: public/data/sf/sf-parcel-fronts-v1.bin.gz
  (DataSF acdm-wktn, PDDL 1.0; road distances ODbL), sha256 {fronts_sha}.
- The setback's ground class: the Liberty Hill yard survey's 0.5 m classes
  (USGS 3DEP lidar and USDA NAIP, public domain; built by
  eo-kit/examples/yard_survey.rs{}), else public/data/sf/sf-land-cover.bin.gz
  (ESA WorldCover 2021, 10 m, CC BY 4.0: (c) ESA WorldCover project 2021 /
  Contains modified Copernicus Sentinel data (2021) processed by ESA
  WorldCover consortium), marked coarse.
- The buildings' fronts: the kit's frames from public/data/sf/sf-city.json.gz
  (OpenStreetMap, ODbL 1.0, and DataSF footprints, PDDL 1.0): this file is a
  Derivative Database of OpenStreetMap, offered under the ODbL 1.0.
Produced by: native/eo-kit/examples/frontage_survey.rs survey
Output sha256: {gz_sha} (sf-frontage-survey-v1.bin.gz)

Method: for every kit building with a street or service front, its front edge
(the kit frame's, at the time of the survey) and, every {SURVEY_STEP_M} m along
it, a ray out of the wall along the edge's outward normal to the first open
run of the lot the station stands in (else the building's lot; the property line, within {PL_SEARCH_M} m; a
run's ends put back {RUN_END_SLACK_M} m toward the lot's corners, the parcels step's
sample and shared-line tolerances):
the setback; where the wall stands past the line (a bay over the walk), the ray
back to it, within {PAST_PL_M} m, as a negative setback. Where the setback holds {MIN_SETBACK_CELLS} DEM cells, the yard over
the walk at the line: the DEM {PL_CELL_M} m inside the line minus the DEM {PL_CELL_M} m
outside it. Every station: the facade foot ({FOOT_M} m out of the wall) and the yard
profile (every metre out of the wall up to the cell inside the line, at most
{MAX_YARD}) minus the same walk cell; a step over {T_MEAS} m between neighbouring
yard samples is a measured level break (a wall or terrace). Heights are
centimetre differences within the one DEM, never absolute heights.

Accuracy: the DEM's, USGS Lidar Base Specification QL1/QL2 non-vegetated
vertical accuracy RMSE 0.10 m, 95 % 0.196 m. The DEM is bare earth: under a
building it is interpolated, so the first cell out of a wall is read.

Held (not measured; one code a station): 1 no lot, 2 no property line within
reach along the normal, 3 setback under {MIN_SETBACK_CELLS} cells (or the wall past the
line), 4 no DEM, 5 the lot has no open line (every side shared with another lot). Held for every front in
this version (the frontage design's lidar fields): walk warps at doors, stair
rise/run/riser fits (to be validated against counted risers before use),
lidar driveway profiles, fences and gates.

Summary: {stats}.

Format (little endian, gzipped): magic \"EOFRSV01\"; u32 front count; per
front: u8 length + ASCII building key; the front edge's start and end as
i32 x, i32 z centimetres on the surveyed 1:1 plan (x east, z south); u8 flags
(1 the lot was found, 2 inside a lidar box); u16 station count; per station
(the station k at k x {SURVEY_STEP_M} m from the start): u8 held code; i16 setback cm (negative: the wall
stands past the line);
i16 yard minus walk at the line cm; i16 facade foot minus walk cm; u8 level
breaks in the yard profile; u8 ground class source (0 none, 1 yard survey
0.5 m, 2 ESA WorldCover 10 m, coarse); u8 class (yard survey: 0 not yard, 1
lawn, 2 planting, 3 paving, 4 deck; ESA: its class code); u8 yard sample count,
then i16 cm each (yard minus walk, 1 m apart from {FOOT_M} m out of the wall). A
centimetre field of -32768 is not measured.
",
            dem_list.join("\n"),
            yard.as_ref().map(|y| format!("; yard-ground.bin.gz sha256 {}", y.sha)).unwrap_or_default(),
        ),
    );
}

fn survey_front(kc: &eo_kit::city::KitCity, b: usize, dem: &Dem, lots: &Lots, yard: Option<&YardGround>, cover: Option<&eo_data::LandCover>, boxes: &[(String, [f64; 2], f64)]) -> Option<Front> {
    let rec = &kc.records[b];
    let c = eo_kit::pipeline::classify_loaded(rec)?;
    if c.archetype == eo_kit::classify::PARKING_STRUCTURE {
        return None;
    }
    let (frame, front, _) = eo_kit::pipeline::resolve_frame(rec, &c, &kc.world, b as u32)?;
    if front.source != "street" && front.source != "service" {
        return None;
    }
    let fi = eo_kit::pipeline::front_edge_index(&frame, &front);
    let e = frame.edges.iter().find(|e| e.index == fi)?;
    let (u, n) = ([e.u.x, e.u.z], [e.n.x, e.n.z]);
    let at = |s: f64, d: f64| [e.start.x + u[0] * s + n[0] * d, e.start.z + u[1] * s + n[1] * d];
    let mid = at(e.length * 0.5, -0.3);
    // the lot the building stands in: its vertex mean's (a front wall's foot can stand past the
    // property line, where bay windows overhang the walk), else the front's middle just inside
    let np = rec.polygon.len().max(1) as f64;
    let (cx, cz) = rec.polygon.iter().fold((0.0, 0.0), |a, q| (a.0 + q.x / np, a.1 + q.z / np));
    let lot = lots.at(cx, cz).or_else(|| lots.at(mid[0], mid[1]));
    let lidar_box = boxes.iter().any(|(_, c, h)| (mid[0] - c[0]).abs() <= *h && (mid[1] - c[1]).abs() <= *h);
    let n_st = ((e.length / SURVEY_STEP_M).floor() as usize).max(1);
    let mut stations = Vec::with_capacity(n_st + 1);
    for k in 0..=n_st {
        let s = (k as f64 * SURVEY_STEP_M).min(e.length);
        let p = at(s, 0.0);
        // the signed setback: out along the normal to the lot's open line, or, where the wall
        // stands past the line, back along it (negative)
        // the station's own lot (a building can stand on several), else the building's
        let q = at(s, -0.3);
        let slot = lots.at(q[0], q[1]).or(lot);
        let setback = slot.and_then(|li| {
            if inside(&lots.rings[li], p[0], p[1]) {
                ray_hit(&lots.runs[li], p, n, PL_SEARCH_M)
            } else {
                ray_hit(&lots.runs[li], p, [-n[0], -n[1]], PAST_PL_M).map(|t| -t)
            }
        });
        let walk = setback.and_then(|d| dem.at(p[0] + n[0] * (d.max(0.0) + PL_CELL_M), p[1] + n[1] * (d.max(0.0) + PL_CELL_M)));
        let held = match (slot, setback, walk) {
            (None, ..) => HELD_NO_LOT,
            (Some(li), None, _) if lots.runs[li].is_empty() => HELD_LOT_CLOSED,
            (Some(_), None, _) => HELD_NO_PL,
            (Some(_), Some(_), None) => HELD_NO_DEM,
            (Some(_), Some(d), Some(_)) if d < MIN_SETBACK_CELLS * PL_CELL_M => HELD_SETBACK_UNDER_MIN,
            _ => MEASURED,
        };
        let (mut delta_pl, mut foot, mut yard_cm, mut walls) = (HELD_CM, HELD_CM, vec![], 0u8);
        if let (Some(d), Some(w)) = (setback, walk) {
            if held == MEASURED {
                if let Some(y) = dem.at(p[0] + n[0] * (d - PL_CELL_M), p[1] + n[1] * (d - PL_CELL_M)) {
                    delta_pl = cm(y - w);
                }
            }
            if let Some(f) = dem.at(p[0] + n[0] * FOOT_M, p[1] + n[1] * FOOT_M) {
                foot = cm(f - w);
            }
            // the yard profile, every metre out of the wall to the cell inside the line
            let mut prev: Option<f64> = None;
            let mut dd = FOOT_M;
            while dd <= d - PL_CELL_M + 1e-9 && yard_cm.len() < MAX_YARD {
                match dem.at(p[0] + n[0] * dd, p[1] + n[1] * dd) {
                    Some(y) => {
                        if prev.is_some_and(|q| (y - q).abs() > T_MEAS) {
                            walls = walls.saturating_add(1);
                        }
                        prev = Some(y);
                        yard_cm.push(cm(y - w));
                    }
                    None => yard_cm.push(HELD_CM),
                }
                dd += SURVEY_STEP_M;
            }
        }
        // the setback's ground class, at its middle (or a metre out where none is measured)
        let cd = setback.map_or(FOOT_M, |d| (d * 0.5).max(0.25));
        let cp = at(s, cd);
        let (class_src, class) = match yard.and_then(|y| y.at(cp[0], cp[1])) {
            Some(cl) => (1u8, cl),
            None => match cover {
                Some(lc) => (2u8, lc.class_at(cp[0], cp[1])),
                None => (0u8, 255u8),
            },
        };
        stations.push(Station { held, setback: setback.map_or(HELD_CM, cm), delta_pl, foot, walls, class_src, class, yard: yard_cm });
    }
    Some(Front { key: rec.key.clone(), start: [e.start.x, e.start.z], end: [e.end.x, e.end.z], lot: lot.is_some(), lidar_box, stations })
}

/// Drops the samples that lie on the straight line between their neighbours
/// (within a millimetre): the run keeps the outline's own corners.
fn simplify(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut out = vec![pts[0]];
    for i in 1..pts.len() - 1 {
        if seg_dist(pts[i], *out.last().unwrap(), pts[i + 1]) > 0.001 {
            out.push(pts[i]);
        }
    }
    out.push(*pts.last().unwrap());
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("parcels") => parcels(),
        Some("areas") => areas(),
        Some("survey") => survey(),
        _ => eprintln!("usage: frontage_survey parcels|areas|survey"),
    }
}
