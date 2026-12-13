//! The street-running rail stops: the boarding islands beside the streetcar and
//! light-rail tracks, from the map, checked against the operator's feed
//! (`features::transit_stops`, `--transit-stops`; off: no island, as before).
//!
//! Where (data, no place in code):
//! * The islands are the closed OpenStreetMap platform ways that serve a tram
//!   or light rail above ground (data/sf-rail-platforms.json, built by
//!   scripts/world-data/build-sf-rail-platforms.py, ODbL; see its NOTICE), each
//!   ring in the city file's frame. The table carries that frame, so a feed's
//!   latitude and longitude land in the same plan.
//! * The feed is every GTFS zip under the transit feeds folder
//!   (`EO_GTFS_ROOT`, else `external/gtfs` of the repository, git-ignored and
//!   never copied into a tracked file: one operator's licence is revocable and
//!   cannot be sublicensed). Its rail stops are the stops of the trips of its
//!   `route_type` 0 routes (GTFS: tram, streetcar, light rail).
//!
//! What (cited):
//! * The island stands one kerb above the street it sits in: the city's
//!   standard curb, 6 in (0.152 m) high with a 6 in top and a 1:4 batter face
//!   (SF Public Works Standard Plan 87,170, `curb-height-sf-standard` in
//!   california-street-standards.json, read through `CaStandards`). The
//!   mapped platforms carry no height; the operator's raised wheelchair
//!   platforms (mapped as their own small ways) are drawn at the same kerb
//!   height and counted, since no source read gives their height.
//! * Its kerb and its top are the street's own concrete (the street palette's
//!   `curbFace`, `curbTop` and `sidewalk` tints and the shared CC0 concrete set),
//!   so an island and the kerb across the lane read as one material.

use crate::geometry::{Frozen, MeshArrays, Rgb, V3};
use anyhow::{Context, Result};
use std::io::Read;
use std::path::{Path, PathBuf};

/// A feed stop counts as served by an island within this distance of it, m:
/// the stop's point stands at its pole or its island's end, and the mapped
/// ring and the feed's point are each placed to a few metres (a count's
/// tolerance, not a look value).
pub const MATCH_M: f64 = 15.0;

pub const PLATFORMS_VERSION: &str = "sf-rail-platforms-v1";

/// The platforms table (scripts/world-data/build-sf-rail-platforms.py), read at run time.
pub fn platforms_json() -> Result<&'static str> {
    eo_data::tables::text("eo-landmarks/data/sf-rail-platforms.json")
}

/// The projection the table's rings are in (the city file's).
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Frame {
    pub center_lat: f64,
    pub center_lon: f64,
    pub meters_per_degree_lat: f64,
    pub meters_per_degree_lon: f64,
}

impl Frame {
    /// (lat, lon) to the surveyed plan (x east, z south, m).
    pub fn plan(&self, lat: f64, lon: f64) -> [f64; 2] {
        [(lon - self.center_lon) * self.meters_per_degree_lon, (self.center_lat - lat) * self.meters_per_degree_lat]
    }
}

/// One mapped platform.
#[derive(Clone, Debug, PartialEq)]
pub struct Platform {
    pub id: u64,
    /// "tram", "light_rail", "bus" joined by "+".
    pub modes: String,
    /// 1 yes, 0 no, -1 not mapped.
    pub shelter: i8,
    pub bench: i8,
    pub tactile: i8,
    pub wheelchair: String,
    /// The operator's stop code where mapped.
    pub stop_ref: String,
    /// The ring on the surveyed plan, not closed.
    pub ring: Vec<[f64; 2]>,
}

impl Platform {
    pub fn centroid(&self) -> [f64; 2] {
        crate::geometry::ring_centroid(&self.ring)
    }
    pub fn area(&self) -> f64 {
        crate::geometry::signed_area(&self.ring).abs()
    }
}

/// The table: its frame and every platform.
pub fn platforms() -> Result<(Frame, Vec<Platform>)> {
    #[derive(serde::Deserialize)]
    struct Table {
        version: String,
        frame: Frame,
        platforms: Vec<(u64, String, i8, i8, i8, String, String, Vec<f64>)>,
    }
    let t: Table = serde_json::from_str(platforms_json()?).context("parsing data/sf-rail-platforms.json")?;
    anyhow::ensure!(t.version == PLATFORMS_VERSION, "data/sf-rail-platforms.json: version {} is not {PLATFORMS_VERSION}", t.version);
    let ps = t
        .platforms
        .into_iter()
        .map(|(id, modes, shelter, bench, tactile, wheelchair, stop_ref, flat)| Platform { id, modes, shelter, bench, tactile, wheelchair, stop_ref, ring: crate::geometry::pairs(&flat) })
        .collect();
    Ok((t.frame, ps))
}

// ---------------------------------------------------------------------------
// the feed
// ---------------------------------------------------------------------------

/// The transit feeds folder: `EO_GTFS_ROOT`, else `external/gtfs` under the repository.
pub fn feeds_root(repo_root: &Path) -> PathBuf {
    std::env::var_os("EO_GTFS_ROOT").map(PathBuf::from).unwrap_or_else(|| repo_root.join("external/gtfs"))
}

/// Every `.zip` one level under `root` (one folder per operator), sorted.
pub fn feed_zips(root: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let Ok(dirs) = std::fs::read_dir(root) else { return out };
    for d in dirs.flatten() {
        let p = d.path();
        if p.is_dir() {
            if let Ok(files) = std::fs::read_dir(&p) {
                out.extend(files.flatten().map(|f| f.path()).filter(|f| f.extension().is_some_and(|e| e == "zip")));
            }
        } else if p.extension().is_some_and(|e| e == "zip") {
            out.push(p);
        }
    }
    out.sort();
    out
}

/// A zip archive's entries by name (stored or deflated; no zip64), read whole.
pub struct Zip {
    bytes: Vec<u8>,
    /// name, method, compressed size, local header offset.
    entries: Vec<(String, u16, usize, usize)>,
}

fn u16_at(b: &[u8], o: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(b.get(o..o + 2).context("zip: short read")?.try_into()?))
}
fn u32_at(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(b.get(o..o + 4).context("zip: short read")?.try_into()?))
}

impl Zip {
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        // the end of central directory record (signature 0x06054b50), searched back from the end.
        let lo = bytes.len().saturating_sub(22 + 65535);
        let eocd = (lo..bytes.len().saturating_sub(21)).rev().find(|&i| bytes[i..i + 4] == [0x50, 0x4b, 0x05, 0x06]).context("zip: no end of central directory")?;
        let count = u16_at(&bytes, eocd + 10)? as usize;
        let mut at = u32_at(&bytes, eocd + 16)? as usize;
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            anyhow::ensure!(u32_at(&bytes, at)? == 0x0201_4b50, "zip: bad central directory entry");
            let method = u16_at(&bytes, at + 10)?;
            let csize = u32_at(&bytes, at + 20)? as usize;
            let (n, e, c) = (u16_at(&bytes, at + 28)? as usize, u16_at(&bytes, at + 30)? as usize, u16_at(&bytes, at + 32)? as usize);
            let local = u32_at(&bytes, at + 42)? as usize;
            let name = String::from_utf8_lossy(bytes.get(at + 46..at + 46 + n).context("zip: short name")?).into_owned();
            entries.push((name, method, csize, local));
            at += 46 + n + e + c;
        }
        Ok(Zip { bytes, entries })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.0.as_str())
    }

    /// The entry `name` as text.
    pub fn text(&self, name: &str) -> Result<String> {
        let (_, method, csize, local) = self.entries.iter().find(|e| e.0 == name).with_context(|| format!("zip: no {name}"))?;
        let b = &self.bytes;
        anyhow::ensure!(u32_at(b, *local)? == 0x0403_4b50, "zip: bad local header for {name}");
        let start = local + 30 + u16_at(b, local + 26)? as usize + u16_at(b, local + 28)? as usize;
        let data = b.get(start..start + csize).context("zip: short entry")?;
        let mut s = String::new();
        match method {
            0 => s.push_str(std::str::from_utf8(data)?),
            8 => {
                flate2::read::DeflateDecoder::new(data).read_to_string(&mut s)?;
            }
            m => anyhow::bail!("zip: {name} uses compression method {m}"),
        }
        Ok(s)
    }
}

/// One CSV line's fields (RFC 4180 quoting; GTFS files are CSV).
pub(crate) fn csv_fields(line: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut quoted = false;
    let mut chars = line.trim_end_matches(['\r', '\n']).chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// A CSV text's header index and its rows.
pub(crate) fn csv(text: &str) -> (std::collections::HashMap<String, usize>, impl Iterator<Item = Vec<String>> + '_) {
    let mut lines = text.lines();
    let head = lines.next().map(|h| csv_fields(h.trim_start_matches('\u{feff}'))).unwrap_or_default();
    let idx = head.into_iter().enumerate().map(|(i, k)| (k.trim().to_string(), i)).collect();
    (idx, lines.filter(|l| !l.trim().is_empty()).map(csv_fields))
}

/// A rail stop of a feed.
#[derive(Clone, Debug, PartialEq)]
pub struct RailStop {
    pub stop_id: String,
    pub stop_code: String,
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    /// The `route_type` 0 routes whose trips call here (short names), sorted.
    pub routes: Vec<String>,
    /// The trips of those routes that call here, all service days of the feed.
    pub calls: u32,
}

/// The stops of the `route_type` 0 routes' trips in one feed (empty when it has none).
pub fn rail_stops(zip: &Path) -> Result<Vec<RailStop>> {
    use std::collections::{BTreeSet, HashMap};
    let z = Zip::open(zip)?;
    let col = |idx: &HashMap<String, usize>, k: &str| idx.get(k).copied().with_context(|| format!("{}: no column {k}", zip.display()));
    let routes_txt = z.text("routes.txt")?;
    let (ri, rows) = csv(&routes_txt);
    let (r_id, r_type, r_short) = (col(&ri, "route_id")?, col(&ri, "route_type")?, col(&ri, "route_short_name")?);
    let rail: HashMap<String, String> = rows.filter(|r| r.get(r_type).map(|t| t.trim()) == Some("0")).map(|r| (r[r_id].clone(), r[r_short].trim().to_string())).collect();
    if rail.is_empty() {
        return Ok(vec![]);
    }
    let trips_txt = z.text("trips.txt")?;
    let (ti, rows) = csv(&trips_txt);
    let (t_route, t_trip) = (col(&ti, "route_id")?, col(&ti, "trip_id")?);
    let trips: HashMap<String, &String> = rows.filter_map(|r| rail.get(&r[t_route]).map(|short| (r[t_trip].clone(), short))).collect();
    let st_txt = z.text("stop_times.txt")?;
    let mut lines = st_txt.lines();
    let head = csv_fields(lines.next().unwrap_or_default().trim_start_matches('\u{feff}'));
    let at = |k: &str| head.iter().position(|h| h.trim() == k).with_context(|| format!("{}: stop_times.txt has no {k}", zip.display()));
    let (s_trip, s_stop) = (at("trip_id")?, at("stop_id")?);
    let mut served: HashMap<String, (BTreeSet<&String>, u32)> = HashMap::new();
    for l in lines {
        // stop_times rows carry no quoted commas in the first columns read here; split plainly for speed.
        let f: Vec<&str> = l.split(',').collect();
        let (Some(trip), Some(stop)) = (f.get(s_trip), f.get(s_stop)) else { continue };
        if let Some(short) = trips.get(*trip) {
            let e = served.entry(stop.trim().to_string()).or_default();
            e.0.insert(short);
            e.1 += 1;
        }
    }
    let stops_txt = z.text("stops.txt")?;
    let (si, rows) = csv(&stops_txt);
    let (s_id, s_code, s_name, s_lat, s_lon) = (col(&si, "stop_id")?, si.get("stop_code").copied(), col(&si, "stop_name")?, col(&si, "stop_lat")?, col(&si, "stop_lon")?);
    let mut out: Vec<RailStop> = rows
        .filter_map(|r| {
            let (routes, calls) = served.get(r.get(s_id)?.trim())?;
            Some(RailStop {
                stop_id: r[s_id].trim().to_string(),
                stop_code: s_code.and_then(|c| r.get(c)).map(|c| c.trim().to_string()).unwrap_or_default(),
                name: r[s_name].clone(),
                lat: r[s_lat].trim().parse().ok()?,
                lon: r[s_lon].trim().parse().ok()?,
                routes: routes.iter().map(|s| s.to_string()).collect(),
                calls: *calls,
            })
        })
        .collect();
    out.sort_by(|a, b| a.stop_id.cmp(&b.stop_id));
    Ok(out)
}

/// Every feed's rail stops under the feeds folder.
pub fn all_rail_stops(repo_root: &Path) -> Result<Vec<RailStop>> {
    let mut out = vec![];
    for z in feed_zips(&feeds_root(repo_root)) {
        out.extend(rail_stops(&z).with_context(|| format!("reading the feed {}", z.display()))?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// matching and drawing
// ---------------------------------------------------------------------------

/// The distance from `p` to the ring (0 inside it).
pub fn distance_to_ring(ring: &[[f64; 2]], p: [f64; 2]) -> f64 {
    let n = ring.len();
    let mut inside = false;
    let mut best = f64::MAX;
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
            inside = !inside;
        }
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dz * dz;
        let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
        best = best.min((p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dz));
    }
    if inside { 0.0 } else { best }
}

/// Two rings overlap (an edge crosses, or a vertex of one is inside the other).
pub fn rings_overlap(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
    a.iter().any(|&p| distance_to_ring(b, p) == 0.0) || b.iter().any(|&p| distance_to_ring(a, p) == 0.0) || {
        let seg = |r: &[[f64; 2]], i: usize| (r[i], r[(i + 1) % r.len()]);
        let cross = |o: [f64; 2], p: [f64; 2], q: [f64; 2]| (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0]);
        (0..a.len()).any(|i| {
            let (p, q) = seg(a, i);
            (0..b.len()).any(|j| {
                let (r, s) = seg(b, j);
                cross(p, q, r) * cross(p, q, s) < 0.0 && cross(r, s, p) * cross(r, s, q) < 0.0
            })
        })
    }
}

/// The corridor's islands: the table's platforms with a vertex within
/// `radius` of `centre` (surveyed plan), less any that overlaps one already
/// kept (a raised wheelchair platform drawn into its island), on the scaled
/// ground plan. Returns (kept, merged ids).
pub fn corridor_platforms(all: &[Platform], centre: [f64; 2], radius: f64) -> (Vec<Platform>, Vec<u64>) {
    let k = eo_data::groundscale::scale();
    let mut near: Vec<&Platform> = all.iter().filter(|p| p.ring.iter().any(|q| (q[0] - centre[0]).hypot(q[1] - centre[1]) <= radius)).collect();
    // the larger island first, so a small platform that overlaps it is the one merged.
    near.sort_by(|a, b| b.area().total_cmp(&a.area()).then(a.id.cmp(&b.id)));
    let (mut kept, mut merged): (Vec<Platform>, Vec<u64>) = (vec![], vec![]);
    for p in near {
        if kept.iter().any(|q| rings_overlap(&q.ring, &p.ring)) {
            merged.push(p.id);
        } else {
            kept.push(p.clone());
        }
    }
    for p in &mut kept {
        for q in &mut p.ring {
            *q = [q[0] * k, q[1] * k];
        }
    }
    kept.sort_by_key(|p| p.id);
    merged.sort();
    (kept, merged)
}

/// Each feed stop within `radius` of `centre` (surveyed plan) with the
/// nearest island and its distance (m, 0 inside it), on the scaled plan.
pub fn match_stops<'a>(stops: &'a [RailStop], frame: &Frame, islands: &'a [Platform], centre: [f64; 2], radius: f64) -> Vec<(&'a RailStop, Option<(&'a Platform, f64)>)> {
    let k = eo_data::groundscale::scale();
    stops
        .iter()
        .filter_map(|s| {
            let p = frame.plan(s.lat, s.lon);
            ((p[0] - centre[0]).hypot(p[1] - centre[1]) <= radius).then(|| {
                let q = [p[0] * k, p[1] * k];
                let best = islands.iter().map(|i| (i, distance_to_ring(&i.ring, q))).min_by(|a, b| a.1.total_cmp(&b.1));
                (s, best)
            })
        })
        .collect()
}

/// The street's concrete for the islands (sRGB hex of the street palette).
#[derive(Clone, Copy, Debug)]
pub struct Tints {
    pub curb_face: u32,
    pub curb_top: u32,
    pub top: u32,
}

/// The kerb section (`CaStandards` `curb-height-sf-standard`).
#[derive(Clone, Copy, Debug)]
pub struct Kerb {
    /// Height over the street, m.
    pub height: f64,
    /// The kerb's top width, m.
    pub top_width: f64,
    /// The face's batter, horizontal run per metre of rise.
    pub batter: f64,
}

impl Kerb {
    /// The city's standard curb: `curb-height-sf-standard` (6 in high, its 6 in
    /// top and 1:4 batter are in the same entry's condition; 6 in = 0.152 m).
    pub fn standard(ca: &eo_data::CaStandards) -> Result<Self> {
        let height = ca.metric("curb-height-sf-standard")?;
        Ok(Kerb { height, top_width: height, batter: 0.25 })
    }
}

/// The islands' kerbs (the batter face and the kerb top band) as a structure:
/// the renderer draws it in the street's material, the face in the street's
/// kerb-face class and the band (up-facing) in its kerb-top class, so an
/// island's kerb is the same scanned concrete as the kerb across the lane.
pub const KERBS: &str = "transit:island-kerbs";
/// The islands' tops inside the kerb band: laid in the street's footway layer
/// (a footway structure), the sidewalk's own concrete and walkable.
pub const TOPS: &str = "transit:island-tops";
/// CA/SF standard Federal Yellow truncated-dome detectable warning edge strips (`:concrete`).
pub const TACTILE: &str = "transit:tactile-warning:concrete";
/// Architectural dark-bronze/charcoal steel shelter frames, columns, ribs, guardrails, bench legs, stop poles (`:steel`).
pub const SHELTER_FRAME: &str = "transit:shelter-frame:steel";
/// Curved ribbed bronze/pewter transit shelter canopy panels (`:metal`).
pub const SHELTER_ROOF: &str = "transit:shelter-roof:metal";
/// Tempered safety glass shelter windscreens (`facade-glass`).
pub const SHELTER_GLASS: &str = "transit:shelter-glass";
/// Slatted oiled-wood platform benches (`:wood`).
pub const BENCH_WOOD: &str = "transit:bench-wood:wood";
/// Transit stop flag blades and vitrine headers (`:metal`).
pub const STOP_SIGN: &str = "transit:stop-sign:metal";

/// CA street-standards values read for reusable rail platform architecture (`CaStandards`).
#[derive(Clone, Copy, Debug)]
pub struct PlatformStandards {
    /// Truncated-dome detectable warning depth (`detectable-warning-size` [depthMin], 3 ft = 0.914 m).
    pub detectable_depth_m: f64,
    /// Max gap at each side of a detectable warning band (`detectable-warning-size` [widthGapEachSideMax], 1 in = 0.025 m).
    pub warning_gap_m: f64,
    /// Pedestrian guard rail height (CBC 1015.3, 42 in = 1.067 m, matching `waterfront::PIER_GUARD_M`).
    pub guard_height_m: f64,
}

impl PlatformStandards {
    pub fn load(ca: &eo_data::CaStandards) -> Result<Self> {
        let detectable_depth_m = ca.metric_key("detectable-warning-size", "depthMin")?;
        let warning_gap_m = ca.metric_key("detectable-warning-size", "widthGapEachSideMax")?;
        Ok(Self {
            detectable_depth_m,
            warning_gap_m,
            guard_height_m: crate::waterfront::PIER_GUARD_M,
        })
    }
}

/// Reusable citywide transit boarding island architectural dressing (empty when `--no-transit-stop-furniture`).
pub struct IslandDressing {
    pub tactile: Frozen,
    pub frame: Frozen,
    pub roof: Frozen,
    pub glass: Frozen,
    pub wood: Frozen,
    pub sign: Frozen,
    pub lights: Vec<crate::LandmarkLight>,
    pub shelters: usize,
    pub benches: usize,
    pub tactile_strips: usize,
}

impl IslandDressing {
    pub fn empty() -> Self {
        Self {
            tactile: MeshArrays::new(TACTILE).freeze(),
            frame: MeshArrays::new(SHELTER_FRAME).freeze(),
            roof: MeshArrays::new(SHELTER_ROOF).freeze(),
            glass: MeshArrays::new(SHELTER_GLASS).freeze(),
            wood: MeshArrays::new(BENCH_WOOD).freeze(),
            sign: MeshArrays::new(STOP_SIGN).freeze(),
            lights: Vec::new(),
            shelters: 0,
            benches: 0,
            tactile_strips: 0,
        }
    }

    pub fn triangles(&self) -> usize {
        self.tactile.triangles()
            + self.frame.triangles()
            + self.roof.triangles()
            + self.glass.triangles()
            + self.wood.triangles()
            + self.sign.triangles()
    }
}

/// Oriented local frame of any mapped rectangular/trapezoidal rail boarding island.
struct PlatformFrame {
    origin: [f64; 2],
    u: [f64; 2],
    v: [f64; 2],
    len: f64,
    wid: f64,
}

impl PlatformFrame {
    fn from_ring(ring: &[[f64; 2]]) -> Option<Self> {
        if ring.len() < 3 {
            return None;
        }
        // Longest edge sets the longitudinal axis `u` along the tracks.
        let mut best_l = 0.0;
        let mut u = [1.0, 0.0];
        let n = ring.len();
        for i in 0..n {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dz);
            if l > best_l {
                best_l = l;
                u = [dx / l, dz / l];
            }
        }
        if best_l < 0.5 {
            return None;
        }
        let v = [-u[1], u[0]];
        let (mut u0, mut u1, mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for &p in ring {
            let pu = p[0] * u[0] + p[1] * u[1];
            let pv = p[0] * v[0] + p[1] * v[1];
            u0 = u0.min(pu);
            u1 = u1.max(pu);
            v0 = v0.min(pv);
            v1 = v1.max(pv);
        }
        let len = u1 - u0;
        let wid = v1 - v0;
        if len < 1.2 || wid < 0.8 {
            return None;
        }
        let uc = 0.5 * (u0 + u1);
        let vc = 0.5 * (v0 + v1);
        let origin = [u[0] * uc + v[0] * vc, u[1] * uc + v[1] * vc];
        Some(Self { origin, u, v, len, wid })
    }

    fn at(&self, lu: f64, lv: f64) -> [f64; 2] {
        [
            self.origin[0] + self.u[0] * lu + self.v[0] * lv,
            self.origin[1] + self.u[1] * lu + self.v[1] * lv,
        ]
    }
}

/// Determine which long edge(s) (`+1.0` for `+v`, `-1.0` for `-v`) of platform `pf` face an adjacent
/// rail track (within 4.8 m of the platform edge). Returns `(board_pos_v, board_neg_v)`.
fn boarding_sides(pf: &PlatformFrame, track_ways: &[Vec<[f64; 2]>]) -> (bool, bool) {
    if track_ways.is_empty() {
        return (true, pf.wid >= 3.2);
    }
    let probe_pos = pf.at(0.0, pf.wid * 0.5 + 1.4);
    let probe_neg = pf.at(0.0, -pf.wid * 0.5 - 1.4);
    let min_dist = |pt: [f64; 2]| -> f64 {
        let mut best = f64::INFINITY;
        for way in track_ways {
            for seg in way.windows(2) {
                let (a, b) = (seg[0], seg[1]);
                let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                let l2 = dx * dx + dz * dz;
                let t = if l2 > 1e-9 { (((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
                let d = (pt[0] - (a[0] + dx * t)).hypot(pt[1] - (a[1] + dz * t));
                if d < best {
                    best = d;
                }
            }
        }
        best
    };
    let (dp, dn) = (min_dist(probe_pos), min_dist(probe_neg));
    let (bp, bn) = (dp < 4.5, dn < 4.5);
    if !bp && !bn {
        if dp <= dn { (true, false) } else { (false, true) }
    } else {
        (bp, bn)
    }
}

/// Build reusable citywide rail platform architectural dressing (tactile warning strips, curved
/// bronze-ribbed glass shelters, slatted benches, back-edge safety guardrails, Muni stop flag
/// pylons, and warm shelter night lights) from `Platform` attributes and `CaStandards`.
pub fn build_dressing(
    islands: &[Platform],
    track_ways: &[Vec<[f64; 2]>],
    surface_at: &dyn Fn(f64, f64) -> f64,
    kerb: Kerb,
    stds: PlatformStandards,
) -> IslandDressing {
    if !crate::features::transit_stop_furniture() {
        return IslandDressing::empty();
    }
    use crate::geometry::Faces;
    let mut tactile = MeshArrays::new(TACTILE);
    let mut frame = MeshArrays::new(SHELTER_FRAME);
    let mut roof = MeshArrays::new(SHELTER_ROOF);
    let mut glass = MeshArrays::new(SHELTER_GLASS);
    let mut wood = MeshArrays::new(BENCH_WOOD);
    let mut sign = MeshArrays::new(STOP_SIGN);
    let mut lights = Vec::new();
    let (mut shelters, mut benches, mut tactile_strips) = (0usize, 0usize, 0usize);

    // Federal Yellow FS 595B #33538 (`detectable-warning-color-sf`, linear RGB), slightly weathered for photorealism.
    let yellow_base: Rgb = [0.76, 0.49, 0.022];
    let yellow_seam: Rgb = [0.42, 0.28, 0.018];
    let steel_dark: Rgb = [0.115, 0.110, 0.105];
    let bronze_roof: Rgb = [0.30, 0.26, 0.21];
    let bronze_rib: Rgb = [0.16, 0.14, 0.12];
    let glass_col: Rgb = [0.06, 0.085, 0.095];
    let wood_col: Rgb = [0.37, 0.23, 0.12];
    let sign_red: Rgb = [0.52, 0.08, 0.06];
    let sign_white: Rgb = [0.78, 0.77, 0.74];
    let up: V3 = [0.0, 1.0, 0.0];

    let push_quad_up = |m: &mut MeshArrays, pts: [[f64; 3]; 4], col: Rgb| {
        let base = m.vertex_count();
        for p in pts {
            m.vertex(p, up, col);
        }
        let a = [pts[0][0], pts[0][2]];
        let b = [pts[1][0], pts[1][2]];
        let c = [pts[2][0], pts[2][2]];
        if tri_area(a, b, c) <= 0.0 {
            m.tri_idx(base, base + 1, base + 2);
            m.tri_idx(base, base + 2, base + 3);
        } else {
            m.tri_idx(base, base + 2, base + 1);
            m.tri_idx(base, base + 3, base + 2);
        }
    };

    for p in islands {
        let Some(pf) = PlatformFrame::from_ring(&p.ring) else { continue };
        let top_y = |q: [f64; 2]| surface_at(q[0], q[1]) + kerb.height;
        let (board_pos, board_neg) = boarding_sides(&pf, track_ways);
        let primary_sign: f64 = if board_pos && !board_neg { 1.0 } else if board_neg && !board_pos { -1.0 } else { 1.0 };
        let back_sign = -primary_sign;
        let half_l = pf.len * 0.5;
        let half_w = pf.wid * 0.5;

        // 1. CA/SF Detectable Warning Yellow Tactile Strip along track-facing boarding edge(s).
        let want_tactile = p.tactile == 1 || p.modes.contains("tram") || p.modes.contains("light_rail");
        if want_tactile {
            let strip_w = stds.detectable_depth_m.min((pf.wid - 2.0 * kerb.top_width) * 0.36).max(0.42);
            let u_end = (half_l - kerb.top_width - stds.warning_gap_m - 0.15).max(0.2);
            if u_end > 0.35 && strip_w >= 0.40 {
                for (side_on, sgn) in [(board_pos, 1.0_f64), (board_neg, -1.0_f64)] {
                    if !side_on {
                        continue;
                    }
                    let v_out = sgn * (half_w - kerb.top_width - stds.warning_gap_m);
                    let v_in = v_out - sgn * strip_w;
                    let tiles = ((2.0 * u_end) / stds.detectable_depth_m).round().max(2.0) as usize;
                    let du = (2.0 * u_end) / tiles as f64;
                    for ti in 0..tiles {
                        let ua = -u_end + du * ti as f64;
                        let ub = ua + du - 0.015;
                        let pts = [
                            pf.at(ua, v_in),
                            pf.at(ub, v_in),
                            pf.at(ub, v_out),
                            pf.at(ua, v_out),
                        ];
                        let tone = if ti % 2 == 0 { 1.0 } else { 0.95 };
                        let col = [yellow_base[0] * tone, yellow_base[1] * tone, yellow_base[2] * tone];
                        let q3 = pts.map(|q| [q[0], top_y(q) + 0.004, q[1]]);
                        push_quad_up(&mut tactile, q3, col);
                        // Crisp dark tile joint seam between 3 ft tactile plates.
                        if ti + 1 < tiles {
                            let spts = [pf.at(ub, v_in), pf.at(ub + 0.015, v_in), pf.at(ub + 0.015, v_out), pf.at(ub, v_out)];
                            let sq3 = spts.map(|q| [q[0], top_y(q) + 0.0035, q[1]]);
                            push_quad_up(&mut tactile, sq3, yellow_seam);
                        }
                    }
                    tactile_strips += 1;
                }
            }
        }

        // Yaw aligning local +X along platform `u` and local +Z toward the primary boarding edge (`primary_sign * v`).
        let yaw_along = (-pf.u[1]).atan2(pf.u[0]);

        // 2. Architectural Curved Bronze-Ribbed Glass Transit Shelter (where `p.shelter == 1` & full island).
        let has_shelter = p.shelter == 1 && pf.len >= 6.5 && pf.wid >= 1.85;
        let shelter_half_l = if has_shelter {
            ((pf.len * 0.56).clamp(4.4, 21.0)) * 0.5
        } else {
            0.0
        };
        if has_shelter {
            let v_back = back_sign * (half_w - kerb.top_width - 0.24);
            let shelter_depth = (pf.wid * 0.62).clamp(1.35, 2.25);
            let v_front = v_back + primary_sign * shelter_depth;
            let bays = ((2.0 * shelter_half_l) / 2.65).round().max(2.0) as usize;
            let pitch = (2.0 * shelter_half_l) / bays as f64;
            let (h_back, h_crown, h_front) = (2.48, 2.86, 2.52);

            // Structural columns along the rear spine (and front edge on wide islands >= 3.6 m), curved ribs & roof vault.
            let arc_segs = 5usize;
            let vault_pt = |lu: f64, f: f64| -> [f64; 3] {
                let lv = v_back + (v_front - v_back) * f;
                let xy = pf.at(lu, lv);
                let arch = (f * std::f64::consts::PI).sin();
                let y = top_y(xy) + h_back + (h_front - h_back) * f + (h_crown - 0.5 * (h_back + h_front)) * arch;
                [xy[0], y, xy[1]]
            };

            for k in 0..=bays {
                let lu = -shelter_half_l + pitch * k as f64;
                let pb = pf.at(lu, v_back);
                let yb = top_y(pb);
                // Rear vertical steel column + bolted cast-iron plinth flange.
                frame.beam_up([pb[0], yb - 0.03, pb[1]], [pb[0], yb + h_back, pb[1]], 0.11, 0.11, steel_dark, None);
                frame.box_(pb[0], pb[1], yb - 0.02, yb + 0.06, 0.13, 0.13, yaw_along, steel_dark, Faces { top: true, bottom: false });
                // Curved overhead architectural bronze-steel rib arching across the platform.
                for a in 0..arc_segs {
                    let p0 = vault_pt(lu, a as f64 / arc_segs as f64);
                    let p1 = vault_pt(lu, (a + 1) as f64 / arc_segs as f64);
                    frame.beam_up(p0, p1, 0.095, 0.13, bronze_rib, None);
                }
                // Cantilever diagonal knee brace from rear post up into vault arch.
                let knee0 = [pb[0], yb + h_back - 0.52, pb[1]];
                let knee1 = vault_pt(lu, 0.34);
                frame.beam_up(knee0, knee1, 0.065, 0.065, steel_dark, None);

                // Between bay posts: curved roof vault skin, longitudinal purlins, and rear glass windscreen.
                if k < bays {
                    let lu_n = -shelter_half_l + pitch * (k + 1) as f64;
                    let roof_col = if k % 2 == 0 { bronze_roof } else { [bronze_roof[0] * 0.84, bronze_roof[1] * 0.84, bronze_roof[2] * 0.84] };
                    for a in 0..arc_segs {
                        let f0 = a as f64 / arc_segs as f64;
                        let f1 = (a + 1) as f64 / arc_segs as f64;
                        let (q00, q10, q11, q01) = (vault_pt(lu, f0), vault_pt(lu_n, f0), vault_pt(lu_n, f1), vault_pt(lu, f1));
                        // Upper roof face + lower soffit face (solid architectural canopy from both aerial & eye-level!).
                        roof.quad(q00, q10, q11, q01, roof_col);
                        let soffit_c = [roof_col[0] * 0.55, roof_col[1] * 0.55, roof_col[2] * 0.55];
                        let drop = |pt: [f64; 3]| [pt[0], pt[1] - 0.045, pt[2]];
                        roof.quad(drop(q01), drop(q11), drop(q10), drop(q00), soffit_c);
                    }
                    // Longitudinal fascia edge beams at front and rear eaves.
                    for ef in [0.0_f64, 1.0_f64] {
                        frame.beam_up(vault_pt(lu, ef), vault_pt(lu_n, ef), 0.075, 0.11, steel_dark, None);
                    }
                    // Rear glass windscreen bay (`y = 0.22 .. 2.25 m`, held cleanly off platform deck for drainage).
                    let pbn = pf.at(lu_n, v_back);
                    let ybn = top_y(pbn);
                    let g0 = [pb[0], yb + 0.22, pb[1]];
                    let g1 = [pbn[0], ybn + 0.22, pbn[1]];
                    let g2 = [pbn[0], ybn + 2.24, pbn[1]];
                    let g3 = [pb[0], yb + 2.24, pb[1]];
                    // Single-sided pane (`DRAW_GLASS_PANE` blended pipeline draws with `cull_mode: None`,
                    // avoiding double-blended overdraw while keeping clear reflections from both sides).
                    glass.quad(g0, g1, g2, g3, glass_col);
                    // Horizontal windscreen frame rails (bottom & top glazing channel).
                    frame.beam_up(g0, g1, 0.055, 0.055, steel_dark, None);
                    frame.beam_up(g3, g2, 0.055, 0.055, steel_dark, None);
                }
            }
            // End-cap transit map/timetable vitrine box at the boarding end of the shelter.
            let vit_xy = pf.at(shelter_half_l - 0.12, v_back + primary_sign * 0.55);
            let vit_y = top_y(vit_xy);
            frame.box_(vit_xy[0], vit_xy[1], vit_y + 0.18, vit_y + 2.22, 0.10, 0.54, yaw_along, steel_dark, Faces { top: true, bottom: true });
            sign.box_(vit_xy[0], vit_xy[1], vit_y + 0.42, vit_y + 1.98, 0.115, 0.44, yaw_along, sign_white, Faces { top: false, bottom: false });

            // Warm interior ceiling soffit downlights (1–2 per shelter so transit stops glow warmly at night).
            let n_lights = if 2.0 * shelter_half_l > 12.0 { 2usize } else { 1usize };
            let colour = crate::lights::unit_luminance(0xffd79a);
            for li in 0..n_lights {
                let frac = (li as f64 + 0.5) / n_lights as f64;
                let lu = -shelter_half_l + (2.0 * shelter_half_l) * frac;
                let pt = vault_pt(lu, 0.48);
                lights.push(crate::lights::light(
                    [pt[0], pt[1] - 0.10, pt[2]],
                    [pt[0], pt[1] - 2.6, pt[2]],
                    colour,
                    240.0,
                    7.5,
                    72.0_f64.to_radians(),
                    0.45,
                ));
            }
            shelters += 1;
        }

        // 3. Slatted Timber & Cast-Iron Platform Benches (where `p.bench == 1` or inside a shelter).
        if (p.bench == 1 || has_shelter) && pf.len >= 5.0 && pf.wid >= 1.85 {
            let v_bench = back_sign * (half_w - kerb.top_width - 0.62);
            let n_benches = if has_shelter && shelter_half_l >= 6.5 { 2usize } else { 1usize };
            for bi in 0..n_benches {
                let lu = if n_benches == 1 {
                    0.0
                } else {
                    (-shelter_half_l * 0.48) + (shelter_half_l * 0.96) * bi as f64
                };
                let bc = pf.at(lu, v_bench);
                let by = top_y(bc);
                // Three cast-iron bench leg frames & backrest uprights.
                for lx in [-0.88, 0.0, 0.88] {
                    let pf_pt = pf.at(lu + lx, v_bench + primary_sign * 0.20);
                    let pb_pt = pf.at(lu + lx, v_bench - primary_sign * 0.20);
                    frame.beam_up([pf_pt[0], by - 0.02, pf_pt[1]], [pf_pt[0], by + 0.44, pf_pt[1]], 0.045, 0.045, steel_dark, None);
                    frame.beam_up([pb_pt[0], by - 0.02, pb_pt[1]], [pb_pt[0], by + 0.84, pb_pt[1]], 0.045, 0.05, steel_dark, None);
                    frame.beam_up([pf_pt[0], by + 0.42, pf_pt[1]], [pb_pt[0], by + 0.42, pb_pt[1]], 0.04, 0.04, steel_dark, None);
                }
                // Warm timber seat & backrest slats.
                for dv in [-0.14, -0.02, 0.10, 0.20] {
                    let spt = pf.at(lu, v_bench + primary_sign * dv);
                    wood.box_(spt[0], spt[1], by + 0.43, by + 0.468, 0.98, 0.042, yaw_along, wood_col, Faces { top: true, bottom: true });
                }
                for (ry, dv) in [(0.58, -0.20), (0.72, -0.22)] {
                    let spt = pf.at(lu, v_bench + primary_sign * dv);
                    wood.box_(spt[0], spt[1], by + ry, by + ry + 0.085, 0.98, 0.024, yaw_along, wood_col, Faces { top: true, bottom: true });
                }
                benches += 1;
            }
        }

        // 4. Back-Edge Tubular Steel Safety Guardrail on single-sided boarding islands (separating waiting
        //    riders from adjacent auto traffic lanes; height = CBC 1015.3 42 in = `stds.guard_height_m`).
        if board_pos ^ board_neg && pf.len >= 5.0 {
            let v_guard = back_sign * (half_w - kerb.top_width - 0.14);
            let run_end = (half_l - 1.35).max(0.5);
            // Leave the shelter's rear glass wall unbroken; run guardrails cleanly on the exposed ends!
            let segments: Vec<(f64, f64)> = if has_shelter {
                vec![(-run_end, -shelter_half_l - 0.15), (shelter_half_l + 0.15, run_end)]
            } else {
                vec![(-run_end, run_end)]
            };
            for (ua, ub) in segments {
                if ub - ua < 1.1 {
                    continue;
                }
                let spans = ((ub - ua) / 1.75).round().max(1.0) as usize;
                let mut pts = Vec::with_capacity(spans + 1);
                for i in 0..=spans {
                    let lu = ua + (ub - ua) * (i as f64 / spans as f64);
                    let xy = pf.at(lu, v_guard);
                    let y = top_y(xy);
                    pts.push([xy[0], y, xy[1]]);
                    frame.beam_up([xy[0], y - 0.02, xy[1]], [xy[0], y + stds.guard_height_m, xy[1]], 0.048, 0.048, steel_dark, None);
                }
                for seg in pts.windows(2) {
                    for (ry, rsz) in [(stds.guard_height_m - 0.02, 0.048), (stds.guard_height_m * 0.55, 0.036)] {
                        frame.beam_up([seg[0][0], seg[0][1] + ry, seg[0][2]], [seg[1][0], seg[1][1] + ry, seg[1][2]], rsz, rsz, steel_dark, None);
                    }
                }
            }
        }

        // 5. Muni Transit Stop Flag Pylon at the platform boarding head.
        if pf.len >= 3.5 {
            let pole_xy = pf.at(half_l - 0.95, back_sign * (half_w - kerb.top_width - 0.28));
            let py = top_y(pole_xy);
            frame.beam_up([pole_xy[0], py - 0.02, pole_xy[1]], [pole_xy[0], py + 3.10, pole_xy[1]], 0.075, 0.075, steel_dark, None);
            // Crisp transit route flag blade (warm Muni crimson header + white schedule plate).
            let blade_xy = pf.at(half_l - 0.95, back_sign * (half_w - kerb.top_width - 0.28) + primary_sign * 0.22);
            sign.box_(blade_xy[0], blade_xy[1], py + 2.48, py + 2.98, 0.035, 0.24, yaw_along, sign_red, Faces { top: true, bottom: true });
            sign.box_(blade_xy[0], blade_xy[1], py + 2.02, py + 2.46, 0.030, 0.22, yaw_along, sign_white, Faces { top: true, bottom: true });
        }
    }

    IslandDressing {
        tactile: tactile.freeze(),
        frame: frame.freeze(),
        roof: roof.freeze(),
        glass: glass.freeze(),
        wood: wood.freeze(),
        sign: sign.freeze(),
        lights,
        shelters,
        benches,
        tactile_strips,
    }
}

/// Reusable citywide pedestrian walkway polylines along mapped rail boarding islands (`len >= 5.5 m`),
/// positioned cleanly on the boarding throughway (clear of shelter back walls & guardrails) so
/// transit riders stroll and gather along every platform citywide.
pub fn platform_walk_paths(islands: &[Platform], track_ways: &[Vec<[f64; 2]>]) -> Vec<(String, Vec<[f64; 2]>)> {
    let mut out = Vec::new();
    for p in islands {
        let Some(pf) = PlatformFrame::from_ring(&p.ring) else { continue };
        if pf.len < 5.5 || pf.wid < 1.6 {
            continue;
        }
        let (board_pos, board_neg) = boarding_sides(&pf, track_ways);
        let primary_sign: f64 = if board_pos && !board_neg { 1.0 } else if board_neg && !board_pos { -1.0 } else { 1.0 };
        let half_l = (pf.len * 0.5 - 1.1).max(1.5);
        // Walk centerline sits 20% toward the boarding edge, leaving full clearance past shelter/benches.
        let walk_v = primary_sign * (pf.wid * 0.14);
        let segs = ((2.0 * half_l) / 4.5).round().max(2.0) as usize;
        let pts: Vec<[f64; 2]> = (0..=segs)
            .map(|i| {
                let lu = -half_l + (2.0 * half_l) * (i as f64 / segs as f64);
                pf.at(lu, walk_v)
            })
            .collect();
        out.push((format!("transit-platform-{}", p.id), pts));
    }
    out
}

/// The islands' meshes: `kerbs` the face and the kerb top band, `tops` the top inside it.
pub struct Islands {
    pub kerbs: Frozen,
    pub tops: Frozen,
    pub count: usize,
}

/// A ring of this module's outward winding (`geometry::orient_ring`: negative
/// signed area in x, z) offset by `d` (outward positive), mitred.
fn offset_ring(ring: &[[f64; 2]], d: f64) -> Vec<[f64; 2]> {
    let n = ring.len();
    // for a negative-area ring the outward normal of edge p -> q is (-dz, dx).
    let out = |p: [f64; 2], q: [f64; 2]| {
        let (dx, dz) = (q[0] - p[0], q[1] - p[1]);
        let l = dx.hypot(dz).max(1e-9);
        [-dz / l, dx / l]
    };
    (0..n)
        .map(|i| {
            let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
            let (n0, n1) = (out(a, b), out(b, c));
            let m = [n0[0] + n1[0], n0[1] + n1[1]];
            let ml = m[0].hypot(m[1]).max(1e-9);
            let m = [m[0] / ml, m[1] / ml];
            // a mitre at most about three times the offset on a sharp corner.
            let cos = (m[0] * n0[0] + m[1] * n0[1]).max(0.35);
            [b[0] + m[0] * d / cos, b[1] + m[1] * d / cos]
        })
        .collect()
}

fn tri_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2.0
}

/// Each island as a kerbed slab on `surface_at` (the drawn street): the kerb
/// face from the street up to `kerb.height` on its batter, the kerb top band,
/// and the top inside it, every vertex `kerb.height` over the street under it.
/// Windings follow `MeshArrays::prism` (front faces outward and up).
pub fn build(islands: &[Platform], surface_at: &dyn Fn(f64, f64) -> f64, kerb: Kerb, tints: Tints) -> Islands {
    let mut kerbs = MeshArrays::new(KERBS);
    let mut tops = MeshArrays::new(TOPS);
    let tag_tops = crate::features::transit_stop_furniture();
    let mut top_tags: Vec<i8> = Vec::new();
    let (face_c, band_c, top_c): (Rgb, Rgb, Rgb) = (crate::geometry::srgb_hex(tints.curb_face), crate::geometry::srgb_hex(tints.curb_top), crate::geometry::srgb_hex(tints.top));
    let h = kerb.height;
    let up: V3 = [0.0, 1.0, 0.0];
    // the face's normal: outward, tilted up by the batter.
    let tilt = (kerb.batter).atan();
    let mut count = 0;
    for p in islands {
        if p.ring.len() < 3 || p.area() < 1e-3 {
            continue;
        }
        let ring = crate::geometry::orient_ring(&p.ring);
        let foot = offset_ring(&ring, h * kerb.batter);
        let top_y = |q: [f64; 2]| surface_at(q[0], q[1]) + h;
        // a short sink under the street so the face meets it on a crown or a grade.
        const SINK_M: f64 = 0.03;
        let n = ring.len();
        for i in 0..n {
            let j = (i + 1) % n;
            let (a, b) = (ring[i], ring[j]);
            let (fa, fb) = (foot[i], foot[j]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dz).max(1e-9);
            let nrm: V3 = [-dz / l * tilt.cos(), tilt.sin(), dx / l * tilt.cos()];
            let base = kerbs.vertex_count();
            kerbs.vertex([fa[0], surface_at(fa[0], fa[1]) - SINK_M, fa[1]], nrm, face_c);
            kerbs.vertex([fb[0], surface_at(fb[0], fb[1]) - SINK_M, fb[1]], nrm, face_c);
            kerbs.vertex([b[0], top_y(b), b[1]], nrm, face_c);
            kerbs.vertex([a[0], top_y(a), a[1]], nrm, face_c);
            kerbs.tri_idx(base, base + 1, base + 2);
            kerbs.tri_idx(base, base + 2, base + 3);
        }
        // the kerb top band and the top inside it.
        let inner = offset_ring(&ring, -kerb.top_width);
        let (ra, ia) = (crate::geometry::signed_area(&ring), crate::geometry::signed_area(&inner));
        let inner_ok = ia < 0.0 && ia.abs() > 0.05 * ra.abs();
        let fill = if inner_ok {
            for i in 0..n {
                let j = (i + 1) % n;
                let base = kerbs.vertex_count();
                for q in [ring[i], ring[j], inner[j], inner[i]] {
                    kerbs.vertex([q[0], top_y(q), q[1]], up, band_c);
                }
                kerbs.tri_idx(base, base + 1, base + 2);
                kerbs.tri_idx(base, base + 2, base + 3);
            }
            inner
        } else {
            ring.clone()
        };
        let mut idx: Vec<u32> = vec![];
        earcut::Earcut::<f64>::new().earcut(fill.iter().copied(), &[] as &[u32], &mut idx);
        let pf = PlatformFrame::from_ring(&ring);
        let base = tops.vertex_count();
        for q in &fill {
            tops.vertex([q[0], top_y(*q), q[1]], up, if inner_ok { top_c } else { band_c });
            if tag_tops {
                // Kerb-distance coordinate along the island's transverse axis (`pf.v`), unlocking
                // real SF 3-ft scored sidewalk slabs & subtle kerb-edge weathering on boarding decks.
                let kd = match &pf {
                    Some(f) => {
                        let dv = (q[0] - f.origin[0]) * f.v[0] + (q[1] - f.origin[1]) * f.v[1];
                        (dv + f.wid * 0.5).clamp(kerb.top_width.max(0.15), 6.20)
                    }
                    None => 1.0,
                };
                top_tags.push(((kd / 6.35).min(1.0) * 127.0).round().clamp(3.0, 124.0) as i8);
            }
        }
        for t in idx.chunks_exact(3) {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            // the prism's top fan winds with the ring (negative area): match it.
            if tri_area(fill[a], fill[b], fill[c]) <= 0.0 {
                tops.tri_idx(base + a as u32, base + b as u32, base + c as u32);
            } else {
                tops.tri_idx(base + a as u32, base + c as u32, base + b as u32);
            }
        }
        count += 1;
    }
    let mut tops_frozen = tops.freeze();
    if tag_tops && top_tags.len() == tops_frozen.vertices() && !top_tags.is_empty() {
        tops_frozen.tags = Some(top_tags);
    }
    Islands { kerbs: kerbs.freeze(), tops: tops_frozen, count }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transit_island_dressing_builds_citywide_shelters_tactile_benches_and_kills_cleanly() {
        let ca = eo_data::CaStandards::bundled().unwrap();
        let kerb = Kerb::standard(&ca).unwrap();
        let stds = PlatformStandards::load(&ca).unwrap();
        assert!((stds.detectable_depth_m - 0.914).abs() < 0.01);
        let (_, all) = platforms().unwrap();
        let centre = crate::ferry_building::spec().tower.centre_surveyed;
        let (islands, _) = corridor_platforms(&all, centre, 250.0);
        assert!(islands.len() >= 4, "expected Embarcadero boarding islands near Ferry Building, got {}", islands.len());

        crate::features::set_transit_stop_furniture(false);
        let off = build_dressing(&islands, &[], &|_, _| 2.4, kerb, stds);
        let off_slabs = build(&islands, &|_, _| 2.4, kerb, Tints { curb_face: 0xc2c4c4, curb_top: 0xd0d2d2, top: 0xeceeef });
        assert_eq!(off.triangles(), 0);
        assert!(off.lights.is_empty());
        assert!(off_slabs.tops.tags.is_none(), "off switch must keep island tops untagged");

        crate::features::set_transit_stop_furniture(true);
        let on = build_dressing(&islands, &[], &|_, _| 2.4, kerb, stds);
        let on_slabs = build(&islands, &|_, _| 2.4, kerb, Tints { curb_face: 0xc2c4c4, curb_top: 0xd0d2d2, top: 0xeceeef });
        let top_tags = on_slabs.tops.tags.as_ref().expect("island tops must carry kd scoring tags when furniture is enabled");
        assert_eq!(top_tags.len(), on_slabs.tops.vertices());
        assert!(top_tags.iter().all(|&t| (3..=124).contains(&t)), "unexpected island top kd tags");
        assert!(on.shelters >= 2, "expected >=2 Ferry Building shelters from OSM shelter=1, got {}", on.shelters);
        assert!(on.benches >= 2, "expected >=2 platform benches, got {}", on.benches);
        assert!(on.tactile_strips >= 4, "expected tactile strips on rail platforms, got {}", on.tactile_strips);
        assert!(!on.tactile.is_empty() && !on.frame.is_empty() && !on.roof.is_empty() && !on.glass.is_empty() && !on.wood.is_empty() && !on.sign.is_empty());
        assert!(on.triangles() > 1_000 && on.triangles() < 25_000, "unexpected dressing tris: {}", on.triangles());
        assert!(!on.lights.is_empty());
        // Strict vertical grounding: every column/leg/post anchors into platform top (`2.4 + kerb.height`).
        let top_y = 2.4 + kerb.height;
        assert!(on.frame.min_y <= top_y + 1e-3 && on.frame.min_y >= top_y - 0.12, "shelter/bench legs must ground cleanly on deck: min_y={}", on.frame.min_y);
        assert!(on.tactile.min_y >= top_y - 0.01 && on.tactile.max_y <= top_y + 0.03, "tactile warning mat must sit flush on deck");
        eprintln!(
            "transit-stop-dressing (<=250m): islands={}, shelters={}, benches={}, tactile_strips={}, tris={}, lights={}",
            islands.len(),
            on.shelters,
            on.benches,
            on.tactile_strips,
            on.triangles(),
            on.lights.len(),
        );
    }
}
