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
        let base = tops.vertex_count();
        for q in &fill {
            tops.vertex([q[0], top_y(*q), q[1]], up, if inner_ok { top_c } else { band_c });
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
    Islands { kerbs: kerbs.freeze(), tops: tops.freeze(), count }
}
