//! Regional OSM inputs. Keep the ODbL extract separate from surveyed overrides.
//! © OpenStreetMap contributors, https://www.openstreetmap.org/copyright
//! The caller supplies the region's f64 east/south projection and ground datum.
//! Read complete offline OSM API JSON or Overpass JSON with inline geometry.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

pub type Ring = Vec<[f64; 2]>;
pub type Tags = BTreeMap<String, String>;

#[derive(Clone, Debug)]
pub struct Footprint {
    pub source: String,
    pub key: u64,
    pub outer: Ring,
    pub holes: Vec<Ring>,
    pub tags: Tags,
    pub parent: Option<(String, u64)>,
}

impl Footprint {
    /// Adapt an existing 1:1 city record without reprojection or f32 roundoff.
    pub fn from_city(b: &crate::Building) -> Option<Self> {
        if b.source != crate::BuildingSource::Extract {
            return None;
        }
        let mut tags = Tags::from([("building".into(), b.tags.building.clone())]);
        if let Some(h) = b.tags.height.filter(|v| *v > 0.) {
            tags.insert("height".into(), h.to_string());
        }
        if let Some(n) = b.tags.levels.filter(|v| *v > 0.) {
            tags.insert("building:levels".into(), n.to_string());
        }
        for (key, value) in [("amenity", &b.tags.amenity), ("name", &b.tags.name)] {
            if !value.is_empty() {
                tags.insert(key.into(), value.clone());
            }
        }
        let mut outer: Ring = b.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        if outer.first() == outer.last() {
            outer.pop();
        }
        Some(Self {
            source: "osm/way".into(),
            key: b.id.parse().ok()?,
            outer,
            holes: vec![],
            tags,
            parent: None,
        })
    }

    pub fn tag(&self, name: &str) -> &str {
        self.tags.get(name).map_or("", String::as_str)
    }

    pub fn metres(&self, name: &str) -> Option<f64> {
        let raw = self.tag(name).trim();
        let (number, scale) = if let Some(feet) = raw.strip_suffix("ft") {
            (feet, 0.3048)
        } else if let Some((feet, inches)) = raw.split_once('\'') {
            let inches = inches.trim().trim_end_matches('"');
            let inch = if inches.is_empty() {
                0.
            } else {
                inches.parse::<f64>().ok()?
            };
            let ft = feet.trim().parse::<f64>().ok()?;
            return (ft.is_finite() && ft >= 0. && (0.0..12.0).contains(&inch))
                .then_some(ft * 0.3048 + inch * 0.0254);
        } else {
            (raw.strip_suffix('m').unwrap_or(raw), 1.)
        };
        number
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_finite() && *n >= 0.)
            .map(|n| n * scale)
    }
}

#[derive(Deserialize)]
struct Extract {
    elements: Vec<Element>,
}

#[derive(Deserialize)]
struct Point {
    lat: f64,
    lon: f64,
}

#[derive(Deserialize)]
struct Member {
    #[serde(rename = "type")]
    kind: String,
    #[serde(rename = "ref")]
    id: u64,
    role: String,
    geometry: Option<Vec<Point>>,
}

#[derive(Deserialize)]
struct Element {
    #[serde(rename = "type")]
    kind: String,
    id: u64,
    #[serde(default)]
    tags: Tags,
    lat: Option<f64>,
    lon: Option<f64>,
    #[serde(default)]
    nodes: Vec<u64>,
    geometry: Option<Vec<Point>>,
    #[serde(default)]
    members: Vec<Member>,
}

fn tagged(tags: &Tags, name: &str) -> bool {
    tags.get(name).is_some_and(|s| !s.is_empty() && s != "no")
}

fn assemble(mut pieces: BTreeMap<u64, Ring>) -> Result<Vec<(u64, Ring)>> {
    let mut rings = vec![];
    while let Some((id, mut ring)) = pieces.pop_first() {
        ensure!(ring.len() >= 2, "missing geometry for way {id}");
        while ring.first() != ring.last() {
            let end = ring.last();
            let next = *pieces
                .iter()
                .find(|(_, p)| p.first() == end || p.last() == end)
                .context("incomplete multipolygon")?
                .0;
            let mut p = pieces.remove(&next).unwrap();
            if p.last() == end {
                p.reverse();
            }
            ring.extend(p.into_iter().skip(1));
        }
        ring.pop();
        ring.dedup();
        ensure!(ring.len() >= 3 && area(&ring) > 1e-6, "invalid ring {id}");
        rings.push((id, ring));
    }
    Ok(rings)
}

fn edges(ring: &Ring) -> impl Iterator<Item = ([f64; 2], [f64; 2])> + '_ {
    ring.iter()
        .copied()
        .zip(ring.iter().copied().cycle().skip(1))
}

fn area(ring: &Ring) -> f64 {
    edges(ring)
        .map(|([x, z], [u, v])| x * v - z * u)
        .sum::<f64>()
        .abs()
        * 0.5
}

fn contains(ring: &Ring, [x, z]: [f64; 2]) -> bool {
    let mut inside = false;
    for ([a, b], [c, d]) in edges(ring) {
        let (dx, dz) = (c - a, d - b);
        if ((x - a) * dz - (z - b) * dx).abs() <= 1e-7 * dx.hypot(dz)
            && (x - a) * (x - c) + (z - b) * (z - d) <= 0.0
        {
            return true;
        }
        if (b > z) != (d > z) && x < a + dx * (z - b) / dz {
            inside = !inside;
        }
    }
    inside
}

// A part may subdivide an outline segment with independently digitized
// points. Berlin way 1563795583 shares nine vertices with 23853131, but one
// intermediate point misses its chord by 18 mm. Only permit this tolerance
// for association with a shared boundary. Never move or snap the geometry.
fn part_of(part: &Ring, outline: &Footprint) -> bool {
    let shared = part
        .iter()
        .filter(|p| outline.outer.contains(p))
        .take(2)
        .count()
        == 2;
    part.iter().all(|&p| {
        if outline.holes.iter().any(|h| contains(h, p)) {
            return false;
        }
        contains(&outline.outer, p)
            || shared
                && edges(&outline.outer).any(|([a, b], [c, d])| {
                    let (dx, dz) = (c - a, d - b);
                    let t =
                        (((p[0] - a) * dx + (p[1] - b) * dz) / (dx * dx + dz * dz)).clamp(0., 1.);
                    (p[0] - a - t * dx).hypot(p[1] - b - t * dz) <= 0.025
                })
    })
}

/// Pass a complete, bounded region including relation members. Clip by object
/// ownership only after assembly. Never close a missing edge across a tile.
pub fn read(bytes: &[u8], project: impl Fn(f64, f64) -> [f64; 2]) -> Result<Vec<Footprint>> {
    read_with_parts(bytes, project, |_| {})
}

/// Observe the part before merging outline tags. The outline's height or
/// storey count cannot establish a shorter wing's own roof clearance.
pub fn read_with_parts(
    bytes: &[u8],
    project: impl Fn(f64, f64) -> [f64; 2],
    mut inspect: impl FnMut(&Footprint),
) -> Result<Vec<Footprint>> {
    let extract: Extract = serde_json::from_slice(bytes)?;
    let point = |lat: f64, lon: f64| -> Result<_> {
        ensure!(
            (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon),
            "invalid WGS84 vertex"
        );
        let p = project(lat, lon);
        ensure!(p.iter().all(|v| v.is_finite()), "invalid projection");
        Ok(p)
    };
    let nodes = extract
        .elements
        .iter()
        .filter(|e| e.kind == "node")
        .map(|e| {
            Ok((
                e.id,
                point(e.lat.context("latitude")?, e.lon.context("longitude")?)?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let ways: BTreeMap<_, _> = extract
        .elements
        .iter()
        .filter(|e| e.kind == "way")
        .map(|e| (e.id, e))
        .collect();
    let geometry = |id: u64, inline: Option<&[Point]>| -> Result<Ring> {
        let way = ways.get(&id);
        if let Some(points) = inline.or_else(|| way.and_then(|w| w.geometry.as_deref())) {
            return points.iter().map(|p| point(p.lat, p.lon)).collect();
        }
        way.context("missing member way")?
            .nodes
            .iter()
            .map(|n| nodes.get(n).copied().context("missing node"))
            .collect()
    };
    let building = |e: &Element| tagged(&e.tags, "building") || tagged(&e.tags, "building:part");
    let mut out = vec![];
    let mut members = BTreeSet::new();
    for rel in extract.elements.iter().filter(|e| {
        e.kind == "relation"
            && building(e)
            && e.tags.get("type").is_some_and(|s| s == "multipolygon")
    }) {
        let (mut outer, mut inner) = (BTreeMap::new(), BTreeMap::new());
        for m in &rel.members {
            if m.kind != "way" {
                continue;
            }
            let target = match m.role.as_str() {
                "inner" => &mut inner,
                "outer" | "" => &mut outer,
                _ => continue,
            };
            ensure!(
                target
                    .insert(m.id, geometry(m.id, m.geometry.as_deref())?)
                    .is_none(),
                "duplicate way"
            );
            members.insert(m.id);
        }
        let mut shells = assemble(outer)?;
        ensure!(!shells.is_empty(), "empty relation {}", rel.id);
        shells.sort_by(|a, b| area(&a.1).total_cmp(&area(&b.1)));
        let multi = shells.len() > 1;
        let mut holes = vec![vec![]; shells.len()];
        for (_, hole) in assemble(inner)? {
            let i = shells
                .iter()
                .position(|(_, ring)| hole.iter().all(|p| contains(ring, *p)))
                .context("orphan hole")?;
            holes[i].push(hole);
        }
        for ((member, outer), holes) in shells.into_iter().zip(holes) {
            let source = if multi {
                format!("osm/relation/outer/{member}")
            } else {
                "osm/relation".into()
            };
            out.push(Footprint {
                source,
                key: rel.id,
                outer,
                holes,
                tags: rel.tags.clone(),
                parent: None,
            });
        }
    }
    for (&key, w) in &ways {
        if !building(w) || members.contains(&key) {
            continue;
        }
        let (_, outer) = assemble(BTreeMap::from([(key, geometry(key, None)?)]))?
            .pop()
            .unwrap();
        out.push(Footprint {
            source: "osm/way".into(),
            key,
            outer,
            holes: vec![],
            tags: w.tags.clone(),
            parent: None,
        });
    }
    // A mapped building outline with parts is the shared attribute source.
    // Emitting its full solid as well would fill recesses and elevated spans.
    out.sort_by(|a, b| (&a.source, a.key).cmp(&(&b.source, b.key)));
    ensure!(
        out.windows(2)
            .all(|s| s[0].key != s[1].key || s[0].source != s[1].source),
        "duplicate object"
    );
    let mut outlines = BTreeSet::new();
    for i in 0..out.len() {
        if !tagged(&out[i].tags, "building:part") {
            continue;
        }
        let parent = out
            .iter()
            .enumerate()
            .filter(|(_, b)| !tagged(&b.tags, "building:part") && part_of(&out[i].outer, b))
            .min_by(|(_, a), (_, b)| area(&a.outer).total_cmp(&area(&b.outer)));
        if let Some((j, b)) = parent {
            inspect(&out[i]);
            let id = (b.source.clone(), b.key);
            let mut tags = b.tags.clone();
            if out[i].tags.contains_key("building:levels") {
                tags.remove("height");
            }
            if out[i].tags.contains_key("height") {
                tags.remove("building:levels");
            }
            tags.append(&mut out[i].tags);
            out[i].tags = tags;
            out[i].parent = Some(id);
            outlines.insert(j);
        }
    }
    Ok(out
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| (!outlines.contains(&i)).then_some(b))
        .collect())
}
