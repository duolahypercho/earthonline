//! Ground-level inlets. Resolve from the source neighbourhood, so streaming
//! either half of a gutter sees the same opening, including across tile edges.
use super::StreetWorld;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

type Point = [f64; 2];
type Tile = (i32, i32);
static MATERIAL_INLETS: AtomicBool = AtomicBool::new(false);
pub fn set_material_inlets(on: bool) {
    MATERIAL_INLETS.store(on, Ordering::Relaxed);
}
pub(crate) fn material_inlets() -> bool {
    MATERIAL_INLETS.load(Ordering::Relaxed)
}

#[derive(Clone, Copy)]
pub(crate) struct Survey {
    pub point: Point,
    kind: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Source {
    Survey(u8),
    Ramp,
}

#[derive(Clone, Copy, Debug)]
pub struct Inlet {
    pub id: u64,
    pub source: Source,
    pub owner: Tile,
    pub opening: Point,
    /// Tangent oriented so its left normal points at the kerb.
    pub axis: Point,
    pub elevation: f64,
    pub grade: f64,
    pub half: Point,
}

fn distance(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

// Coordinates are projected metres. Centimetres distinguish separate surveyed
// openings without tying identity to the order of the tile or the road list.
fn source_id(p: Point) -> u64 {
    let cm = |x: f64| (100.0 * x).round() as i32 as u32 as u64;
    cm(p[0]) << 32 | cm(p[1])
}

fn resolve_duplicates(mut items: Vec<Inlet>) -> Vec<Inlet> {
    // Resolve surveys first. Only overlapping openings compete, never an
    // entire corner: a pair of adjacent catch basins must stay a pair.
    items.sort_by_key(|d| (d.source == Source::Ramp, d.id));
    let mut result: Vec<Inlet> = Vec::new();
    for d in items {
        if !result.iter().any(|a| {
            let separation = distance(a.opening, d.opening);
            a.id == d.id
                || separation
                    < if d.source == Source::Ramp {
                        10.0
                    } else {
                        a.half[1] + d.half[1]
                    }
        }) {
            result.push(d);
        }
    }
    result
}

impl StreetWorld {
    /// Project onto the same tapered, clipped gutter strips as emit_span.
    /// The material follows the actual pavement triangles at every LOD.
    fn fit_inlet(&self, p: Point, source: Source) -> Option<Inlet> {
        let key = crate::tile_key(p[0], p[1]);
        let mut best = None;
        let mut score = (2.5, u32::MAX, u32::MAX);
        let width = self.o.gutter_width;
        if width <= 0.0 {
            return None;
        }
        for dz in -1..=1 {
            for dx in -1..=1 {
                let Some(tile) = self.tiles.get(&(key.0 + dx, key.1 + dz)) else {
                    continue;
                };
                for &(entry, span) in &tile.spans {
                    let ei = entry as usize;
                    let i = span as usize;
                    let g = &self.geoms[ei];
                    if !g.keep.get(i).copied().unwrap_or(false) {
                        continue;
                    }
                    let e = &self.plan.entries[ei];
                    let (a, b) = (g.stations[i], g.stations[i + 1]);
                    let side = usize::from((p[0] - a.x) * a.nx + (p[1] - a.z) * a.nz < 0.);
                    if e.walks[side] < self.o.min_sidewalk_width || g.side_clipped(i, side, e.half)
                    {
                        continue;
                    }
                    let sign = if side == 0 { 1. } else { -1. };
                    let (ha, hb) = (self.half_at(ei, a.s), self.half_at(ei, b.s));
                    if ha.min(hb) < width {
                        continue;
                    }
                    let (ka, kb) = (a.at(sign * ha), b.at(sign * hb));
                    let len = distance(ka, kb);
                    if len < 1e-5 {
                        continue;
                    }
                    let axis = [(kb[0] - ka[0]) / len, (kb[1] - ka[1]) / len];
                    let t =
                        (((p[0] - ka[0]) * axis[0] + (p[1] - ka[1]) * axis[1]) / len).clamp(0., 1.);
                    let lerp = |a: f64, b: f64| a + (b - a) * t;
                    let miss = distance(p, [lerp(ka[0], kb[0]), lerp(ka[1], kb[1])]);
                    if !miss.is_finite() || (miss, entry, span) >= score {
                        continue;
                    }
                    let ua = sign * (ha - width * 0.5);
                    let ub = sign * (hb - width * 0.5);
                    let (ca, cb) = (a.at(ua), b.at(ub));
                    let opening = [lerp(ca[0], cb[0]), lerp(ca[1], cb[1])];
                    let ya = g.pavement_y(&self.o, i, ua, ha);
                    let yb = g.pavement_y(&self.o, i + 1, ub, hb);
                    if !ya.is_finite() || !yb.is_finite() {
                        continue;
                    }
                    // The existing iron occupies 85% of the gutter pan. Do
                    // not introduce procedural hardware in an apron or ramp.
                    let hw = 0.425 * width;
                    let half = [1.48 * hw, hw];
                    if source == Source::Ramp
                        && (g.crosses_apron(i, i + 1)
                            || g.dep[side][i].max(g.dep[side][i + 1]) > 0.)
                    {
                        continue;
                    }
                    if [-half[0], half[0]].iter().any(|&u| {
                        [-hw, hw].iter().any(|&v| {
                            self.buildings.contains(
                                opening[0] + axis[0] * u - axis[1] * v,
                                opening[1] + axis[1] * u + axis[0] * v,
                            )
                        })
                    }) {
                        continue;
                    }
                    score = (miss, entry, span);
                    let facing = if (axis[0] * a.nz - axis[1] * a.nx) * sign < 0.0 { -1.0 } else { 1.0 };
                    best = Some(Inlet {
                        id: source_id(p),
                        source,
                        owner: crate::tile_key(opening[0], opening[1]),
                        opening,
                        axis: axis.map(|x| x * facing),
                        elevation: lerp(ya, yb),
                        grade: (yb - ya) * facing / len,
                        half,
                    });
                }
            }
        }
        best
    }

    pub fn inlets_near(&self, key: Tile) -> Vec<Inlet> {
        let mut candidates = Vec::new();
        let index = sf_storm_drains_index();
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(points) = index.get(&(key.0 + dx, key.1 + dz)) {
                    candidates.extend(
                        points
                            .iter()
                            .filter_map(|s| self.fit_inlet(s.point, Source::Survey(s.kind))),
                    );
                }
            }
        }
        // Reuse the existing regional upstream approach fallback, but resolve
        // the gutter side from the street, and suppress against the full halo.
        if let Some(sw) = self.streetscape_tile(key) {
            for j in &sw.junctions.junctions {
                if j.level_id != 0 {
                    continue;
                }
                for r in &j.curb_ramps {
                    let n = r.outward_normal;
                    let len = n[0].hypot(n[1]);
                    if len < 1e-4 {
                        continue;
                    }
                    let upstream = (r.width_m * 0.5 + 1.1) / len;
                    let p = [
                        r.kerb_point[0] - n[1] * upstream,
                        r.kerb_point[1] + n[0] * upstream,
                    ];
                    if let Some(inlet) = self.fit_inlet(p, Source::Ramp) {
                        candidates.push(inlet);
                    }
                }
            }
        }
        resolve_duplicates(candidates)
    }
}
/// Lazily loaded spatial tile index of surveyed SFPUC catch-basin inlets from
/// `public/data/sf/sf-storm-drains.json.gz` (DataSF `jtgq-b7c5`), projected into the
/// current SF world frame (`eo_data::Frame::sf()` * `groundscale::scale()`).
pub(crate) fn sf_storm_drains_index() -> &'static HashMap<(i32, i32), Vec<Survey>> {
    static DRAINS: std::sync::OnceLock<HashMap<(i32, i32), Vec<Survey>>> =
        std::sync::OnceLock::new();
    DRAINS.get_or_init(|| {
        let mut by_tile: HashMap<(i32, i32), Vec<Survey>> = HashMap::new();
        let Ok(paths) = eo_data::DataPaths::discover() else {
            return by_tile;
        };
        let Ok(bytes) = eo_data::read_maybe_gzip(&paths.sf("sf-storm-drains.json.gz")) else {
            return by_tile;
        };
        let Ok(root) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return by_tile;
        };
        let Some(arr) = root.get("drains").and_then(|v| v.as_array()) else {
            return by_tile;
        };
        let frame = eo_data::Frame::sf();
        let scale = eo_data::groundscale::scale();
        for item in arr {
            let Some(tuple) = item.as_array() else {
                continue;
            };
            let (Some(lat), Some(lon)) = (
                tuple.first().and_then(|v| v.as_f64()),
                tuple.get(1).and_then(|v| v.as_f64()),
            ) else {
                continue;
            };
            let x = (lon - frame.center_lon) * frame.m_per_deg_lon * scale;
            let z = (frame.center_lat - lat) * frame.m_per_deg_lat * scale;
            if x.is_finite() && z.is_finite() {
                by_tile
                    .entry(crate::tile_key(x, z))
                    .or_default()
                    .push(Survey {
                        point: [x, z],
                        kind: tuple.get(2).and_then(|v| v.as_u64()).unwrap_or(0) as u8,
                    });
            }
        }
        by_tile
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuildingIndex, StreetCity, StreetOptions, Terrain};
    use std::sync::Arc;

    #[test]
    fn surveyed_pair_wins_over_duplicate_and_missing_coverage_uses_ramp() {
        let inlet = |x: f64, source| Inlet {
            id: source_id([x, 0.]),
            source,
            opening: [x, 0.],
            owner: crate::tile_key(x, 0.),
            axis: [1., 0.],
            elevation: 2.,
            grade: 0.04,
            half: [0.3, 0.2],
        };
        let a = inlet(-0.4, Source::Survey(0));
        let b = inlet(0.4, Source::Survey(0));
        let c = inlet(1.0, Source::Ramp);
        assert_ne!(a.owner, b.owner);
        let picked = resolve_duplicates(vec![c, b, a, a]);
        assert_eq!(picked.len(), 2);
        assert!(picked.iter().all(|d| d.source == Source::Survey(0)));
        assert_eq!(resolve_duplicates(vec![c])[0].id, c.id);
    }

    #[test]
    fn grant_inlet_survives_neighbour_streaming_and_follows_the_grade() {
        let f = eo_data::Frame::sf();
        let p = eo_data::groundscale::plan([
            (-122.4055704 - f.center_lon) * f.m_per_deg_lon,
            (f.center_lat - 37.7907902) * f.m_per_deg_lat,
        ]);
        let mut city = StreetCity::load().unwrap();
        city.segments
            .retain(|s| s.points.iter().any(|&q| distance(q, p) < 150.));
        let mut o = StreetOptions::load().unwrap();
        o.streetscape = false;
        let paths = eo_data::DataPaths::discover().unwrap();
        let terrain = Terrain {
            grid: Arc::new(eo_data::ElevationGrid::load(&paths).unwrap()),
            carpet_lift: o.open_ground_lift,
        };
        let world = StreetWorld::build(
            o,
            StreetCity {
                segments: city.segments,
                ..Default::default()
            },
            terrain,
            BuildingIndex::new(vec![]),
        );
        let key = crate::tile_key(p[0], p[1]);
        let at = |k| {
            world
                .inlets_near(k)
                .into_iter()
                .filter(|d| d.id == source_id(p))
                .collect::<Vec<_>>()
        };
        let base = at(key);
        assert_eq!(base.len(), 1);
        let a = base[0];
        eprintln!("Grant inlet {a:?}");
        assert_eq!(a.owner, crate::tile_key(a.opening[0], a.opening[1]));
        assert!((a.axis[0].hypot(a.axis[1]) - 1.).abs() < 1e-5);
        assert!(a.grade.is_finite() && a.grade.abs() > 1e-4);
        for k in [(key.0 + 1, key.1), (key.0, key.1 - 1)] {
            let other = at(k);
            assert_eq!(other.len(), 1);
            assert_eq!(other[0].opening, a.opening);
            assert_eq!(other[0].axis, a.axis);
        }
    }
}
