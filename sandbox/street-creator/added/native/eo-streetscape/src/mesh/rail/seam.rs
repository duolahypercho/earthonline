//! Split a long road edge at its matching short-side vertex where a rail
//! crosses a T-junction. The matching side supplies the exact 3D position.
use super::super::{ClipVert, SurfaceKind, TILE_M, lerp_clip_vert, sem_flags};
use super::{Bed, Cell, Row, TileBuilder, Track, rows};
use crate::geom2d::{
    P2, bbox, bboxes_overlap, cross, dist, dot, intersect_segments, point_in_polygon, sub,
};
use std::collections::{BTreeMap, BTreeSet};

type Vertex = [f32; 3];
type Key = [u32; 3];

fn xy(p: Vertex) -> P2 {
    [p[0] as f64, p[2] as f64]
}

fn road(kind: SurfaceKind) -> bool {
    matches!(
        kind,
        SurfaceKind::Asphalt
            | SurfaceKind::Gutter
            | SurfaceKind::JunctionPad
            | SurfaceKind::BikeLane
    )
}

#[derive(Clone, Copy)]
struct Edge {
    face: usize,
    from: usize,
    to: usize,
    opposite: usize,
}

// Count incidences by actual position. Different paving materials can share
// a boundary but keep their own texture coordinates and vertex indices.
fn boundaries(tile: &TileBuilder) -> BTreeMap<Key, Vec<Edge>> {
    let mut incidence = BTreeMap::new();
    for (face, tri) in tile.indices.chunks_exact(3).enumerate() {
        if !road(tile.surface_kinds[face])
            || tile.semantics[tri[0] as usize].flags
                & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)
                != 0
        {
            continue;
        }
        for i in 0..3 {
            let from = tri[i] as usize;
            let to = tri[(i + 1) % 3] as usize;
            let mut pair = [from, to].map(|j| tile.positions[j].map(f32::to_bits));
            pair.sort_unstable();
            let edge = Edge {
                face,
                from,
                to,
                opposite: tri[(i + 2) % 3] as usize,
            };
            incidence
                .entry(pair)
                .and_modify(|other| *other = None)
                .or_insert(Some(edge));
        }
    }
    let mut edges: BTreeMap<Key, Vec<Edge>> = BTreeMap::new();
    for edge in incidence.into_values().flatten() {
        edges
            .entry(tile.positions[edge.from].map(f32::to_bits))
            .or_default()
            .push(edge);
        edges
            .entry(tile.positions[edge.to].map(f32::to_bits))
            .or_default()
            .push(Edge {
                from: edge.to,
                to: edge.from,
                ..edge
            });
    }
    edges
}

fn intersects(a: P2, b: P2, ring: &[P2]) -> bool {
    point_in_polygon(a, ring)
        || point_in_polygon(b, ring)
        || (0..ring.len())
            .any(|i| intersect_segments(a, b, ring[i], ring[(i + 1) % ring.len()], 0.).is_some())
}

fn crossed(bed: &Bed, strips: &[[Row; 2]], a: P2, b: P2) -> bool {
    let bounds = bbox(&[a, b]);
    strips.iter().any(|[first, second]| {
        let strip = [first[0], first[4], second[4], second[0]];
        bboxes_overlap(bounds, bbox(&strip), 0.)
            && intersects(a, b, &strip)
            && !bed.blocked(first, second)
    })
}

struct Split {
    edge: Edge,
    pivot: Vertex,
    t: f64,
    snap: Option<Vertex>,
}

fn candidate(
    tile: &TileBuilder,
    edges: &BTreeMap<Key, Vec<Edge>>,
    bed: &Bed,
    strips: &[[Row; 2]],
    long: Edge,
    short: Edge,
) -> Option<Split> {
    let p = &tile.positions;
    let a = xy(p[long.from]);
    let b = xy(p[long.to]);
    let c = xy(p[short.to]);
    let d = sub(b, a);
    let len = dist(a, b);
    if len < 0.1 {
        return None;
    }
    let t = dot(sub(c, a), d) / (len * len);
    if t * len < 0.04 || (1. - t) * len < 0.04 {
        return None;
    }
    let side = |q| cross(d, sub(q, a)) / len;
    let offset = side(c);
    let y = |i: usize| p[i][1] as f64;
    let dy = y(short.to) - (y(long.from) + t * (y(long.to) - y(long.from)));
    // Only a narrow open wedge, with carriageway on opposite sides.
    // Reject overlapping faces, a curb step, and already collinear edges.
    if !(1e-8..=0.0025).contains(&offset.abs())
        || dy.abs() > 0.010
        // A coplanar sub-50 µm seam is already continuous at export precision.
        || (offset.abs() <= 0.00005 && dy.abs() <= 0.00005)
        || side(xy(p[long.opposite])) * offset >= 0.
        || side(xy(p[short.opposite])) * offset <= 0.
        || !crossed(bed, strips, a, c)
    {
        return None;
    }
    let mut snap = None;
    for edge in &edges[&p[short.to].map(f32::to_bits)] {
        let target = p[edge.to];
        if dist(xy(target), b) <= 0.0025
            && (y(edge.to) - y(long.to)).abs() <= 0.002
            && target != p[long.to]
        {
            snap = Some(target);
        }
    }
    // Never move a tile boundary or a vertex shared with a walk, curb or median.
    if snap.is_some() {
        if b.iter()
            .any(|v| (v / TILE_M - (v / TILE_M).round()).abs() * TILE_M < 0.003)
        {
            return None;
        }
        for (i, tri) in tile.indices.chunks_exact(3).enumerate() {
            if !road(tile.surface_kinds[i]) && tri.iter().any(|&j| p[j as usize] == p[long.to]) {
                return None;
            }
        }
    }
    let wedge = [a, c, b, snap.map(xy).unwrap_or(b)];
    let bounds = bbox(&wedge);
    for (i, tri) in tile.indices.chunks_exact(3).enumerate() {
        if matches!(
            tile.surface_kinds[i],
            SurfaceKind::Marking | SurfaceKind::Rail
        ) || road(tile.surface_kinds[i])
        {
            continue;
        }
        let obstacle = [tri[0], tri[1], tri[2]].map(|j| xy(p[j as usize]));
        if bboxes_overlap(bounds, bbox(&obstacle), 0.)
            && (intersects(a, c, &obstacle)
                || intersects(c, b, &obstacle)
                || intersects(a, b, &obstacle))
        {
            return None;
        }
    }
    Some(Split {
        edge: long,
        pivot: p[short.to],
        t,
        snap,
    })
}

fn apply(tile: &mut TileBuilder, split: Split) {
    let Edge {
        face,
        from,
        to,
        opposite,
    } = split.edge;
    let old = tile.positions[to];
    if let Some(target) = split.snap {
        // All incident road faces use exactly the same revised endpoint.
        for pos in &mut tile.positions {
            if *pos == old {
                *pos = target;
            }
        }
    }
    let vertex = |i: usize| ClipVert {
        pos: tile.positions[i].map(f64::from),
        sem: tile.semantics[i],
    };
    let interp = lerp_clip_vert(vertex(from), vertex(to), split.t);
    // Keep the long side's UVs even if the short side has a different lane
    // station. TileBuilder::finish recomputes normals on the revised faces.
    let id = tile.positions.len() as u32;
    tile.positions.push(split.pivot);
    tile.colors.push(tile.colors[from]);
    tile.normals.push(tile.normals[from]);
    tile.semantics.push(interp.sem);
    let tri = &mut tile.indices[face * 3..face * 3 + 3];
    let forward = (0..3).any(|k| tri[k] as usize == from && tri[(k + 1) % 3] as usize == to);
    let mut first = [from as u32, id, opposite as u32];
    let mut second = [id, to as u32, opposite as u32];
    if !forward {
        first.swap(0, 1);
        second.swap(0, 1);
    }
    tri.copy_from_slice(&first);
    tile.indices.extend(second);
    tile.surface_kinds.push(tile.surface_kinds[face]);
}

pub(super) fn close(
    builders: &mut BTreeMap<Cell, TileBuilder>,
    tracks: &[Track],
    bed: &Bed,
) -> bool {
    let mut strips = Vec::new();
    for (_, pts, gauge) in tracks {
        let gauge = gauge.filter(|g| g.is_finite() && *g > 0.).unwrap_or(1.435);
        let points = super::super::subdivide_polyline_edges(pts, 1.);
        for sign in [-1., 1.] {
            strips.extend(
                rows(&points, gauge, sign)
                    .windows(2)
                    .map(|pair| [pair[0], pair[1]]),
            );
        }
    }
    let mut changed = false;
    for tile in builders.values_mut() {
        let lo = [tile.key.0 as f64 * TILE_M, tile.key.1 as f64 * TILE_M];
        let hi = [lo[0] + TILE_M, lo[1] + TILE_M];
        let local = strips
            .iter()
            .filter(|pair| bboxes_overlap((lo, hi), bbox(&[pair[0][0], pair[1][4]]), 0.1))
            .copied()
            .collect::<Vec<_>>();
        if local.is_empty() {
            continue;
        }
        let edges = boundaries(tile);
        let mut reserved = BTreeSet::new();
        let mut splits = Vec::new();
        for incident in edges.values() {
            for &a in incident {
                for &b in incident {
                    if a.face == b.face || reserved.contains(&a.face) || reserved.contains(&b.face)
                    {
                        continue;
                    }
                    if let Some(split) = candidate(tile, &edges, bed, &local, a, b) {
                        reserved.extend([a.face, b.face]);
                        splits.push(split);
                    }
                }
            }
        }
        for split in splits {
            apply(tile, split);
            changed = true;
        }
    }
    changed
}
#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    fn scene(blocked: bool) -> BTreeMap<Cell, TileBuilder> {
        let mut tile = TileBuilder::new((0, 0));
        let a = [2., 0., 2.];
        let b = [5., 0., 2.];
        let pivot = [3.7, 0.008, 1.999];
        let last = [5., 0., 1.998];
        let above = [2., 0., 4.];
        let below = [3.7, 0., 0.];
        let mut road = |vertices: [[f64; 3]; 3], kind: SurfaceKind| {
            let sems = vertices.map(|p| {
                let mut sem = super::super::VertexSemantics::zeroed();
                sem.surface_kind = kind as u8;
                sem.uv = [p[0] as f32, p[2] as f32];
                sem
            });
            tile.push_tri(vertices, 0, kind, sems);
        };
        road([a, b, above], SurfaceKind::Asphalt);
        road([a, pivot, below], SurfaceKind::Asphalt);
        road([pivot, last, below], SurfaceKind::Asphalt);
        if blocked {
            road(
                [[2.3, 0.15, 1.9], [2.9, 0.15, 2.1], [2.3, 0.15, 2.1]],
                SurfaceKind::Median,
            );
        }
        BTreeMap::from([((0, 0), tile)])
    }

    #[test]
    fn matched_open_edges_close_without_adding_a_sliver() {
        let mut tiles = scene(false);
        let tracks = [(1, vec![[3., 1.], [3., 3.]], Some(1.067))];
        let bed = Bed::prepare(&mut tiles, &tracks);
        let tile = &tiles[&(0, 0)];
        assert_eq!(tile.surface_kinds.len(), 4);
        assert_eq!(tile.indices.len(), 12);
        assert!(bed.road_height([3.7, 1.9995]).is_some());
        assert!(bed.road_height([4.9, 1.999]).is_some());
        let edges = boundaries(tile);
        assert!(!edges.contains_key(&[3.7_f32, 0.008, 1.999].map(f32::to_bits)));
        let last = tile.semantics.last().unwrap();
        assert!((last.uv[0] - 3.7).abs() < 1e-5);
        let original = tile.indices.clone();
        Bed::prepare(&mut tiles, &tracks);
        assert_eq!(tiles[&(0, 0)].indices, original);
    }

    #[test]
    fn another_surface_or_missing_track_prevents_a_repair() {
        let tracks = [(1, vec![[3., 1.], [3., 3.]], Some(1.067))];
        let mut blocked = scene(true);
        let indices = blocked[&(0, 0)].indices.clone();
        Bed::prepare(&mut blocked, &tracks);
        assert_eq!(blocked[&(0, 0)].indices, indices);
        let mut clear = scene(false);
        let positions = clear[&(0, 0)].positions.clone();
        Bed::prepare(&mut clear, &[(1, vec![[8., 1.], [8., 3.]], Some(1.067))]);
        assert_eq!(clear[&(0, 0)].positions, positions);
    }
}
