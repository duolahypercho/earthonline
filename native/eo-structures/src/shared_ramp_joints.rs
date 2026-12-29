//! Generic merge/diverge ramp-joint helpers: interior pavement tagging (so the
//! renderer suppresses gutter wear along merged inner edges), cross-slope
//! tolerance for grade-separated overlapping decks, and polygon-clipped gore
//! marking draping onto drawn deck triangles.

use crate::mesh::{Builder, V3};
use crate::sweep::Sweep;
use crate::{Chain, SHARED_PAVEMENT_ALPHA, StructureClass};
use eo_street::material::StreetMaterial;
use eo_street::plan::{P2, arc_table, frame_at};

pub fn enabled() -> bool {
    crate::road_review().joints
}

/// True when two overlapping decks at the same logical level are actually
/// vertically separated beyond their combined crown + gutter band (so one deck
/// should not clip or suppress the barrier of the other).
pub(crate) fn within_merge_elevation_band(
    dy: f64,
    half_a: f64,
    half_b: f64,
    cross_slope: f64,
    gutter_depth: f64,
) -> bool {
    let band = (cross_slope * (half_a + half_b) + gutter_depth).max(0.25);
    dy.abs() <= band
}

/// Mark the side of each section that has become part of a shared merged
/// pavement. The renderer uses `SHARED_PAVEMENT_ALPHA` to keep gutter wear on
/// the surviving outside edges rather than along the interior merge seam.
pub(crate) fn tag_pavement_interior(b: &mut Builder, sw: &Sweep, idx: &[usize], start: usize) {
    for v in start..b.m.colors.len() {
        if b.m.classes[v] != StructureClass::DeckSurface as u8 {
            continue;
        }
        let [along, offset] = b.m.uv[v];
        let row = idx.partition_point(|&i| (sw.st[i].s as f32) < along);
        let Some(&i) = idx.get(row) else { continue };
        let st = &sw.st[i];
        let side = usize::from(offset < 0.0);
        if st.s as f32 == along && st.merge_inside[side] && !st.barrier[side] {
            b.m.colors[v] =
                (b.m.colors[v] & 0x00ff_ffff) | (u32::from(SHARED_PAVEMENT_ALPHA) << 24);
        }
    }
}

/// Drape arbitrary gore or funnel pavement markings onto the drawn asphalt
/// triangles starting at `asphalt_start`. Clipping at each triangle's edges
/// follows deck banking, crown, and slab joints cleanly.
#[allow(dead_code)]
pub(crate) fn drape_markings(
    b: &mut Builder,
    asphalt_start: usize,
    strokes: &[(bool, f64, Vec<P2>)],
) {
    if strokes.is_empty() {
        return;
    }
    let material = StreetMaterial::get();
    let (white, yellow) = (
        material.tint("markingWhite"),
        material.tint("markingYellow"),
    );
    let mut markings = Vec::new();
    for (is_yellow, width, path) in strokes {
        if path.len() < 2 {
            continue;
        }
        let arc = arc_table(path);
        let color = if *is_yellow { yellow } else { white };
        let rows: Vec<_> = arc
            .iter()
            .map(|&s| {
                let frame = frame_at(path, &arc, s, true);
                [-width / 2.0, width / 2.0].map(|u| frame.at(u))
            })
            .collect();
        for pair in rows.windows(2) {
            let [[a, b0], [d, c]] = [pair[0], pair[1]];
            let stroke = [a, b0, c, d];
            let limits = |points: &[P2]| {
                std::array::from_fn::<_, 2, _>(|axis| {
                    points
                        .iter()
                        .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], p| {
                            [lo.min(p[axis]), hi.max(p[axis])]
                        })
                })
            };
            let span = limits(&stroke);
            for t in b.m.indices[asphalt_start..].chunks_exact(3) {
                let face = [t[0], t[1], t[2]].map(|i| b.m.positions[i as usize].map(f64::from));
                let footprint = face.map(|p| [p[0], p[2]]);
                let bounds = limits(&footprint);
                if (0..2).any(|i| bounds[i][1] < span[i][0] || span[i][1] < bounds[i][0]) {
                    continue;
                }
                let points: Vec<V3> = clip_stroke(stroke.to_vec(), footprint)
                    .into_iter()
                    .filter_map(|[x, z]| {
                        crate::mesh::plan_height(&face, x, z)
                            .map(|y| [x, y + crate::PAINT_LIFT_M, z])
                    })
                    .collect();
                for k in 2..points.len() {
                    markings.push(([points[0], points[k - 1], points[k]], color));
                }
            }
        }
    }
    let up = [0.0, 1.0, 0.0];
    for (face, color) in markings {
        let vertices = face.map(|p| b.v(p, up, color, 1.0, [p[0], p[2]], StructureClass::Paint));
        b.tri(vertices, up);
    }
}

pub(crate) fn clip_stroke(mut polygon: Vec<P2>, face: [P2; 3]) -> Vec<P2> {
    let area = |a: P2, b: P2, p: P2| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let orientation = area(face[0], face[1], face[2]).signum();
    if orientation == 0.0 {
        return Vec::new();
    }
    for edge in 0..3 {
        let distance = |p| orientation * area(face[edge], face[(edge + 1) % 3], p);
        let Some(&last) = polygon.last() else {
            break;
        };
        let (mut a, mut da) = (last, distance(last));
        let mut clipped = Vec::with_capacity(polygon.len() + 1);
        for p in polygon {
            let dp = distance(p);
            if (da < 0.0) != (dp < 0.0) {
                let t = da / (da - dp);
                clipped.push(std::array::from_fn(|i| a[i] + t * (p[i] - a[i])));
            }
            if dp >= 0.0 {
                clipped.push(p);
            }
            (a, da) = (p, dp);
        }
        polygon = clipped;
    }
    polygon
}

/// True when two chains at the same level share a node and at least one is a
/// ramp/link entering or leaving a mainline.
#[allow(dead_code)]
pub(crate) fn is_ramp_mainline_pair(a: &Chain, b: &Chain) -> bool {
    a.level == b.level
        && a.shares_end(b)
        && ((a.class == crate::RoadClass::MotorwayLink && b.class == crate::RoadClass::Motorway)
            || (b.class == crate::RoadClass::MotorwayLink && a.class == crate::RoadClass::Motorway))
}
