//! Carry the two resolved sides of S2 across the S4 road union. A block sees only
//! the side facing it, regardless of driving side or the direction of the road.

use super::{CorridorSection, StripKind, TrimmedCorridor};
use crate::geom2d::{
    P2, add, dist, dot, normalize, orient2d, poly_difference, polygon_area, right_normal, scale,
    sub,
};

// Match the ring cleanup tolerance in extract_complement_blocks.
const SNAP: f64 = 1e-3;

#[derive(Clone, Copy)]
struct Widths {
    furnishing: f64,
    frontage: f64,
}

pub(super) struct Kerb {
    a: P2,
    b: P2,
    widths: Widths,
}

pub(super) fn collect_kerbs(out: &mut Vec<Kerb>, tc: &TrimmedCorridor, sec: &CorridorSection) {
    for (right, line, kerb, walk) in [
        (
            false,
            &tc.left_kerb_edge,
            sec.kerb_width_left_m,
            sec.walk_left_m,
        ),
        (
            true,
            &tc.right_kerb_edge,
            sec.kerb_width_right_m,
            sec.walk_right_m,
        ),
    ] {
        let edge_zone: f64 = sec
            .strips
            .iter()
            .filter(|s| {
                (s.center_u() > 0.0) == right
                    && matches!(s.kind, StripKind::EdgeZone | StripKind::FurnishingPlanting)
            })
            .map(|s| s.width())
            .sum();
        let widths = Widths {
            furnishing: kerb + edge_zone.min(walk),
            frontage: kerb + walk,
        };
        // Orient both sides with the block on the right (positive winding).
        for pair in line.windows(2) {
            let (a, b) = if right {
                (pair[0], pair[1])
            } else {
                (pair[1], pair[0])
            };
            out.push(Kerb { a, b, widths });
        }
    }
}

struct Span {
    a: P2,
    b: P2,
    widths: Option<Widths>,
}

/// A boolean union may merge several collinear kerbs into one face edge.
/// Restore their station breaks so each surveyed width survives the union.
fn match_edge(a: P2, b: P2, kerbs: &[Kerb], out: &mut Vec<Span>) {
    let length = dist(a, b);
    let tangent = normalize(sub(b, a));
    let normal = right_normal(tangent);
    let mut hits = Vec::new();
    for k in kerbs {
        let p = sub(k.a, a);
        let q = sub(k.b, a);
        if dot(p, normal).abs() > SNAP || dot(q, normal).abs() > SNAP {
            continue;
        }
        let start = dot(p, tangent).max(0.0);
        let end = dot(q, tangent).min(length);
        if end - start > SNAP {
            hits.push((start, end, k.widths));
        }
    }
    hits.sort_by(|l, r| l.0.total_cmp(&r.0));
    let mut cursor = 0.0;
    let mut prev = a;
    for (start, end, widths) in hits {
        if end <= cursor + SNAP {
            continue;
        }
        if start > cursor + SNAP {
            let next = add(a, scale(tangent, start));
            out.push(Span {
                a: prev,
                b: next,
                widths: None,
            });
            prev = next;
        }
        let next = if length - end <= SNAP {
            b
        } else {
            add(a, scale(tangent, end))
        };
        out.push(Span {
            a: prev,
            b: next,
            widths: Some(widths),
        });
        cursor = end;
        prev = next;
    }
    if prev != b {
        out.push(Span {
            a: prev,
            b,
            widths: None,
        });
    }
}

pub(super) struct Rings {
    pub furnishing: Option<Vec<P2>>,
    pub frontage: Option<Vec<P2>>,
}

pub(super) fn insets(face: &[P2], inner: &[P2], kerbs: &[Kerb]) -> Option<Rings> {
    if kerbs.is_empty() {
        return None;
    }
    let mut spans = Vec::new();
    for (i, &a) in face.iter().enumerate() {
        match_edge(a, face[(i + 1) % face.len()], kerbs, &mut spans);
    }
    let first = spans.iter().position(|s| s.widths.is_some())?;
    spans.rotate_left(first);
    let furnishing = inset(inner, &spans, |w| w.furnishing);
    // Clip to the furnishing loop as well so the two zones stay nested even
    // when a narrow neck splits a concave block into separate components.
    let frontage = furnishing
        .as_deref()
        .and_then(|ring| inset(ring, &spans, |w| w.frontage));
    Some(Rings {
        furnishing,
        frontage,
    })
}

/// Sweep bands from the kerb face and subtract their union from the previous
/// ring. Convex joins overlap, reflex joins need a bevel to close the wedge.
/// Interpolate only the unmeasured part of each junction by arc length.
fn inset(inner: &[P2], spans: &[Span], width: fn(Widths) -> f64) -> Option<Vec<P2>> {
    let mut clips = Vec::with_capacity(spans.len());
    let last = &spans[spans.len() - 1];
    let normal = right_normal(normalize(sub(last.b, last.a)));
    let last_width = width(last.widths.or(spans[0].widths).unwrap());
    let mut prev_tip = add(last.b, scale(normal, last_width));
    let mut i = 0;
    while i < spans.len() {
        let next = (i + 1..spans.len())
            .find(|&j| spans[j].widths.is_some())
            .unwrap_or(spans.len());
        let start = width(spans[i].widths.unwrap());
        let end = width(spans[next % spans.len()].widths.unwrap());
        let gap: f64 = spans[i + 1..next].iter().map(|s| dist(s.a, s.b)).sum();
        let mut w = start;
        let mut offset = 0.0;
        for (j, s) in spans[i..next].iter().enumerate() {
            let n = right_normal(normalize(sub(s.b, s.a)));
            let p_raw = add(s.a, scale(n, w));
            // Share the exact join vertex across collinear / near-collinear spans so
            // 1-ULP normal drift never creates a sub-mm bevel dropped by `prep_poly_for_overlay`
            // (which otherwise leaves a zero-width hairpin slit in `poly_difference`).
            let p = if dist(prev_tip, p_raw) <= SNAP { prev_tip } else { p_raw };
            if j > 0 {
                offset += dist(s.a, s.b);
                w = start + (end - start) * (offset / gap);
            }
            let q = add(s.b, scale(n, w));
            if p != prev_tip && orient2d(s.a, prev_tip, p) < 0.0 {
                clips.push(vec![s.a, prev_tip, p]);
            }
            clips.push(vec![s.a, s.b, q, p]);
            prev_tip = q;
        }
        i = next;
    }
    // CityBlock stores one core, as in geom2d::inset_polygon. A fully
    // consumed core is a pedestrian island, never a compressed survey.
    poly_difference(inner, &clips)
        .into_iter()
        .filter(|shape| shape.holes.is_empty())
        .map(|shape| shape.outer)
        .max_by(|a, b| polygon_area(a).total_cmp(&polygon_area(b)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::build_blocks_with_frontages;
    use crate::geom2d::{
        arc_lengths, distance_to_ring_boundary, inset_polygon, sample_polyline, signed_area,
    };
    use crate::ingest::build_world_hardset_network;
    use crate::junction::build_junctions;
    use crate::network::clean_network;
    use crate::section::build_sections_with_frontages;
    use eo_data::standards::Rulebook;

    #[test]
    fn both_sides_reach_their_own_frontages_in_left_and_right_hand_traffic() {
        for (case, id, absent) in [
            ("tokyo-shinjuku-lht-arterial", "jp-meiji-ns", true),
            ("amsterdam-rht-star-bikeway", "nl-star-leg-0", false),
        ] {
            let mut src = build_world_hardset_network(case).unwrap();
            let rb = Rulebook::bundled(&src.rulebook_id).unwrap();
            let left = if absent {
                0.0
            } else {
                rb.sidewalk_width_alley().unwrap()
            };
            let right = rb.sidewalk_width_commercial().unwrap();
            let way = src.ways.iter_mut().find(|w| w.id == id).unwrap();
            way.sidewalk_left_m = Some(left);
            way.sidewalk_right_m = Some(right);
            let net = clean_network(&src, &rb).unwrap();
            let sections = build_sections_with_frontages(&net, &rb, true).unwrap();
            let junctions = build_junctions(&net, &sections, &rb).unwrap();
            let layout =
                build_blocks_with_frontages(&net, &sections, &junctions, &rb, true).unwrap();
            let ci = net
                .corridors
                .iter()
                .position(|c| c.source_way_ids.iter().any(|s| s == id))
                .unwrap();
            let road = &junctions.trimmed_corridors[ci];
            let kerb = rb.curb_height().unwrap();
            for (edge, expected) in [
                (&road.left_kerb_edge, left.max(kerb)),
                (&road.right_kerb_edge, right),
            ] {
                let stations = arc_lengths(edge);
                let (p, _) = sample_polyline(edge, &stations, stations.last().unwrap() * 0.5);
                let block = layout
                    .blocks
                    .iter()
                    .find(|b| distance_to_ring_boundary(p, &b.kerb_loop) < SNAP)
                    .unwrap();
                let core = block.sidewalk_inner_loop.as_ref().unwrap();
                let actual = distance_to_ring_boundary(p, core);
                assert!(
                    (actual - expected).abs() < SNAP,
                    "{id}: expected {expected}, got {actual}"
                );
                let furnishing = block.furnishing_inner_loop.as_ref().unwrap();
                assert!(distance_to_ring_boundary(p, furnishing) <= expected + SNAP);
                assert!(signed_area(core) > 0.0 && signed_area(core) < signed_area(furnishing));
            }
        }
    }

    #[test]
    fn open_junction_does_not_borrow_walks_from_the_opposite_side() {
        let mut src = build_world_hardset_network("tokyo-shinjuku-lht-arterial").unwrap();
        let rb = Rulebook::bundled(&src.rulebook_id).unwrap();
        // Keep the cross without the enclosing roads, with one sidewalk on
        // the south side of the eastbound axis and none on the cross street.
        src.ways
            .retain(|w| matches!(w.id.as_str(), "jp-shinjuku-ew" | "jp-meiji-ns"));
        for way in &mut src.ways {
            way.sidewalk_left_m = Some(0.0);
            way.sidewalk_right_m = Some(if way.id == "jp-shinjuku-ew" {
                rb.sidewalk_width_commercial().unwrap()
            } else {
                0.0
            });
        }
        let net = clean_network(&src, &rb).unwrap();
        let sections = build_sections_with_frontages(&net, &rb, true).unwrap();
        let junctions = build_junctions(&net, &sections, &rb).unwrap();
        let layout = build_blocks_with_frontages(&net, &sections, &junctions, &rb, true).unwrap();
        assert!(!layout.exterior_strips.is_empty());
        for strip in layout.exterior_strips {
            assert!(
                strip.polygon.iter().all(|p| p[1] >= -SNAP),
                "unexpected walk north of junction: {strip:?}"
            );
        }
    }

    #[test]
    fn collinear_kerbs_keep_their_station_break_and_ignore_opposite_sides() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let narrow = rb.sidewalk_width_alley().unwrap();
        let wide = rb.sidewalk_width_commercial().unwrap();
        let kerb = rb.curb_height().unwrap();
        let side = 10.0 * wide;
        let face = [[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]];
        let split = [side * 0.5, 0.0];
        let edge = |a, b, frontage| Kerb {
            a,
            b,
            widths: Widths {
                furnishing: kerb,
                frontage,
            },
        };
        let kerbs = [
            edge(face[1], face[0], wide),
            edge(face[0], split, narrow),
            edge(split, face[1], wide),
        ];
        let inner = inset_polygon(&face, kerb).unwrap();
        let core = insets(&face, &inner, &kerbs).unwrap().frontage.unwrap();
        for (station, expected) in [(0.25, narrow), (0.75, wide)] {
            let d = distance_to_ring_boundary([station * side, 0.0], &core);
            assert!((d - expected).abs() < SNAP, "expected {expected}, got {d}");
        }
    }
}
