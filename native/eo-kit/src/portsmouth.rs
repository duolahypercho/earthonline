//! Portsmouth Square's southwest restroom pavilion, as seen in May 2026
//! before the park works. The mapped outline is sf-city way 66642980,
//! amenity=toilets. The City views establish orientation and paired entries:
//! https://recpark.sf.gov/DocumentCenter/View/1582/Conceptual-Design-PDF
//! The architect describes the block base, red transom screens and concave
//! cedar structure in CMACN Profiles, July 2015, p. 12:
//! https://cmacn.org/u/2021/05/CMU_Profiles_July_2015_v3.pdf#page=12
//! The record has no height. Heights and member sizes are estimates from
//! the elevations. The whole roof fits inside the recorded outline.

use crate::elevation::{PartArgs, Plan, lift_part};
use crate::frame::{Basis, Frame};

const ID: &str = "sf-building-66642980";
const MASONRY_TOP: f64 = 2.48;
const ROOF_HIGH: f64 = 4.07;

pub(crate) fn add(plan: &mut Plan, frame: &Frame) {
    if plan.id != ID || frame.polygon.len() != 4 {
        return;
    }
    // Plaza to the east, Walter U. Lum Place behind. Use the existing
    // footprint even on a scaled map or with a different chosen front.
    let Some(edge) = frame.edges.iter().find(|e| e.n.x > 0.95) else { return };
    let depth = frame.edges[edge.next_index].length.min(frame.edges[edge.prev_index].length) - 0.25;
    let (x, z) = edge.basis.at(0.22, -0.08);
    let basis = Basis { origin: [x, z], ..edge.basis };
    let width = edge.length - 0.44;
    if depth < 3.0
        || width < 9.0
        || [0., width].iter().any(|&s| {
            let (x, z) = basis.at(s, -depth);
            !frame.contains_point(x, z)
        })
    {
        return;
    }

    // The general planner's apartment, tenant signs and roof equipment
    // have no place on this single-storey public facility.
    *plan = Plan { id: plan.id.clone(), seed: plan.seed.clone(), seed_hash: plan.seed_hash, base_y: plan.base_y, height: ROOF_HIGH, ..Plan::empty() };
    plan.envelope.wall_top = MASONRY_TOP;
    plan.envelope.roof_top = ROOF_HIGH;
    plan.envelope.height = ROOF_HIGH;
    for (slot, material) in [
        ("wall", "painted-block@e7ca9f"),
        ("post", "concrete-precast"),
        ("grille", "painted-steel-light@ea4837"),
        ("cedar", "painted-shingle@d88b55"),
        ("cover", "standing-seam-metal"),
        ("recess", "anodized-aluminium"),
    ] {
        plan.materials.insert(slot.into(), material.into());
    }
    let back = -depth + 0.50;
    let front = -depth * 0.22;
    let a = 0.56;
    let b = width - a;
    let span = (b - a) / 3.;
    // Two recessed gates on the plaza face, separated by the projecting
    // centre bay. There are no enterable rooms behind these screens.
    plan.add_box(&basis, PartArgs::new("pavilion-core", "wall", a, b, 0., MASONRY_TOP, back, front - 0.43));
    for (s0, s1) in [(a, a + 0.54 * span), (a + 0.98 * span, b - 0.98 * span), (b - 0.54 * span, b)] {
        plan.add_box(&basis, PartArgs::new("pavilion-bay", "wall", s0, s1, 0., MASONRY_TOP, front - 0.43, front));
    }
    for s in [a + 0.54 * span, b - 0.98 * span] {
        let end = s + span * 0.44;
        plan.add_box(&basis, PartArgs::new("gate-shadow", "recess", s, end, 0., MASONRY_TOP, front - 0.43, front - 0.40));
        grille(plan, &basis, [s, end], [0.04, MASONRY_TOP], front - 0.15, 2);
    }
    grille(plan, &basis, [a, b], [MASONRY_TOP, 3.00], front - 0.25, 12);
    grille(plan, &basis, [a, b], [MASONRY_TOP, 2.79], back + 0.06, 12);
    for i in 0..=3 {
        let s = a + i as f64 * span;
        for (w, y) in [(front - 0.22, 3.00), (back + 0.04, 2.79)] {
            plan.add_box(&basis, PartArgs::new("pavilion-pier", "post", s - 0.12, s + 0.12, 0., y, w - 0.12, w + 0.12));
        }
    }
    // A common curve through every exposed beam and the two layers above
    // them. The high edge cantilevers towards the square.
    let height = |u: f64| 3.32 + (ROOF_HIGH - 3.32) * u * u;
    for (w, y) in [(front - 0.22, 3.00), (back + 0.04, 2.79)] {
        let head = height(1. + w / depth) - 0.46;
        plan.add_box(&basis, PartArgs::new("pavilion-lintel", "post", a - 0.14, b + 0.14, y, head, w - 0.14, w + 0.14));
    }
    let curve = |lo: f64, hi: f64| {
        let line = |i: usize, offset: f64| {
            let u = i as f64 / 8.;
            [depth * (u - 1.), height(u) + offset]
        };
        (0..=8).map(|i| line(i, lo)).chain((0..=8).rev().map(|i| line(i, hi))).collect()
    };
    for i in 0..=12 {
        let s = a + i as f64 * (b - a) / 12.;
        plan.add_profile(&basis, PartArgs::profile("cedar-beam", "cedar", s - 0.082, s + 0.082, curve(-0.46, -0.18)));
    }
    plan.add_profile(&basis, PartArgs::profile("cedar-deck", "cedar", 0., width, curve(-0.18, -0.075)));
    plan.add_profile(&basis, PartArgs::profile("pavilion-roof", "cover", 0., width, curve(-0.075, 0.)));
    for p in &mut plan.parts {
        lift_part(p, plan.base_y);
    }
}

/// Red steel framing with the angular infill seen in the architect's
/// photographs. The broad rails survive past the near-detail grille bars.
fn grille(plan: &mut Plan, basis: &Basis, [a, b]: [f64; 2], [lo, hi]: [f64; 2], w: f64, bays: usize) {
    for y in [lo, hi - 0.055] {
        plan.add_box(basis, PartArgs::new("pavilion-rail", "grille", a, b, y, y + 0.055, w - 0.06, w));
    }
    let pitch = (b - a) / bays as f64;
    for i in 0..=bays {
        let s = a + i as f64 * pitch;
        plan.add_box(basis, PartArgs::new("pavilion-stile", "grille", s - 0.028, s + 0.028, lo + 0.055, hi - 0.055, w - 0.06, w));
        if i == bays {
            break;
        }
        let rows = ((hi - lo) / 0.55).round().max(1.) as usize;
        for j in 0..rows {
            let y = |t: f64| lo + 0.055 + (hi - lo - 0.11) * (j as f64 + t) / rows as f64;
            let (u, v) = if (i + j) % 2 == 0 { (0.12, 0.83) } else { (0.83, 0.12) };
            let mut bar = PartArgs::new("gate-picket", "grille", 0., 0., 0., 0., w - 0.046, w - 0.01);
            bar.profile = vec![[s, y(u)], [s + pitch, y(v)], [s + pitch, y(v) + 0.036], [s, y(u) + 0.036]];
            plan.add_plate(basis, bar);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameOptions, P2, footprint_frame};
    use crate::mesh::{Clamp, Sink, emit_part};

    #[test]
    fn chinatown_portsmouth_roof_rises_to_the_square_within_its_footprint() {
        let mut ring = [P2::new(1217., -1828.5), P2::new(1214.4, -1844.3), P2::new(1209.3, -1843.5), P2::new(1211.8, -1827.6)];
        for scale in [1., 1.25] {
            let points = ring.map(|p| P2::new(p.x * scale, p.z * scale));
            let frame = footprint_frame(&points, 1, &FrameOptions::default()).unwrap();
            let mut plan = Plan { base_y: 16., ..Plan::empty() };
            add(&mut plan, &frame);
            assert!(plan.parts.is_empty());
            plan.id = ID.into();
            add(&mut plan, &frame);
            assert_eq!(plan.parts.iter().filter(|p| p.kind == "gate-shadow").count(), 2);
            let mut clamp = Clamp::new(&plan, &frame);
            let mut mesh = Sink::default();
            for p in &plan.parts {
                assert!(plan.material(&p.slot).is_some());
                emit_part(&mut mesh, p, &mut clamp);
            }
            assert!(!mesh.positions.is_empty());
            assert_eq!(clamp.clamped, 0);
            assert!(mesh.positions.iter().all(|[x, y, z]| frame.contains_point(*x, *z) && *y >= plan.base_y));
            let high = mesh.positions.iter().filter(|p| p[1] > plan.base_y + ROOF_HIGH - 0.01);
            assert!(high.clone().count() > 0);
            assert!(high.into_iter().all(|p| p[0] > 1214.0 * scale));
            ring.reverse();
        }
    }
}
