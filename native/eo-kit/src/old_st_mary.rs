//! Old Saint Mary's, 660 California. The projecting entrance and nave outline
//! come from way 260520154 in sf-city.json.gz. The main ridge uses its 19 m
//! height. The tower height, lancet spacing, clock and trim are inferred from
//! the proportions in these open photographs (visual reference only).
//! https://commons.wikimedia.org/wiki/File:Old_St._Mary's_Cathedral,_San_Francisco.jpg
//! https://commons.wikimedia.org/wiki/File:Old_Saint_Mary's_Cathedral_bell_tower_clock.JPG

use crate::elevation::{PartArgs, Plan, arc_points, lift_part};
use crate::frame::{Basis, Edge, Frame};
use serde_json::json;
use std::f64::consts::TAU;

const ID: &str = "sf-building-260520154";

fn plate(plan: &mut Plan, b: &Basis, kind: &str, slot: &str, profile: Vec<[f64; 2]>, depth: [f64; 2]) {
    plan.add_plate(b, PartArgs { kind: kind.into(), slot: slot.into(), profile, w0: depth[0], w1: depth[1], ..Default::default() });
}

// Two curved shoulders meet at a point. The surround stands proud of the
// opening. The deep portal has a second, narrower moulding inside it.
fn lancet(plan: &mut Plan, b: &Basis, x: f64, width: f64, bottom: f64, top: f64, surround: &str) {
    let arch = |r: f64, peak: f64| {
        let spring = top - width * 0.62;
        let mut points = vec![[x - r, bottom], [x + r, bottom]];
        for i in 0..=10 {
            let t = i as f64 / 5.0 - 1.0;
            let u = 1.0 - t.abs();
            points.push([x - r * t * (2.0 - t.abs()), spring + u * (peak - spring)]);
        }
        points
    };
    let r = width / 2.0;
    let portal = surround == "stone";
    let rim = if portal { 0.44 } else { 0.16 };
    plate(plan, b, "window-surround", surround, arch(r + rim, top + rim), [0.0, 0.12]);
    if portal {
        plate(plan, b, "window-surround", "trim", arch(r + 0.17, top + 0.18), [0.12, 0.21]);
    }
    let depth = if portal { 0.21 } else { 0.12 };
    plate(plan, b, "glass", "glass", arch(r, top), [depth, depth + 0.03]);
    plan.add_box(b, PartArgs::new("mullion", "iron", x - 0.045, x + 0.045, bottom, top - 0.08, depth + 0.03, depth + 0.09));
    plan.add_box(b, PartArgs::new("sill", "trim", x - r - rim, x + r + rim, bottom - 0.13, bottom, 0.0, depth + 0.1));
}

fn clock(plan: &mut Plan, b: &Basis, y: f64) {
    for (slot, radius, depth) in [("iron", 1.43, [0.0, 0.14]), ("stone", 1.24, [0.14, 0.17])] {
        let mut disc = arc_points(0.0, y, radius, 0.0, TAU, 32);
        disc.pop();
        plate(plan, b, "clock", slot, disc, depth);
    }
    let mut stroke = |angle: f64, start: f64, end: f64, half: f64| {
        let (s, c) = angle.sin_cos();
        let p = |r: f64, w: f64| [r * s + w * c, y + r * c - w * s];
        plate(plan, b, "frame", "iron", vec![p(start, -half), p(start, half), p(end, half), p(end, -half)], [0.17, 0.20]);
    };
    for i in 0..12 {
        stroke(i as f64 * TAU / 12.0, 0.91, 1.16, 0.065);
    }
    // Fixed architectural detail, independent of the simulation clock.
    stroke(-TAU / 6.0, 0.0, 0.68, 0.065);
    stroke(TAU / 6.0, 0.0, 0.96, 0.05);
}

fn tower(plan: &mut Plan, front: &Edge, eave: f64, ridge: f64) {
    let b = Basis { origin: [front.midpoint.x, front.midpoint.z], ..front.basis };
    let r = front.length / 2.0;
    let crown = ridge + 10.0;
    plan.add_box(&b, PartArgs::new("roof-penthouse", "wall", -r, r, eave, crown, -2.0 * r, 0.0));
    for (y, depth, mat) in [(ridge + 3.15, 0.1, "brick"), (crown, 0.19, "brick"), (crown + 0.35, 0.26, "trim")] {
        plan.add_box(&b, PartArgs::new("cornice", mat, -r - depth, r + depth, y, y + 0.35, -2.0 * r - depth, depth));
    }
    for (x, w, u) in [(0.0, 0.0, b.u), (-r, -r, b.n), (r, -r, [-b.n[0], -b.n[1]])] {
        let (ox, oz) = b.at(x, w);
        let face = Basis { origin: [ox, oz], u, n: [-u[1], u[0]] };
        clock(plan, &face, ridge + 0.95);
        for side in [-1.0, 1.0] {
            let post = side * (r - 0.38);
            let start = if w == 0.0 { 0.0 } else { eave };
            plan.add_box(&face, PartArgs::new("pier", "brick", post - 0.29, post + 0.29, start, crown, 0.0, 0.22));
            let mid = side * r * 0.32;
            lancet(plan, &face, mid, 1.63, ridge + 4.0, crown - 0.70, "brick");
            for i in 0..11 {
                let y = ridge + 4.12 + i as f64 * 0.37;
                plan.add_box(&face, PartArgs::new("slat", "iron", mid - 0.80, mid + 0.80, y, y + 0.14, 0.15, 0.22));
            }
        }
    }
    for x in [0.3 - r, r - 0.3] {
        for w in [-0.3, 0.3 - 2.0 * r] {
            plan.add_box(&b, PartArgs::new("pinnacle", "wall", x - 0.33, x + 0.33, crown + 0.7, crown + 1.65, w - 0.33, w + 0.33));
            plan.add_box(&b, PartArgs::new("pinnacle", "iron", x - 0.09, x + 0.09, crown + 1.65, crown + 2.38, w - 0.09, w + 0.09));
        }
    }
    plan.add_box(&b, PartArgs::new("cross", "iron", -0.10, 0.10, crown + 0.7, crown + 3.45, -r - 0.10, 0.10 - r));
    plan.add_box(&b, PartArgs::new("cross", "iron", -0.85, 0.85, crown + 2.45, crown + 2.65, -r - 0.10, 0.10 - r));
    lancet(plan, &b, 0.0, 3.12, 0.2, 6.3, "stone");
    plan.add_box(&b, PartArgs::new("cornice", "stone", -2.32, 2.32, 6.85, 7.20, 0.0, 0.34));
}

pub(crate) fn apply(plan: &mut Plan, frame: &Frame) {
    if plan.id != ID {
        return;
    }
    // The south-facing projection, independent of the frontage the general
    // planner chooses at this corner. The two returns lead to the aisles.
    let Some(front) = frame.edges.iter().filter(|e| e.n.z > 0.95).max_by(|a, b| a.midpoint.z.total_cmp(&b.midpoint.z)) else { return };
    let west = &frame.edges[frame.edges[front.prev_index].prev_index];
    let east = &frame.edges[frame.edges[front.next_index].next_index];
    if front.length < 5.0 || [west, east].iter().any(|e| e.n.z < 0.95 || e.length < 8.0) {
        return;
    }
    let ridge = plan.height;
    let eave = ridge * 0.71;
    // One exterior shell. Do not retain the generic shop apertures, fire
    // escapes, tenant signs or roof equipment of the replaced plan.
    *plan = Plan { id: plan.id.clone(), seed: plan.seed.clone(), seed_hash: plan.seed_hash, base_y: plan.base_y, height: ridge, ..Plan::empty() };
    plan.envelope.wall_top = eave;
    plan.envelope.roof_top = eave;
    plan.envelope.height = ridge;
    plan.envelope.roof_plant_allowance = ridge + 13.45 - eave;
    plan.extra.insert("archetype".into(), json!({"roof":"gable"}));
    // Shared 4K brick scans distinguish the exposed body from weathered
    // buttresses and archivolts. Dressed pale stone returns at the portal.
    for (slot, name) in [
        ("wall", "brick-running-bond"),
        ("brick", "brick-common-bond"),
        ("trim", "cast-stone-trim"),
        ("stone", "limestone-ashlar"),
        ("iron", "painted-steel"),
        ("glass", "glass-dark"),
        ("roof", "standing-seam-metal"),
    ] {
        plan.materials.insert(slot.into(), name.into());
    }
    plan.add_prism(PartArgs { kind: "wall".into(), slot: "wall".into(), points: frame.polygon.clone(), y0: 0.0, y1: eave, ..Default::default() });
    let b = Basis { origin: [front.midpoint.x, front.midpoint.z], ..front.basis };
    let depth = |edge: &Edge| (edge.midpoint.x - b.origin[0]) * b.n[0] + (edge.midpoint.z - b.origin[1]) * b.n[1];
    let back = frame.edges.iter().map(depth).fold(0.0, f64::min);
    let face = depth(west).max(depth(east)) + 0.20;
    let half = 1.5 * front.length;
    let gable = vec![[-half, eave], [half, eave], [0.0, ridge]];
    plate(plan, &b, "gable", "wall", gable, [back, face]);
    for side in [-1.0, 1.0] {
        let x = side * half;
        let profile = vec![[x, eave], [0.0, ridge], [0.0, ridge + 0.2], [x, eave + 0.2]];
        plate(plan, &b, "roof-gable", "roof", profile, [back, face + 0.15]);
    }
    for wing in [west, east] {
        let center = wing.length / 2.0;
        lancet(plan, &wing.basis, center, 2.9, 0.2, 5.6, "brick");
        for x in [center - 1.08, center + 1.08] {
            lancet(plan, &wing.basis, x, 1.62, 7.1, 11.4, "brick");
        }
    }
    for side in frame.edges.iter().filter(|e| e.n.x < -0.95 && e.length > 10.0) {
        let bays = (side.length / 4.5).round() as usize;
        let span = side.length / bays as f64;
        for i in 0..bays {
            let x = span * i as f64;
            plan.add_box(&side.basis, PartArgs::new("pier", "brick", x, x + 0.48, 0.0, eave, 0.0, 0.27));
            lancet(plan, &side.basis, x + 0.5 * span, 1.68, 3.2, eave - 1.4, "brick");
        }
    }
    tower(plan, front, eave, ridge);
    for p in &mut plan.parts {
        if p.y1 > eave {
            p.meta = json!({"roof":true});
        }
        lift_part(p, plan.base_y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameOptions, footprint_frame};
    use crate::mesh::{Clamp, Sink, emit_part};
    use crate::pipeline::flat_to_points;

    #[test]
    fn chinatown_old_st_mary_faces_california_and_keeps_its_belfry() {
        // California frontage and Grant return of 260520154, closed at the
        // rear for the fixture. The planner's primary edge is on Grant.
        let mut outline = flat_to_points(&[
            1214.0, -1624.1, 1203.2, -1622.4, 1203.8, -1618.7, 1197.0, -1617.7, 1196.4, -1621.4, 1186.7, -1619.8, 1186.1, -1623.7, 1188.9, -1624.2,
            1185.2, -1647.7, 1181.9, -1647.2, 1179.9, -1659.7, 1183.2, -1660.2, 1182.8, -1662.2, 1204.0, -1665.5, 1209.7, -1627.9, 1213.3, -1628.4,
        ]);
        for _ in 0..2 {
            let frame = footprint_frame(&outline, 7, &FrameOptions::default()).unwrap();
            let mut plan = Plan { height: 19.0, base_y: 17.0, ..Plan::empty() };
            apply(&mut plan, &frame);
            assert!(plan.parts.is_empty());
            plan.id = ID.into();
            apply(&mut plan, &frame);
            let portal = plan.parts.iter().find(|p| p.kind == "window-surround" && p.slot == "stone").unwrap();
            assert!(portal.basis.n[1] > 0.98);
            assert!((portal.basis.origin[0] - 1200.4).abs() < 0.01);
            assert_eq!(plan.material("wall"), Some("brick-running-bond"));
            assert_eq!(plan.material("stone"), Some("limestone-ashlar"));
            for rung in 0..=2 {
                let mut clamp = Clamp::new(&plan, &frame);
                let mut mesh = Sink::default();
                let parts = crate::lod::reduce_plan_to_lod(&plan, &frame, rung);
                assert_eq!(parts.iter().filter(|p| p.kind == "clock" && p.slot == "stone").count(), 3);
                for part in &parts {
                    assert!(plan.material(&part.slot).is_some());
                    emit_part(&mut mesh, part, &mut clamp);
                }
                assert!(mesh.positions.iter().all(|p| p.iter().all(|v| v.is_finite()) && p[1] >= plan.base_y));
                assert!(mesh.positions.iter().any(|p| p[1] > plan.base_y + 32.0));
                assert_eq!(clamp.clamped, 0);
            }
            outline.reverse();
        }
    }
}
