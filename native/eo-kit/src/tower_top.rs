//! (`--tower-records`) A tower does not end flat: the top of its height is
//! taken by one of a few general forms, the record's `crown` line for a listed
//! tower, by age and seed for the rest. The parts are rings along the
//! footprint's own edges, kind `roof-crown`, so every distance keeps the same
//! outline. Heights of the forms INFERRED from photographs of downtown.

use crate::elevation::{Part, PartArgs, Plan};
use crate::frame::{Frame, P2};
use crate::js::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Top {
    Flat,
    Screen,
    Steps,
    Notch,
    Pyramid,
}

impl Top {
    pub fn parse(s: &str) -> Option<Top> {
        Some(match s {
            "flat" => Top::Flat,
            "screen" => Top::Screen,
            "steps" => Top::Steps,
            "notch" => Top::Notch,
            "pyramid" => Top::Pyramid,
            _ => return None,
        })
    }

    /// The form of an unlisted tower: by the year it was built and `roll` (0..1).
    pub fn unlisted(year: f64, roll: f64) -> Top {
        let shares: [(Top, f64); 4] = if year > 0.0 && year < 1945.0 {
            [(Top::Steps, 0.45), (Top::Flat, 0.30), (Top::Pyramid, 0.15), (Top::Screen, 0.10)]
        } else if year >= 1985.0 {
            [(Top::Screen, 0.35), (Top::Steps, 0.30), (Top::Notch, 0.25), (Top::Pyramid, 0.10)]
        } else {
            [(Top::Screen, 0.55), (Top::Flat, 0.25), (Top::Notch, 0.15), (Top::Steps, 0.05)]
        };
        let mut at = roll;
        for (t, w) in shares {
            at -= w;
            if at < 0.0 {
                return t;
            }
        }
        shares[0].0
    }

    /// How much of a `height` metre tower the form takes, metres.
    pub fn height(self, height: f64) -> f64 {
        match self {
            Top::Flat => 2.0,
            Top::Screen => 5.0,
            Top::Notch => (height * 0.06).clamp(4.0, 9.0),
            Top::Steps => (height * 0.12).clamp(6.0, 18.0),
            Top::Pyramid => (height * 0.14).clamp(7.0, 28.0),
        }
    }
}

/// Whether a part is a tower's top: every far layer keeps these as geometry.
pub fn is_top(part: &Part) -> bool {
    part.meta.get("part").and_then(|v| v.as_str()) == Some("tower-top")
}

fn area(p: &[P2]) -> f64 {
    (0..p.len()).map(|i| p[i].x * p[(i + 1) % p.len()].z - p[(i + 1) % p.len()].x * p[i].z).sum::<f64>() / 2.0
}

/// The footprint moved `d` metres in from every face; none where it closes up.
fn inset(frame: &Frame, d: f64) -> Option<Vec<P2>> {
    let p = &frame.polygon;
    let n = p.len();
    if n < 3 {
        return None;
    }
    let turn = area(p).signum();
    let inward = |a: P2, b: P2| {
        let (x, z) = (b.x - a.x, b.z - a.z);
        let l = x.hypot(z).max(1e-9);
        (-z / l * turn, x / l * turn)
    };
    let out: Vec<P2> = (0..n)
        .map(|i| {
            let (a, b) = (inward(p[(i + n - 1) % n], p[i]), inward(p[i], p[(i + 1) % n]));
            let k = d / (1.0 + a.0 * b.0 + a.1 * b.1).max(0.34);
            P2 { x: p[i].x + (a.0 + b.0) * k, z: p[i].z + (a.1 + b.1) * k }
        })
        .collect();
    let kept = area(&out) * turn > 20.0 && out.iter().all(|q| frame.signed_distance(q.x, q.z) < -0.4 * d);
    kept.then_some(out)
}

/// The footprint with each corner cut `c` metres back along both faces.
fn chamfer(p: &[P2], c: f64) -> Vec<P2> {
    let n = p.len();
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        let (a, v, b) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
        let (l1, l2) = ((v.x - a.x).hypot(v.z - a.z), (b.x - v.x).hypot(b.z - v.z));
        let straight = ((v.x - a.x) * (b.x - v.x) + (v.z - a.z) * (b.z - v.z)) / (l1 * l2).max(1e-9) > 0.85;
        let cut = c.min(0.3 * l1).min(0.3 * l2);
        if straight || cut < 0.5 {
            out.push(v);
        } else {
            out.push(P2 { x: v.x + (a.x - v.x) / l1 * cut, z: v.z + (a.z - v.z) / l1 * cut });
            out.push(P2 { x: v.x + (b.x - v.x) / l2 * cut, z: v.z + (b.z - v.z) / l2 * cut });
        }
    }
    out
}

fn solid(plan: &mut Plan, slot: &str, points: Vec<P2>, y0: f64, y1: f64) {
    let args = PartArgs { kind: "roof-crown".into(), slot: slot.into(), points, y0, y1, side_faces: Some(true), meta: Some(json!({ "part": "tower-top", "roof": true })), ..Default::default() };
    plan.add_prism(args);
}

/// The form over the shaft, `top` metres above its parapet. Every tier is closed
/// by a deck, so nothing is hollow from above.
pub fn add(plan: &mut Plan, frame: &Frame, form: Top, top: f64) {
    let base = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let deck = plan.envelope.wall_top + base;
    let from = plan.envelope.roof_top + base;
    plan.envelope.roof_plant_allowance = plan.envelope.roof_plant_allowance.max(top + 1.0);
    let limit = (frame.width.min(frame.depth) / 2.0 - 2.0).max(0.5);
    // (inset from the face, head as a share of the form's height)
    let tiers: &[(f64, f64)] = match form {
        Top::Flat | Top::Screen | Top::Notch => &[],
        Top::Steps => &[(1.5, 0.45), (3.8, 0.75), (6.2, 1.0)],
        Top::Pyramid => &[(0.6, 0.2), (2.4, 0.4), (4.2, 0.6), (6.0, 0.8), (7.8, 1.0)],
    };
    let mut foot = deck;
    for &(d, head) in tiers {
        let Some(points) = inset(frame, d.min(limit)) else { break };
        let y = from + top * head;
        solid(plan, "parapet", points.clone(), foot, y);
        solid(plan, "roof", points, y, y + 0.1);
        foot = y;
    }
    match form {
        Top::Notch => {
            let points = chamfer(&inset(frame, 0.3).unwrap_or_else(|| frame.polygon.clone()), 4.0);
            solid(plan, "parapet", points.clone(), deck, from + top);
            solid(plan, "roof", points, from + top, from + top + 0.1);
        }
        Top::Flat | Top::Screen => {
            // a screen round the roof's deck, and the plant inside it
            let d: f64 = if form == Top::Flat { 2.5 } else { 3.0 };
            let d = d.min(limit);
            for edge in &frame.edges {
                let end = d.min(edge.length * 0.3);
                if edge.length - 2.0 * end >= 1.0 {
                    let args = PartArgs::new("roof-crown", "parapet", end, edge.length - end, deck, from + top, -d - 0.4, -d)
                        .edge(edge.index)
                        .meta(json!({ "part": "tower-top", "roof": true }));
                    plan.add_box(&edge.basis, args);
                }
            }
            if let Some(points) = inset(frame, (d + 3.0).min(limit)) {
                solid(plan, "roof", points, deck, from + top * 0.6);
            }
        }
        _ => {}
    }
}
