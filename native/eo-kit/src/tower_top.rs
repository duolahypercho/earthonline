//! (`--tower-records`) A tower does not end flat: the top of its height is
//! taken by one of a few general forms, the record's `crown` line for a listed
//! tower, by age and seed for the rest. The parts are rings along the
//! footprint's own edges, kind `roof-crown`, so every distance keeps the same
//! outline. Heights of the forms INFERRED from photographs of downtown.

use crate::elevation::{PartArgs, Plan};
use crate::frame::Frame;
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

/// The form's rings above the shaft's parapet, `top` metres of them.
pub fn add(plan: &mut Plan, frame: &Frame, form: Top, top: f64) {
    let base = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let from = plan.envelope.roof_top + base;
    let shortest = frame.width.min(frame.depth);
    let limit = (shortest / 2.0 - 2.0).max(0.5);
    // (inset from the face, foot and head as shares of the form's height, ends left open)
    let tiers: &[(f64, f64, f64, f64)] = match form {
        Top::Flat => &[(2.5, 0.0, 1.0, 0.0)],
        Top::Screen => &[(3.0, 0.0, 1.0, 0.0)],
        Top::Notch => &[(0.3, 0.0, 1.0, 3.5)],
        Top::Steps => &[(1.5, 0.0, 0.45, 0.0), (3.8, 0.45, 0.75, 0.0), (6.2, 0.75, 1.0, 0.0)],
        Top::Pyramid => &[(0.6, 0.0, 0.2, 0.0), (2.4, 0.2, 0.4, 0.0), (4.2, 0.4, 0.6, 0.0), (6.0, 0.6, 0.8, 0.0), (7.8, 0.8, 1.0, 0.0)],
    };
    plan.envelope.roof_plant_allowance = plan.envelope.roof_plant_allowance.max(top + 1.0);
    for &(inset, a, b, open) in tiers {
        let d = inset.min(limit);
        for edge in &frame.edges {
            let end = d.max(open).min(edge.length * 0.3);
            if edge.length - 2.0 * end < 1.0 {
                continue;
            }
            let args = PartArgs::new("roof-crown", "parapet", end, edge.length - end, from + top * a, from + top * b, -d - 0.5, -d)
                .edge(edge.index)
                .meta(json!({ "part": "tower-top", "roof": true }));
            plan.add_box(&edge.basis, args);
        }
    }
}
