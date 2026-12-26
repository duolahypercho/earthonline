//! `--facade-orders` (off by default; off, the plans and their cache key are as
//! before): a block that drew as a clean box with one window grid gets the
//! parts its age would have given it, by the record's year built (the
//! archetype's where the record has none) and its own storeys.
//!
//! - Before 1946, three storeys or more (the city's apartment, hotel, loft and
//!   civic blocks): a stone base of rusticated piers between the ground floor's
//!   openings, a belt course over it, piers up the corners, a band under the
//!   top storey so it reads as an attic, and a cornice where the plan has none.
//! - 1955 to 1990, five storeys or more: a precast slab edge at every floor, the
//!   second material of the period's frames.
//! - 1955 to 1990, 22 m or taller, and towers of those years: a mechanical
//!   penthouse set back from the parapet, where the plan has none.
//!
//! References: SF Planning's Historic Context Statements for Van Ness Avenue
//! and the Tenderloin (base, shaft and cornice of the pre-war blocks); sizes
//! INFERRED.
//!
//! Rungs (lod.rs): `order-pier`, `order-course` and the penthouse carry the
//! silhouette and stay through 470 m; `order-joint` (the base's courses) to 65 m.

use crate::classify::Classified;
use crate::elevation::{PartArgs, Plan};
use crate::frame::{Edge, Frame};
use crate::js::*;

static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--facade-orders`.
pub fn set_enabled(on: bool) {
    ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// The tag in the kit tile cache key (empty off).
pub fn cache_tag() -> &'static str {
    if enabled() { "facade-orders-v1" } else { "" }
}

/// The block's period, as far as it changes the parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Era {
    PreWar,
    Frame,
    Other,
}

/// By the record's year, else by what the archetype stands for in the city.
pub fn era(archetype: &str, year_built: f64) -> Era {
    if year_built > 1800.0 {
        return if year_built < 1946.0 {
            Era::PreWar
        } else if (1955.0..=1990.0).contains(&year_built) {
            Era::Frame
        } else {
            Era::Other
        };
    }
    match archetype {
        crate::classify::BAY_WINDOW_APARTMENT | crate::classify::SOMA_WAREHOUSE => Era::PreWar,
        _ => Era::Other,
    }
}

const PIER_M: f64 = 0.55;

/// Add the block's orders to its finished plan.
pub fn add(plan: &mut Plan, frame: &Frame, c: &Classified) {
    let dressed = [
        crate::classify::BAY_WINDOW_APARTMENT,
        crate::classify::CIVIC_CONCRETE,
        crate::classify::RETAIL_STRIP,
        crate::classify::SOMA_WAREHOUSE,
    ]
    .contains(&c.archetype);
    let tower = c.archetype == crate::classify::DOWNTOWN_TOWER;
    if !dressed && !tower {
        return;
    }
    let era = era(c.archetype, c.year_built);
    let base_y = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let storeys: Vec<(f64, f64)> = plan.storeys.iter().map(|s| (s.y0 + base_y, s.y1 + base_y)).collect();
    let wall_top = plan.envelope.wall_top + base_y;
    let n = storeys.len();
    if era == Era::Frame && plan.envelope.wall_top >= 22.0 {
        penthouse(plan, frame, wall_top);
    }
    if tower || n < 3 {
        return;
    }
    let mut edges: Vec<&Edge> = Vec::new();
    edges.extend(frame.edge_for_role("front"));
    edges.extend(frame.edges_for_role("front-secondary"));
    for edge in edges {
        if edge.party || edge.length < 4.0 {
            continue;
        }
        let Some(rec) = plan.edges.iter().position(|e| e.index == edge.index) else { continue };
        let openings: Vec<(f64, f64, f64, f64)> = plan.edges[rec].openings.iter().map(|o| (o.s0, o.s1, o.y0, o.y1)).collect();
        match era {
            Era::PreWar => pre_war(plan, edge, &openings, &storeys, wall_top),
            Era::Frame if n >= 5 => slab_edges(plan, edge, &openings, &storeys),
            _ => {}
        }
    }
}

fn part(edge: &Edge, kind: &str, slot: &str, s: (f64, f64), y: (f64, f64), w: (f64, f64)) -> PartArgs {
    PartArgs::new(kind, slot, s.0, s.1, y.0, y.1, w.0, w.1).edge(edge.index).meta(json!({ "part": "facade-order" }))
}

/// The stretches of `[0, length]` no opening between `y0` and `y1` takes.
fn solid(openings: &[(f64, f64, f64, f64)], length: f64, y0: f64, y1: f64) -> Vec<(f64, f64)> {
    let mut taken: Vec<(f64, f64)> = openings.iter().filter(|o| o.2 < y1 && o.3 > y0).map(|o| (o.0 - 0.06, o.1 + 0.06)).collect();
    taken.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut at, mut free) = (0.0, Vec::new());
    for (a, b) in taken {
        if a - at > 0.2 {
            free.push((at, a));
        }
        at = f64::max(at, b);
    }
    if length - at > 0.2 {
        free.push((at, length));
    }
    free
}

fn pre_war(plan: &mut Plan, edge: &Edge, openings: &[(f64, f64, f64, f64)], storeys: &[(f64, f64)], wall_top: f64) {
    let n = storeys.len();
    let (ground_foot, ground_top) = storeys[0];
    let proud = |p: f64| p.min(edge.allowance - 0.02).max(0.04);
    let len = edge.length;
    let eb = edge.basis;
    // the stone base: piers between the ground floor's openings, joints cut across them
    let p = proud(0.09);
    for (a, b) in solid(openings, len, ground_foot + 0.3, ground_top - 0.4) {
        let mut y = ground_foot;
        while y < ground_top - 0.3 {
            let top = (y + 0.46).min(ground_top - 0.1);
            plan.add_box(&eb, part(edge, "order-pier", "base", (a, b), (y, top - 0.035), (-0.01, p)));
            plan.add_box(&eb, part(edge, "order-joint", "base", (a, b), (top - 0.035, top), (-0.01, p - 0.03)));
            y = top;
        }
    }
    // the belt course over the base, the attic's sill band under the top storey
    plan.add_box(&eb, part(edge, "order-course", "trim", (0.0, len), (ground_top - 0.10, ground_top + 0.20), (-0.01, proud(0.20))));
    let attic = storeys[n - 1].0;
    plan.add_box(&eb, part(edge, "order-course", "trim", (0.0, len), (attic - 0.14, attic + 0.10), (-0.01, proud(0.16))));
    // corner piers up the shaft, where no window comes to the corner
    for (a, b) in [(0.0, PIER_M), (len - PIER_M, len)] {
        if !openings.iter().any(|o| o.0 < b + 0.04 && o.1 > a - 0.04 && o.3 > ground_top + 0.3) {
            plan.add_box(&eb, part(edge, "order-pier", "trim", (a, b), (ground_top + 0.20, wall_top - 0.5), (-0.01, proud(0.09))));
        }
    }
    // a cornice where the archetype drew none on this edge
    let has_cornice = plan.parts.iter().any(|q| q.kind == "cornice" && q.edge == Some(edge.index));
    if !has_cornice {
        for (lo, hi, out) in [(-0.62, -0.38, 0.14), (-0.38, -0.16, 0.30), (-0.16, 0.02, 0.45)] {
            plan.add_box(&eb, part(edge, "order-course", "trim", (0.0, len), (wall_top + lo, wall_top + hi), (-0.01, proud(out))));
        }
    }
}

fn slab_edges(plan: &mut Plan, edge: &Edge, openings: &[(f64, f64, f64, f64)], storeys: &[(f64, f64)]) {
    let p = 0.09f64.min(edge.allowance - 0.02).max(0.04);
    plan.materials.entry("slab-edge".into()).or_insert_with(|| "concrete-precast".into());
    for &(floor, _) in storeys.iter().skip(1) {
        let (y0, y1) = (floor - 0.20, floor + 0.14);
        // glass carried past the floor (a ribbon or curtain wall) keeps its own spandrel
        if openings.iter().any(|o| o.2 < y1 - 0.02 && o.3 > y0 + 0.02) {
            continue;
        }
        plan.add_box(&edge.basis, part(edge, "order-course", "slab-edge", (0.0, edge.length), (y0, y1), (-0.01, p)));
    }
}

/// A mechanical penthouse over the middle of the roof, set back from every side.
fn penthouse(plan: &mut Plan, frame: &Frame, wall_top: f64) {
    if plan.parts.iter().any(|p| p.kind == "roof-penthouse") {
        return;
    }
    let Some(front) = frame.edge_for_role("front") else { return };
    let basis = front.basis;
    let ([ox, oz], [ux, uz], [nx, nz]) = (basis.origin, basis.u, basis.n);
    let depth = frame.polygon.iter().map(|p| -((p.x - ox) * nx + (p.z - oz) * nz)).fold(0.0f64, f64::max);
    let l = front.length;
    let (s0, s1, w0, w1) = (l * 0.24, l * 0.70, -depth * 0.70, -depth * 0.30);
    if s1 - s0 < 3.0 || w1 - w0 < 3.0 {
        return;
    }
    let inside = [(s0, w0), (s1, w0), (s0, w1), (s1, w1)].iter().all(|&(s, w)| frame.signed_distance(ox + ux * s + nx * w, oz + uz * s + nz * w) < -1.5);
    if !inside {
        return;
    }
    plan.envelope.roof_plant_allowance = plan.envelope.roof_plant_allowance.max(4.0);
    plan.materials.entry("penthouse".into()).or_insert_with(|| "painted-concrete".into());
    let meta = json!({ "part": "facade-order", "roof": true });
    plan.add_box(&basis, PartArgs::new("roof-penthouse", "penthouse", s0, s1, wall_top - 0.4, wall_top + 3.2, w0, w1).meta(meta.clone()).shadow(true));
    plan.add_box(&basis, PartArgs::new("roof-penthouse", "penthouse", s0 - 0.12, s1 + 0.12, wall_top + 3.2, wall_top + 3.45, w0 - 0.12, w1 + 0.12).meta(meta).shadow(true));
}
