//! Two rules for the whole city, both off by default (off, the plans and their
//! cache key are as before).
//!
//! `--shed-walls`: an industrial shed stops being a smooth box. Metal walls
//! (any archetype's) are painted weathered steel, not bare mirroring metal; a
//! shed (pier sheds, warehouses of the industrial classes) gets a concrete
//! foot, structural bays of about 6.5 m with a downpipe at each line, a tall
//! roll-up door in every third bay, steel-sash windows in the others, and on
//! metal cladding vertical ribs at 0.3 m with sheet joints. Sizes and paint
//! colours INFERRED from the piers' and Dogpatch's sheds as described in the
//! port's historic-district surveys; not measured from a photograph.
//!
//! `--tower-roofs`: a flat downtown-tower roof gets window-washing rails inside
//! the parapet and one cradle carriage, a louvred plant screen, cooling towers
//! and vents (sizes INFERRED). Larger civic and loft blocks get the rails only:
//! roof_plant.rs already gives them plant.

use crate::classify::Classified;
use crate::elevation::{PartArgs, Plan};
use crate::frame::{Edge, Frame};
use crate::js::*;
use std::sync::atomic::{AtomicBool, Ordering};

static SHEDS: AtomicBool = AtomicBool::new(false);
static ROOFS: AtomicBool = AtomicBool::new(false);

/// `--shed-walls`.
pub fn set_sheds(on: bool) {
    SHEDS.store(on, Ordering::Relaxed);
}

/// `--tower-roofs`.
pub fn set_roofs(on: bool) {
    ROOFS.store(on, Ordering::Relaxed);
}

/// Which finishes this process applies to the next kit build.
pub fn enabled() -> (bool, bool) {
    (SHEDS.load(Ordering::Relaxed), ROOFS.load(Ordering::Relaxed))
}

/// The tag in the kit tile cache key (empty off).
pub fn cache_tag() -> String {
    let mut t = Vec::new();
    if SHEDS.load(Ordering::Relaxed) {
        t.push("shed-walls-v1");
    }
    if ROOFS.load(Ordering::Relaxed) {
        t.push("tower-roofs-v1");
    }
    t.join("+")
}

/// Bay pitch aimed at, metres.
const BAY_M: f64 = 6.5;
/// Rib pitch on metal cladding, metres.
const RIB_M: f64 = 0.3;
const FOOT_M: f64 = 1.2;

/// Weathered paint on steel cladding: grey, off-white, red oxide, grey-green, blue-grey.
const PAINTS: [&str; 5] = ["painted-white@8a9094", "painted-white@b9b6ac", "painted-white@84503f", "painted-white@6f7a6c", "painted-white@687887"];

fn metal(name: &str) -> bool {
    name == "corrugated-metal" || name == "standing-seam-metal"
}

/// Before the plan: a metal wall takes its building's paint. Returns whether it did.
pub fn paint(spec: &mut J, seed: u32) -> bool {
    if !SHEDS.load(Ordering::Relaxed) {
        return false;
    }
    let Some(materials) = spec.get_mut("materials").and_then(|m| m.as_object_mut()) else { return false };
    let paint = PAINTS[(seed as usize / 7) % PAINTS.len()];
    let mut did = false;
    for slot in ["wall", "parapet", "spandrel"] {
        if materials.get(slot).and_then(|v| v.as_str()).is_some_and(metal) {
            materials.insert(slot.into(), paint.into());
            did = true;
        }
    }
    did
}

/// After the plan: the shed's bays and the tower's roof. `clad` = the wall was metal.
pub fn add(plan: &mut Plan, frame: &Frame, c: &Classified, clad: bool) {
    if SHEDS.load(Ordering::Relaxed) && c.archetype == crate::classify::INDUSTRIAL_SHED {
        for edge in &frame.edges {
            if !edge.party && edge.length >= 6.0 {
                shed_edge(plan, edge, clad);
            }
        }
    }
    if ROOFS.load(Ordering::Relaxed) {
        roof(plan, frame, c);
    }
}

fn part(edge: &Edge, kind: &str, slot: &str, s: (f64, f64), y: (f64, f64), proud: f64) -> PartArgs {
    let p = proud.min(edge.allowance - 0.01).max(0.02);
    PartArgs::new(kind, slot, s.0, s.1, y.0, y.1, -0.01, p).edge(edge.index).meta(json!({ "part": "shed-wall" }))
}

fn shed_edge(plan: &mut Plan, edge: &Edge, clad: bool) {
    let base = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let (foot, top) = (base, plan.envelope.wall_top + base);
    let h = top - foot;
    if h < 3.0 {
        return;
    }
    // what is already open on this wall: (s0, s1, y0, y1)
    let mut taken: Vec<(f64, f64, f64, f64)> = plan
        .edges
        .iter()
        .filter(|e| e.index == edge.index)
        .flat_map(|e| e.openings.iter().map(|o| (o.s0 - 0.15, o.s1 + 0.15, o.y0 + base, o.y1 + base)))
        .collect();
    let eb = edge.basis;
    let n = (edge.length / BAY_M).round().max(1.0) as usize;
    let bw = edge.length / n as f64;
    let free = |taken: &[(f64, f64, f64, f64)], s0: f64, s1: f64, y0: f64, y1: f64| !taken.iter().any(|t| t.0 < s1 && t.1 > s0 && t.2 < y1 && t.3 > y0);
    for i in 0..n {
        let (a, b) = (i as f64 * bw, (i + 1) as f64 * bw);
        let mid = (a + b) / 2.0;
        if i % 3 == 1 {
            // a roll-up door: leaf, hood, jambs, slats
            let (w, dh) = ((bw - 1.4).min(4.2), (h - 0.8).min(4.5));
            let (s0, s1) = (mid - w / 2.0, mid + w / 2.0);
            if w >= 2.4 && dh >= 2.6 && free(&taken, s0, s1, foot, foot + dh) {
                plan.add_box(&eb, part(edge, "shed-bay", "roller", (s0, s1), (foot, foot + dh), 0.03));
                plan.add_box(&eb, part(edge, "shed-bay", "trim", (s0 - 0.12, s1 + 0.12), (foot + dh, foot + dh + 0.35), 0.14));
                for x in [s0 - 0.12, s1] {
                    plan.add_box(&eb, part(edge, "shed-bay", "trim", (x, x + 0.12), (foot, foot + dh), 0.08));
                }
                let mut y = foot + 0.45;
                while y < foot + dh - 0.1 {
                    plan.add_box(&eb, part(edge, "shed-rib", "trim", (s0, s1), (y, y + 0.03), 0.045));
                    y += 0.45;
                }
                taken.push((s0 - 0.12, s1 + 0.12, foot, foot + dh + 0.35));
            }
        } else {
            // a steel-sash window: glass, its frame, the small lights
            let (w, y0, y1) = ((bw - 1.8).min(3.8), foot + 2.0, foot + (h - 0.6).min(4.8));
            let (s0, s1) = (mid - w / 2.0, mid + w / 2.0);
            if w >= 1.6 && y1 - y0 >= 1.2 && free(&taken, s0, s1, y0, y1) {
                plan.add_box(&eb, part(edge, "shed-bay", "glass", (s0, s1), (y0, y1), 0.025));
                for (s, y) in [((s0 - 0.09, s1 + 0.09), (y0 - 0.09, y0)), ((s0 - 0.09, s1 + 0.09), (y1, y1 + 0.09)), ((s0 - 0.09, s0), (y0, y1)), ((s1, s1 + 0.09), (y0, y1))] {
                    plan.add_box(&eb, part(edge, "shed-bay", "trim", s, y, 0.09));
                }
                let cols = (w / 0.6).round() as usize;
                for k in 1..cols {
                    let x = s0 + w * k as f64 / cols as f64;
                    plan.add_box(&eb, part(edge, "mullion", "trim", (x - 0.02, x + 0.02), (y0, y1), 0.05));
                }
                let mut y = y0 + 0.75;
                while y < y1 - 0.2 {
                    plan.add_box(&eb, part(edge, "transom", "trim", (s0, s1), (y, y + 0.04), 0.05));
                    y += 0.75;
                }
                taken.push((s0 - 0.09, s1 + 0.09, y0 - 0.09, y1 + 0.09));
            }
        }
    }
    // the concrete foot, broken at doors
    let mut cuts: Vec<(f64, f64)> = taken.iter().filter(|t| t.2 < foot + FOOT_M && t.3 > foot).map(|t| (t.0, t.1)).collect();
    cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut at = 0.0;
    for (a, b) in cuts.into_iter().chain([(edge.length, edge.length)]) {
        if a - at > 0.2 {
            plan.add_box(&eb, part(edge, "shed-bay", "base", (at, a.min(edge.length)), (foot, foot + FOOT_M), 0.07));
        }
        at = f64::max(at, b);
    }
    // a downpipe at each bay line
    for i in 0..=n {
        let x = (i as f64 * bw).clamp(0.1, edge.length - 0.1);
        if free(&taken, x - 0.07, x + 0.07, foot + FOOT_M, top - 0.1) {
            plan.add_box(&eb, part(edge, "shed-bay", "trim", (x - 0.07, x + 0.07), (foot, top - 0.1), 0.11));
        }
    }
    if !clad {
        return;
    }
    // ribs, each broken where a window or door takes the wall; then sheet joints
    let mut x = RIB_M / 2.0;
    while x < edge.length - 0.03 {
        let mut spans: Vec<(f64, f64)> = taken.iter().filter(|t| t.0 < x + 0.03 && t.1 > x - 0.03).map(|t| (t.2, t.3)).collect();
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut at = foot + FOOT_M;
        for (a, b) in spans.into_iter().chain([(top - 0.05, top)]) {
            if a - at > 0.15 {
                plan.add_box(&eb, part(edge, "shed-rib", "wall", (x - 0.035, x + 0.035), (at, a.min(top - 0.05)), 0.04));
            }
            at = f64::max(at, b);
        }
        x += RIB_M;
    }
}

fn roof(plan: &mut Plan, frame: &Frame, c: &Classified) {
    let tower = c.archetype == crate::classify::DOWNTOWN_TOWER;
    let block = c.archetype == crate::classify::CIVIC_CONCRETE || c.archetype == crate::classify::SOMA_WAREHOUSE;
    let base = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let deck = plan.envelope.wall_top + base;
    if !(tower || block) || plan.envelope.wall_top < 20.0 || frame.area < 300.0 {
        return;
    }
    let Some(front) = frame.edge_for_role("front") else { return };
    let basis = front.basis;
    let ([ox, oz], [ux, uz], [nx, nz]) = (basis.origin, basis.u, basis.n);
    let depth = frame.polygon.iter().map(|p| -((p.x - ox) * nx + (p.z - oz) * nz)).fold(0.0f64, f64::max);
    let inside = |s: (f64, f64), w: (f64, f64), by: f64| {
        [(s.0, w.0), (s.1, w.0), (s.0, w.1), (s.1, w.1)].iter().all(|&(s, w)| frame.signed_distance(ox + ux * s + nx * w, oz + uz * s + nz * w) < -by)
    };
    plan.materials.entry("roof-steel".into()).or_insert_with(|| "painted-steel-mid".into());
    plan.materials.entry("roof-pale".into()).or_insert_with(|| "painted-steel-light".into());
    plan.envelope.roof_plant_allowance = plan.envelope.roof_plant_allowance.max(4.0);
    let args = |kind: &str, slot: &str, s: (f64, f64), y: (f64, f64), w: (f64, f64)| {
        PartArgs::new(kind, slot, s.0, s.1, deck + y.0, deck + y.1, w.0, w.1).meta(json!({ "part": "tower-roof", "roof": true }))
    };
    // the cradle's two rails, inside every edge
    for edge in &frame.edges {
        if edge.length < 8.0 {
            continue;
        }
        for w in [-1.6, -2.5] {
            let s = (2.6, edge.length - 2.6);
            plan.add_box(&edge.basis, args("bmu-rail", "roof-steel", s, (0.12, 0.24), (w - 0.06, w + 0.06)).edge(edge.index));
        }
    }
    if !tower {
        return;
    }
    let l = front.length;
    // the carriage on the front's rails, its arm reaching to the parapet
    if l >= 12.0 && inside((l * 0.42, l * 0.42 + 2.4), (-2.7, -1.4), 0.3) {
        let s = (l * 0.42, l * 0.42 + 2.4);
        plan.add_box(&basis, args("bmu", "roof-pale", s, (0.24, 1.7), (-2.7, -1.4)));
        plan.add_box(&basis, args("bmu", "roof-steel", (s.0 + 1.0, s.0 + 1.3), (1.7, 2.6), (-2.1, -1.8)));
        plan.add_box(&basis, args("bmu", "roof-pale", (s.0 + 1.0, s.0 + 1.3), (2.4, 2.65), (-1.8, -0.4)));
    }
    // a louvred screen round the plant, where no penthouse stands
    let (s, w) = ((l * 0.22, l * 0.60), (-depth * 0.70, -depth * 0.32));
    let penthouse = plan.parts.iter().any(|p| p.kind == "roof-penthouse" || p.kind == "penthouse");
    if !penthouse && s.1 - s.0 >= 5.0 && w.1 - w.0 >= 4.0 && inside(s, w, 3.0) {
        for (sa, wa) in [((s.0, s.1), (w.1 - 0.12, w.1)), ((s.0, s.1), (w.0, w.0 + 0.12)), ((s.0, s.0 + 0.12), w), ((s.1 - 0.12, s.1), w)] {
            let mut y = 0.3;
            while y < 3.0 {
                plan.add_box(&basis, args("roof-screen", "roof-pale", sa, (y, y + 0.2), wa));
                y += 0.34;
            }
        }
        plan.add_box(&basis, args("roof-screen", "roof-steel", (s.0 + 0.8, s.1 - 0.8), (0.0, 2.4), (w.0 + 0.8, w.1 - 0.8)));
    }
    // cooling towers in a row beside it
    let mut x = l * 0.66;
    let w = (-depth * 0.62, -depth * 0.62 + 2.6);
    for _ in 0..3 {
        if inside((x, x + 2.4), w, 3.0) {
            plan.add_box(&basis, args("cooling-tower", "roof-pale", (x, x + 2.4), (0.0, 2.2), w));
            plan.add_box(&basis, args("cooling-tower", "roof-steel", (x + 0.45, x + 1.95), (2.2, 2.65), (w.0 + 0.55, w.1 - 0.55)));
        }
        x += 3.2;
    }
    // vents
    for k in 0..7u32 {
        let r = |m: u32| (c.seed.wrapping_mul(m).wrapping_add(k * 97) % 1000) as f64 / 1000.0;
        let (s, w) = (l * (0.1 + 0.8 * r(31)), -depth * (0.12 + 0.76 * r(57)));
        if inside((s, s + 0.6), (w, w + 0.6), 2.8) {
            plan.add_box(&basis, args("roof-vent", "roof-steel", (s, s + 0.6), (0.0, 0.7), (w, w + 0.6)));
        }
    }
}
