//! `parking-structure` (`--garage-structures`, parking plan stage P8): an
//! open-deck multi-storey garage. Every deck edge is a row of open bays
//! between concrete columns, a spandrel (the deck's guard) below each opening
//! and the next deck's slab edge above it, with nothing in the opening, so
//! the decks, their columns and what stands on them show through. Ground
//! bays at the mapped entrances (`garages::Garage::entrances`) open full
//! height for the cars. Inside: a concrete slab at every deck and a column
//! grid; on top, an open roof deck behind a guard-high parapet.
//!
//! Dimensions: the decks at the surveyed floor-to-floor and the columns at
//! three surveyed stall spacings (`garages::Registry`); the guard, the slab
//! edge, the column and the slab below are this archetype's own values
//! (a building, not a street: the street standards table does not cover
//! them), set against the reference concept of 833 Mission Street.

use crate::classify::Classified;
use crate::elevation::{PartArgs, Plan};
use crate::frame::{Basis, Frame, DEFAULT_PROJECTION_ALLOWANCE, P2};
use crate::js::*;

pub const PARKING_STRUCTURE_VERSION: u32 = 5;
/// The deck's guard: the spandrel under each opening (the building code's 42 in guard).
const GUARD_M: f64 = 1.07;
/// The next deck's slab and beam edge over each opening.
pub const SLAB_EDGE_M: f64 = 0.6;
/// (`--garage-ceiling`) The soffit's finish under each slab, the ramps and the roof: a skin this
/// thick in its own concrete (painted where surveyed), so the deck's worn floor is not drawn
/// upside down over the storey under it.
pub const SOFFIT_SKIN_M: f64 = 0.005;
/// A column, square.
pub const COLUMN_M: f64 = 0.6;
/// A deck slab's thickness under its floor.
pub const SLAB_M: f64 = 0.3;
const WALL_THICKNESS_M: f64 = 0.3;
/// The low wall along a ramp strip's sides, and between the strip and the outside wall.
const GUARD_THICKNESS_M: f64 = 0.2;
/// (`--garage-lights`) A deck's luminaire: a 4 ft linear LED fixture, surface-mounted on the
/// soffit along the drive aisles, its lens face down. INFERRED (a common garage fixture).
pub const LUMINAIRE_LEN_M: f64 = 1.22;
pub const LUMINAIRE_W_M: f64 = 0.15;
const LUMINAIRE_HOUSING_M: f64 = 0.08;
const LUMINAIRE_LENS_M: f64 = 0.01;

/// One edge's bays at the column spacing: a portal in each bay holding an entrance's station
/// (on the ground, or the deck `site` gives its bay), and on a hillside (`site`'s ground over a
/// bay) each open bay's sill raised to the ground outside (`elevation` closes one with too
/// little opening left).
fn bays_for(edge: usize, length: f64, spacing: f64, portals: &[f64], site: Option<&crate::garages::Site>, decks: usize, deck_h: f64) -> J {
    let n = (length / spacing).round().max(1.0) as usize;
    let w = length / n as f64;
    let bays: Vec<J> = (0..n)
        .map(|i| {
            let (s0, s1) = (i as f64 * w, (i + 1) as f64 * w);
            let mut storeys = Map::new();
            let at = portals.iter().any(|&s| s >= s0 && s < s1).then(|| site.and_then(|t| t.portal_decks.get(&(edge, i)).copied()).unwrap_or((0, None)));
            let portal = at.map(|a| a.0);
            if let Some(g) = site.and_then(|t| t.bay_grade.get(&(edge, i))) {
                for k in 0..decks {
                    let sill = g - k as f64 * deck_h;
                    if sill > GUARD_M && portal != Some(k) {
                        storeys.insert(k.to_string(), json!({ "window": "open", "groundSill": sill }));
                    }
                }
            }
            if let Some(k) = portal {
                storeys.insert(k.to_string(), json!("portal"));
            }
            // an upper deck's portal over a street below it: the storey under it opens from the
            // street up to the deck, no band between (the throat its apron rises through)
            if let Some((k, Some(sill))) = at.filter(|a| a.0 > 0) {
                storeys.insert((k - 1).to_string(), json!({ "window": "portal", "groundSill": sill, "portalHeadClear": 0.0 }));
            }
            if storeys.is_empty() { json!({ "width": w }) } else { json!({ "width": w, "storeys": storeys }) }
        })
        .collect();
    J::Array(bays)
}

pub fn spec(c: &Classified, frame: &Frame) -> J {
    let reg = crate::garages::registry();
    let spacing = reg.map(|r| r.column_spacing).unwrap_or(f64::NAN);
    let decks = c.storeys.max(1.0) as usize;
    let deck_h = c.height / decks as f64;
    let key = c.record_id.trim_start_matches("sf-building-");
    let entrances: Vec<[f64; 2]> = crate::garages::garage(key).map(|g| g.entrances.clone()).unwrap_or_default();
    // (the street side's asks: `plan_kit_building` plans with them; every other plan, without)
    let site = crate::garages::site(key);
    let open_spec = json!({ "pier": COLUMN_M, "spandrelHeight": GUARD_M, "headClear": SLAB_EDGE_M, "portalHeadClear": SLAB_M });
    let mut by_edge = Map::new();
    let mut portals_total = 0;
    for e in &frame.edges {
        // an entrance belongs to the edge it lies nearest, at its station along it
        let portals: Vec<f64> = entrances
            .iter()
            .filter_map(|p| {
                let (dx, dz) = (p[0] - e.basis.origin[0], p[1] - e.basis.origin[1]);
                let s = dx * e.basis.u[0] + dz * e.basis.u[1];
                let w = dx * e.basis.n[0] + dz * e.basis.n[1];
                let nearest = frame.edges.iter().map(|f| {
                    let (fx, fz) = (p[0] - f.basis.origin[0], p[1] - f.basis.origin[1]);
                    let fs = (fx * f.basis.u[0] + fz * f.basis.u[1]).clamp(0.0, f.length);
                    let (qx, qz) = (f.basis.origin[0] + f.basis.u[0] * fs, f.basis.origin[1] + f.basis.u[1] * fs);
                    (p[0] - qx).hypot(p[1] - qz)
                }).fold(f64::MAX, f64::min);
                let here = {
                    let cs = s.clamp(0.0, e.length);
                    let (qx, qz) = (e.basis.origin[0] + e.basis.u[0] * cs, e.basis.origin[1] + e.basis.u[1] * cs);
                    (p[0] - qx).hypot(p[1] - qz)
                };
                let _ = w;
                (here <= nearest + 1e-9 && (0.0..=e.length).contains(&s)).then_some(s)
            })
            .collect();
        portals_total += portals.len();
        if spacing.is_finite() && e.length > 1.0 {
            by_edge.insert(e.index.to_string(), json!({ "window": "open", "ground": "open", "bays": bays_for(e.index, e.length, spacing, &portals, site.as_ref(), decks, deck_h), "endPier": 0.0, "openSpec": open_spec }));
        }
    }
    let elevation = json!({ "window": "open", "ground": "open", "bays": { "count": 1 }, "openSpec": open_spec });
    let storeys_j: Vec<J> = (0..decks).map(|_| json!({ "height": deck_h, "use": "parking" })).collect();
    let mut out = json!({
        "id": format!("sf-archetype-{}", c.seed),
        "seed": c.seed,
        "height": c.height,
        "storeys": storeys_j,
        "wallThickness": WALL_THICKNESS_M,
        "parapet": { "height": GUARD_M, "thickness": 0.2 },
        "coping": { "height": 0.08, "overhang": 0.02 },
        "materials": {
            "wall": "concrete-precast",
            "parapet": "concrete-precast",
            "spandrel": "concrete-precast",
            "coping": "cast-stone",
            "trim": "concrete-precast",
            "base": "concrete-precast",
            // (`--garage-deck-finish`) the roof deck and the decks under it in bare cast-in-place
            // concrete; without it, the roof membrane
            "roof": if crate::garages::deck_finish() { "deck-concrete" } else { "membrane-roof" },
            "deck": if crate::garages::deck_finish() { "deck-concrete" } else { "membrane-roof" },
            "column": "concrete-precast",
            "luminaire": "painted-steel-light",
            "lens": "lamp-lens",
        },
        "elevations": {
            "front": elevation.clone(),
            "front-secondary": elevation.clone(),
            "left": elevation.clone(),
            "right": elevation.clone(),
            "back": elevation.clone(),
            "default": elevation,
            "byEdge": by_edge,
        },
        "openSpec": open_spec,
        "roof": { "slab": SLAB_M },
        "archetype": {
            "kind": "parking-structure",
            "version": PARKING_STRUCTURE_VERSION,
            "decks": decks,
            "deckHeight": deck_h,
            "columnSpacing": spacing,
            "moduleWidth": reg.map(|r| r.module_width).unwrap_or(f64::NAN),
            "rampWidth": reg.map(|r| r.aisle_width).unwrap_or(f64::NAN),
            "portals": portals_total,
            // (`--garage-cores`) its stair and elevator cores, the lift cores a source counts
            // (else one from three storeys up)
            "cores": crate::garages::cores(),
            "liftCores": crate::garages::survey(key).and_then(|s| s.lift_cores).unwrap_or(if decks >= LIFT_MIN_STOREYS { 1 } else { 0 }),
            // (`--garage-ceiling`) each storey's ceiling as built (eo-render `garage_ceiling`)
            "ceiling": crate::garages::ceiling(),
        },
    });
    if crate::garages::ceiling() {
        if let Some(m) = out.get_mut("materials").and_then(|m| m.as_object_mut()) {
            // the soffit and the beams: painted where photographed (833 Mission St: white), else
            // the columns' bare concrete; the services under it in their own names (a paint after
            // `@`), so the collision world can leave them out (eo-app `garage_decks`)
            let concrete = if crate::garages::survey(key).is_some_and(|s| s.ceiling_painted) { "painted-concrete" } else { "concrete-precast" };
            for (slot, name) in [
                ("soffit", concrete),
                ("beam", concrete),
                ("pipe", "painted-white@ececec"),
                ("pipe-grey", "painted-steel-light@ffffff"),
                ("conduit", "painted-steel-light@f2f2f2"),
                ("hanger", "painted-steel-light@e2e2e2"),
                // (BP-01C column MEP downspouts & fire standpipes, INFERRED)
                ("fire-pipe", "painted-white@9a2622"),
                ("drain-pipe", "painted-steel-mid@4e5358"),
            ] {
                m.insert(slot.into(), json!(name));
            }
        }
    }
    if crate::garages::deck_finish() {
        if let Some(m) = out.get_mut("materials").and_then(|m| m.as_object_mut()) {
            // (BP-06C precast concrete wheel stops, INFERRED)
            m.insert("wheel-stop".into(), json!("painted-concrete@bcb8b0"));
        }
    }
    if crate::garages::cores() {
        if let Some(m) = out.get_mut("materials").and_then(|m| m.as_object_mut()) {
            for (slot, name) in [
                ("core-wall", "painted-block"),
                ("core-face", "painted-block"),
                ("core-door", "painted-steel-mid"),
                ("lift-door", "painted-steel-light@e4e8ec"),
                ("lift-trim", "painted-steel@484d52"),
                // (the lift lobbies, per BP-06C & BP-01C: raised concrete apron w/ safety-yellow curb,
                // weathered teal sign plate, green stair EXIT sign, domed 6" pipe bollards w/ bolted
                // base plates & reflective white collar bands, spun brushed-stainless Ø500x900 mm bin)
                ("lobby-apron", "painted-concrete@c2bfb8"),
                ("lobby-curb", "painted-white@d8a822"),
                ("bollard", "painted-steel-light"),
                ("bollard-plate", "painted-steel@484d52"),
                ("bollard-band", "painted-white@f4f6f8"),
                ("lobby-sign", "painted-white@22555a"),
                ("exit-sign", "painted-white@226c3a"),
                ("bin", "painted-steel-light@e8ecf0"),
                ("bin-plinth", "painted-steel@2a2d30"),
                ("bin-throat", "painted-steel@16181a"),
                ("canopy", "painted-white"),
                ("canopy-post", "painted-steel-light"),
            ] {
                m.insert(slot.into(), json!(name));
            }
        }
        // the cores' headhouses rise over the roof as its plant does (the mesh's roof clamp)
        if let Some(r) = out.get_mut("roof").and_then(|r| r.as_object_mut()) {
            r.insert("plantAllowance".into(), json!(LIFT_HEAD_M + 0.5));
        }
    }
    out
}

fn inside(p: [f64; 2], poly: &[crate::frame::P2]) -> bool {
    let mut c = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (&poly[i], &poly[j]);
        if (a.z > p[1]) != (b.z > p[1]) && p[0] < (b.x - a.x) * (p[1] - a.z) / (b.z - a.z) + a.x {
            c = !c;
        }
        j = i;
    }
    c
}

fn edge_distance(p: [f64; 2], poly: &[crate::frame::P2]) -> f64 {
    let mut best = f64::MAX;
    for i in 0..poly.len() {
        let (a, b) = (&poly[i], &poly[(i + 1) % poly.len()]);
        let (dx, dz) = (b.x - a.x, b.z - a.z);
        let l2 = dx * dx + dz * dz;
        let t = if l2 > 0.0 { (((p[0] - a.x) * dx + (p[1] - a.z) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
        best = best.min((p[0] - a.x - dx * t).hypot(p[1] - a.z - dz * t));
    }
    best
}

/// Keep the part of polygon `poly` where `f(p) >= 0` (f affine).
fn clip(poly: &[P2], f: &dyn Fn(&P2) -> f64) -> Vec<P2> {
    let mut out = vec![];
    for i in 0..poly.len() {
        let (a, b) = (&poly[i], &poly[(i + 1) % poly.len()]);
        let (fa, fb) = (f(a), f(b));
        if fa >= 0.0 {
            out.push(*a);
        }
        if (fa >= 0.0) != (fb >= 0.0) {
            let t = fa / (fa - fb);
            out.push(P2 { x: a.x + (b.x - a.x) * t, z: a.z + (b.z - a.z) * t });
        }
    }
    out
}

/// The ramp strip: along one inside wall, `width` wide and `length` long, clear of the
/// ground's portals by a width at both ends, on the longest edge where it fits. In the
/// edge's basis: (edge, s0, s1, w_in, w_out) with w negative inward.
fn ramp_strip(plan: &Plan, frame: &Frame, width: f64, length: f64) -> Option<(usize, f64, f64, f64, f64)> {
    let mut edges: Vec<_> = frame.edges.iter().collect();
    edges.sort_by(|a, b| b.length.total_cmp(&a.length).then(a.index.cmp(&b.index)));
    for e in edges {
        if e.length < length + 2.0 * width {
            continue;
        }
        let (s0, s1) = (width, width + length);
        let w_out = -(WALL_THICKNESS_M + GUARD_THICKNESS_M);
        let w_in = w_out - width;
        let portal_here = plan.edges.iter().filter(|r| r.index == e.index).flat_map(|r| &r.openings).any(|o| o.type_ == "portal" && o.s1 > s0 - width && o.s0 < s1 + width);
        if portal_here {
            continue;
        }
        let at = |s: f64, w: f64| {
            let (x, z) = e.basis.at(s, w);
            [x, z]
        };
        let samples = [(s0, w_in), (s1, w_in), (s0, w_out), (s1, w_out), ((s0 + s1) / 2.0, w_in), ((s0 + s1) / 2.0, w_out)];
        if samples.iter().all(|&(s, w)| inside(at(s, w), &frame.polygon) && edge_distance(at(s, w), &frame.polygon) >= WALL_THICKNESS_M - 1e-6) {
            return Some((e.index, s0, s1, w_in, w_out));
        }
    }
    None
}

pub fn detail(plan: &mut Plan, frame: &Frame, spec: &J) {
    let Some(meta) = spec.get_nn("archetype") else { return };
    let base_y = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let storeys = plan.storeys.clone();
    let tag = |part: &str| json!({ "archetype": "parking-structure", "part": part });
    // The ramps (`garage-ramp-grade`, the user's approved 15 %): one strip, the ramps stacked in it, each
    // rising the same way from a deck at its near end to the next deck at its far end (so each runs a
    // deck's height under the next: a constant headroom of a deck less its slab).
    let grade = eo_data::standards::deviation("garage-ramp-grade").ok();
    let deck_h = meta.num("deckHeight");
    let ramp_width = meta.num("rampWidth");
    let strip = match grade {
        Some(g) if g > 0.0 && storeys.len() >= 2 && deck_h > 0.0 && ramp_width > 0.0 => ramp_strip(plan, frame, ramp_width, deck_h / g),
        _ => None,
    };
    let edge = strip.and_then(|(i, ..)| frame.edges.iter().find(|e| e.index == i)).cloned();
    // (`--garage-ceiling`) the soffit's skin under every slab over a storey, each ramp and the roof
    let skin = meta.at("ceiling").and_then(|v| v.as_bool()).unwrap_or(false);
    // the decks: the ground's slab whole, every deck over it with the ramp strip cut out
    for st in &storeys {
        let top = base_y + st.y0;
        let pieces: Vec<Vec<P2>> = match (&edge, strip) {
            (Some(e), Some((_, s0, s1, w_in, w_out))) if st.index > 0 => {
                let sw = |p: &P2| {
                    let (dx, dz) = (p.x - e.basis.origin[0], p.z - e.basis.origin[1]);
                    (dx * e.basis.u[0] + dz * e.basis.u[1], dx * e.basis.n[0] + dz * e.basis.n[1])
                };
                let band = clip(&clip(&frame.polygon, &|p| sw(p).1 - w_in), &|p| w_out - sw(p).1);
                vec![
                    clip(&frame.polygon, &|p| w_in - sw(p).1),
                    clip(&frame.polygon, &|p| sw(p).1 - w_out),
                    clip(&band, &|p| s0 - sw(p).0),
                    clip(&band, &|p| sw(p).0 - s1),
                ]
            }
            _ => vec![frame.polygon.clone()],
        };
        for piece in pieces.into_iter().filter(|p| p.len() >= 3) {
            if skin && st.index > 0 {
                let a = PartArgs { kind: "soffit".into(), slot: "soffit".into(), points: piece.clone(), y0: top - SLAB_M - SOFFIT_SKIN_M, y1: top - SLAB_M, ..Default::default() };
                // (its storey's ceiling, under deck `slab`: an apron's cut takes it with the slab)
                plan.add_prism(a.meta(json!({ "archetype": "parking-structure", "part": "soffit", "storey": st.index - 1, "slab": st.index })));
            }
            let a = PartArgs { kind: "deck-slab".into(), slot: "deck".into(), points: piece, y0: top - SLAB_M, y1: top, ..Default::default() };
            plan.add_prism(a.meta(json!({ "archetype": "parking-structure", "part": "deck", "storey": st.index })));
        }
    }
    // (the roof's slab over the top storey: the plan's roof, its underside the soffit)
    if let (true, Some(last)) = (skin, storeys.last()) {
        let y = base_y + last.y1 - SLAB_M;
        let a = PartArgs { kind: "soffit".into(), slot: "soffit".into(), points: frame.polygon.clone(), y0: y - SOFFIT_SKIN_M, y1: y, ..Default::default() };
        plan.add_prism(a.meta(json!({ "archetype": "parking-structure", "part": "soffit", "storey": last.index })));
    }
    let mut ramps = 0;
    if let (Some(e), Some((_, s0, s1, w_in, w_out))) = (&edge, strip) {
        for pair in storeys.windows(2) {
            let (y0, y1) = (base_y + pair[0].y0, base_y + pair[1].y0);
            let profile = vec![[s0, y0 - SLAB_M], [s1, y1 - SLAB_M], [s1, y1], [s0, y0]];
            let mut a = PartArgs::profile("ramp", "deck", s0, s1, profile);
            a.w0 = w_in;
            a.w1 = w_out;
            plan.add_plate(&e.basis, a.meta(tag("ramp")));
            if skin {
                let (lo, hi) = (SLAB_M + SOFFIT_SKIN_M, SLAB_M);
                let under = vec![[s0, y0 - lo], [s1, y1 - lo], [s1, y1 - hi], [s0, y0 - hi]];
                let mut a = PartArgs::profile("soffit", "soffit", s0, s1, under);
                a.w0 = w_in;
                a.w1 = w_out;
                plan.add_plate(&e.basis, a.meta(tag("soffit")));
            }
            ramps += 1;
        }
        // guards along the strip's long sides on every deck over the ground
        for st in storeys.iter().filter(|s| s.index > 0) {
            let y = base_y + st.y0;
            for (a, b) in [(w_in - GUARD_THICKNESS_M, w_in), (w_out, w_out + GUARD_THICKNESS_M)] {
                plan.add_box(&e.basis, PartArgs::new("ramp-guard", "wall", s0, s1, y, y + GUARD_M, a, b).meta(tag("ramp-guard")));
            }
        }
    }
    // (`--garage-cores`) the stair and elevator cores, set in the longest wall clear of the ramp
    // strip and the portals; the column grid and the luminaires keep out of them
    let cores = if meta.at("cores").and_then(|v| v.as_bool()).unwrap_or(false) {
        let strip_quad = match (&edge, strip) {
            // (with the ramps' landings: a car comes off a ramp straight along its lane)
            (Some(e), Some((_, s0, s1, w_in, w_out))) => Some(edge_quad(e, s0 - ramp_width * (1.0 + RAMP_LANDING_WIDTHS), s1 + ramp_width * (1.0 + RAMP_LANDING_WIDTHS), w_in - GUARD_THICKNESS_M, w_out + GUARD_THICKNESS_M)),
            _ => None,
        };
        let lifts = meta.at("liftCores").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let placed = place_cores(plan, frame, lifts, strip_quad);
        build_cores(plan, frame, &placed, &storeys, base_y);
        placed
    } else {
        vec![]
    };
    let in_core = |p: [f64; 2], m: f64| cores.iter().any(|c| c.holds(frame, p, m));
    let in_strip = |p: [f64; 2]| match (&edge, strip) {
        (Some(e), Some((_, s0, s1, w_in, w_out))) => {
            let (dx, dz) = (p[0] - e.basis.origin[0], p[1] - e.basis.origin[1]);
            let (s, w) = (dx * e.basis.u[0] + dz * e.basis.u[1], dx * e.basis.n[0] + dz * e.basis.n[1]);
            let m = COLUMN_M + GUARD_THICKNESS_M;
            s > s0 - ramp_width && s < s1 + ramp_width && w > w_in - m && w < w_out + m
        }
        _ => false,
    };
    // the column grid: along the front at the column spacing, across it at the deck module, clear of the ramps
    let (spacing, module) = (meta.num("columnSpacing"), meta.num("moduleWidth"));
    let front = frame.edge_for_role("front").or(frame.edges.first());
    let top = base_y + storeys.last().map(|s| s.y1).unwrap_or(0.0) - SLAB_M;
    if let (Some(front), true) = (front, spacing > 1.0 && module > 1.0 && !storeys.is_empty()) {
        let (u, n) = (front.basis.u, front.basis.n);
        let (mut s0, mut s1, mut w0, mut w1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in &frame.polygon {
            let (dx, dz) = (p.x - front.basis.origin[0], p.z - front.basis.origin[1]);
            let (s, w) = (dx * u[0] + dz * u[1], dx * n[0] + dz * n[1]);
            s0 = s0.min(s);
            s1 = s1.max(s);
            w0 = w0.min(w);
            w1 = w1.max(w);
        }
        let mut w = w0 + module / 2.0;
        while w < w1 {
            let mut s = s0 + spacing;
            while s < s1 {
                let at = [front.basis.origin[0] + u[0] * s + n[0] * w, front.basis.origin[1] + u[1] * s + n[1] * w];
                if inside(at, &frame.polygon) && edge_distance(at, &frame.polygon) > spacing / 2.0 && !in_strip(at) && !in_core(at, COLUMN_M) {
                    let basis = Basis { origin: at, u, n };
                    let h = COLUMN_M / 2.0;
                    plan.add_box(&basis, PartArgs::new("column", "column", -h, h, base_y, top, -h, h).meta(tag("column")));
                }
                s += spacing;
            }
            w += module;
        }
    }
    // (`--garage-lights`) the luminaires: one a column bay along the front, two a deck module
    // across (over each half of it), each halfway between the column lines, on every storey's
    // soffit clear of the ramp strip and the walls; sized so the darkest point between four of
    // them, on the deck under them, has the CBC's least egress light (`garage-egress-illumination`):
    // a Lambertian downlight of peak I0 at height h lights the floor I0 h^2 / d^4, so
    // 4 I0 h^2 / (h^2 + r^2)^2 >= E at the cell's middle, r its half-diagonal.
    let mut lights = J::Null;
    let lux = crate::garages::registry().map(|r| r.egress_lux).filter(|_| crate::garages::lights());
    if let (Some(front), Some(lux), true) = (front, lux, spacing > 1.0 && module > 1.0 && !storeys.is_empty()) {
        let (u, n) = (front.basis.u, front.basis.n);
        let (mut s0, mut s1, mut w0, mut w1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in &frame.polygon {
            let (dx, dz) = (p.x - front.basis.origin[0], p.z - front.basis.origin[1]);
            let (s, w) = (dx * u[0] + dz * u[1], dx * n[0] + dz * n[1]);
            s0 = s0.min(s);
            s1 = s1.max(s);
            w0 = w0.min(w);
            w1 = w1.max(w);
        }
        // over the ramp strip (its guards included) the ceiling is the next ramp's underside,
        // climbing with it (`garage-ramp-grade`) a deck's height over the ramp under it: a
        // luminaire well inside the strip hangs from it at the station of its middle, one by the
        // strip's sides or ends from nothing (None); everywhere else from the deck's whole soffit
        let ceiling = |p: [f64; 2], k: usize| -> Option<f64> {
            let flat = base_y + storeys[k].y1 - SLAB_M;
            let (Some(e), Some((_, a0, a1, w_in, w_out))) = (&edge, strip) else { return Some(flat) };
            let (dx, dz) = (p[0] - e.basis.origin[0], p[1] - e.basis.origin[1]);
            let (s, w) = (dx * e.basis.u[0] + dz * e.basis.u[1], dx * e.basis.n[0] + dz * e.basis.n[1]);
            let m = LUMINAIRE_LEN_M / 2.0 + GUARD_THICKNESS_M;
            if !(s > a0 - m && s < a1 + m && w > w_in - m && w < w_out + m) {
                return Some(flat);
            }
            let core = s > a0 + m && s < a1 - m && w > w_in + LUMINAIRE_W_M && w < w_out - LUMINAIRE_W_M;
            // the ramp over storey k climbs from deck k + 1 (none over the top two storeys' strip)
            let g = grade.unwrap_or(0.0);
            (core && k + 2 < storeys.len()).then(|| base_y + storeys[k + 1].y0 + g * (s - a0) - SLAB_M)
        };
        let (pitch_s, pitch_w) = (spacing, module / 2.0);
        let mut count = 0;
        let mut candela = vec![];
        let mut decks = vec![];
        // the footprint along the front (s) and across it (w), for the deck fill's boxes
        let sw: Vec<[f64; 2]> = frame
            .polygon
            .iter()
            .map(|p| {
                let (dx, dz) = (p.x - front.basis.origin[0], p.z - front.basis.origin[1]);
                [dx * u[0] + dz * u[1], dx * n[0] + dz * n[1]]
            })
            .collect();
        // (cut along the front or across it: whichever takes fewer pieces)
        let across: Vec<[f64; 2]> = sw.iter().map(|p| [p[1], p[0]]).collect();
        let (along_cut, across_cut) = (deck_trapezoids(&sw), deck_trapezoids(&across));
        let (traps, fu, fn_) = if across_cut.len() < along_cut.len() { (across_cut, n, u) } else { (along_cut, u, n) };
        for (k, st) in storeys.iter().enumerate() {
            // (the mount over a deck; over a ramp it is the same: the ramp above runs a deck's
            // height over the one under it)
            let h = st.y1 - SLAB_M - LUMINAIRE_HOUSING_M - LUMINAIRE_LENS_M - st.y0;
            let i0 = candela_for(lux, h, [pitch_s, pitch_w]);
            candela.push(i0);
            let mut lamps = 0;
            let mut w = w0 + pitch_w / 2.0;
            while w < w1 {
                let mut s = s0 + pitch_s;
                while s < s1 {
                    let at = [front.basis.origin[0] + u[0] * s + n[0] * w, front.basis.origin[1] + u[1] * s + n[1] * w];
                    let soffit = ceiling(at, k);
                    if let (Some(soffit), true) = (soffit, inside(at, &frame.polygon) && edge_distance(at, &frame.polygon) > LUMINAIRE_LEN_M && !in_core(at, LUMINAIRE_LEN_M)) {
                        let lens_y = soffit - LUMINAIRE_HOUSING_M - LUMINAIRE_LENS_M;
                        let basis = Basis { origin: at, u, n };
                        let (hl, hw) = (LUMINAIRE_LEN_M / 2.0, LUMINAIRE_W_M / 2.0);
                        let meta = json!({ "archetype": "parking-structure", "part": "luminaire", "storey": st.index, "candela": i0, "mountM": h, "floorY": base_y + st.y0 });
                        plan.add_box(&basis, PartArgs::new("luminaire", "luminaire", -hl, hl, lens_y + LUMINAIRE_LENS_M, soffit, -hw, hw).meta(meta.clone()));
                        plan.add_box(&basis, PartArgs::new("luminaire-lens", "lens", -hl + 0.02, hl - 0.02, lens_y, lens_y + LUMINAIRE_LENS_M, -hw + 0.02, hw - 0.02).meta(meta));
                        count += 1;
                        lamps += 1;
                    }
                    s += pitch_s;
                }
                w += pitch_w;
            }
            // (the deck fill) the storey's deck in trapezoids, lit by its luminaires' flux over it
            if lamps > 0 {
                let area: f64 = traps.iter().map(|t| t.area()).sum();
                let lux = lamps as f64 * std::f64::consts::PI * i0 / area;
                for t in &traps {
                    let (centre, edges, hw) = t.placed(front.basis.origin, fu, fn_);
                    decks.push(json!({ "storey": st.index, "centre": centre, "u": fu, "halfW": hw, "edges": edges, "y": [base_y + st.y0, base_y + st.y1 - SLAB_M], "lux": lux, "lamps": lamps }));
                }
            }
        }
        lights = json!({ "lux": lux, "pitch": [pitch_s, pitch_w], "candela": candela, "count": count, "lensArea": LENS_AREA_M2, "decks": decks });
    }
    let ramp = match (&edge, strip) {
        (Some(e), Some((_, s0, s1, w_in, w_out))) => json!({ "edge": e.index, "s": [s0, s1], "w": [w_in, w_out], "grade": grade, "count": ramps }),
        _ => J::Null,
    };
    let cores_j: Vec<J> = cores.iter().map(|c| json!({ "edge": c.edge, "s": c.s, "w": c.w, "lift": c.lift, "canopy": c.canopy })).collect();
    plan.extra.insert("archetype".into(), json!({ "kind": "parking-structure", "version": meta.at("version"), "decks": meta.at("decks"), "portals": meta.at("portals"), "ramp": ramp, "lights": lights, "cores": cores_j }));
}

/// (`--garage-cores`) The cores' spacing along their wall, at most (on the scaled plan; INFERRED:
/// the aerial photograph of 833 Mission St shows its stair and lift towers about this far apart
/// along its street side).
pub const CORE_SPACING_M: f64 = 60.0;
/// The end cores stand this far in from their wall's ends (INFERRED: a column bay or so).
pub const CORE_END_INSET_M: f64 = 6.0;
/// A stair core along its wall and into the deck, metres (INFERRED: two flights of the CBC's
/// 44 in stair and their landings, inside 0.2 m block walls).
pub const STAIR_CORE_M: [f64; 2] = [6.0, 3.2];
/// A lift core (two cars and a stair beside them), along its wall and into the deck (INFERRED).
pub const LIFT_CORE_M: [f64; 2] = [9.0, 3.6];
/// A core's block walls' thickness (INFERRED: an 8 in block wall).
pub const CORE_WALL_M: f64 = 0.2;
/// A core door's height (a 7 ft door) and widths: a stair door, a lift's (INFERRED).
pub const DOOR_H_M: f64 = 2.13;
pub const STAIR_DOOR_M: f64 = 1.0;
pub const LIFT_DOOR_M: f64 = 1.1;
/// Kept clear of parked cars in front of a core's doors (INFERRED: a door's swing and a path).
pub const DOOR_APRON_M: f64 = 1.5;
/// How far a core rises over the roof deck: a stair's headhouse, a lift's overrun (INFERRED).
pub const STAIR_HEAD_M: f64 = 3.0;
pub const LIFT_HEAD_M: f64 = 4.2;
/// A garage gets a lift core from this many storeys when no source counts them (INFERRED).
pub const LIFT_MIN_STOREYS: usize = 3;
/// A lift core's lobby: kept clear this deep before its face (INFERRED: the photographed lobby's
/// depth to its bollards and a path past them), its bollards along its edge.
pub const LOBBY_DEPTH_M: f64 = 3.0;
/// A bollard: a 6 in steel pipe, 42 in tall, about this far apart (INFERRED from the photograph).
pub const BOLLARD_D_M: f64 = 0.168;
pub const BOLLARD_H_M: f64 = 1.07;
pub const BOLLARD_STEP_M: f64 = 1.5;
/// The lobby sign over the lift doors, its plate's height (its words: eo-render `letter_signs`).
pub const SIGN_H_M: f64 = 0.3;
/// The roof lobby's curved canopy (the aerial photograph's): its radius, its soffit over the roof
/// deck, its slab (INFERRED).
pub const CANOPY_R_M: f64 = 4.0;
pub const CANOPY_Y_M: f64 = 2.9;
pub const CANOPY_T_M: f64 = 0.3;

/// No core stands in a ramp's lane this many ramp widths past its run-in and run-out: the landing
/// a car comes off the ramp onto, straight on (INFERRED: a car's length and room to turn).
pub const RAMP_LANDING_WIDTHS: f64 = 2.0;

/// A stair or lift core: on frame edge `edge`, from `s[0]` to `s[1]` along it and from `w[0]`
/// (its deck face) to `w[1]` (against the wall) across it (negative w is inside the footprint).
#[derive(Clone, Debug, PartialEq)]
pub struct Core {
    pub edge: usize,
    pub s: [f64; 2],
    pub w: [f64; 2],
    pub lift: bool,
    /// The roof lobby's curved canopy (the lift core nearest the wall's middle).
    pub canopy: bool,
}

impl Core {
    /// Whether `p` (world x, z) is in the core or within `m` of it.
    pub fn holds(&self, frame: &Frame, p: [f64; 2], m: f64) -> bool {
        let Some(e) = frame.edges.iter().find(|e| e.index == self.edge) else { return false };
        let (dx, dz) = (p[0] - e.basis.origin[0], p[1] - e.basis.origin[1]);
        let (s, w) = (dx * e.basis.u[0] + dz * e.basis.u[1], dx * e.basis.n[0] + dz * e.basis.n[1]);
        s > self.s[0] - m && s < self.s[1] + m && w > self.w[0] - m && w < self.w[1] + m
    }
}

fn edge_quad(e: &crate::frame::Edge, s0: f64, s1: f64, w0: f64, w1: f64) -> [[f64; 2]; 4] {
    let at = |s: f64, w: f64| {
        let (x, z) = e.basis.at(s, w);
        [x, z]
    };
    [at(s0, w0), at(s1, w0), at(s1, w1), at(s0, w1)]
}

fn quad_inside(p: [f64; 2], q: &[[f64; 2]; 4]) -> bool {
    let poly: Vec<P2> = q.iter().map(|c| P2 { x: c[0], z: c[1] }).collect();
    inside(p, &poly)
}

/// Two quads overlap: a corner or the middle of either inside the other.
fn quads_meet(a: &[[f64; 2]; 4], b: &[[f64; 2]; 4]) -> bool {
    let mid = |q: &[[f64; 2]; 4]| [(q[0][0] + q[2][0]) / 2.0, (q[0][1] + q[2][1]) / 2.0];
    a.iter().chain(std::iter::once(&mid(a))).any(|&c| quad_inside(c, b)) || b.iter().chain(std::iter::once(&mid(b))).any(|&c| quad_inside(c, a))
}

/// (`--garage-cores`) Where the cores stand: along the footprint's longest wall, one near each end
/// (`CORE_END_INSET_M`) and between them at most `CORE_SPACING_M` apart, evenly; the `lifts` nearest
/// the wall's middle hold elevators. Each is against the wall's inside face; one that would stand
/// in the ramp strip (its run-in and run-out), a portal's opening or out of the footprint, or with
/// its door's apron so, moves along the wall a little (up to 12 m; an end's core inward up to the
/// spacing, so each end keeps a stair), else is left out. The ramp strip counts with its landings
/// (`RAMP_LANDING_WIDTHS`).
pub fn place_cores(plan: &Plan, frame: &Frame, lifts: usize, strip: Option<[[f64; 2]; 4]>) -> Vec<Core> {
    let mut out: Vec<Core> = vec![];
    let Some(e) = frame.edges.iter().max_by(|a, b| a.length.total_cmp(&b.length).then(b.index.cmp(&a.index))) else { return out };
    let (a, b) = (CORE_END_INSET_M + LIFT_CORE_M[0] / 2.0, e.length - CORE_END_INSET_M - LIFT_CORE_M[0] / 2.0);
    if b <= a {
        return out;
    }
    let n = (((b - a) / CORE_SPACING_M).ceil() as usize + 1).max(2);
    let at: Vec<f64> = (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).collect();
    let mid = e.length / 2.0;
    let mut by_mid: Vec<usize> = (0..n).collect();
    by_mid.sort_by(|&i, &j| (at[i] - mid).abs().total_cmp(&(at[j] - mid).abs()));
    let lift_at: Vec<usize> = by_mid.into_iter().take(lifts.min(n)).collect();
    let portals: Vec<(f64, f64)> = plan.edges.iter().filter(|r| r.index == e.index).flat_map(|r| &r.openings).filter(|o| o.type_ == "portal").map(|o| (o.s0, o.s1)).collect();
    let w1 = -WALL_THICKNESS_M;
    for (i, &sc) in at.iter().enumerate() {
        let lift = lift_at.contains(&i);
        let [len, depth] = if lift { LIFT_CORE_M } else { STAIR_CORE_M };
        let w0 = w1 - depth;
        // (an end's core may go further in, past a ramp strip at its end: a stair near each end)
        let end = i == 0 || i + 1 == n;
        let reach = if end { CORE_SPACING_M as i32 } else { 12 };
        let offsets = (0..=reach).flat_map(|k| if k == 0 { vec![0.0] } else if end { vec![if i == 0 { k as f64 } else { -(k as f64) }] } else { vec![k as f64, -(k as f64)] });
        for off in offsets {
            let (s0, s1) = (sc - len / 2.0 + off, sc + len / 2.0 + off);
            if s0 < WALL_THICKNESS_M || s1 > e.length - WALL_THICKNESS_M {
                continue;
            }
            let body = edge_quad(e, s0, s1, w0, w1);
            let reach = edge_quad(e, s0, s1, w0 - if lift { LOBBY_DEPTH_M } else { DOOR_APRON_M }, w1);
            let fits = reach.iter().all(|c| inside(*c, &frame.polygon));
            let by_portal = portals.iter().any(|&(p0, p1)| s1 > p0 - 2.0 && s0 < p1 + 2.0);
            let on_ramp = strip.is_some_and(|q| quads_meet(&reach, &q));
            let on_core = out.iter().any(|c| c.edge == e.index && s1 > c.s[0] - 1.0 && s0 < c.s[1] + 1.0);
            let _ = body;
            if fits && !by_portal && !on_ramp && !on_core {
                out.push(Core { edge: e.index, s: [s0, s1], w: [w0, w1], lift, canopy: false });
                break;
            }
        }
    }
    // the photographed curved canopy: over the roof door of the lift core nearest the middle
    if let Some(i) = (0..out.len()).filter(|&i| out[i].lift).min_by(|&i, &j| ((out[i].s[0] + out[i].s[1]) / 2.0 - mid).abs().total_cmp(&((out[j].s[0] + out[j].s[1]) / 2.0 - mid).abs())) {
        out[i].canopy = true;
    }
    out
}

/// (`--garage-cores`) Builds the cores: block walls from the ground deck to the headhouse over the
/// roof (`STAIR_HEAD_M`, `LIFT_HEAD_M`), capped; on every deck (the roof's too) the deck face with
/// its doors (a lift core's two lift doors and its stair door, a stair core's one), their leaves
/// set in, the face's pieces tagged with the storey (eo-render paints them in its level's colour).
pub fn build_cores(plan: &mut Plan, frame: &Frame, cores: &[Core], storeys: &[crate::elevation::Storey], base_y: f64) {
    let Some(top) = storeys.last() else { return };
    let roof = base_y + top.y1;
    let t = CORE_WALL_M;
    for c in cores {
        let Some(e) = frame.edges.iter().find(|e| e.index == c.edge).cloned() else { continue };
        let head = roof + if c.lift { LIFT_HEAD_M } else { STAIR_HEAD_M };
        let ([s0, s1], [w0, w1]) = (c.s, c.w);
        // (`roof`: the mesh lets them past the roof's top to the plant allowance)
        let meta = |part: &str, k: Option<usize>| json!({ "archetype": "parking-structure", "part": part, "storey": k, "lift": c.lift, "roof": true });
        // the two ends, the back against the wall, the cap
        for (a, b) in [(s0, s0 + t), (s1 - t, s1)] {
            plan.add_box(&e.basis, PartArgs::new("core-wall", "core-wall", a, b, base_y, head, w0, w1).meta(meta("core-wall", None)));
        }
        plan.add_box(&e.basis, PartArgs::new("core-wall", "core-wall", s0 + t, s1 - t, base_y, head, w1 - t, w1).meta(meta("core-wall", None)));
        plan.add_box(&e.basis, PartArgs::new("core-wall", "core-wall", s0, s1, head, head + 0.25, w0, w1).meta(meta("core-cap", None)));
        // the doors along the deck face: (middle, width, slot)
        let doors: Vec<(f64, f64, &str)> = if c.lift {
            vec![(s0 + 1.9, LIFT_DOOR_M, "lift-door"), (s0 + 4.3, LIFT_DOOR_M, "lift-door"), (s1 - 1.6, STAIR_DOOR_M, "core-door")]
        } else {
            vec![((s0 + s1) / 2.0, STAIR_DOOR_M, "core-door")]
        };
        // each deck's face: the storeys from their deck to their soffit, the roof's to the headhouse's top
        let levels: Vec<(usize, f64, f64)> = storeys.iter().map(|st| (st.index, base_y + st.y0, base_y + st.y1 - SLAB_M)).chain(std::iter::once((top.index + 1, roof, head))).collect();
        for (k, y0, y1) in levels {
            // (BP-01C) Lift lobbies stand on a raised 12 cm concrete apron with a safety-yellow curb
            // face along the drive edge (INFERRED).
            let apron_h = if c.lift && k <= top.index { 0.12 } else { 0.0 };
            let floor_y = y0 + apron_h;
            if apron_h > 0.0 {
                let edge_w = w0 - LOBBY_DEPTH_M + BOLLARD_D_M * 0.5;
                plan.add_box(&e.basis, PartArgs::new("lobby-apron", "lobby-apron", s0, s1, y0, floor_y, edge_w + 0.08, w0).meta(meta("lobby-apron", Some(k))));
                plan.add_box(&e.basis, PartArgs::new("lobby-curb", "lobby-curb", s0, s1, y0, floor_y, edge_w, edge_w + 0.08).meta(meta("lobby-curb", Some(k))));
            }
            let mut from = s0 + t;
            for &(dm, dw, slot) in &doors {
                let (d0, d1) = (dm - dw / 2.0, dm + dw / 2.0);
                plan.add_box(&e.basis, PartArgs::new("core-face", "core-face", from, d0, y0, y1, w0, w0 + t).meta(meta("core-face", Some(k))));
                let dh = (floor_y + DOOR_H_M).min(y1);
                plan.add_box(&e.basis, PartArgs::new("core-face", "core-face", d0, d1, dh, y1, w0, w0 + t).meta(meta("core-face", Some(k))));
                // the leaf, deeply recessed into the CMU wall opening with dark steel jamb surround
                plan.add_box(&e.basis, PartArgs::new("core-door", slot, d0, d1, floor_y, dh, w0 + t * 0.62, w0 + t).meta(meta("core-door", Some(k))));
                // Recessed side & head metal jamb surround on every door (BP-01C, INFERRED)
                plan.add_box(&e.basis, PartArgs::new("lift-trim", "lift-trim", d0 - 0.045, d0 + 0.015, floor_y, dh + 0.04, w0 - 0.015, w0 + t * 0.64).meta(meta("lift-trim", Some(k))));
                plan.add_box(&e.basis, PartArgs::new("lift-trim", "lift-trim", d1 - 0.015, d1 + 0.045, floor_y, dh + 0.04, w0 - 0.015, w0 + t * 0.64).meta(meta("lift-trim", Some(k))));
                plan.add_box(&e.basis, PartArgs::new("lift-trim", "lift-trim", d0 - 0.045, d1 + 0.045, dh - 0.04, dh + 0.045, w0 - 0.015, w0 + t * 0.64).meta(meta("lift-trim", Some(k))));
                // (BP-01C) elevator doors: dark center-parting reveal seam & overhead lantern bezel;
                // stairwell fire doors: stainless steel panic push-bar at ADA 0.98 m height (INFERRED).
                if slot == "lift-door" {
                    plan.add_box(&e.basis, PartArgs::new("lift-trim", "lift-trim", dm - 0.009, dm + 0.009, floor_y, dh, w0 + t * 0.62 - 0.008, w0 + t * 0.62 + 0.004).meta(meta("lift-trim", Some(k))));
                    if dh + 0.11 < y1 {
                        plan.add_box(&e.basis, PartArgs::new("lift-trim", "lift-trim", dm - 0.12, dm + 0.12, dh + 0.045, dh + 0.10, w0 - 0.025, w0).meta(meta("lift-trim", Some(k))));
                    }
                } else {
                    plan.add_box(&e.basis, PartArgs::new("lift-trim", "bin", d0 + 0.12, d1 - 0.12, floor_y + 0.95, floor_y + 1.02, w0 + t * 0.62 - 0.06, w0 + t * 0.62).meta(meta("lift-trim", Some(k))));
                }
                from = d1;
            }
            plan.add_box(&e.basis, PartArgs::new("core-face", "core-face", from, s1 - t, y0, y1, w0, w0 + t).meta(meta("core-face", Some(k))));
            // the stair door's green EXIT sign over it (lettered by eo-render `garage_stalls::letter_signs`)
            if let Some(&(dm, _, _)) = doors.iter().find(|d| d.2 == "core-door") {
                let ey0 = (floor_y + DOOR_H_M + 0.06).min(y1 - 0.22);
                plan.add_box(&e.basis, PartArgs::new("exit-sign", "exit-sign", dm - 0.22, dm + 0.22, ey0, (ey0 + 0.20).min(y1 - 0.01), w0 - 0.06, w0).meta(meta("exit-sign", Some(k))));
            }
            if !c.lift {
                continue;
            }
            // the lift lobby: the sign over its two doors (its words: eo-render `letter_signs`), hall
            // call button plate, BP-06C Ø500x900 mm spun-stainless bin, and BP-06C 6" domed bollards
            let (l0, l1) = (doors[0].0 - doors[0].1 / 2.0, doors[1].0 + doors[1].1 / 2.0);
            let sy = (floor_y + DOOR_H_M + 0.08).min(y1 - SIGN_H_M - 0.02);
            if sy + SIGN_H_M < y1 {
                plan.add_box(&e.basis, PartArgs::new("lobby-sign", "lobby-sign", l0 - 0.1, l1 + 0.1, sy, sy + SIGN_H_M, w0 - 0.04, w0).meta(meta("lobby-sign", Some(k))));
            }
            let bm = (doors[0].0 + doors[1].0) / 2.0;
            // Hall call button plate centered between lift doors at ADA 1.07 m height (INFERRED per BP-01C)
            plan.add_box(&e.basis, PartArgs::new("lift-trim", "bin", bm - 0.06, bm + 0.06, floor_y + 0.96, floor_y + 1.20, w0 - 0.022, w0).meta(meta("lift-trim", Some(k))));
            // BP-06C hero spun-stainless lobby bin: Ø500x900 mm, 24-seg, recessed black rubber plinth,
            // 3 swage stiffening ribs, conical funnel hood, and dark recessed Ø210 mm disposal throat (INFERRED).
            let bw = w0 - 0.35;
            plan.add_prism(PartArgs { kind: "bin-plinth".into(), slot: "bin-plinth".into(), points: ring_at(&e, bm, bw, 0.230, 24), y0: floor_y, y1: floor_y + 0.040, ..Default::default() }.meta(meta("bin-plinth", Some(k))));
            plan.add_prism(PartArgs { kind: "bin".into(), slot: "bin".into(), points: ring_at(&e, bm, bw, 0.250, 24), y0: floor_y + 0.040, y1: floor_y + 0.845, ..Default::default() }.meta(meta("bin", Some(k))));
            for rib_y in [0.140, 0.460, 0.780] {
                plan.add_prism(PartArgs { kind: "bin-rib".into(), slot: "bin".into(), points: ring_at(&e, bm, bw, 0.255, 24), y0: floor_y + rib_y - 0.007, y1: floor_y + rib_y + 0.007, ..Default::default() }.meta(meta("bin", Some(k))));
            }
            for (r, dy0, dy1) in [(0.254, 0.845, 0.860), (0.242, 0.860, 0.875), (0.214, 0.875, 0.890), (0.175, 0.890, 0.900)] {
                plan.add_prism(PartArgs { kind: "bin-top".into(), slot: "bin".into(), points: ring_at(&e, bm, bw, r, 24), y0: floor_y + dy0, y1: floor_y + dy1, ..Default::default() }.meta(meta("bin", Some(k))));
            }
            plan.add_prism(PartArgs { kind: "bin-throat".into(), slot: "bin-throat".into(), points: ring_at(&e, bm, bw, 0.105, 20), y0: floor_y + 0.896, y1: floor_y + 0.903, ..Default::default() }.meta(meta("bin-throat", Some(k))));
            // BP-06C 6" Sch-40 pipe bollards flanking the lobby & stair piers along the raised apron curb
            // (unobstructed ADA approaches to both elevator doors, the lobby bin, and the stairwell door; INFERRED).
            let edge_w = w0 - LOBBY_DEPTH_M + BOLLARD_D_M + 0.16;
            let br = BOLLARD_D_M / 2.0;
            let dome_base = BOLLARD_H_M - br;
            let bollard_stations = [
                s0 + 0.48,
                (doors[1].0 + doors[2].0) * 0.5,
                s1 - 0.48,
            ];
            for bs in bollard_stations {
                plan.add_prism(PartArgs { kind: "bollard-plate".into(), slot: "bollard-plate".into(), points: ring_at(&e, bs, edge_w, 0.140, 20), y0: floor_y, y1: floor_y + 0.014, ..Default::default() }.meta(meta("bollard-plate", Some(k))));
                plan.add_prism(PartArgs { kind: "bollard".into(), slot: "bollard".into(), points: ring_at(&e, bs, edge_w, br, 20), y0: floor_y + 0.014, y1: floor_y + dome_base, ..Default::default() }.meta(meta("bollard", Some(k))));
                plan.add_prism(PartArgs { kind: "bollard-band".into(), slot: "bollard-band".into(), points: ring_at(&e, bs, edge_w, br + 0.002, 20), y0: floor_y + 0.820, y1: floor_y + 0.870, ..Default::default() }.meta(meta("bollard-band", Some(k))));
                for (rf, dy0, dy1) in [(0.94, 0.00, 0.34), (0.76, 0.34, 0.68), (0.46, 0.68, 1.00)] {
                    plan.add_prism(PartArgs { kind: "bollard".into(), slot: "bollard".into(), points: ring_at(&e, bs, edge_w, br * rf, 16), y0: floor_y + dome_base + br * dy0, y1: floor_y + dome_base + br * dy1, ..Default::default() }.meta(meta("bollard", Some(k))));
                }
            }
        }
        // the roof lobby's curved canopy (the photographed one: the lift core nearest the middle)
        if c.canopy {
            let m = (s0 + s1) / 2.0;
            let pts: Vec<P2> = (0..=16)
                .map(|i| {
                    let a = std::f64::consts::PI * i as f64 / 16.0;
                    let (x, z) = e.basis.at(m + CANOPY_R_M * a.cos(), w0 - CANOPY_R_M * a.sin());
                    P2 { x, z }
                })
                .collect();
            let y = roof + CANOPY_Y_M;
            plan.add_prism(PartArgs { kind: "canopy".into(), slot: "canopy".into(), points: pts, y0: y, y1: y + CANOPY_T_M, ..Default::default() }.meta(meta("canopy", Some(top.index + 1))));
            for a in [std::f64::consts::PI / 4.0, 3.0 * std::f64::consts::PI / 4.0] {
                let (ps, pw) = (m + (CANOPY_R_M - 0.4) * a.cos(), w0 - (CANOPY_R_M - 0.4) * a.sin());
                plan.add_box(&e.basis, PartArgs::new("canopy-post", "canopy-post", ps - 0.1, ps + 0.1, roof, y, pw - 0.1, pw + 0.1).meta(meta("canopy-post", Some(top.index + 1))));
            }
        }
    }
}

/// A round thing's outline (`n` sides) at (s, w) on edge `e`, radius `r`: world points.
fn ring_at(e: &crate::frame::Edge, s: f64, w: f64, r: f64, n: usize) -> Vec<P2> {
    (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            let (x, z) = e.basis.at(s + r * a.cos(), w + r * a.sin());
            P2 { x, z }
        })
        .collect()
}

/// A ground-storey portal and the paved level just outside it, measured by the caller that has
/// the street world (eo-render `kit::plan_kit_building`).
#[derive(Clone, Copy, Debug)]
pub struct PortalLevel {
    pub edge: usize,
    pub s0: f64,
    pub s1: f64,
    /// The street's paved surface outside the portal, game y.
    pub outside_y: f64,
    /// How far out of the facade that paving begins, metres (0 where it meets the facade): the
    /// apron runs out over the unpaved frontage to it, a driveway at the street's level.
    pub reach: f64,
    /// The deck (storey index) the portal opens on: the ground, or an upper deck up a hill.
    pub deck: usize,
}

/// A portal of the plan: its edge, its span along it, its bay and the storey it opens on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortalAt {
    pub edge: usize,
    pub s0: f64,
    pub s1: f64,
    pub bay: usize,
    pub storey: usize,
}

/// The plan's portals, on whichever deck they open (a portal's throat, the opening under an
/// upper deck's portal in the same bay, is not one).
pub fn portals(plan: &Plan) -> Vec<PortalAt> {
    plan.edges
        .iter()
        .flat_map(|r| {
            let throat = |o: &crate::elevation::OpeningRecord| r.openings.iter().any(|u| u.type_ == "portal" && u.bay == o.bay && u.storey == o.storey + 1);
            r.openings.iter().filter(move |o| o.type_ == "portal" && !throat(o)).map(move |o| PortalAt { edge: r.index, s0: o.s0, s1: o.s1, bay: o.bay, storey: o.storey })
        })
        .collect()
}

/// A portal on deck `k` whose street stands under the deck: the street's height over the floor
/// of the storey below (its throat's sill; `bays_for`), with the ground deck's floor at
/// `base_y`. None on the ground, or with the street at or over the deck.
pub fn throat_sill(plan: &Plan, outside_y: f64, base_y: f64, k: usize) -> Option<f64> {
    let (below, deck) = (plan.storeys.get(k.checked_sub(1)?)?, plan.storeys.get(k)?);
    (outside_y < base_y + deck.y0 - APRON_MIN_STEP_M).then(|| (outside_y - (base_y + below.y0)).max(0.0))
}

/// Whether the ground outside an open bay, `over_floor` metres over its storey's floor, walls
/// the bay up (over the guard: `bays_for` raises the sill to it).
pub fn walls_bay(over_floor: f64) -> bool {
    over_floor > GUARD_M
}

/// A step under this between the street and the ground deck is left as the portal's threshold.
const APRON_MIN_STEP_M: f64 = 0.03;

/// Whether an apron `len` deep inward fits inside the garage at portal `lv`.
fn apron_fits(frame: &Frame, lv: &PortalLevel, len: f64) -> bool {
    let Some(e) = frame.edges.iter().find(|e| e.index == lv.edge) else { return false };
    let at = |s: f64, w: f64| {
        let (x, z) = e.basis.at(s, w);
        [x, z]
    };
    [(lv.s0, -len), (lv.s1, -len), ((lv.s0 + lv.s1) / 2.0, -len)].iter().all(|&(s, w)| inside(at(s, w), &frame.polygon))
}

/// How a portal at street level `outside_y` meets deck `k` with the ground deck's floor at
/// `base_y`: "level", "apron", "no-room" (its apron would not fit inside) or "low-head" (the
/// street stands too high over the deck for the portal's headroom, the next deck's slab
/// underside less `clearance`), and the step from the deck up to the street.
fn meets(plan: &Plan, frame: &Frame, lv: &PortalLevel, k: usize, base_y: f64, clearance: Option<f64>, grade: f64) -> (&'static str, f64) {
    let Some(st) = plan.storeys.get(k) else { return ("no-room", f64::NAN) };
    let head = st.y1 - st.y0 - SLAB_M;
    let step = lv.outside_y - (base_y + st.y0);
    // the storey under the deck (the ground's own height for the ground deck): a street further
    // down is a lower level's entrance, not an apron's
    let below = k.checked_sub(1).and_then(|j| plan.storeys.get(j)).map(|b| st.y0 - b.y0).unwrap_or(st.y1 - st.y0);
    let m = if clearance.is_some_and(|c| step > head - c + 1e-9) {
        "low-head"
    } else if -step > below {
        "no-room"
    } else if step.abs() < APRON_MIN_STEP_M {
        "level"
    } else if !apron_fits(frame, lv, step.abs() / grade) {
        "no-room"
    } else {
        "apron"
    };
    (m, step)
}

/// The deck a portal lets a car in on with the ground deck's floor at `base_y`, and the height
/// its apron makes up: of the decks it meets level or by an apron, the one with the smallest
/// step (None: none lets a car in).
fn best_deck(plan: &Plan, frame: &Frame, lv: &PortalLevel, base_y: f64, clearance: f64, grade: f64) -> Option<(usize, f64)> {
    (0..plan.storeys.len())
        .filter_map(|k| {
            let (m, step) = meets(plan, frame, lv, k, base_y, Some(clearance), grade);
            matches!(m, "level" | "apron").then_some((k, step.abs()))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// The garage's levels against its streets: the ground deck's floor and the deck each portal
/// opens on.
#[derive(Clone, Debug, PartialEq)]
pub struct DeckChoice {
    pub base_y: f64,
    /// Per portal (as given): the deck a car gets in on (None: none, at this floor).
    pub decks: Vec<Option<usize>>,
}

/// The ground deck's floor and each portal's deck that let the most portals in: each portal
/// on the deck it meets with the smallest step, level or by an apron that fits, its headroom
/// keeping `clearance` (the CBC's for the route to the accessible spaces) over the apron's
/// mouth. A hill garage's streets meet different decks. The candidates are the plan's own
/// floor (`plan.base_y`, the street-front floor) and, for each portal and deck, the floors that
/// put the deck level with its street or at its headroom's limit, no more than `max_shift`
/// from the plan's floor (the garage moves a storey at most). Of those letting as many in, the
/// one whose aprons make up the least height, the floor's move counted with them (a garage on
/// a gentle slope keeps its entrances on the ground, a hill garage's upper streets meet upper
/// decks).
pub fn choose_decks(plan: &Plan, frame: &Frame, levels: &[PortalLevel], clearance: f64, max_shift: f64) -> DeckChoice {
    let base0 = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let Some(grade) = eo_data::standards::deviation("garage-ramp-grade").ok().filter(|g| *g > 0.0) else {
        return DeckChoice { base_y: base0, decks: vec![None; levels.len()] };
    };
    let at = |base: f64| levels.iter().map(|lv| best_deck(plan, frame, lv, base, clearance, grade)).collect::<Vec<_>>();
    let cost = |b: f64, d: &[Option<(usize, f64)>]| d.iter().flatten().map(|x| x.1).sum::<f64>() + (b - base0).abs();
    let mut candidates = vec![base0];
    for lv in levels {
        for st in &plan.storeys {
            let head = st.y1 - st.y0 - SLAB_M;
            candidates.push(lv.outside_y - st.y0);
            candidates.push(lv.outside_y - (head - clearance) - st.y0);
        }
    }
    candidates.retain(|b| (b - base0).abs() <= max_shift + 1e-9);
    let mut best: Option<(usize, f64, f64, Vec<Option<(usize, f64)>>)> = None;
    for b in candidates {
        let decks = at(b);
        let (n, c) = (decks.iter().filter(|d| d.is_some()).count(), cost(b, &decks));
        let better = match &best {
            None => true,
            Some((bn, bc, _, _)) => n > *bn || (n == *bn && c < *bc - 1e-9),
        };
        if better {
            best = Some((n, c, b, decks));
        }
    }
    let (_, _, base_y, decks) = best.unwrap();
    DeckChoice { base_y, decks: decks.into_iter().map(|d| d.map(|x| x.0)).collect() }
}


/// (along, across) of `p` in edge basis `b`, across negative inward.
fn local(b: &Basis, p: &P2) -> (f64, f64) {
    let (dx, dz) = (p.x - b.origin[0], p.z - b.origin[1]);
    (dx * b.u[0] + dz * b.u[1], dx * b.n[0] + dz * b.n[1])
}

/// The aprons (`garage-ramp-grade`, the approved 15 %): at each portal whose street stands
/// above or below its deck (`PortalLevel::deck`), a ramp across the portal's width from the
/// street's level at the facade to the deck's, running inward at the grade, and out of the facade a
/// driveway at the street's level over any unpaved frontage to where the street's paving
/// begins (`PortalLevel::reach`). A street above the deck gets a wedge on the slab; a street
/// below it, a sloped slab where the ground slab is cut back. Columns standing on an apron
/// leave. With `fill_y` (the foundation's bottom), each apron is solid down to it and a down
/// apron's cut sides are walled under the slab to it, so no void shows under the ground deck
/// (else an apron is a slab's thickness). Each apron is recorded in the
/// archetype's extra (`aprons`), and each portal with how it meets its street (`portalLevels`).
/// Returns how many aprons.
pub fn add_aprons(plan: &mut Plan, frame: &Frame, levels: &[PortalLevel], fill_y: Option<f64>) -> usize {
    if plan.extra.get("archetype").and_then(|a| a.get("kind")).and_then(|k| k.as_str()) != Some("parking-structure") {
        return 0;
    }
    let Some(grade) = eo_data::standards::deviation("garage-ramp-grade").ok().filter(|g| *g > 0.0) else { return 0 };
    let Some(ground) = plan.storeys.first() else { return 0 };
    let base_y = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let ground_floor = base_y + ground.y0;
    let tag = || json!({ "archetype": "parking-structure", "part": "apron" });
    let clearance = crate::garages::registry().map(|r| r.portal_clearance);
    let fill = fill_y.filter(|f| f.is_finite() && *f < ground_floor - SLAB_M);
    if fill.is_some() {
        // the ground slab drawn its whole thickness (the cheeks below meet its underside)
        for p in plan.parts.iter_mut().filter(|p| p.kind == "deck-slab" && p.meta.get("storey").and_then(|s| s.as_u64()) == Some(0)) {
            p.meta["belowFloor"] = json!(true);
        }
    }
    let mut records = vec![];
    // each portal and how it meets its street: "level", "apron", "no-room" (its apron would not
    // fit inside), "low-head" (its street stands too high over the deck for its headroom)
    let mut portals = vec![];
    for lv in levels {
        let Some(e) = frame.edges.iter().find(|e| e.index == lv.edge) else { continue };
        let k = lv.deck.min(plan.storeys.len() - 1);
        let floor = base_y + plan.storeys[k].y0;
        let (meets, step) = meets(plan, frame, lv, k, base_y, clearance, grade);
        let len = step.abs() / grade;
        portals.push(json!({ "edge": lv.edge, "s": [lv.s0, lv.s1], "deck": k, "outsideY": lv.outside_y, "step": step, "meets": meets }));
        if meets != "apron" || lv.s1 - lv.s0 < 1.0 {
            continue;
        }
        // (the ground deck stands on fill; an upper deck's apron is a slab)
        let fill = fill.filter(|_| k == 0);
        // in the edge's basis: across (w, negative inward) and y, extruded along the portal; the
        // driveway first, out over the unpaved frontage at the street's level
        let (r, out) = (lv.reach.max(0.0), lv.outside_y);
        // the apron's underside: the fill's, else a slab's thickness under its top
        let under = |top: f64| fill.map(|f| f.min(top - SLAB_M)).unwrap_or(top - SLAB_M);
        let drive = |inner: Vec<[f64; 2]>| -> Vec<[f64; 2]> {
            if r < 0.02 {
                return inner;
            }
            let mut p = vec![[r, out], [r, under(out)], [0.0, under(out)]];
            p.extend(inner.into_iter().filter(|q| !(q[0] == 0.0 && (q[1] - under(out)).abs() < 1e-9)));
            p
        };
        let profile = if step > 0.0 {
            // a wedge on the slab from the street's level at the facade down to the deck
            drive(vec![[0.0, floor], [-len, floor], [0.0, out]])
        } else {
            // cut the ground slab back where the apron goes: what is left is the slab beyond
            // the apron's depth and the slab either side of the portal
            // (`--garage-ceiling`) and the soffit's skin under it
            let ground_slabs: Vec<usize> = (0..plan.parts.len())
                .filter(|&i| {
                    let (q, at) = (&plan.parts[i], |key: &str| plan.parts[i].meta.get(key).and_then(|s| s.as_u64()));
                    (q.kind == "deck-slab" && at("storey") == Some(k as u64)) || (q.kind == "soffit" && at("slab") == Some(k as u64))
                })
                .collect();
            for &i in ground_slabs.iter().rev() {
                let part = plan.parts.remove(i);
                let crate::elevation::Shape::Prism(points) = &part.shape else {
                    plan.parts.insert(i, part);
                    continue;
                };
                let b = e.basis;
                let (s0, s1) = (lv.s0, lv.s1);
                let near = clip(points, &|p| local(&b, p).1 + len);
                let pieces = [
                    clip(points, &|p| -len - local(&b, p).1),
                    clip(&near, &|p| s0 - local(&b, p).0),
                    clip(&near, &|p| local(&b, p).0 - s1),
                ];
                for piece in pieces.into_iter().filter(|p| p.len() >= 3) {
                    let a = PartArgs { kind: part.kind.clone(), slot: part.slot.clone(), points: piece, y0: part.y0, y1: part.y1, ..Default::default() };
                    plan.add_prism(a.meta(part.meta.clone()));
                }
            }
            // a sloped slab up from the street's level to the deck (on fill: solid to it)
            match fill {
                // the driveway's end, the fill, the deck's edge, the slope (and the facade without a driveway)
                Some(_) if r >= 0.02 => vec![[r, out], [r, under(out)], [-len, under(out)], [-len, floor], [0.0, out]],
                Some(_) => vec![[0.0, out], [0.0, under(out)], [-len, under(out)], [-len, floor]],
                None => drive(vec![[0.0, out - SLAB_M], [-len, floor - SLAB_M], [-len, floor], [0.0, out]]),
            }
        };
        // (below the ground deck, and out of the footprint by the driveway: kept whole by the mesh's clamp)
        let mut meta = tag();
        meta["belowFloor"] = json!(true);
        meta["projection"] = json!(r + DEFAULT_PROJECTION_ALLOWANCE);
        plan.add_profile(&e.basis, PartArgs::profile("apron", "deck", lv.s0, lv.s1, profile).meta(meta));
        // (`--garage-ceiling`) an upper deck's down-sloping apron hangs over the storey below:
        // line its underside inside the garage with the soffit skin (as ramps in `detail` do)
        // so the storey below never sees the deck's worn floor scan upside down.
        if k > 0 && step < 0.0 && fill.is_none() && plan.material("soffit").is_some() {
            let (lo, hi) = (SLAB_M + SOFFIT_SKIN_M, SLAB_M);
            let under = vec![[0.0, out - lo], [-len, floor - lo], [-len, floor - hi], [0.0, out - hi]];
            let mut sm = json!({ "archetype": "parking-structure", "part": "soffit", "storey": k - 1, "slab": k });
            sm["belowFloor"] = json!(true);
            plan.add_profile(&e.basis, PartArgs::profile("soffit", "soffit", lv.s0, lv.s1, under).meta(sm));
        }
        // under a down apron's cut sides, from the fill to the slab's underside: the void under
        // the ground deck closed where the cut shows it
        if let (Some(f), true) = (fill, step < 0.0) {
            let mut cheek = json!({ "archetype": "parking-structure", "part": "apron-cheek" });
            cheek["belowFloor"] = json!(true);
            for (a, b) in [(lv.s0 - GUARD_THICKNESS_M, lv.s0), (lv.s1, lv.s1 + GUARD_THICKNESS_M)] {
                plan.add_box(&e.basis, PartArgs::new("apron-cheek", "wall", a, b, f, floor - SLAB_M, -len, 0.0).meta(cheek.clone()));
            }
        }
        // no column on the apron
        let b = e.basis;
        let m = COLUMN_M / 2.0 + GUARD_THICKNESS_M;
        plan.parts.retain(|p| {
            if p.kind != "column" {
                return true;
            }
            let (s, w) = local(&b, &P2 { x: p.basis.origin[0], z: p.basis.origin[1] });
            !(s > lv.s0 - m && s < lv.s1 + m && w > -len - m)
        });
        records.push(json!({ "edge": lv.edge, "s": [lv.s0, lv.s1], "deck": k, "outsideY": out, "deckY": floor, "length": len, "reach": r, "underY": under(out) }));
    }
    let n = records.len();
    if let Some(a) = plan.extra.get_mut("archetype").and_then(|a| a.as_object_mut()) {
        a.insert("aprons".into(), J::Array(records));
        a.insert("portalLevels".into(), J::Array(portals));
    }
    n
}

/// Where no car parks: on which decks (storey indices, the roof deck one past the top storey)
/// and the quad (world x, z).
#[derive(Clone, Debug)]
pub struct ClearZone {
    pub decks: std::ops::RangeInclusive<usize>,
    pub quad: [[f64; 2]; 4],
}

/// The planned garage's zones kept clear of parked cars: the ramp strip with a ramp's width of
/// run-in and run-out at its ends on every storey's deck (the ramps stand in it, and on the
/// decks over the ground it is open), and on its deck each apron with a ramp's width inside it
/// (an upper deck's apron down to its street on the storey under it too; none for a plan with
/// no ramp or apron).
pub fn keep_clear(plan: &Plan, frame: &Frame) -> Vec<ClearZone> {
    let mut out = vec![];
    let Some(a) = plan.extra.get("archetype") else { return out };
    let quad = |e: &crate::frame::Edge, s0: f64, s1: f64, w0: f64, w1: f64| {
        let at = |s: f64, w: f64| {
            let (x, z) = e.basis.at(s, w);
            [x, z]
        };
        [at(s0, w0), at(s1, w0), at(s1, w1), at(s0, w1)]
    };
    let edge = |j: &J| j.get("edge").and_then(|v| v.as_u64()).and_then(|i| frame.edges.iter().find(|e| e.index as u64 == i));
    let pair = |j: &J, k: &str| Some((j.get(k)?.get(0)?.as_f64()?, j.get(k)?.get(1)?.as_f64()?));
    let ramp = a.get("ramp").filter(|r| !r.is_null());
    let mut run = 0.0;
    if let Some(r) = ramp {
        if let (Some(e), Some((s0, s1)), Some((w_in, w_out))) = (edge(r), pair(r, "s"), pair(r, "w")) {
            run = w_out - w_in;
            let top = plan.storeys.len().saturating_sub(1);
            out.push(ClearZone { decks: 0..=top, quad: quad(e, s0 - run, s1 + run, w_in - GUARD_THICKNESS_M, w_out + GUARD_THICKNESS_M) });
        }
    }
    for ap in a.get("aprons").and_then(|v| v.as_array()).into_iter().flatten() {
        if let (Some(e), Some((s0, s1)), Some(len)) = (edge(ap), pair(ap, "s"), ap.get("length").and_then(|v| v.as_f64())) {
            let k = ap.get("deck").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            // an upper deck's apron down to its street hangs into the storey under it
            let down = ap.get("outsideY").and_then(|v| v.as_f64()) < ap.get("deckY").and_then(|v| v.as_f64());
            let lowest = if down && k > 0 { k - 1 } else { k };
            out.push(ClearZone { decks: lowest..=k, quad: quad(e, s0, s1, -(len + run), 0.0) });
        }
    }
    // (`--garage-cores`) each core and the apron before its doors, on every deck and the roof
    for c in a.get("cores").and_then(|v| v.as_array()).into_iter().flatten() {
        if let (Some(e), Some((s0, s1)), Some((w0, w1))) = (edge(c), pair(c, "s"), pair(c, "w")) {
            let lift = c.get("lift").and_then(|v| v.as_bool()).unwrap_or(false);
            out.push(ClearZone { decks: 0..=plan.storeys.len(), quad: quad(e, s0, s1, w0 - if lift { LOBBY_DEPTH_M } else { DOOR_APRON_M }, w1) });
            // the roof lobby's canopy over its door, kept clear on the roof
            if c.get("canopy").and_then(|v| v.as_bool()).unwrap_or(false) {
                let m = (s0 + s1) / 2.0;
                out.push(ClearZone { decks: plan.storeys.len()..=plan.storeys.len(), quad: quad(e, m - CANOPY_R_M - 0.5, m + CANOPY_R_M + 0.5, w0 - CANOPY_R_M - 0.5, w0) });
            }
        }
    }
    out
}

/// The luminaires' photometry (`--garage-lights`), for a deck of the surveyed floor-to-floor
/// under a slab (`detail` lays them out the same): each a Lambertian downlight on the soffit,
/// one a column bay along and two a deck module across, of the peak intensity that lights the
/// darkest point between four of them to the CBC's least egress light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Photometry {
    /// Peak intensity straight down, candela.
    pub candela: f64,
    /// The lens's area, m2 (its luminance is `candela / lens_area`).
    pub lens_area: f64,
    /// The lens's height over the deck it lights, m.
    pub mount: f64,
    /// The pitch along and across, m.
    pub pitch: [f64; 2],
    /// The least light it is sized to, lux.
    pub lux: f64,
}

/// (`--garage-lights`) The luminaires' photometry (None without the switch or the registry).
pub fn luminaire_photometry() -> Option<Photometry> {
    let r = crate::garages::registry().filter(|_| crate::garages::lights())?;
    let mount = r.floor_to_floor - SLAB_M - LUMINAIRE_HOUSING_M - LUMINAIRE_LENS_M;
    let pitch = [r.column_spacing, r.module_width / 2.0];
    Some(Photometry { candela: candela_for(r.egress_lux, mount, pitch), lens_area: LENS_AREA_M2, mount, pitch, lux: r.egress_lux })
}

/// The lens's lit area: the fixture less its housing's rim each way.
const LENS_AREA_M2: f64 = (LUMINAIRE_LEN_M - 0.04) * (LUMINAIRE_W_M - 0.04);

/// The peak intensity a grid of Lambertian downlights at `pitch`, `mount` over the floor, needs
/// for `lux` at the middle of a cell of four (I0 h^2 / d^4 each, d its half-diagonal's slant).
fn candela_for(lux: f64, mount: f64, pitch: [f64; 2]) -> f64 {
    let r2 = (pitch[0] / 2.0).powi(2) + (pitch[1] / 2.0).powi(2);
    lux * (mount * mount + r2).powi(2) / (4.0 * mount * mount)
}

/// A deck's luminaire (`--garage-lights`): its lens's middle (world, game y), the storey it
/// lights, its peak intensity straight down (candela, a Lambertian downlight), its height over
/// that storey's deck and the lens's area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Luminaire {
    pub pos: [f64; 3],
    pub storey: usize,
    pub candela: f64,
    pub mount: f64,
    pub along: [f64; 2],
    pub lens_area: f64,
}

/// The plan's luminaires, from their lens parts (none without `--garage-lights`).
pub fn luminaires(plan: &Plan) -> Vec<Luminaire> {
    let area = plan.extra.get("archetype").and_then(|a| a.get("lights")).and_then(|l| l.get("lensArea")).and_then(|v| v.as_f64()).unwrap_or(0.0);
    plan.parts
        .iter()
        .filter(|p| p.kind == "luminaire-lens")
        .map(|p| Luminaire {
            pos: [p.basis.origin[0], p.y0, p.basis.origin[1]],
            storey: p.meta.get("storey").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            candela: p.meta.get("candela").and_then(|v| v.as_f64()).unwrap_or(0.0),
            mount: p.meta.get("mountM").and_then(|v| v.as_f64()).unwrap_or(0.0),
            along: p.basis.u,
            lens_area: area,
        })
        .collect()
}

/// How far a luminaire's lens hangs under its soffit (its housing and the lens): a
/// `Luminaire`'s `pos` y is its soffit's less this.
pub const LUMINAIRE_DROP_M: f64 = LUMINAIRE_HOUSING_M + LUMINAIRE_LENS_M;

/// (`--garage-lights`) A deck's fill: a piece of a storey's deck, lit as its luminaires' grid
/// lights the deck on average, their flux (a Lambertian downlight of peak I0 sends pi I0 lumens
/// down) over the deck's floor. A grid of Lambertian sources seen from much farther than its
/// pitch is a ceiling of even exitance; eo-render lights a deck so where its luminaires are not
/// lit one by one (garage_lights.rs).
///
/// The piece is a trapezoid in its frame (s along `along`, w across it along (-along.z,
/// along.x), both from `centre`): w within `half_w`, s from `edges[0] + edges[1] w` to
/// `edges[2] + edges[3] w`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeckFill {
    pub centre: [f64; 2],
    pub along: [f64; 2],
    pub half_w: f64,
    pub edges: [f64; 4],
    /// The deck's top and the soffit over it (world, game y).
    pub y: [f64; 2],
    pub storey: usize,
    /// The storey's luminaires, and their mean light on its deck (lux).
    pub lamps: usize,
    pub lux: f64,
}

impl DeckFill {
    /// Whether the point (world x, z) lies over the piece.
    pub fn holds(&self, x: f64, z: f64) -> bool {
        let (dx, dz) = (x - self.centre[0], z - self.centre[1]);
        let s = dx * self.along[0] + dz * self.along[1];
        let w = -dx * self.along[1] + dz * self.along[0];
        w.abs() <= self.half_w && s >= self.edges[0] + self.edges[1] * w && s <= self.edges[2] + self.edges[3] * w
    }

    /// Its four corners (world x, z).
    pub fn corners(&self) -> [[f64; 2]; 4] {
        let n = [-self.along[1], self.along[0]];
        let at = |s: f64, w: f64| [self.centre[0] + self.along[0] * s + n[0] * w, self.centre[1] + self.along[1] * s + n[1] * w];
        let (h, e) = (self.half_w, self.edges);
        [at(e[0] - e[1] * h, -h), at(e[2] - e[3] * h, -h), at(e[2] + e[3] * h, h), at(e[0] + e[1] * h, h)]
    }

    /// Its floor's area (m2).
    pub fn area(&self) -> f64 {
        2.0 * self.half_w * (self.edges[2] - self.edges[0])
    }
}

/// The plan's deck fills (none without `--garage-lights`).
pub fn deck_fills(plan: &Plan) -> Vec<DeckFill> {
    let decks = plan.extra.get("archetype").and_then(|a| a.get("lights")).and_then(|l| l.get("decks")).and_then(|d| d.as_array());
    let nums = |v: Option<&J>, n: usize| -> Vec<f64> {
        let a = v.and_then(|v| v.as_array());
        (0..n).map(|i| a.and_then(|a| a.get(i)).and_then(|x| x.as_f64()).unwrap_or(0.0)).collect()
    };
    decks
        .into_iter()
        .flatten()
        .filter_map(|d| {
            let (c, u, e, y) = (nums(d.get("centre"), 2), nums(d.get("u"), 2), nums(d.get("edges"), 4), nums(d.get("y"), 2));
            let f = DeckFill {
                centre: [c[0], c[1]],
                along: [u[0], u[1]],
                half_w: d.get("halfW").and_then(|v| v.as_f64()).unwrap_or(0.0),
                edges: [e[0], e[1], e[2], e[3]],
                y: [y[0], y[1]],
                storey: d.get("storey").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                lamps: d.get("lamps").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                lux: d.get("lux").and_then(|v| v.as_f64()).unwrap_or(0.0),
            };
            (f.half_w > 0.0 && f.area() > 0.0 && f.lux > 0.0).then_some(f)
        })
        .collect()
}

/// A piece of the footprint in the front's frame: w from `w[0]` to `w[1]`, s from `lo` to `hi`
/// (each at the two w's, straight between).
#[derive(Clone, Copy, Debug)]
struct Trap {
    w: [f64; 2],
    lo: [f64; 2],
    hi: [f64; 2],
}

impl Trap {
    fn area(&self) -> f64 {
        (self.w[1] - self.w[0]) * ((self.hi[0] - self.lo[0]) + (self.hi[1] - self.lo[1])) / 2.0
    }

    /// Its middle (world x, z), its edges as `DeckFill::edges` and its half width, `n` the front's
    /// across (the fill's w runs along (-u.z, u.x): flipped with it).
    fn placed(&self, origin: [f64; 2], u: [f64; 2], n: [f64; 2]) -> ([f64; 2], [f64; 4], f64) {
        let hw = (self.w[1] - self.w[0]) / 2.0;
        let wc = (self.w[0] + self.w[1]) / 2.0;
        let sc = (self.lo[0] + self.lo[1] + self.hi[0] + self.hi[1]) / 4.0;
        let flip = if n[0] * -u[1] + n[1] * u[0] < 0.0 { -1.0 } else { 1.0 };
        let edge = |e: [f64; 2]| [(e[0] + e[1]) / 2.0 - sc, flip * (e[1] - e[0]) / (2.0 * hw)];
        let (l, h) = (edge(self.lo), edge(self.hi));
        ([origin[0] + u[0] * sc + n[0] * wc, origin[1] + u[1] * sc + n[1] * wc], [l[0], l[1], h[0], h[1]], hw)
    }
}

/// The polygon `ring` (s, w) drawn in by `d` from every wall (each wall moved in along its
/// normal, each corner where its two walls' moved lines meet).
fn inset_ring(ring: &[[f64; 2]], d: f64) -> Vec<[f64; 2]> {
    let n = ring.len();
    let twice: f64 = (0..n).map(|i| ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1]).sum();
    let side = if twice > 0.0 { 1.0 } else { -1.0 };
    // the wall from i to i + 1 moved in: a point on it and its direction
    let moved = |i: usize| {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dz).max(1e-12);
        let inward = [-dz / l * side, dx / l * side];
        ([a[0] + inward[0] * d, a[1] + inward[1] * d], [dx / l, dz / l])
    };
    (0..n)
        .map(|i| {
            let (p, u) = moved((i + n - 1) % n);
            let (q, v) = moved(i);
            let cross = u[0] * v[1] - u[1] * v[0];
            if cross.abs() < 1e-9 {
                return q; // walls running on: the corner moved in with them
            }
            let t = ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / cross;
            [p[0] + u[0] * t, p[1] + u[1] * t]
        })
        .collect()
}

/// (`--garage-lights`) The footprint (in the front's frame, s along and w across), a half guard
/// in from its walls (a guard's inner face over a piece, its outer face off it), in trapezoids:
/// between the w's of consecutive corners each of its chords' ends runs straight along one wall,
/// so each chord there is one trapezoid; pieces whose walls run on are one. They tile it.
fn deck_trapezoids(sw: &[[f64; 2]]) -> Vec<Trap> {
    let inset = inset_ring(sw, GUARD_THICKNESS_M / 2.0);
    // the fewest corners that keep the deck: corners of no more than `cut` m2 cut off, until a
    // storey's light is in at most `DECK_PIECES` pieces or the next cut would take more than
    // `DECK_CUT_SHARE` of the deck
    let whole: f64 = trapezoids_of(&inset).iter().map(|t| t.area()).sum();
    let mut best = trapezoids_of(&inner_ring(&inset, 0.0));
    let mut cut = 0.5;
    while best.len() > DECK_PIECES && cut <= 256.0 {
        let next = trapezoids_of(&inner_ring(&inset, cut));
        if next.iter().map(|t| t.area()).sum::<f64>() < whole * (1.0 - DECK_CUT_SHARE) {
            break;
        }
        best = next;
        cut *= 2.0;
    }
    best
}

/// The most of a deck its fill may leave off to keep its pieces few.
const DECK_CUT_SHARE: f64 = 0.02;

/// The pieces a storey's light is cut in where its footprint's walls allow (more where they bend).
const DECK_PIECES: usize = 6;
/// How far a corner taken out may leave the walls bulging out past where they were (m): a near
/// straight corner bent out a little.
const DECK_BULGE_M: f64 = 0.04;

/// The ring with its corners taken out one by one while one cuts off no more than `cut` m2 of
/// it (a corner pointing out: the wall drawn straight across it, inside it; nothing else of the
/// ring in the cut) or bulges no more than `DECK_BULGE_M` past it (a corner pointing in).
fn inner_ring(ring: &[[f64; 2]], cut: f64) -> Vec<[f64; 2]> {
    let mut r = ring.to_vec();
    let twice = |r: &[[f64; 2]]| (0..r.len()).map(|i| r[i][0] * r[(i + 1) % r.len()][1] - r[(i + 1) % r.len()][0] * r[i][1]).sum::<f64>();
    let side = twice(&r).signum();
    while r.len() > 3 {
        let n = r.len();
        let mut best: Option<(f64, usize)> = None;
        for i in 0..n {
            let (a, b, c) = (r[(i + n - 1) % n], r[i], r[(i + 1) % n]);
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            let area = cross.abs() / 2.0;
            let ok = if cross * side > 0.0 {
                // out: nothing else of the ring in the triangle cut off
                let tri = [a, b, c];
                area <= cut
                    && !(0..n).filter(|&j| j != i && j != (i + n - 1) % n && j != (i + 1) % n).any(|j| {
                        let p = r[j];
                        let s = |u: [f64; 2], v: [f64; 2]| (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0]);
                        let (d0, d1, d2) = (s(tri[0], tri[1]), s(tri[1], tri[2]), s(tri[2], tri[0]));
                        (d0 >= 0.0 && d1 >= 0.0 && d2 >= 0.0) || (d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0)
                    })
            } else {
                let base = (c[0] - a[0]).hypot(c[1] - a[1]);
                base > 1e-9 && cross.abs() / base <= DECK_BULGE_M
            };
            if ok && best.is_none_or(|(e, _)| area < e) {
                best = Some((area, i));
            }
        }
        let Some((_, i)) = best else { break };
        r.remove(i);
    }
    r
}

/// The pieces of `ring` (s, w): see `deck_trapezoids`.
fn trapezoids_of(ring: &[[f64; 2]]) -> Vec<Trap> {
    // a chord's end at w along the wall it lies on across the band (wa, wb): linear in w
    let along = |wall: &[[f64; 2]; 2], w: f64| wall[0][0] + (wall[1][0] - wall[0][0]) * (w - wall[0][1]) / (wall[1][1] - wall[0][1]);
    let walls_at = |w: f64| -> Vec<[[f64; 2]; 2]> {
        let mut ws = vec![];
        for i in 0..ring.len() {
            let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
            if (p[1] > w) != (q[1] > w) {
                ws.push([p, q]);
            }
        }
        ws.sort_by(|a, b| along(a, w).total_cmp(&along(b, w)));
        ws
    };
    let mut ws: Vec<f64> = ring.iter().map(|p| p[1]).collect();
    ws.sort_by(|a, b| a.total_cmp(b));
    ws.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let mut out: Vec<Trap> = vec![];
    for b in ws.windows(2) {
        let (wa, wb) = (b[0], b[1]);
        let walls = walls_at((wa + wb) / 2.0);
        for pair in walls.chunks_exact(2) {
            let t = Trap { w: [wa, wb], lo: [along(&pair[0], wa), along(&pair[0], wb)], hi: [along(&pair[1], wa), along(&pair[1], wb)] };
            // the piece under it whose walls run on into this one's takes it
            let runs_on = |p: &Trap| {
                let slope = |a: [f64; 2], w: [f64; 2]| (a[1] - a[0]) / (w[1] - w[0]);
                (p.w[1] - t.w[0]).abs() < 1e-9
                    && (p.lo[1] - t.lo[0]).abs() < 1e-6
                    && (p.hi[1] - t.hi[0]).abs() < 1e-6
                    && (slope(p.lo, p.w) - slope(t.lo, t.w)).abs() < 1e-6
                    && (slope(p.hi, p.w) - slope(t.hi, t.w)).abs() < 1e-6
            };
            if let Some(p) = out.iter_mut().find(|p| runs_on(p)) {
                p.w[1] = t.w[1];
                p.lo[1] = t.lo[1];
                p.hi[1] = t.hi[1];
            } else {
                out.push(t);
            }
        }
    }
    out
}
