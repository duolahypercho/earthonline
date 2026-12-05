//! Kit building relief (`--kit-relief`, off by default in every run, tier and
//! `--play`): rooftop plant drawn as equipment, the roof's flashing, drains and
//! walkway pads, and copings with an overhang, a drip and bevelled arrises.
//!
//! It runs once on the finished plan, after the roof plant (`roof_plant::add`),
//! from the plan's own seed on its own random stream (`|kit-relief`), so every
//! roll the planner made before is untouched. With the switch off nothing here
//! runs: the plan, the cooked bytes and the tile cache key are as before
//! (`examples/relief_census.rs` digests the cook both ways).
//!
//! What it does, per building:
//! - Copings: a flat coping's rectangle becomes a weathered cap (the top falls
//!   to the roof side), with a drip lip under each overhang and 2 cm chamfers
//!   on the top arrises whose normals blend into the faces beside them
//!   (`mesh.rs` `bevel`), so the arris catches a highlight line.
//! - Flashing: the roof membrane runs up the inside of each parapet with a cant
//!   at its foot and a metal termination bar on top, and around penthouse and
//!   bulkhead bases.
//! - Plant: each packaged unit and condenser stands on a membrane-wrapped curb
//!   or on steel rails, in a painted steel casing, with a louvred coil section
//!   (dark coil behind slats), fan shrouds with grilles on top (or a front fan
//!   grille on a split condenser), service panels with seams and handles, a
//!   disconnect box, and a line set or conduit on supports to a pipe portal by
//!   the roof edge. Exhaust fans become mushroom fans on curbs, vent stacks and
//!   flues become round pipes with boots and caps, ducts stand on supports with
//!   flanged joints, hatches and skylights get frames, and a tower's cooling
//!   fan stack becomes a round shroud with a grille.
//! - Drains (domed strainers) and walkway pads from the roof access to the units.
//!
//! The cheap parts that read from afar (copings, flashing, curbs, rails, the
//! dark coil section, fan discs, casings) keep to rung 2 (new kinds no LOD list
//! names); sub-decimetre parts are `roof-plant-detail`, which rung 2 drops.
//! Finishes are the kit's existing ones (no new material entries): painted
//! steel, painted white, concrete precast, the roof's own finish.

use crate::classify::Classified;
use crate::elevation::{Part, PartArgs, Plan, Shape};
use crate::frame::{Basis, Frame, P2};
use crate::js::*;
use crate::rng::Rng;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// `--kit-relief` / `--no-kit-relief` (eo-app `kit_look_switch`).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether `--kit-relief` is on.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub const RELIEF_VERSION: &str = "kit-relief-v1";

/// The tile cache key's tag (`rules_cache_tag`): empty with the switch off.
pub fn cache_tag() -> String {
    if enabled() { RELIEF_VERSION.to_string() } else { String::new() }
}

/// Box faces a relief part draws (`mesh.rs` reads the part's `faces` meta):
/// the +n (w1) and -n (w0) faces, the +u (s1) and -u (s0) ends, top and bottom.
pub const F_WP: u32 = 1;
pub const F_WN: u32 = 2;
pub const F_SP: u32 = 4;
pub const F_SN: u32 = 8;
pub const F_TOP: u32 = 16;
pub const F_BOT: u32 = 32;
pub const F_ALL: u32 = 63;
const F_SIDES: u32 = F_WP | F_WN | F_SP | F_SN;
const F_UP: u32 = F_SIDES | F_TOP;

/// Sub-decimetre relief: rungs 0 and 1 (lod.rs drops it from rung 2).
const FINE: &str = crate::roof_plant::ROOF_DETAIL_KIND;
/// Relief kept through rung 2 (no LOD list names these kinds).
const CURB: &str = "relief-curb";
const FLASH: &str = "relief-flashing";
const FAN: &str = "relief-fan";
const LOUVRE: &str = "relief-louvre";
/// Vents keep the roof plant's kind (rung 2 drops it, as it drops the plant's vents today).
const VENT: &str = "roof-vent";
/// The plant body keeps the roof plant's kind (the far layer keeps the largest two).
const PLANT: &str = "roof-plant";

/// Material slots the relief adds to the plan (existing kit finishes only).
pub const CASING: &str = "reliefCasing";
pub const DARK: &str = "reliefDark";
pub const METAL: &str = "reliefMetal";
pub const GALV: &str = "reliefGalv";
pub const PAD: &str = "reliefPad";
const ROOF: &str = "roof";

/// Coping relief: chamfer on the top arrises, the drip lip's depth under each
/// overhang and the top's fall to the roof side (metres; INFERRED from precast
/// coping sections: 20-25 mm arrises, 25-30 mm drips, a 1:12 weathering).
const COPING_CHAMFER_M: f64 = 0.02;
const COPING_DRIP_M: f64 = 0.03;
const COPING_FALL_M: f64 = 0.025;
/// Base flashing up a parapet or curb (INFERRED: 200-300 mm upstands).
const FLASHING_M: f64 = 0.28;
/// Louvre slat pitch and thickness on a coil guard (INFERRED, 75-90 mm pitch).
const SLAT_PITCH_M: f64 = 0.115;
const SLAT_T_M: f64 = 0.022;

/// Apply the relief to a finished plan (called from `roof_plant::add` when on).
pub fn apply(plan: &mut Plan, frame: &Frame, c: &Classified) {
    copings(plan);
    let flat = !crate::roof_plant::has_pitched_roof(plan) && plan.parts.iter().any(|p| p.kind == "roof-slab");
    if !flat {
        return;
    }
    let base_y = if plan.base_y.is_finite() { plan.base_y } else { 0.0 };
    let ry = plan.envelope.wall_top + base_y;
    let ceiling = plan.envelope.roof_top + plan.envelope.roof_plant_allowance + base_y - 0.05;
    let area = if frame.area.is_finite() { frame.area } else { 0.0 };
    let residential = matches!(c.archetype, "bay-window-apartment" | "victorian-row" | "midcentury-stucco" | "stucco-row" | "edwardian-flats" | "cottage-garage");
    let mut rng = Rng::new(&format!("{}|kit-relief", c.seed));
    // the casing's paint by use and age: older and residential roofs mostly grey galvanized-look
    // enamel, newer commercial plant mostly the off-white factory finish (INFERRED shares).
    let white_share = if residential { 0.3 } else if c.year_built >= 1970.0 { 0.65 } else { 0.45 };
    let casing = if rng.next() < white_share { "painted-white" } else { "painted-steel-light" };
    for (slot, finish) in [(CASING, casing), (DARK, "painted-steel"), (METAL, "painted-steel-mid"), (GALV, "painted-steel-light"), (PAD, "concrete-precast")] {
        plan.materials.entry(slot.into()).or_insert_with(|| finish.into());
    }
    let pt = plan.parts.iter().filter(|p| p.kind == "parapet" && p.is_box()).map(|p| p.w1 - p.w0).fold(0.0f64, f64::max);
    let fb = frame.basis;
    let zb = Basis { origin: fb.origin, u: fb.n, n: [-fb.u[0], -fb.u[1]] };
    // fine relief per building, triangles (rung 0): bounded so a large roof's near pack stays near today's.
    let fine_cap = (1800.0 + area * 6.0).min(9000.0);
    let mut cx = Cx { plan, frame, fb, zb, ceiling, rng, fine_tris: 0.0, fine_cap, obstacles: vec![], drop: vec![], pt: pt.max(0.15), access: None };
    cx.collect_obstacles();
    flashing(&mut cx);
    let units = cx.units();
    for u in &units {
        cx.dress_unit(u);
    }
    cx.vents();
    cx.ducts();
    cx.hatches();
    cx.penthouses();
    cx.cooling_fans();
    cx.drains(ry, area);
    cx.pads(&units);
    let drop = std::mem::take(&mut cx.drop);
    if !drop.is_empty() {
        let mut i = 0usize;
        cx.plan.parts.retain(|_| {
            let keep = !drop.contains(&i);
            i += 1;
            keep
        });
    }
}

// ---------------------------------------------------------------------------
// Copings
// ---------------------------------------------------------------------------

/// The weathered, dripped and chamfered section in place of a flat coping's rectangle.
fn copings(plan: &mut Plan) {
    for part in plan.parts.iter_mut() {
        if part.kind != "coping" {
            continue;
        }
        let Shape::Profile(pr) = &part.shape else { continue };
        if pr.len() != 4 {
            continue;
        }
        let (mut w0, mut w1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for [w, y] in pr {
            w0 = w0.min(*w);
            w1 = w1.max(*w);
            y0 = y0.min(*y);
            y1 = y1.max(*y);
        }
        // a rectangle only (the flat section): every corner on the box
        let rect = pr.iter().all(|[w, y]| ((w - w0).abs() < 1e-6 || (w - w1).abs() < 1e-6) && ((y - y0).abs() < 1e-6 || (y - y1).abs() < 1e-6));
        let (h, depth) = (y1 - y0, w1 - w0);
        if !rect || h < 0.05 || depth < 0.12 {
            continue;
        }
        let c = COPING_CHAMFER_M.min(h * 0.2);
        let fall = COPING_FALL_M.min(h * 0.25);
        let d = COPING_DRIP_M.min(h * 0.4);
        // the outer overhang is w1 past the wall face (w = 0); the inner one the same past the parapet.
        // the drip lip under the street-side overhang (the roof side's is not seen)
        let lip = (w1 * 0.45).min(0.02);
        let prof = if w1 >= 0.025 {
            vec![[w1, y0 - d], [w1, y1 - c], [w1 - c, y1], [w0, y1 - fall], [w0, y0], [w1 - lip, y0], [w1 - lip, y0 - d]]
        } else {
            // no overhang to hang a drip from: the face runs down to the parapet top
            vec![[w1, y0], [w1, y1 - c], [w1 - c, y1], [w0, y1 - fall], [w0, y0]]
        };
        if w1 >= 0.025 {
            part.y0 = y0 - d;
        }
        part.shape = Shape::Profile(prof);
        let mut m = match &part.meta {
            J::Object(o) => o.clone(),
            _ => serde_json::Map::new(),
        };
        m.insert("bevel".into(), json!([1]));
        m.insert("relief".into(), json!(RELIEF_VERSION));
        part.meta = J::Object(m);
    }
}

// ---------------------------------------------------------------------------
// The relief context
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum UnitKind {
    /// A packaged rooftop unit: cabinet, coil section, fans on top, on a curb.
    Packaged,
    /// A top-discharge condenser: coil on four sides, one fan on top, on rails.
    TopCondenser,
    /// A side-discharge (split) condenser: a fan grille on its front, on a stand.
    SideCondenser,
}

#[derive(Clone, Debug)]
struct Unit {
    idx: usize,
    kind: UnitKind,
    /// plan rect x0, x1, z0, z1 and the unit's foot (its roof) and top
    r: [f64; 4],
    ry: f64,
    top: f64,
    name: String,
}

/// A unit's own frame: a along the long side (basis u), b across (basis n).
#[derive(Clone, Copy)]
struct Local {
    basis: Basis,
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
}

struct Cx<'a> {
    plan: &'a mut Plan,
    frame: &'a Frame,
    /// the plan basis (s = plan x, w = plan z) and the quarter turn of it (s = plan z, w = -plan x)
    fb: Basis,
    zb: Basis,
    ceiling: f64,
    rng: Rng,
    fine_tris: f64,
    fine_cap: f64,
    /// plan rects on the roof (x0, x1, z0, z1) that runs and pads keep off
    obstacles: Vec<[f64; 4]>,
    /// parts replaced by the relief, removed at the end
    drop: Vec<usize>,
    pt: f64,
    /// where the walkway pads start: before a bulkhead door (plan x, z, roof y)
    access: Option<(f64, f64, f64)>,
}

fn meta(part: &str, faces: u32) -> J {
    if faces == F_ALL {
        json!({ "roof": true, "part": part, "relief": RELIEF_VERSION })
    } else {
        json!({ "roof": true, "part": part, "relief": RELIEF_VERSION, "faces": faces })
    }
}

fn box_tris(faces: u32) -> f64 {
    2.0 * faces.count_ones() as f64
}

fn rect_hit(a: &[f64; 4], b: &[f64; 4], gap: f64) -> bool {
    a[0] < b[1] + gap && a[1] > b[0] - gap && a[2] < b[3] + gap && a[3] > b[2] - gap
}

impl Cx<'_> {
    fn affords(&self, kind: &str, tris: f64) -> bool {
        kind != FINE || self.fine_tris + tris <= self.fine_cap
    }
    fn spend(&mut self, kind: &str, tris: f64) {
        if kind == FINE {
            self.fine_tris += tris;
        }
    }

    /// A box in `basis` (s, y, w), drawing `faces`.
    #[allow(clippy::too_many_arguments)]
    fn bx(&mut self, basis: Basis, kind: &str, slot: &str, s0: f64, s1: f64, y0: f64, y1: f64, w0: f64, w1: f64, part: &str, faces: u32, cast: bool) -> Option<usize> {
        let t = box_tris(faces);
        if !self.affords(kind, t) {
            return None;
        }
        let y1 = y1.min(self.ceiling);
        let k = self.plan.add_box(&basis, PartArgs::new(kind, slot, s0, s1, y0, y1, w0, w1).shadow(cast).receive(true).meta(meta(part, faces)))?;
        self.spend(kind, t);
        Some(k)
    }

    /// A box on the plan (x, y, z).
    #[allow(clippy::too_many_arguments)]
    fn pbox(&mut self, kind: &str, slot: &str, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64, part: &str, faces: u32, cast: bool) -> Option<usize> {
        let b = self.fb;
        self.bx(b, kind, slot, x0, x1, y0, y1, z0, z1, part, faces, cast)
    }

    /// A box in a unit's frame (a, y, b).
    #[allow(clippy::too_many_arguments)]
    fn lbox(&mut self, l: &Local, kind: &str, slot: &str, a0: f64, a1: f64, y0: f64, y1: f64, b0: f64, b1: f64, part: &str, faces: u32, cast: bool) -> Option<usize> {
        self.bx(l.basis, kind, slot, a0, a1, y0, y1, b0, b1, part, faces, cast)
    }

    /// An upright n-gon prism about a plan point (smooth sides when `smooth`).
    #[allow(clippy::too_many_arguments)]
    fn prism(&mut self, kind: &str, slot: &str, cx: f64, cz: f64, r: f64, sides: usize, y0: f64, y1: f64, part: &str, caps: (bool, bool, bool), smooth: bool) -> Option<usize> {
        let (side, top, bottom) = caps;
        let n = sides as f64;
        let t = if side { 2.0 * n } else { 0.0 } + if top { n - 2.0 } else { 0.0 } + if bottom { n - 2.0 } else { 0.0 };
        let y1 = y1.min(self.ceiling);
        if !self.affords(kind, t) || !(y1 - y0 > 1e-3) || !(r > 1e-3) {
            return None;
        }
        let pts: Vec<P2> = (0..sides)
            .map(|i| {
                let a = std::f64::consts::TAU * (i as f64 + 0.5) / n;
                self.frame.to_world(cx + r * a.cos(), cz + r * a.sin())
            })
            .collect();
        let mut m = meta(part, F_ALL);
        if smooth {
            m["shade"] = json!("smooth");
        }
        let k = self.plan.add_prism(PartArgs {
            kind: kind.into(),
            slot: slot.into(),
            points: pts,
            y0,
            y1,
            cast_shadow: Some(true),
            receive_shadow: Some(true),
            meta: Some(m),
            side_faces: Some(side),
            ..Default::default()
        })?;
        self.plan.parts[k].top_cap = top;
        self.plan.parts[k].bottom_cap = bottom;
        self.spend(kind, t);
        Some(k)
    }

    /// A prism over world points offset outward by `out` (a band around a penthouse).
    #[allow(clippy::too_many_arguments)]
    fn band(&mut self, kind: &str, slot: &str, pts: &[P2], out: f64, y0: f64, y1: f64, part: &str) -> Option<usize> {
        let t = 2.0 * pts.len() as f64;
        let y1 = y1.min(self.ceiling);
        if pts.len() < 3 || !self.affords(kind, t) || !(y1 - y0 > 1e-3) {
            return None;
        }
        let off = offset_ring(pts, out);
        let k = self.plan.add_prism(PartArgs {
            kind: kind.into(),
            slot: slot.into(),
            points: off,
            y0,
            y1,
            cast_shadow: Some(false),
            receive_shadow: Some(true),
            meta: Some(meta(part, F_ALL)),
            side_faces: Some(true),
            ..Default::default()
        })?;
        self.plan.parts[k].top_cap = false;
        self.plan.parts[k].bottom_cap = false;
        self.spend(kind, t);
        Some(k)
    }

    /// A front plate (an n-gon disc) on a unit face: `pts` in (a, y), extruded b0..b1.
    #[allow(clippy::too_many_arguments)]
    fn plate(&mut self, l: &Local, kind: &str, slot: &str, ca: f64, cy: f64, r: f64, sides: usize, b0: f64, b1: f64, part: &str) -> Option<usize> {
        let n = sides as f64;
        let t = 2.0 * (n - 2.0) + 2.0 * n;
        if !self.affords(kind, t) {
            return None;
        }
        let pts: Vec<[f64; 2]> = (0..sides)
            .map(|i| {
                let a = std::f64::consts::TAU * (i as f64 + 0.5) / n;
                [ca + r * a.cos(), cy + r * a.sin()]
            })
            .collect();
        let k = self.plan.add_plate(
            &l.basis,
            PartArgs { kind: kind.into(), slot: slot.into(), w0: b0, w1: b1, profile: pts, cast_shadow: Some(false), receive_shadow: Some(true), meta: Some(meta(part, F_ALL)), ..Default::default() },
        )?;
        self.spend(kind, t);
        Some(k)
    }

    /// A round pipe (smooth hexagon) along a plan axis, from `a` to `b` along it at `c` across, centre height `yc`.
    #[allow(clippy::too_many_arguments)]
    fn pipe(&mut self, along_x: bool, a: f64, b: f64, c: f64, yc: f64, r: f64, slot: &str, part: &str) -> Option<usize> {
        let t = 12.0 + 8.0;
        if !self.affords(FINE, t) || (b - a).abs() < 0.02 {
            return None;
        }
        let (basis, wc) = if along_x { (self.fb, c) } else { (self.zb, -c) };
        let prof: Vec<[f64; 2]> = (0..6)
            .map(|i| {
                let t = std::f64::consts::TAU * i as f64 / 6.0;
                [wc + r * t.cos(), yc + r * t.sin()]
            })
            .collect();
        let mut m = meta(part, F_ALL);
        m["shade"] = json!("smooth");
        let k = self.plan.add_profile(&basis, PartArgs { kind: FINE.into(), slot: slot.into(), s0: a.min(b), s1: a.max(b), profile: prof, cast_shadow: Some(true), receive_shadow: Some(true), meta: Some(m), ..Default::default() })?;
        self.spend(FINE, t);
        Some(k)
    }

    /// A unit's local frame on its plan rect (a along the longer side).
    fn local(&self, r: [f64; 4]) -> Local {
        let [x0, x1, z0, z1] = r;
        if x1 - x0 >= z1 - z0 {
            Local { basis: self.fb, a0: x0, a1: x1, b0: z0, b1: z1 }
        } else {
            // zb: s = plan z, w = -plan x
            Local { basis: self.zb, a0: z0, a1: z1, b0: -x1, b1: -x0 }
        }
    }

    /// Plan rects of everything standing on the roof.
    fn collect_obstacles(&mut self) {
        let fb = self.fb;
        let mut out = vec![];
        for p in &self.plan.parts {
            let roofy = p.kind.starts_with("roof-") || p.kind == "cooling-tower" || p.kind == "chimney" || p.kind == "antenna";
            if !roofy || p.kind == "roof-slab" {
                continue;
            }
            match &p.shape {
                Shape::Box if p.basis == fb => out.push([p.s0, p.s1, p.w0, p.w1]),
                Shape::Prism(pts) => {
                    let (mut a, mut b, mut c, mut d) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                    for q in pts {
                        let l = self.frame.to_plan(q.x, q.z);
                        a = a.min(l.x);
                        b = b.max(l.x);
                        c = c.min(l.z);
                        d = d.max(l.z);
                    }
                    if a.is_finite() {
                        out.push([a, b, c, d]);
                    }
                }
                _ => {}
            }
        }
        self.obstacles = out;
    }

    /// Distance inside the roof edge of a plan point (positive inside).
    fn inside(&self, x: f64, z: f64) -> f64 {
        let w = self.frame.to_world(x, z);
        -self.frame.signed_distance(w.x, w.z)
    }

    /// The packaged units and condensers on the plan basis.
    fn units(&self) -> Vec<Unit> {
        let mut out = vec![];
        for (i, p) in self.plan.parts.iter().enumerate() {
            if !p.is_box() || p.basis != self.fb || !matches!(p.kind.as_str(), "roof-plant" | "roof-unit") {
                continue;
            }
            let name = p.meta.s("part").unwrap_or("").to_string();
            if name == "bmu-cradle" {
                continue;
            }
            let (w, d, h) = (p.s1 - p.s0, p.w1 - p.w0, p.y1 - p.y0);
            let (long, short) = (w.max(d), w.min(d));
            if h < 0.4 || long < 0.5 || short < 0.3 {
                continue;
            }
            // the deck's small inner box under a unit (elevation.rs layout_roof) is no unit
            if p.kind == "roof-unit" && h < 0.3 {
                continue;
            }
            let kind = if name == "split-condenser" || name == "mini-split" || (short / long < 0.62 && long < 1.7) {
                UnitKind::SideCondenser
            } else if long < 1.3 {
                UnitKind::TopCondenser
            } else {
                UnitKind::Packaged
            };
            out.push(Unit { idx: i, kind, r: [p.s0, p.s1, p.w0, p.w1], ry: p.y0 + 0.02, top: p.y1, name });
        }
        out
    }

    /// The roof plant's own crude dressing on a unit (curb ring, fan box, grille box): replaced.
    fn drop_old_dressing(&mut self, r: [f64; 4]) {
        let fb = self.fb;
        for (i, p) in self.plan.parts.iter().enumerate() {
            if !p.is_box() || p.basis != fb {
                continue;
            }
            let n = p.meta.s("part").unwrap_or("");
            if p.meta.s("relief").is_some() || !matches!(n, "unit-curb" | "fan-shroud" | "unit-grille") {
                continue;
            }
            let c = [(p.s0 + p.s1) * 0.5, (p.w0 + p.w1) * 0.5];
            if c[0] > r[0] - 0.1 && c[0] < r[1] + 0.1 && c[1] > r[2] - 0.1 && c[1] < r[3] + 0.1 {
                self.drop.push(i);
            }
        }
    }

    fn dress_unit(&mut self, u: &Unit) {
        let l = self.local(u.r);
        let (a0, a1, b0, b1) = (l.a0, l.a1, l.b0, l.b1);
        let (len, dep) = (a1 - a0, b1 - b0);
        // a unit the roof plant stood at the plant ceiling gives its fans room (the vertex clamp would flatten them)
        let top = if u.kind == UnitKind::SideCondenser { u.top.min(self.ceiling) } else { u.top.min(self.ceiling - 0.09) };
        let h = top - u.ry;
        let ry = u.ry;
        let flip = self.rng.next() < 0.5;
        // the base: a membrane-wrapped curb under a packaged unit, steel rails under a condenser
        let base = match u.kind {
            UnitKind::Packaged => (0.30 + self.rng.next() * 0.08).min(h - 0.55),
            _ => 0.14f64.min(h - 0.45),
        };
        if base < 0.06 {
            // too low to lift: the unit stays as it was
            return;
        }
        self.drop_old_dressing(u.r);
        self.drop.push(u.idx);
        let yb = ry + base;
        let yt = top;
        let lid = 0.045;
        let name = u.name.clone();
        match u.kind {
            UnitKind::Packaged => {
                let ins = 0.05;
                self.lbox(&l, CURB, ROOF, a0 + ins, a1 - ins, ry - 0.02, yb, b0 + ins, b1 - ins, "unit-curb", F_SIDES, true);
                // metal counterflashing at the curb's top
                self.lbox(&l, FINE, METAL, a0 + ins - 0.014, a1 - ins + 0.014, yb - 0.07, yb - 0.004, b0 + ins - 0.014, b1 - ins + 0.014, "curb-flashing", F_SIDES | F_BOT, false);
            }
            _ => {
                for bc in [b0 + dep * 0.16, b1 - dep * 0.16] {
                    self.lbox(&l, CURB, METAL, a0 - 0.1, a1 + 0.1, ry - 0.02, yb, bc - 0.04, bc + 0.04, "unit-rail", F_UP, true);
                }
                // rubber pads under the rail ends
                for bc in [b0 + dep * 0.16, b1 - dep * 0.16] {
                    for ac in [a0 - 0.02, a1 + 0.02] {
                        self.lbox(&l, FINE, DARK, ac - 0.09, ac + 0.09, ry - 0.02, ry + 0.035, bc - 0.08, bc + 0.08, "rail-pad", F_UP, false);
                    }
                }
            }
        }
        // the lid, with a small overhang
        self.lbox(&l, PLANT, CASING, a0 - 0.02, a1 + 0.02, yt - lid, yt, b0 - 0.02, b1 + 0.02, &name, F_SIDES | F_TOP | F_BOT, true);
        let body_top = yt - lid;
        match u.kind {
            UnitKind::Packaged => {
                // the coil section at one end (38-50 % of the length), the cabinet beside it
                let f = 0.38 + self.rng.next() * 0.12;
                let (c0, c1, k0, k1) = if flip { (a0, a0 + len * f, a0 + len * f, a1) } else { (a1 - len * f, a1, a0, a1 - len * f) };
                self.lbox(&l, PLANT, CASING, k0, k1, yb, body_top, b0, b1, &name, F_SIDES | F_BOT, true);
                let coil_end = if flip { F_SN } else { F_SP };
                self.coil(&l, c0, c1, yb, body_top, coil_end, &name);
                self.panels(&l, k0, k1, yb, body_top, if flip { F_SP } else { F_SN });
                // fans over the coil section
                let fans = if c1 - c0 > 1.25 { 2 } else { 1 };
                let fr = ((c1 - c0) / fans as f64).min(dep) * 0.4;
                for k in 0..fans {
                    let ac = c0 + (c1 - c0) * (k as f64 + 0.5) / fans as f64;
                    self.fan(&l, ac, (b0 + b1) * 0.5, fr, yt);
                }
                // the disconnect box on the cabinet's end, and a conduit to the roof edge
                let (ae, dir) = if flip { (a1, 1.0) } else { (a0, -1.0) };
                let bc = b0 + dep * 0.3;
                let (ea0, ea1) = if dir > 0.0 { (ae, ae + 0.12) } else { (ae - 0.12, ae) };
                self.lbox(&l, FINE, METAL, ea0, ea1, yb + 0.22, (yb + 0.56).min(body_top - 0.05), bc - 0.13, bc + 0.13, "disconnect", F_ALL & !F_BOT, false);
                self.run(u, &l, (ae + dir * 0.12, bc), yb + 0.24, false);
            }
            UnitKind::TopCondenser => {
                self.coil(&l, a0, a1, yb, body_top, F_SP | F_SN, &name);
                self.fan(&l, (a0 + a1) * 0.5, (b0 + b1) * 0.5, len.min(dep) * 0.4, yt);
                let ae = if flip { a1 } else { a0 };
                let dir = if flip { 1.0 } else { -1.0 };
                self.run(u, &l, (ae + dir * 0.06, b0 + dep * 0.75), yb + 0.2, true);
            }
            UnitKind::SideCondenser => {
                self.lbox(&l, PLANT, CASING, a0, a1, yb, body_top, b0, b1, &name, F_SIDES | F_BOT, true);
                // the fan grille on the front, the coil guard on the back
                let (front, fw0, fw1, back_b) = if flip { (F_WP, b1, b1 + 0.018, b0) } else { (F_WN, b0 - 0.018, b0, b1) };
                let _ = front;
                let hb = body_top - yb;
                let gr = (hb * 0.4).min(len * 0.3);
                let ga = a0 + len * 0.4;
                let gy = yb + hb * 0.5;
                let (rw0, rw1) = if flip { (b1, b1 + 0.008) } else { (b0 - 0.008, b0) };
                self.plate(&l, FINE, CASING, ga, gy, gr * 1.1, 12, rw0, rw1, "fan-ring");
                self.plate(&l, FINE, DARK, ga, gy, gr, 12, fw0, fw1, "fan-grille");
                for (da, dy) in [(1.0, 0.0), (0.0, 1.0)] {
                    let (ha, hy) = (gr * da + 0.008, gr * dy + 0.008);
                    let (gw0, gw1) = if flip { (b1 + 0.018, b1 + 0.028) } else { (b0 - 0.028, b0 - 0.018) };
                    self.lbox(&l, FINE, METAL, ga - ha, ga + ha, gy - hy, gy + hy, gw0, gw1, "fan-guard", F_ALL, false);
                }
                // coil guard slats on the back face and on the far end
                let (cb0, cb1) = if flip { (back_b - 0.004, back_b + 0.03) } else { (back_b - 0.03, back_b + 0.004) };
                self.lbox(&l, FINE, DARK, a0 + 0.06, a1 - 0.06, yb + 0.06, body_top - 0.05, cb0.min(cb1), cb0.max(cb1), "coil-back", if flip { F_WN } else { F_WP }, false);
                let mut y = yb + 0.08;
                while y + SLAT_T_M < body_top - 0.06 {
                    let (sb0, sb1) = if flip { (back_b - 0.016, back_b - 0.004) } else { (back_b + 0.004, back_b + 0.016) };
                    if self.lbox(&l, FINE, CASING, a0 + 0.06, a1 - 0.06, y, y + SLAT_T_M, sb0, sb1, "coil-slat", (if flip { F_WN } else { F_WP }) | F_TOP, false).is_none() {
                        break;
                    }
                    y += SLAT_PITCH_M;
                }
                // service panel seams on the end with the valves
                let ae = if flip { a0 } else { a1 };
                let dir = if flip { -1.0 } else { 1.0 };
                self.run(u, &l, (ae + dir * 0.06, b0 + dep * 0.5), yb + 0.18, true);
            }
        }
        // the unit's plan rect, with its base, for the runs and pads that follow
        self.obstacles.push([u.r[0] - 0.12, u.r[1] + 0.12, u.r[2] - 0.12, u.r[3] + 0.12]);
    }

    /// A coil section: a dark coil inset behind casing posts and rails, slats on the
    /// long faces and on the ends named by `ends` (F_SP / F_SN).
    #[allow(clippy::too_many_arguments)]
    fn coil(&mut self, l: &Local, c0: f64, c1: f64, yb: f64, top: f64, ends: u32, name: &str) {
        let (b0, b1) = (l.b0, l.b1);
        let ins = 0.045;
        let e0 = if ends & F_SN != 0 { ins } else { 0.0 };
        let e1 = if ends & F_SP != 0 { ins } else { 0.0 };
        self.lbox(l, PLANT, DARK, c0 + e0, c1 - e1, yb, top, b0 + ins, b1 - ins, name, F_SIDES | F_BOT, true);
        let post = 0.05;
        // corner posts (at the coil's free corners) and the base and head rails
        for (pa, end) in [(c0, F_SN), (c1, F_SP)] {
            if ends & end == 0 {
                continue;
            }
            let (pa0, pa1) = if end == F_SN { (pa, pa + post) } else { (pa - post, pa) };
            for (pb0, pb1) in [(b0, b0 + post), (b1 - post, b1)] {
                self.lbox(l, FINE, CASING, pa0, pa1, yb, top, pb0, pb1, "coil-post", F_SIDES, false);
            }
        }
        self.lbox(l, FINE, CASING, c0, c1, yb, yb + 0.07, b0, b1, "coil-base", F_SIDES | F_TOP, false);
        self.lbox(l, FINE, CASING, c0, c1, top - 0.05, top, b0, b1, "coil-head", F_SIDES | F_BOT, false);
        // slats: long faces, then the ends
        let (lo, hi) = (yb + 0.09, top - 0.065);
        let mut y = lo;
        while y + SLAT_T_M <= hi {
            let ok_a = self.lbox(l, FINE, CASING, c0 + e0 * 0.5, c1 - e1 * 0.5, y, y + SLAT_T_M, b1 - 0.035, b1 - 0.008, "coil-slat", F_WP | F_TOP, false);
            let ok_b = self.lbox(l, FINE, CASING, c0 + e0 * 0.5, c1 - e1 * 0.5, y, y + SLAT_T_M, b0 + 0.008, b0 + 0.035, "coil-slat", F_WN | F_TOP, false);
            for (end, a_lo, a_hi, face) in [(F_SP, c1 - 0.035, c1 - 0.008, F_SP), (F_SN, c0 + 0.008, c0 + 0.035, F_SN)] {
                if ends & end != 0 {
                    self.lbox(l, FINE, CASING, a_lo, a_hi, y, y + SLAT_T_M, b0 + post, b1 - post, "coil-slat", face | F_TOP, false);
                }
            }
            if ok_a.is_none() && ok_b.is_none() {
                break;
            }
            y += SLAT_PITCH_M;
        }
    }

    /// Service panels with seams and handles on a cabinet's two long faces and the end `end`.
    #[allow(clippy::too_many_arguments)]
    fn panels(&mut self, l: &Local, k0: f64, k1: f64, yb: f64, top: f64, end: u32) {
        let (b0, b1) = (l.b0, l.b1);
        let gap = 0.012;
        let proud = 0.008;
        let (p0, p1) = (yb + 0.07, top - 0.05);
        if p1 - p0 < 0.25 {
            return;
        }
        let n = ((k1 - k0) / 0.72).round().max(1.0) as usize;
        let step = (k1 - k0) / n as f64;
        for i in 0..n {
            let s0 = k0 + step * i as f64 + gap;
            let s1 = k0 + step * (i + 1) as f64 - gap;
            for (w0, w1, face) in [(b1, b1 + proud, F_WP), (b0 - proud, b0, F_WN)] {
                if self.lbox(l, FINE, CASING, s0, s1, p0, p1, w0, w1, "service-panel", face | F_TOP | F_SP | F_SN, false).is_none() {
                    return;
                }
                let hs = if i % 2 == 0 { s1 - 0.09 } else { s0 + 0.06 };
                let (hw0, hw1) = if face == F_WP { (b1 + proud, b1 + proud + 0.022) } else { (b0 - proud - 0.022, b0 - proud) };
                let hy = (p0 + p1) * 0.5;
                self.lbox(l, FINE, DARK, hs, hs + 0.03, hy - 0.07, hy + 0.07, hw0, hw1, "panel-handle", face | F_TOP, false);
            }
        }
        // the end panel
        let (ea0, ea1, face) = if end == F_SN { (k0 - proud, k0, F_SN) } else { (k1, k1 + proud, F_SP) };
        let nb = ((b1 - b0) / 0.7).round().max(1.0) as usize;
        let bstep = (b1 - b0) / nb as f64;
        for i in 0..nb {
            let w0 = b0 + bstep * i as f64 + gap;
            let w1 = b0 + bstep * (i + 1) as f64 - gap;
            self.lbox(l, FINE, CASING, ea0, ea1, p0, p1, w0, w1, "service-panel", face | F_TOP | F_WP | F_WN, false);
        }
    }

    /// A fan on a unit's lid: shroud ring, dark grille disc set into it, guard bars and hub.
    fn fan(&mut self, l: &Local, ac: f64, bc: f64, r: f64, top: f64) {
        if r < 0.12 {
            return;
        }
        let (x, z) = local_to_plan(l, ac, bc, self.fb == l.basis);
        // the dark fan disc on the lid (to rung 2), the shroud ring round it, guard bars and hub (near rung)
        self.prism(FAN, DARK, x, z, r * 0.97, 10, top, top + 0.03, "fan-grille", (false, true, false), false);
        self.prism(FINE, CASING, x, z, r, 10, top - 0.005, top + 0.07, "fan-shroud", (true, false, false), true);
        let gy = top + 0.055;
        let w = 0.011;
        self.pbox(FINE, METAL, x - r * 0.95, x + r * 0.95, gy, gy + 0.012, z - w, z + w, "fan-guard", F_TOP | F_WP | F_WN, false);
        self.pbox(FINE, METAL, x - w, x + w, gy, gy + 0.012, z - r * 0.95, z + r * 0.95, "fan-guard", F_TOP | F_SP | F_SN, false);
        self.prism(FINE, METAL, x, z, r * 0.17, 6, top + 0.03, gy, "fan-hub", (true, true, false), true);
    }

    /// A line set (condensers) or a conduit (packaged units) from a unit to a pipe portal
    /// by the roof edge: out of the unit at `from` (local a, b), down to the roof, along it on supports.
    fn run(&mut self, u: &Unit, l: &Local, from: (f64, f64), y_out: f64, line_set: bool) {
        let along_a = l.basis == self.fb;
        let (sx, sz) = local_to_plan(l, from.0, from.1, along_a);
        // the unit's inside, seen from the start: never run back through it
        let (ucx, ucz) = ((u.r[0] + u.r[1]) * 0.5, (u.r[2] + u.r[3]) * 0.5);
        let inward = if along_a { [(ucx - sx).signum(), 0.0] } else { [0.0, (ucz - sz).signum()] };
        // the four plan directions, nearest edge first, keeping clear of everything on the roof
        let mut best: Option<(f64, [f64; 2])> = None;
        let start = (self.rng.next() * 4.0) as usize;
        for k in 0..4 {
            let dir = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]][(start + k) % 4];
            if dir == inward {
                continue;
            }
            let mut t = 0.0;
            let margin = self.pt + 0.45;
            let mut ok = true;
            while t < 9.0 {
                let (x, z) = (sx + dir[0] * (t + 0.25), sz + dir[1] * (t + 0.25));
                if self.inside(x, z) < margin {
                    break;
                }
                let probe = [x.min(x - dir[0] * 0.25) - 0.08, x.max(x - dir[0] * 0.25) + 0.08, z.min(z - dir[1] * 0.25) - 0.08, z.max(z - dir[1] * 0.25) + 0.08];
                if self.obstacles.iter().any(|o| rect_hit(o, &probe, 0.0) && !rect_hit(o, &[u.r[0], u.r[1], u.r[2], u.r[3]], 0.13)) {
                    ok = false;
                    break;
                }
                t += 0.25;
            }
            if !ok || t < 0.75 {
                continue;
            }
            if best.is_none_or(|b| t < b.0) {
                best = Some((t, dir));
            }
        }
        let Some((len, dir)) = best else { return };
        let ry = u.ry;
        let (ex, ez) = (sx + dir[0] * len, sz + dir[1] * len);
        let along_x = dir[0] != 0.0;
        // across offsets of the two lines (a line set: insulated suction line and liquid line)
        let lines: &[(f64, f64, &str)] = if line_set { &[(0.0, 0.026, DARK), (0.075, 0.011, METAL)] } else { &[(0.0, 0.013, GALV)] };
        let yc = ry + 0.055;
        for &(off, r, slot) in lines {
            let (px, pz) = if along_x { (sx, sz + off) } else { (sx + off, sz) };
            // the drop from the unit to the roof run
            self.pbox(FINE, slot, px - r, px + r, yc - r, y_out, pz - r, pz + r, "line-drop", F_SIDES | F_TOP, false);
            if along_x {
                self.pipe(true, px, ex, pz, yc + r, r, slot, "line-run");
            } else {
                self.pipe(false, pz, ez, px, yc + r, r, slot, "line-run");
            }
        }
        // supports every 2.5 m
        let n = (len / 2.5).floor() as usize;
        for i in 0..=n {
            let t = (0.3 + 2.5 * i as f64).min(len - 0.2);
            let (x, z) = (sx + dir[0] * t, sz + dir[1] * t);
            let (hx, hz) = if along_x { (0.05, 0.14) } else { (0.14, 0.05) };
            let (ox, oz) = if along_x { (0.0, 0.03) } else { (0.03, 0.0) };
            self.pbox(FINE, DARK, x - hx + ox, x + hx + ox, ry - 0.01, yc, z - hz + oz, z + hz + oz, "line-support", F_UP, false);
        }
        // the pipe portal: a membrane curb with a cap the lines turn down into
        let (pcx, pcz) = (ex + dir[0] * 0.16, ez + dir[1] * 0.16);
        let (pcx, pcz) = if along_x { (pcx, pcz + 0.035) } else { (pcx + 0.035, pcz) };
        self.pbox(FINE, ROOF, pcx - 0.17, pcx + 0.17, ry - 0.02, ry + 0.3, pcz - 0.17, pcz + 0.17, "pipe-portal", F_SIDES, true);
        self.pbox(FINE, METAL, pcx - 0.2, pcx + 0.2, ry + 0.3, ry + 0.35, pcz - 0.2, pcz + 0.2, "pipe-portal-cap", F_ALL & !F_BOT, true);
        let (lo, hi) = (sx.min(ex), sx.max(ex));
        let (zlo, zhi) = (sz.min(ez), sz.max(ez));
        self.obstacles.push([lo - 0.15, hi + 0.15, zlo - 0.15, zhi + 0.15]);
        self.obstacles.push([pcx - 0.25, pcx + 0.25, pcz - 0.25, pcz + 0.25]);
    }

    /// Exhaust fans to mushroom fans on curbs; vent stacks and flues to round pipes with boots and caps.
    fn vents(&mut self) {
        let fb = self.fb;
        let list: Vec<(usize, String, [f64; 4], f64, f64)> = self
            .plan
            .parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_box() && p.basis == fb && p.kind == "roof-vent")
            .map(|(i, p)| (i, p.meta.s("part").unwrap_or("").to_string(), [p.s0, p.s1, p.w0, p.w1], p.y0, p.y1))
            .collect();
        for (i, name, r, y0, y1) in list {
            let (cx, cz) = ((r[0] + r[1]) * 0.5, (r[2] + r[3]) * 0.5);
            let side = (r[1] - r[0]).min(r[3] - r[2]);
            let ry = y0 + 0.02;
            let h = y1 - ry;
            match name.as_str() {
                "exhaust-fan" if h > 0.3 => {
                    self.drop.push(i);
                    let curb = (h * 0.45).clamp(0.2, 0.32);
                    self.pbox(VENT, ROOF, cx - side * 0.5, cx + side * 0.5, ry - 0.02, ry + curb, cz - side * 0.5, cz + side * 0.5, "fan-curb", F_SIDES, true);
                    self.pbox(FINE, METAL, cx - side * 0.5 - 0.012, cx + side * 0.5 + 0.012, ry + curb - 0.05, ry + curb + 0.012, cz - side * 0.5 - 0.012, cz + side * 0.5 + 0.012, "fan-curb-cap", F_ALL & !F_BOT, false);
                    let neck = ry + curb + 0.012;
                    let hood0 = neck + (h - curb) * 0.35;
                    self.prism(VENT, DARK, cx, cz, side * 0.3, 8, neck, hood0, "fan-neck", (true, false, false), true);
                    self.prism(VENT, CASING, cx, cz, side * 0.6, 12, hood0, hood0 + (y1 - hood0) * 0.45, "fan-hood", (true, false, true), true);
                    self.prism(VENT, CASING, cx, cz, side * 0.44, 12, hood0 + (y1 - hood0) * 0.45, y1, "fan-dome", (true, true, false), true);
                }
                "vent-stack" | "flue" => {
                    self.drop.push(i);
                    let flue = name == "flue";
                    let rr = side * if flue { 0.42 } else { 0.5 };
                    let slot = if flue || self.rng.next() < 0.5 { GALV } else { DARK };
                    self.prism(VENT, slot, cx, cz, rr, if flue { 8 } else { 6 }, ry - 0.02, y1, &name, (true, true, false), true);
                    self.prism(FINE, ROOF, cx, cz, rr * 1.9, 6, ry - 0.02, ry + 0.06, "vent-boot", (true, true, false), true);
                    if flue {
                        // a rain cap on legs above the flue
                        self.prism(FINE, GALV, cx, cz, rr * 1.5, 8, y1 + 0.12, y1 + 0.18, "flue-cap", (true, true, true), true);
                    }
                }
                _ => {}
            }
        }
        // the roof plant's square flue caps give way to the round ones
        for (i, p) in self.plan.parts.iter().enumerate() {
            if p.is_box() && p.basis == fb && p.meta.s("part") == Some("flue-cap") && p.meta.s("relief").is_none() {
                self.drop.push(i);
            }
        }
    }

    /// Ducts on supports, with flanged joints.
    fn ducts(&mut self) {
        let fb = self.fb;
        let list: Vec<(usize, [f64; 4], f64, f64)> = self
            .plan
            .parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_box() && p.basis == fb && p.kind == "roof-duct")
            .map(|(i, p)| (i, [p.s0, p.s1, p.w0, p.w1], p.y0, p.y1))
            .collect();
        let ry0 = self.plan.envelope.wall_top + self.plan.base_y;
        for (i, r, y0, y1) in list {
            let ry = if (y0 - (ry0 - 0.02)).abs() < 0.05 { y0 + 0.02 } else { ry0 };
            let (d0, d1) = (y0, y1);
            self.plan.parts[i].slot = GALV.into();
            let along_x = r[1] - r[0] >= r[3] - r[2];
            let (a0, a1, c0, c1) = if along_x { (r[0], r[1], r[2], r[3]) } else { (r[2], r[3], r[0], r[1]) };
            let len = a1 - a0;
            // a raised duct's supports every 1.8 m: a strut under it on two posts
            if d0 > ry + 0.06 {
                let n = (len / 2.4).ceil().max(1.0) as usize;
                for k in 0..=n {
                    let t = a0 + 0.25 + (len - 0.5) * k as f64 / n as f64;
                    let (x0, x1, z0, z1) = if along_x { (t - 0.04, t + 0.04, c0 - 0.06, c1 + 0.06) } else { (c0 - 0.06, c1 + 0.06, t - 0.04, t + 0.04) };
                    self.pbox(FINE, METAL, x0, x1, d0 - 0.05, d0, z0, z1, "duct-strut", F_SIDES | F_BOT, true);
                    for c in [c0 - 0.04, c1 + 0.04] {
                        let (px0, px1, pz0, pz1) = if along_x { (t - 0.025, t + 0.025, c - 0.025, c + 0.025) } else { (c - 0.025, c + 0.025, t - 0.025, t + 0.025) };
                        self.pbox(FINE, METAL, px0, px1, ry - 0.02, d0 - 0.05, pz0, pz1, "duct-post", F_SIDES, true);
                    }
                }
            }
            // flanged joints every 1.6 m
            let m = (len / 1.6).floor() as usize;
            for k in 1..=m {
                let t = a0 + len * k as f64 / (m + 1) as f64;
                let (x0, x1, z0, z1) = if along_x { (t - 0.02, t + 0.02, c0 - 0.018, c1 + 0.018) } else { (c0 - 0.018, c1 + 0.018, t - 0.02, t + 0.02) };
                let faces = if along_x { F_WP | F_WN | F_TOP | F_SP | F_SN } else { F_SP | F_SN | F_TOP | F_WP | F_WN };
                self.pbox(FINE, GALV, x0, x1, d0 - 0.018, d1 + 0.018, z0, z1, "duct-flange", faces, false);
            }
        }
    }

    /// Roof hatches and skylights: frames, handles, glass.
    fn hatches(&mut self) {
        let fb = self.fb;
        let list: Vec<(usize, String, String, [f64; 4], f64, f64)> = self
            .plan
            .parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_box() && p.basis == fb && p.meta.s("relief").is_none() && matches!(p.kind.as_str(), "roof-hatch" | "roof-curb" | "roof-skylight" | "roof-plant-detail"))
            .map(|(i, p)| (i, p.kind.clone(), p.meta.s("part").unwrap_or("").to_string(), [p.s0, p.s1, p.w0, p.w1], p.y0, p.y1))
            .collect();
        for (i, kind, name, r, _y0, y1) in list {
            match (kind.as_str(), name.as_str()) {
                ("roof-hatch", "hatch") | ("roof-hatch", "skylight") => {
                    // the hatch curb is steel; the lid (its detail box) is given a frame, a handle and hinges
                    self.plan.parts[i].slot = CASING.into();
                    let (x0, x1, z0, z1) = (r[0], r[1], r[2], r[3]);
                    if name == "skylight" {
                        self.pbox(FINE, "skylightGlass", x0 + 0.06, x1 - 0.06, y1 + 0.02, y1 + 0.07, z0 + 0.06, z1 - 0.06, "skylight-glass", F_TOP | F_SIDES, false);
                        self.plan.materials.entry("skylightGlass".into()).or_insert_with(|| "glass-sky".into());
                        self.frame_bars(x0, x1, z0, z1, y1 + 0.02, y1 + 0.085);
                    } else {
                        self.pbox(FINE, METAL, x1 + 0.05, x1 + 0.08, y1, y1 + 0.05, (z0 + z1) * 0.5 - 0.09, (z0 + z1) * 0.5 + 0.09, "hatch-handle", F_ALL & !F_BOT, false);
                        for zc in [z0 + 0.15, z1 - 0.15] {
                            self.pbox(FINE, METAL, x0 - 0.08, x0 - 0.05, y1 - 0.02, y1 + 0.05, zc - 0.06, zc + 0.06, "hatch-hinge", F_ALL & !F_BOT, false);
                        }
                    }
                }
                ("roof-plant-detail", n) if n.ends_with("-lid") => {
                    self.plan.parts[i].slot = CASING.into();
                }
                ("roof-curb", "skylight-curb") => {
                    self.plan.parts[i].slot = ROOF.into();
                    self.pbox(FINE, METAL, r[0] - 0.014, r[1] + 0.014, y1 - 0.06, y1 + 0.012, r[2] - 0.014, r[3] + 0.014, "skylight-flashing", F_ALL & !F_BOT, false);
                }
                ("roof-skylight", "skylight-pane") => {
                    self.frame_bars(r[0], r[1], r[2], r[3], y1 - 0.02, y1 + 0.03);
                }
                ("roof-curb", "bulkhead-cap") | ("roof-curb", "overrun-cap") | ("roof-curb", "penthouse-cap") | ("roof-curb", "unit-curb") => {
                    // a sheet-metal cap, not the wall's own finish
                    if name != "unit-curb" {
                        self.plan.parts[i].slot = METAL.into();
                    }
                }
                _ => {}
            }
        }
    }

    /// An aluminium frame and one mullion around a glazed rect.
    #[allow(clippy::too_many_arguments)]
    fn frame_bars(&mut self, x0: f64, x1: f64, z0: f64, z1: f64, y0: f64, y1: f64) {
        let t = 0.045;
        let (fx, fz) = (F_TOP | F_WP | F_WN, F_TOP | F_SP | F_SN);
        self.pbox(FINE, DARK, x0, x1, y0, y1, z0, z0 + t, "skylight-frame", fx, false);
        self.pbox(FINE, DARK, x0, x1, y0, y1, z1 - t, z1, "skylight-frame", fx, false);
        self.pbox(FINE, DARK, x0, x0 + t, y0, y1, z0 + t, z1 - t, "skylight-frame", fz, false);
        self.pbox(FINE, DARK, x1 - t, x1, y0, y1, z0 + t, z1 - t, "skylight-frame", fz, false);
        if x1 - x0 >= z1 - z0 {
            let m = (x0 + x1) * 0.5;
            self.pbox(FINE, DARK, m - 0.02, m + 0.02, y0, y1 - 0.01, z0 + t, z1 - t, "skylight-mullion", fz, false);
        } else {
            let m = (z0 + z1) * 0.5;
            self.pbox(FINE, DARK, x0 + t, x1 - t, y0, y1 - 0.01, m - 0.02, m + 0.02, "skylight-mullion", fx, false);
        }
    }

    /// Base flashing around bulkheads and penthouses; a door on a stair bulkhead; a louvre band on a tower's penthouse.
    fn penthouses(&mut self) {
        let fb = self.fb;
        let list: Vec<(usize, Part)> = self.plan.parts.iter().enumerate().filter(|(_, p)| matches!(p.kind.as_str(), "roof-bulkhead" | "roof-penthouse")).map(|(i, p)| (i, p.clone())).collect();
        for (_i, p) in list {
            let ry = p.y0 + 0.02;
            let h = p.y1 - ry;
            match &p.shape {
                Shape::Box if p.basis == fb => {
                    let (x0, x1, z0, z1) = (p.s0, p.s1, p.w0, p.w1);
                    self.pbox(FLASH, ROOF, x0 - 0.018, x1 + 0.018, ry - 0.02, ry + FLASHING_M, z0 - 0.018, z1 + 0.018, "base-flashing", F_SIDES, false);
                    self.pbox(FINE, METAL, x0 - 0.03, x1 + 0.03, ry + FLASHING_M - 0.01, ry + FLASHING_M + 0.035, z0 - 0.03, z1 + 0.03, "termination-bar", F_SIDES | F_TOP | F_BOT, false);
                    let name = p.meta.s("part").unwrap_or("");
                    if name == "stair-bulkhead" && h > 1.95 {
                        self.door(x0, x1, z0, z1, ry, h);
                    }
                }
                Shape::Prism(pts) => {
                    self.band(FLASH, ROOF, pts, 0.018, ry - 0.02, ry + FLASHING_M, "base-flashing");
                    if h > 2.2 {
                        // a mechanical penthouse's louvre band: a dark band and fins across it
                        let (l0, l1) = (p.y1 - 1.35f64.min(h * 0.45), p.y1 - 0.35);
                        self.band(LOUVRE, DARK, pts, 0.012, l0, l1, "penthouse-louvre");
                        let mut y = l0 + 0.04;
                        while y + 0.035 < l1 {
                            if self.band(FINE, &p.slot.clone(), pts, 0.045, y, y + 0.035, "louvre-fin").is_none() {
                                break;
                            }
                            y += 0.16;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// A steel door in a frame on the bulkhead face with the most roof before it.
    #[allow(clippy::too_many_arguments)]
    fn door(&mut self, x0: f64, x1: f64, z0: f64, z1: f64, ry: f64, h: f64) {
        let (cx, cz) = ((x0 + x1) * 0.5, (z0 + z1) * 0.5);
        let faces = [(cx, z1 + 1.2, 0), (cx, z0 - 1.2, 1), (x1 + 1.2, cz, 2), (x0 - 1.2, cz, 3)];
        let Some(&(_, _, f)) = faces.iter().max_by(|a, b| self.inside(a.0, a.1).partial_cmp(&self.inside(b.0, b.1)).unwrap_or(std::cmp::Ordering::Equal)) else { return };
        let dh = (h - 0.3).min(2.05);
        let dw = 0.9f64.min(if f < 2 { x1 - x0 } else { z1 - z0 } - 0.4);
        if dw < 0.6 {
            return;
        }
        let (fr, dp) = (0.06, 0.03);
        match f {
            0 | 1 => {
                let (w0, w1) = if f == 0 { (z1, z1 + dp) } else { (z0 - dp, z0) };
                let (fw0, fw1) = if f == 0 { (z1, z1 + dp + 0.02) } else { (z0 - dp - 0.02, z0) };
                self.pbox(FINE, METAL, cx - dw * 0.5, cx + dw * 0.5, ry + 0.05, ry + dh, w0, w1, "bulkhead-door", F_ALL & !F_BOT, false);
                self.pbox(FINE, CASING, cx - dw * 0.5 - fr, cx - dw * 0.5, ry, ry + dh + fr, fw0, fw1, "door-frame", F_ALL & !F_BOT, false);
                self.pbox(FINE, CASING, cx + dw * 0.5, cx + dw * 0.5 + fr, ry, ry + dh + fr, fw0, fw1, "door-frame", F_ALL & !F_BOT, false);
                self.pbox(FINE, CASING, cx - dw * 0.5, cx + dw * 0.5, ry + dh, ry + dh + fr, fw0, fw1, "door-frame", F_ALL & !F_BOT, false);
                self.pbox(FINE, DARK, cx - 0.1, cx + 0.1, ry + dh + 0.12, ry + dh + 0.3, if f == 0 { z1 } else { z0 - 0.12 }, if f == 0 { z1 + 0.12 } else { z0 }, "wall-pack", F_ALL & !F_BOT, false);
            }
            _ => {
                let (w0, w1) = if f == 2 { (x1, x1 + dp) } else { (x0 - dp, x0) };
                let (fw0, fw1) = if f == 2 { (x1, x1 + dp + 0.02) } else { (x0 - dp - 0.02, x0) };
                self.pbox(FINE, METAL, w0, w1, ry + 0.05, ry + dh, cz - dw * 0.5, cz + dw * 0.5, "bulkhead-door", F_ALL & !F_BOT, false);
                self.pbox(FINE, CASING, fw0, fw1, ry, ry + dh + fr, cz - dw * 0.5 - fr, cz - dw * 0.5, "door-frame", F_ALL & !F_BOT, false);
                self.pbox(FINE, CASING, fw0, fw1, ry, ry + dh + fr, cz + dw * 0.5, cz + dw * 0.5 + fr, "door-frame", F_ALL & !F_BOT, false);
                self.pbox(FINE, CASING, fw0, fw1, ry + dh, ry + dh + fr, cz - dw * 0.5, cz + dw * 0.5, "door-frame", F_ALL & !F_BOT, false);
                self.pbox(FINE, DARK, if f == 2 { x1 } else { x0 - 0.12 }, if f == 2 { x1 + 0.12 } else { x0 }, ry + dh + 0.12, ry + dh + 0.3, cz - 0.1, cz + 0.1, "wall-pack", F_ALL & !F_BOT, false);
            }
        }
        // the access point the walkway pads start from
        let (ax, az) = [(cx, z1 + 0.6), (cx, z0 - 0.6), (x1 + 0.6, cz), (x0 - 0.6, cz)][f];
        self.access = Some((ax, az, ry));
    }

    /// A tower's square cooling fan stack becomes a round shroud with a grille.
    fn cooling_fans(&mut self) {
        let fb = self.fb;
        let list: Vec<(usize, [f64; 4], f64, f64)> = self
            .plan
            .parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_box() && p.basis == fb && p.meta.s("part") == Some("cooling-fan-stack"))
            .map(|(i, p)| (i, [p.s0, p.s1, p.w0, p.w1], p.y0, p.y1))
            .collect();
        for (i, r, y0, y1) in list {
            self.drop.push(i);
            let (cx, cz) = ((r[0] + r[1]) * 0.5, (r[2] + r[3]) * 0.5);
            let rr = (r[1] - r[0]).min(r[3] - r[2]) * 0.5;
            self.prism(FAN, METAL, cx, cz, rr, 14, y0, y1, "cooling-fan-stack", (true, false, false), true);
            self.prism(FAN, DARK, cx, cz, rr * 0.97, 14, y0, y1 - 0.06, "cooling-fan-grille", (false, true, false), false);
        }
    }

    /// Roof drains: domed strainers on clear roof, away from plant and the edge.
    fn drains(&mut self, ry: f64, area: f64) {
        if area < 50.0 {
            return;
        }
        let n = (area / 260.0).round().clamp(1.0, 4.0) as usize;
        let b = self.frame.plan_bounds.clone();
        let mut placed = 0;
        for _ in 0..n * 12 {
            if placed >= n {
                break;
            }
            let x = b.min_x + self.rng.next() * (b.max_x - b.min_x);
            let z = b.min_z + self.rng.next() * (b.max_z - b.min_z);
            if self.inside(x, z) < self.pt + 0.9 {
                continue;
            }
            let probe = [x - 0.5, x + 0.5, z - 0.5, z + 0.5];
            if self.obstacles.iter().any(|o| rect_hit(o, &probe, 0.0)) {
                continue;
            }
            self.prism(FINE, METAL, x, z, 0.3, 8, ry - 0.02, ry + 0.008, "drain-ring", (false, true, false), false);
            self.prism(FINE, DARK, x, z, 0.13, 8, ry, ry + 0.085, "drain-dome", (true, true, false), true);
            self.obstacles.push(probe);
            placed += 1;
        }
    }

    /// Walkway pads from the roof access (the bulkhead door, or a hatch) to the larger units.
    fn pads(&mut self, units: &[Unit]) {
        let access = self.access.or_else(|| {
            let fb = self.fb;
            self.plan.parts.iter().find(|p| p.is_box() && p.basis == fb && p.kind == "roof-hatch" && p.meta.s("part") == Some("hatch")).map(|p| {
                let (cx, cz) = ((p.s0 + p.s1) * 0.5, p.w1 + 0.55);
                (cx, cz, p.y0 + 0.02)
            })
        });
        let Some((ax, az, ry)) = access else { return };
        let mut targets: Vec<&Unit> = units.iter().filter(|u| u.kind == UnitKind::Packaged || u.kind == UnitKind::TopCondenser).collect();
        targets.sort_by(|a, b| {
            let da = ((a.r[0] + a.r[1]) * 0.5 - ax).hypot((a.r[2] + a.r[3]) * 0.5 - az);
            let db = ((b.r[0] + b.r[1]) * 0.5 - ax).hypot((b.r[2] + b.r[3]) * 0.5 - az);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut pads = 0;
        for u in targets.into_iter().take(3) {
            // to the middle of the unit's nearer long side, 0.5 m off it
            let (ux, uz) = ((u.r[0] + u.r[1]) * 0.5, (u.r[2] + u.r[3]) * 0.5);
            let tx = ux;
            let tz = if (u.r[2] - az).abs() < (u.r[3] - az).abs() { u.r[2] - 0.55 } else { u.r[3] + 0.55 };
            let _ = uz;
            // an L: along x at the access's z, then along z at the target's x
            let mut cells: Vec<(f64, f64)> = vec![];
            let step = 0.72;
            let nx = ((tx - ax).abs() / step).round() as usize;
            for k in 0..=nx {
                cells.push((ax + (tx - ax) * if nx == 0 { 0.0 } else { k as f64 / nx as f64 }, az));
            }
            let nz = ((tz - az).abs() / step).round() as usize;
            for k in 1..=nz {
                cells.push((tx, az + (tz - az) * k as f64 / nz as f64));
            }
            let clear = cells.iter().all(|&(x, z)| {
                let probe = [x - 0.3, x + 0.3, z - 0.3, z + 0.3];
                self.inside(x, z) > self.pt + 0.45 && !self.obstacles.iter().any(|o| rect_hit(o, &probe, 0.0))
            });
            if !clear || cells.len() > 28 {
                continue;
            }
            for &(x, z) in &cells {
                if pads >= 48 {
                    return;
                }
                self.pbox(FINE, PAD, x - 0.3, x + 0.3, ry - 0.02, ry + 0.028, z - 0.3, z + 0.3, "walkway-pad", F_UP, false);
                pads += 1;
            }
            for &(x, z) in &cells {
                self.obstacles.push([x - 0.3, x + 0.3, z - 0.3, z + 0.3]);
            }
        }
    }
}

/// Plan (x, z) of a unit-local (a, b) point.
fn local_to_plan(l: &Local, a: f64, b: f64, along_x: bool) -> (f64, f64) {
    let _ = l;
    if along_x { (a, b) } else { (-b, a) }
}

/// The ring offset outward by `d` (mitred, the miter capped at 3 d).
fn offset_ring(pts: &[P2], d: f64) -> Vec<P2> {
    let n = pts.len();
    let mut area = 0.0;
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        area += a.x * b.z - b.x * a.z;
    }
    // (x, z) with z the second axis: a ring of positive area turns counter-clockwise, its outside on the right
    let sign = if area > 0.0 { 1.0 } else { -1.0 };
    let normal = |a: P2, b: P2| {
        let (dx, dz) = (b.x - a.x, b.z - a.z);
        let l = dx.hypot(dz).max(1e-9);
        (sign * dz / l, -sign * dx / l)
    };
    (0..n)
        .map(|i| {
            let (p, a, b) = (pts[(i + n - 1) % n], pts[i], pts[(i + 1) % n]);
            let (n0, n1) = (normal(p, a), normal(a, b));
            let (mx, mz) = (n0.0 + n1.0, n0.1 + n1.1);
            let ml = mx.hypot(mz);
            if ml < 1e-6 {
                return P2::new(a.x + n1.0 * d, a.z + n1.1 * d);
            }
            let (mx, mz) = (mx / ml, mz / ml);
            let k = (d / (mx * n1.0 + mz * n1.1).max(1.0 / 3.0)).min(3.0 * d);
            P2::new(a.x + mx * k, a.z + mz * k)
        })
        .collect()
}

/// Base flashing up the inside of each parapet: the membrane with a cant at its foot, a metal termination bar on top.
fn flashing(cx: &mut Cx) {
    let list: Vec<Part> = cx.plan.parts.iter().filter(|p| p.kind == "parapet" && p.is_box() && p.edge.is_some()).cloned().collect();
    for p in list {
        let e = p.edge.unwrap();
        let Some(edge) = cx.frame.edges.get(e) else { continue };
        let ph = p.y1 - p.y0;
        if ph < 0.25 {
            continue;
        }
        let fh = FLASHING_M.min(ph * 0.5) + 0.004 * (e % 2) as f64;
        let (w0, y0) = (p.w0, p.y0);
        let pt = p.w1 - p.w0;
        // keep the band's ends off the next parapet at a convex corner; past the corner at a reflex one
        let s0 = p.s0 + if edge.convex_start { pt } else { -pt.min(0.3) };
        let s1 = p.s1 - if edge.convex_end { pt } else { -pt.min(0.3) };
        if s1 - s0 < 0.3 {
            continue;
        }
        let basis = p.basis;
        // the upstand (rung 2: its face and top) and the bar on top (near rung)
        cx.bx(basis, FLASH, ROOF, s0, s1, y0 - 0.02, y0 + fh, w0 - 0.018, w0, "parapet-flashing", F_WN | F_TOP, false);
        cx.bx(basis, FINE, METAL, s0, s1, y0 + fh - 0.008, y0 + fh + 0.04, w0 - 0.032, w0, "termination-bar", F_WN | F_TOP, false);
    }
}
