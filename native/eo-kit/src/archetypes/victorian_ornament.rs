//! `--victorian-detail` (off by default; off, the plans and their cache key are
//! as before): the ornament a Victorian row house carries over the bare kit of
//! openings, bays, stoop, brackets and gable. Every house gets it by its own
//! proportions and its own draw (the plan's seed), never a named house:
//!
//! - a third paint, the accent, on the frieze between the cornice brackets, the
//!   apron panels under the windows, a stripe under the belt courses and the
//!   triangles of the gable beside its attic window, with a finial at the apex;
//! - a porch: a pedimented hood on an entablature over the door, capitals,
//!   bases and curved brackets on the posts, a spindle frieze between them;
//! - casings standing proud of the bay windows, so each sits in a reveal;
//! - curtains: drawn drapes, a valance, a half curtain or one side tied, window
//!   by window.
//!
//! References: the Postcard Row and the Westerfeld House photographs (Wikimedia
//! Commons; HABS CA-2218-1) for the panel, porch and gable arrangement; sizes
//! INFERRED from them against the kit's storeys.
//!
//! Kinds and their rungs (lod.rs): `vic-accent` and `vic-porch` carry colour and
//! silhouette and stay through 470 m; `vic-casing` and `vic-curtain` to 170 m;
//! `vic-fret` (spindles) to 65 m.

use crate::elevation::{Part, PartArgs, Plan, Shape};
use crate::frame::{Basis, Frame};
use crate::js::*;
use crate::rng::Rng;

static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--victorian-detail`.
pub fn set_enabled(on: bool) {
    ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// The tag in the kit tile cache key (empty off).
pub fn cache_tag() -> &'static str {
    if enabled() { "victorian-detail-v1" } else { "" }
}

/// Accent paints (sRGB) and fabrics, one of each a house. INFERRED from photographs of painted rows.
const ACCENTS: [u32; 7] = [0x8e3a32, 0x2f4568, 0x3d5c43, 0xc09342, 0x6a3f58, 0x2f6a6a, 0xa85a3a];
const FABRICS: [u32; 5] = [0xe9e2d0, 0xd9d2c4, 0xc9b48e, 0xb9a0a0, 0x9fa8a0];
/// Where the kit's punched windows' glass lies behind the face (victorian_row.rs `reveal`).
const REVEAL_DETAIL_M: f64 = 0.27;
const REVEAL_M: f64 = 0.22;

struct House<'a> {
    basis: Basis,
    edge: usize,
    kind: &'a str,
}

impl House<'_> {
    fn part(&self, kind: &str, slot: &str, s: (f64, f64), y: (f64, f64), w: (f64, f64)) -> PartArgs {
        PartArgs::new(kind, slot, s.0, s.1, y.0, y.1, w.0, w.1).edge(self.edge).meta(json!({ "archetype": self.kind })).shadow(false)
    }

    fn add(&self, plan: &mut Plan, kind: &str, slot: &str, s: (f64, f64), y: (f64, f64), w: (f64, f64)) {
        plan.add_box(&self.basis, self.part(kind, slot, s, y, w));
    }

    /// A flat shape in (s, y), from `w0` to `w1` off the face.
    fn plate(&self, plan: &mut Plan, kind: &str, slot: &str, points: Vec<[f64; 2]>, w: (f64, f64), roof: bool) {
        plan.add_plate(
            &self.basis,
            PartArgs {
                kind: kind.into(),
                slot: slot.into(),
                edge: Some(self.edge),
                profile: points,
                w0: w.0,
                w1: w.1,
                cast_shadow: Some(false),
                receive_shadow: Some(true),
                meta: Some(json!({ "archetype": self.kind, "roof": roof })),
                ..Default::default()
            },
        );
    }
}

/// Hang one window's curtain in front of its glass (`face` just off it).
fn curtain(h: &House, plan: &mut Plan, s: (f64, f64), y: (f64, f64), face: f64, key: u32) {
    let (width, height) = (s.1 - s.0, y.1 - y.0);
    if width < 0.4 || height < 0.7 {
        return;
    }
    let w = (face, face + 0.004);
    let drape = width * (0.14 + 0.10 * ((key >> 8) % 100) as f64 / 100.0);
    let top = y.1 - 0.04;
    match key % 100 {
        0..=34 => {}
        35..=59 => {
            for (a, b) in [(s.0 + 0.02, s.0 + drape), (s.1 - drape, s.1 - 0.02)] {
                h.add(plan, "vic-curtain", "fabric", (a, b), (y.0 + 0.04, top), w);
            }
        }
        60..=74 => h.add(plan, "vic-curtain", "fabric", (s.0 + 0.02, s.1 - 0.02), (top - height * 0.16, top), w),
        75..=84 => h.add(plan, "vic-curtain", "fabric", (s.0 + 0.02, s.1 - 0.02), (y.0 + 0.04, y.0 + height * 0.42), w),
        _ => {
            // one side drawn further and tied: a full drape at the head, narrower below the tie
            let (a, b) = if key & 1 == 0 { (s.0 + 0.02, s.0 + drape * 1.5) } else { (s.1 - drape * 1.5, s.1 - 0.02) };
            let tie = y.0 + height * 0.42;
            let (c, d) = if key & 1 == 0 { (a, a + drape * 0.7) } else { (b - drape * 0.7, b) };
            h.add(plan, "vic-curtain", "fabric", (a, b), (tie, top), w);
            h.add(plan, "vic-curtain", "fabric", (c, d), (y.0 + 0.04, tie), w);
        }
    }
}

/// The ornament of one house, on its front (called at the end of `victorian_row::detail`).
pub fn add(plan: &mut Plan, frame: &Frame, meta: &J) {
    let Some(front) = frame.edge_for_role("front") else { return };
    let Some(rec) = plan.edges.iter().position(|e| e.index == front.index) else { return };
    let base_y = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let kind = meta.s("kind").unwrap_or("victorian-row").to_string();
    let h = House { basis: front.basis, edge: front.index, kind: &kind };
    let len = front.length;
    if len < 3.0 {
        return;
    }
    let detail_on = crate::typology::detail_enabled();
    let cornice_bottom = plan.envelope.wall_top + base_y - meta.num("corniceHeight");
    let mut r = Rng::new(&format!("{}|victorian-ornament", plan.seed));
    let accent = ACCENTS[((r.next() * ACCENTS.len() as f64) as usize).min(ACCENTS.len() - 1)];
    let fabric = FABRICS[((r.next() * FABRICS.len() as f64) as usize).min(FABRICS.len() - 1)];
    let (frieze, aprons, stripe, spindles) = (r.next() < 0.7, r.next() < 0.75, r.next() < 0.5, r.next() < 0.8);
    plan.materials.insert("accent".into(), format!("painted-white@{accent:06x}"));
    plan.materials.insert("fabric".into(), format!("canvas-plain@{fabric:06x}"));
    let oriels: Vec<usize> = meta.arr("orielIndices").map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as usize).collect()).unwrap_or_default();

    // -- the frieze: a panel between each pair of cornice brackets
    if frieze {
        let count = 2f64.max(js_round(len / super::victorian_row::BRACKET_PITCH_M));
        let pitch = len / count;
        for i in 0..count as usize {
            let (a, b) = (i as f64 * pitch + 0.17, (i as f64 + 1.0) * pitch - 0.17);
            // none across a window whose head reaches up into the frieze
            let taken = plan.edges[rec].openings.iter().any(|o| o.type_ == "punched" && !oriels.contains(&o.bay) && o.y1 > cornice_bottom - 0.50 && o.s0 < b + 0.03 && o.s1 > a - 0.03);
            if b - a > 0.15 && !taken {
                h.add(plan, "vic-accent", "accent", (a, b), (cornice_bottom - 0.42, cornice_bottom - 0.09), (-0.01, 0.022));
                h.add(plan, "vic-casing", "trim", (a - 0.03, b + 0.03), (cornice_bottom - 0.46, cornice_bottom - 0.42), (-0.01, 0.05));
            }
        }
    }
    // -- a stripe of the accent under each belt course
    if stripe {
        let courses: Vec<f64> = plan.storeys.iter().skip(1).map(|s| s.y0 + base_y).collect();
        for y in courses {
            h.add(plan, "vic-accent", "accent", (0.34, len - 0.34), (y - 0.19, y - 0.11), (-0.01, 0.028));
        }
    }

    // -- the front's punched windows: apron panel and curtain
    let windows: Vec<(f64, f64, f64, f64, usize)> = plan.edges[rec]
        .openings
        .iter()
        .filter(|op| op.type_ == "punched" && !oriels.contains(&op.bay))
        .map(|op| (op.s0, op.s1, op.y0, op.y1, op.storey))
        .collect();
    let reveal = if detail_on { REVEAL_DETAIL_M } else { REVEAL_M };
    for (i, &(s0, s1, y0, y1, storey)) in windows.iter().enumerate() {
        let floor = plan.storeys.get(storey).map(|s| s.y0 + base_y).unwrap_or(y0);
        if aprons && y0 - floor > 0.55 {
            let (a, b) = ((y0 - 0.56).max(floor + 0.06), y0 - 0.17);
            if b - a > 0.14 {
                h.add(plan, "vic-accent", "accent", (s0 + 0.04, s1 - 0.04), (a + 0.04, b - 0.04), (-0.01, 0.02));
                h.add(plan, "vic-casing", "trim", (s0 - 0.02, s1 + 0.02), (a, a + 0.045), (-0.01, 0.045));
                h.add(plan, "vic-casing", "trim", (s0 - 0.02, s1 + 0.02), (b - 0.045, b), (-0.01, 0.045));
            }
        }
        let key = crate::rng::hash_seed(&format!("{}|curtain|{i}|{storey}", plan.seed));
        curtain(&h, plan, (s0 + 0.06, s1 - 0.06), (y0 + 0.06, y1 - 0.06), -reveal + 0.016, key);
    }

    // -- the bay windows: casings proud of the glass, an apron panel, a curtain
    let face_is_front = |p: &Part| {
        p.kind == "glass" && p.edge == Some(front.index) && matches!(p.shape, Shape::Box) && p.basis.origin == front.basis.origin && p.basis.u == front.basis.u && p.w0 > 0.1
    };
    let bays: Vec<(f64, f64, f64, f64, f64)> = plan.parts.iter().filter(|p| face_is_front(p) && p.meta.s("face") != Some("gable")).map(|p| (p.s0, p.s1, p.y0, p.y1, p.w1)).collect();
    for (i, &(s0, s1, y0, y1, w)) in bays.iter().enumerate() {
        for (a, b) in [(s0 - 0.13, s0 - 0.04), (s1 + 0.04, s1 + 0.13)] {
            h.add(plan, "vic-casing", "trim", (a, b), (y0 - 0.05, y1 + 0.05), (w - 0.02, w + 0.07));
        }
        if aprons {
            h.add(plan, "vic-accent", "accent", (s0, s1), (y0 - 0.50, y0 - 0.16), (w - 0.03, w + 0.012));
        }
        let key = crate::rng::hash_seed(&format!("{}|bay-curtain|{i}", plan.seed));
        curtain(&h, plan, (s0 + 0.02, s1 - 0.02), (y0, y1), w + 0.010, key);
    }

    porch(&h, plan, meta, front, rec, base_y, spindles);
    gable(&h, plan, meta, len, base_y);
}

/// The hood over the door and its posts' joinery.
fn porch(h: &House, plan: &mut Plan, meta: &J, front: &crate::frame::Edge, rec: usize, base_y: f64, spindles: bool) {
    if meta.truthy("frontageStoop") || meta.truthy("retail") {
        return;
    }
    let Some(entry) = plan.apertures.iter().find(|a| a.f("edge").map(|e| e as usize) == Some(front.index)).cloned() else { return };
    let (es0, es1) = (entry.num("s0"), entry.num("s1"));
    let id = entry.s("id").unwrap_or("");
    let op_y0 = plan.edges[rec].openings.iter().find(|o| o.id == id).map(|o| o.y0);
    let Some(entry_y0) = entry.f("y0").or(op_y0) else { return };
    let rise = meta.num("stoopRise");
    let stooped = rise > 0.55;
    let width = 1.3f64.max(es1 - es0 + 0.26);
    let mid = (es0 + es1) / 2.0;
    let (ss0, ss1) = (mid - width / 2.0, mid + width / 2.0);
    // how far the porch may stand off the face, as the stoop's own run
    let room = 0.2f64.max(front.allowance.min(super::victorian_row::AT_GRADE_ALLOWANCE_M)) - 0.05;
    let steps = 3f64.max(js_round(rise / 0.175));
    let out = if stooped { 1.15f64.min(steps * 0.27).min(room) } else { 0.7f64.min(room) };
    if out < 0.3 {
        return;
    }
    let hood = entry_y0 + 2.38 + 0.42 + 0.15;
    // the entablature, the pediment over it and the accent in its field
    h.add(plan, "vic-porch", "trim", (ss0 - 0.08, ss1 + 0.08), (hood - 0.02, hood + 0.20), (-0.01, out));
    let top = hood + 0.20;
    let peak = top + width * 0.30;
    h.plate(plan, "vic-porch", "trim", vec![[ss0 - 0.14, top], [ss1 + 0.14, top], [mid, peak]], (-0.01, out), false);
    h.plate(plan, "vic-accent", "accent", vec![[ss0 + 0.14, top + 0.05], [ss1 - 0.14, top + 0.05], [mid, peak - 0.13]], (out, out + 0.015), false);
    // curved brackets against the wall, under the hood
    for (a, b) in [(ss0, ss0 + 0.09), (ss1 - 0.09, ss1)] {
        let reach = (out * 0.8).min(0.55);
        let curve = vec![[-0.01, hood - 0.02], [reach, hood - 0.02], [reach * 0.72, hood - 0.14], [reach * 0.34, hood - 0.26], [0.09, hood - 0.62], [-0.01, hood - 0.62]];
        plan.add_profile(&h.basis, PartArgs::profile("vic-porch", "trim", a, b, curve).edge(h.edge).meta(json!({ "archetype": h.kind })));
    }
    if !stooped {
        return;
    }
    // the posts' capitals and bases (victorian_row.rs's posts stand at ss0 + 0.05 and ss1 - 0.17)
    let (w0, w1) = (out - 0.24, out - 0.12);
    let deck = base_y + rise;
    for ps in [ss0 + 0.05, ss1 - 0.17] {
        h.add(plan, "vic-porch", "trim", (ps - 0.035, ps + 0.155), (hood - 0.16, hood - 0.02), (w0 - 0.035, w1 + 0.035));
        h.add(plan, "vic-porch", "trim", (ps - 0.025, ps + 0.145), (deck, deck + 0.20), (w0 - 0.025, w1 + 0.025));
        h.add(plan, "vic-casing", "accent", (ps - 0.01, ps + 0.13), (hood - 0.34, hood - 0.29), (w0 - 0.01, w1 + 0.01));
    }
    if spindles {
        let (a, b) = (ss0 + 0.17, ss1 - 0.17);
        h.add(plan, "vic-casing", "trim", (a, b), (hood - 0.34, hood - 0.29), (w0 + 0.03, w0 + 0.08));
        let count = ((b - a) / 0.11).floor().max(0.0) as usize;
        for i in 0..count {
            let x = a + (i as f64 + 0.5) * (b - a) / count as f64;
            h.add(plan, "vic-fret", "trim", (x - 0.018, x + 0.018), (hood - 0.29, hood - 0.02), (w0 + 0.035, w0 + 0.07));
        }
    }
}

/// The accent triangles beside the attic window, and the finial.
fn gable(h: &House, plan: &mut Plan, meta: &J, len: f64, base_y: f64) {
    let Some(rise) = meta.get_nn("gable").and_then(|g| g.f("rise")).filter(|r| *r > 0.9) else { return };
    let y0 = plan.envelope.wall_top + base_y;
    let half = len / 2.0;
    let window = 0.9f64.min(len * 0.18) / 2.0 + 0.24;
    let rake = |s: f64| y0 + rise * (1.0 - (s - half).abs() / half);
    let foot = y0 + 0.36;
    let inner = half - window;
    // the outer corner sits where the rake clears the frieze by a hand
    let outer = half * (0.36 + 0.28) / rise + 0.12;
    if inner - outer > 0.35 && rake(inner) - 0.42 - foot > 0.22 {
        for mirror in [false, true] {
            let at = |s: f64, y: f64| [if mirror { len - s } else { s }, y];
            h.plate(plan, "vic-accent", "accent", vec![at(outer, foot), at(inner, foot), at(inner, rake(inner) - 0.42)], (0.12, 0.135), true);
        }
    }
    let apex = y0 + rise;
    h.add(plan, "vic-porch", "trim", (half - 0.035, half + 0.035), (apex + 0.05, apex + 0.42), (0.12, 0.19));
    h.add(plan, "vic-porch", "trim", (half - 0.07, half + 0.07), (apex + 0.24, apex + 0.32), (0.10, 0.21));
}
