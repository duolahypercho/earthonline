//! Near-field structured roof planner from measured LiDAR massing
//! (`eo_data::lidar_buildings`; opt-in behind its own switch, off by default).
//!
//! When enabled and a record has a measured massing descriptor:
//! - **Flat**: keeps the kit's walls, roof slab, parapet and coping; strips any
//!   archetype-drawn pitched or mansard roof parts and adds the measured
//!   rooftop penthouse / mechanical / bulkhead boxes as kit parts sitting on
//!   the roof plane, each with a thin cap in the `roof` slot.
//! - **Gable**: strips the flat roof slab, parapet, coping, chimneys and any
//!   pitched/roof-plant parts, and builds a measured gable roof over an
//!   inscribed rectangle aligned to `axis_rad` (a bent `roof-gable` slab in
//!   the `pitchedRoof` slot plus `gable-infill` end walls in the `wall` slot).
//! - **Shed**: a single-slope `roof-slope` plate with `axis_rad` as the
//!   downslope direction and a triangular `gable-infill` wedge.
//! - **Stepped**: treated as a flat roof at the lower plateau with the
//!   measured setback / upper box(es) rendered through the same box renderer.
//! - **Hip**: left unchanged (no hipped roof is synthesized here; avoids
//!   emitting broken geometry).
//!
//! Heights are real metres above the building base. Horizontal offsets and
//! extents are surveyed 1:1 metres and are multiplied by
//! `eo_data::groundscale::scale()` when mapped onto the drawn plan, matching
//! `MassingBox::world_quad` / `hlod_bake.rs`.

use crate::elevation::{Part, PartArgs, Plan};
use crate::frame::{Basis, Frame, P2};
use crate::js::*;
use eo_data::lidar_buildings::{self, BuildingMassing, MassingBox, RoofForm, BOX_MECHANICAL, BOX_PENTHOUSE, BOX_SETBACK};
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Below this measured confidence the archetype plan is left untouched.
const MIN_CONFIDENCE: f32 = 0.45;
/// Minimum gap kept between an inscribed roof rectangle and the footprint edge.
const RECT_INSET_M: f64 = 0.04;
/// Margin used when verifying a measured box's corners lie inside the footprint.
const BOX_INSIDE_MARGIN_M: f64 = 0.02;
const GABLE_SLAB_M: f64 = 0.22;
const ROOF_EAVE_OVERHANG_M: f64 = 0.18;
const ROOF_RAKE_OVERHANG_M: f64 = 0.12;
const GABLE_END_THICKNESS_M: f64 = 0.14;
const BOX_ROOF_EMBED_M: f64 = 0.02;
const BOX_CAP_OVERHANG_M: f64 = 0.06;
const BOX_CAP_HEIGHT_M: f64 = 0.10;
const MIN_BOX_HEIGHT_M: f64 = 0.45;
const MIN_BOX_HALF_M: f64 = 0.35;

/// (`--lidar-roofs` / `--no-lidar-roofs`) Enable the near-field structured
/// roof planner fed by the measured LiDAR massing table.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether the near-field structured roof planner is on.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Cache key contribution for the kit tile cache: empty when off, otherwise
/// `lidar-roofs-v1:<lidar table tag or no-table>`.
pub fn cache_tag() -> String {
    if !enabled() {
        return String::new();
    }
    let tag = lidar_buildings::cache_tag();
    if tag.is_empty() {
        "lidar-roofs-v1:no-table".into()
    } else {
        format!("lidar-roofs-v1:{tag}")
    }
}

/// Apply the measured roof plan for one building record when the switch is on
/// and the LiDAR table holds a massing entry for `record_id`. Returns whether
/// the plan was modified.
pub fn apply(plan: &mut Plan, frame: &Frame, record_id: &str) -> bool {
    if !enabled() {
        return false;
    }
    let Some(m) = lidar_buildings::get(record_id) else { return false };
    apply_massing(plan, frame, &m)
}

/// Apply a measured massing descriptor directly (no switch or table lookup).
/// Deterministic and idempotent: parts this planner added are marked
/// `roofPlan` and replaced on re-application.
pub fn apply_massing(plan: &mut Plan, frame: &Frame, m: &BuildingMassing) -> bool {
    if !(m.confidence >= MIN_CONFIDENCE) {
        return false;
    }
    match m.form {
        RoofForm::Flat | RoofForm::Stepped => apply_flat(plan, frame, m),
        RoofForm::Gable => apply_gable(plan, frame, m),
        RoofForm::Shed => apply_shed(plan, frame, m),
        // HIP: intentionally left unchanged. Archetype flat/hipped plans stay
        // as planned; no partially formed hip geometry is emitted here.
        RoofForm::Hip => false,
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn base_y(plan: &Plan) -> f64 {
    if plan.base_y.is_finite() { plan.base_y } else { 0.0 }
}

fn groundscale() -> f64 {
    let gs = eo_data::groundscale::scale();
    if gs.is_finite() && gs > 0.0 { gs } else { 1.0 }
}

/// Area-weighted centroid of a footprint polygon (vertex mean fallback).
fn polygon_centroid(poly: &[P2]) -> P2 {
    let n = poly.len();
    if n == 0 {
        return P2::new(0.0, 0.0);
    }
    let (mut a2, mut sx, mut sz) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let c = a.x * b.z - b.x * a.z;
        a2 += c;
        sx += (a.x + b.x) * c;
        sz += (a.z + b.z) * c;
    }
    if a2.abs() > 1e-9 {
        P2::new(sx / (3.0 * a2), sz / (3.0 * a2))
    } else {
        let (mut mx, mut mz) = (0.0, 0.0);
        for p in poly {
            mx += p.x;
            mz += p.z;
        }
        P2::new(mx / n as f64, mz / n as f64)
    }
}

fn archetype_kind(plan: &Plan) -> String {
    plan.extra
        .get("archetype")
        .and_then(|a| a.s("kind"))
        .filter(|k| !k.is_empty())
        .unwrap_or("lidar-roof")
        .to_string()
}

fn ensure_archetype_object(plan: &mut Plan) -> &mut Map<String, J> {
    if !matches!(plan.extra.get("archetype"), Some(J::Object(_))) {
        plan.extra.insert("archetype".into(), json!({}));
    }
    match plan.extra.get_mut("archetype") {
        Some(J::Object(map)) => map,
        _ => unreachable!(),
    }
}

fn clear_pitched_flags(plan: &mut Plan) {
    if let Some(J::Object(map)) = plan.extra.get_mut("archetype") {
        map.insert("pitched".into(), json!(false));
        map.insert("mansard".into(), json!(false));
    }
}

/// Archetype-added pitched / mansard roof parts (and chimneys attached to them).
fn is_pitched_part(p: &Part) -> bool {
    if matches!(
        p.kind.as_str(),
        "roof-gable" | "roof-slope" | "gable" | "gable-rake" | "gable-infill" | "mansard-skirt" | "roof-mansard" | "bargeboard" | "chimney" | "gable-vent" | "ridge-cap"
    ) {
        return true;
    }
    matches!(
        p.meta.s("part"),
        Some("gable-roof" | "gable-end" | "gable-infill" | "mansard-skirt" | "bargeboard" | "chimney")
    )
}

/// Generated / archetype rooftop plant and box kinds (removed when measured
/// boxes take over the roof).
fn is_roof_plant_part(p: &Part) -> bool {
    matches!(
        p.kind.as_str(),
        "roof-penthouse"
            | "roof-bulkhead"
            | "roof-mechanical"
            | "roof-setback"
            | "roof-plant"
            | "roof-plant-detail"
            | "roof-vent"
            | "roof-curb"
            | "roof-duct"
            | "roof-hatch"
            | "roof-solar"
            | "roof-solar-rack"
            | "roof-solar-step"
            | "roof-deck"
            | "roof-deck-rail"
            | "roof-water-tank"
            | "roof-screen"
            | "roof-skylight"
            | "roof-unit"
            | "roof-monitor"
            | "roof-crown"
            | "roof-cap"
            | "cooling-tower"
            | "cooling-fan-stack"
            | "cooling-louver"
            | "chiller-skid"
            | "antenna"
            | "elevator-overrun"
            | "penthouse"
            | "penthouse-cap"
    )
}

/// Remove the parts this planner added on an earlier application (idempotency).
fn release_planned_parts(plan: &mut Plan) {
    plan.parts.retain(|p| !p.meta.truthy("roofPlan"));
}

/// Strip the flat roof slab, parapet, coping, pitched/mansard parts, chimneys,
/// roof plant and anything carrying the roof meta flag. Walls stay.
fn strip_roof_for_pitched(plan: &mut Plan) {
    plan.parts.retain(|p| {
        !(matches!(p.kind.as_str(), "roof-slab" | "parapet" | "coping")
            || is_pitched_part(p)
            || is_roof_plant_part(p)
            || p.meta.truthy("roof"))
    });
}

/// Keep the mesh clamp's vertical envelope open for the new pitched roof.
fn ensure_roof_allowance(plan: &mut Plan, top_above_wall_top: f64) {
    let need = top_above_wall_top.max(0.0) + 0.3;
    let cur = plan.envelope.roof_plant_allowance;
    if !cur.is_finite() || cur < need {
        plan.envelope.roof_plant_allowance = need;
    }
}

/// Measured ridge rise clamped to `[min, max]` and capped so the ridge stays
/// reasonable against the record's height.
fn clamped_rise(plan: &Plan, measured: f64, min: f64, max: f64) -> f64 {
    let r = if measured.is_finite() { measured.clamp(min, max) } else { min };
    let height = if plan.height.is_finite() && plan.height > 0.0 { plan.height } else { max };
    let cap = (height * 0.55).clamp(min, max);
    r.min(cap).max(min)
}

// ---------------------------------------------------------------------------
// Inscribed rectangle aligned to a measured axis
// ---------------------------------------------------------------------------

fn axis_basis(frame: &Frame, angle: f64) -> Option<Basis> {
    if !angle.is_finite() || frame.polygon.len() < 3 {
        return None;
    }
    let (s, c) = angle.sin_cos();
    let ctr = polygon_centroid(&frame.polygon);
    Some(Basis { origin: [ctr.x, ctr.z], u: [c, s], n: [-s, c] })
}

fn basis_point(b: &Basis, s: f64, w: f64) -> P2 {
    P2::new(b.origin[0] + b.u[0] * s + b.n[0] * w, b.origin[1] + b.u[1] * s + b.n[1] * w)
}

fn rect_fits(frame: &Frame, b: &Basis, sc: f64, wc: f64, l: f64, w: f64) -> bool {
    if !(l > 0.0 && w > 0.0) {
        return false;
    }
    let samples = [
        (sc - l, wc - w),
        (sc + l, wc - w),
        (sc + l, wc + w),
        (sc - l, wc + w),
        (sc, wc),
        (sc - l, wc),
        (sc + l, wc),
        (sc, wc - w),
        (sc, wc + w),
    ];
    for (s, ww) in samples {
        let p = basis_point(b, s, ww);
        if !(frame.signed_distance(p.x, p.z) <= -BOX_INSIDE_MARGIN_M) {
            return false;
        }
    }
    true
}

/// Largest inscribed rectangle (aligned to `b`'s u/n axes) found by a
/// deterministic shrink + small center-shift search. Returns
/// `(centre_s, centre_w, half_len_along_u, half_width_along_n)`.
fn inscribed_rect(frame: &Frame, b: &Basis) -> Option<(f64, f64, f64, f64)> {
    let mut smin = f64::INFINITY;
    let mut smax = f64::NEG_INFINITY;
    let mut wmin = f64::INFINITY;
    let mut wmax = f64::NEG_INFINITY;
    for p in &frame.polygon {
        let dx = p.x - b.origin[0];
        let dz = p.z - b.origin[1];
        let s = dx * b.u[0] + dz * b.u[1];
        let w = dx * b.n[0] + dz * b.n[1];
        smin = smin.min(s);
        smax = smax.max(s);
        wmin = wmin.min(w);
        wmax = wmax.max(w);
    }
    if !(smin.is_finite() && smax.is_finite() && wmin.is_finite() && wmax.is_finite()) {
        return None;
    }
    let mid_s = 0.5 * (smin + smax);
    let mid_w = 0.5 * (wmin + wmax);
    let avail_s = 0.5 * (smax - smin) - RECT_INSET_M;
    let avail_w = 0.5 * (wmax - wmin) - RECT_INSET_M;
    if !(avail_s >= 1.0 && avail_w >= 1.0) {
        return None;
    }
    // Descending uniform scale: the first fit is the largest similar rectangle.
    for step in 0..=16 {
        let t = 1.0 - step as f64 * 0.05;
        let l = avail_s * t;
        let w = avail_w * t;
        if l < 1.0 || w < 1.0 {
            break;
        }
        let slack_s = avail_s - l;
        let slack_w = avail_w - w;
        for fs in [0.0, -1.0, 1.0] {
            for fw in [0.0, -1.0, 1.0] {
                let sc = mid_s + fs * slack_s;
                let wc = mid_w + fw * slack_w;
                if rect_fits(frame, b, sc, wc, l, w) {
                    return Some((sc, wc, l, w));
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Flat / Stepped: keep the flat roof, add measured rooftop boxes
// ---------------------------------------------------------------------------

struct PlannedBox {
    basis: Basis,
    s0: f64,
    s1: f64,
    w0: f64,
    w1: f64,
    cap_s0: f64,
    cap_s1: f64,
    cap_w0: f64,
    cap_w1: f64,
    y0: f64,
    y1: f64,
    cap_y1: Option<f64>,
    kind: &'static str,
    slot: &'static str,
}

fn box_kind_and_slot(kind: u8, half_x: f64, half_z: f64) -> (&'static str, &'static str) {
    match kind {
        BOX_SETBACK => ("roof-setback", "wall"),
        BOX_MECHANICAL => ("roof-mechanical", "plant"),
        BOX_PENTHOUSE => {
            if (2.0 * half_x).max(2.0 * half_z) <= 2.6 {
                ("roof-bulkhead", "wall")
            } else {
                ("roof-penthouse", "wall")
            }
        }
        _ => ("roof-penthouse", "wall"),
    }
}

fn box_quad_inside(frame: &Frame, basis: &Basis, half_x: f64, half_z: f64, margin: f64) -> bool {
    for (s, w) in [(-half_x, -half_z), (half_x, -half_z), (half_x, half_z), (-half_x, half_z), (0.0, 0.0)] {
        let p = basis_point(basis, s, w);
        if frame.signed_distance(p.x, p.z) > -margin {
            return false;
        }
    }
    true
}

fn finite_box(b: &MassingBox) -> bool {
    b.dx.is_finite()
        && b.dz.is_finite()
        && b.hx.is_finite()
        && b.hz.is_finite()
        && b.y0.is_finite()
        && b.y1.is_finite()
        && b.angle_rad.is_finite()
}

fn plan_measured_boxes(plan: &Plan, frame: &Frame, m: &BuildingMassing) -> Vec<PlannedBox> {
    let mut out = Vec::new();
    if frame.polygon.len() < 3 {
        return out;
    }
    let gs = groundscale();
    let ctr = polygon_centroid(&frame.polygon);
    let base = base_y(plan);
    let wall_top = base + plan.envelope.wall_top;
    let roof_top = base + plan.envelope.roof_top;
    let allowance = if plan.envelope.roof_plant_allowance.is_finite() { plan.envelope.roof_plant_allowance.max(0.0) } else { 0.0 };
    let ceiling = roof_top + allowance - 0.05;
    for b in m.boxes() {
        if !b.is_valid() || !finite_box(b) {
            continue;
        }
        let hx_raw = b.hx as f64 * gs;
        let hz_raw = b.hz as f64 * gs;
        if !(hx_raw.is_finite() && hz_raw.is_finite() && hx_raw > 0.0 && hz_raw > 0.0) {
            continue;
        }
        let angle = b.angle_rad as f64;
        let (sn, cs) = angle.sin_cos();
        let basis = Basis {
            origin: [ctr.x + b.dx as f64 * gs, ctr.z + b.dz as f64 * gs],
            u: [cs, sn],
            n: [-sn, cs],
        };
        // Shrink the box around its measured centre until every corner lies
        // inside the footprint; boxes that cannot fit a usable size are skipped.
        let mut scale = 1.0f64;
        let mut fitted = false;
        for _ in 0..24 {
            let hx = hx_raw * scale;
            let hz = hz_raw * scale;
            if hx < MIN_BOX_HALF_M || hz < MIN_BOX_HALF_M {
                break;
            }
            if box_quad_inside(frame, &basis, hx, hz, BOX_INSIDE_MARGIN_M) {
                fitted = true;
                break;
            }
            scale *= 0.86;
        }
        if !fitted {
            continue;
        }
        let hx = hx_raw * scale;
        let hz = hz_raw * scale;
        let measured_height = b.y1 as f64 - b.y0 as f64;
        if !(measured_height.is_finite() && measured_height > 0.4) {
            continue;
        }
        let y0 = wall_top - BOX_ROOF_EMBED_M;
        let y1 = (y0 + measured_height + BOX_ROOF_EMBED_M).min(ceiling);
        if !(y1 - y0 >= MIN_BOX_HEIGHT_M) {
            continue;
        }
        let cap_y1 = (y1 + BOX_CAP_HEIGHT_M).min(ceiling);
        let cap_y1 = if cap_y1 - (y1 - 0.02) > 0.03 { Some(cap_y1) } else { None };
        let (cap_hx, cap_hz) = if box_quad_inside(frame, &basis, hx + BOX_CAP_OVERHANG_M, hz + BOX_CAP_OVERHANG_M, 0.0) {
            (hx + BOX_CAP_OVERHANG_M, hz + BOX_CAP_OVERHANG_M)
        } else {
            (hx, hz)
        };
        let (kind, slot) = box_kind_and_slot(b.kind, hx, hz);
        out.push(PlannedBox {
            basis,
            s0: -hx,
            s1: hx,
            w0: -hz,
            w1: hz,
            cap_s0: -cap_hx,
            cap_s1: cap_hx,
            cap_w0: -cap_hz,
            cap_w1: cap_hz,
            y0,
            y1,
            cap_y1,
            kind,
            slot,
        });
    }
    out
}

fn apply_flat(plan: &mut Plan, frame: &Frame, m: &BuildingMassing) -> bool {
    let kind = archetype_kind(plan);
    let boxes = plan_measured_boxes(plan, frame, m);
    let has_boxes = !boxes.is_empty();
    release_planned_parts(plan);
    // Keep walls, roof-slab, parapet and coping; remove pitched/mansard roof
    // parts the archetype might have added (and clear its flags).
    plan.parts.retain(|p| !is_pitched_part(p));
    clear_pitched_flags(plan);
    if has_boxes {
        // Measured boxes replace the generated rooftop plant.
        plan.parts.retain(|p| !is_roof_plant_part(p));
        let arch = ensure_archetype_object(plan);
        arch.insert("pitched".into(), json!(false));
        arch.insert("mansard".into(), json!(false));
        arch.insert("roofPlant".into(), json!(false));
        plan.materials.entry("roof".into()).or_insert_with(|| "asphalt-roof".into());
        for (i, pb) in boxes.iter().enumerate() {
            let meta = json!({
                "archetype": kind,
                "part": "measured-box",
                "roof": true,
                "roofPlan": true,
                "measured": true,
            });
            plan.add_box(
                &pb.basis,
                PartArgs::new(pb.kind, pb.slot, pb.s0, pb.s1, pb.y0, pb.y1, pb.w0, pb.w1)
                    .id(&format!("roof-plan:box:{i}"))
                    .shadow(true)
                    .receive(true)
                    .meta(meta.clone()),
            );
            if let Some(cap_y1) = pb.cap_y1 {
                let cap_meta = json!({
                    "archetype": kind,
                    "part": "measured-box-cap",
                    "roof": true,
                    "roofPlan": true,
                    "measured": true,
                });
                plan.add_box(
                    &pb.basis,
                    PartArgs::new("roof-cap", "roof", pb.cap_s0, pb.cap_s1, pb.y1 - 0.02, cap_y1, pb.cap_w0, pb.cap_w1)
                        .id(&format!("roof-plan:cap:{i}"))
                        .shadow(true)
                        .receive(true)
                        .meta(cap_meta),
                );
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Gable: measured ridge axis, inscribed rectangle, bent roof-gable slab
// ---------------------------------------------------------------------------

fn apply_gable(plan: &mut Plan, frame: &Frame, m: &BuildingMassing) -> bool {
    if !(m.axis_rad.is_finite() && m.eave_h.is_finite() && m.ridge_h.is_finite()) {
        return false;
    }
    let Some(mut b) = axis_basis(frame, m.axis_rad as f64) else { return false };
    let Some((sc, wc, half_len, half_w)) = inscribed_rect(frame, &b) else { return false };

    // Move the local basis origin to the inscribed rectangle's centre.
    let ox = b.origin[0] + b.u[0] * sc + b.n[0] * wc;
    let oz = b.origin[1] + b.u[1] * sc + b.n[1] * wc;
    b.origin = [ox, oz];

    let base = base_y(plan);
    let wall_top = base + plan.envelope.wall_top;
    let measured_rise = m.ridge_h as f64 - m.eave_h as f64;
    let rise = clamped_rise(plan, measured_rise, 1.0, 5.0);
    let slab = GABLE_SLAB_M;
    let gs = groundscale();
    let ridge_w = ((m.ridge_offset_m as f64) * gs).clamp(-0.55 * half_w, 0.55 * half_w);
    let ridge_y = wall_top + rise;

    let oh_eave = ROOF_EAVE_OVERHANG_M.min(half_w * 0.4).max(0.0);
    let left_span = (half_w + ridge_w).max(0.2);
    let right_span = (half_w - ridge_w).max(0.2);
    let slope_left = rise / left_span;
    let slope_right = rise / right_span;
    let y_left = wall_top - oh_eave * slope_left;
    let y_right = wall_top - oh_eave * slope_right;
    let profile = vec![
        [-(half_w + oh_eave), y_left],
        [ridge_w, ridge_y],
        [half_w + oh_eave, y_right],
        [half_w + oh_eave, y_right + slab],
        [ridge_w, ridge_y + slab],
        [-(half_w + oh_eave), y_left + slab],
    ];
    let end_profile = vec![
        [-half_w, wall_top - 0.01],
        [half_w, wall_top - 0.01],
        [ridge_w, ridge_y - 0.02],
    ];
    if !profile.iter().all(|p| p[0].is_finite() && p[1].is_finite())
        || !end_profile.iter().all(|p| p[0].is_finite() && p[1].is_finite())
    {
        return false;
    }
    let rake = ROOF_RAKE_OVERHANG_M.min(half_len * 0.2).max(0.0);
    let end_th = GABLE_END_THICKNESS_M.min(half_len * 0.4).max(0.05);

    release_planned_parts(plan);
    strip_roof_for_pitched(plan);
    let kind = archetype_kind(plan);
    {
        let arch = ensure_archetype_object(plan);
        arch.insert("pitched".into(), json!(true));
        arch.insert("mansard".into(), json!(false));
        arch.insert("roofPlant".into(), json!(false));
    }
    ensure_roof_allowance(plan, rise + slab + 0.1);
    plan.materials.entry("pitchedRoof".into()).or_insert_with(|| "composition-shingle".into());

    let roof_meta = json!({
        "archetype": kind,
        "part": "roof-slope",
        "roof": true,
        "roofPlan": true,
        "measured": true,
    });
    plan.add_profile(
        &b,
        PartArgs::profile("roof-gable", "pitchedRoof", -half_len - rake, half_len + rake, profile)
            .id("roof-plan:gable")
            .shadow(true)
            .receive(true)
            .meta(roof_meta),
    );
    let end_meta = json!({
        "archetype": kind,
        "part": "gable-end",
        "roof": true,
        "roofPlan": true,
        "measured": true,
    });
    plan.add_profile(
        &b,
        PartArgs::profile("gable-infill", "wall", -half_len, -half_len + end_th, end_profile.clone())
            .id("roof-plan:gable-end-0")
            .meta(end_meta.clone()),
    );
    plan.add_profile(
        &b,
        PartArgs::profile("gable-infill", "wall", half_len - end_th, half_len, end_profile)
            .id("roof-plan:gable-end-1")
            .meta(end_meta),
    );
    true
}

// ---------------------------------------------------------------------------
// Shed: single-slope roof plane; axis_rad points downslope
// ---------------------------------------------------------------------------

fn apply_shed(plan: &mut Plan, frame: &Frame, m: &BuildingMassing) -> bool {
    if !(m.axis_rad.is_finite() && m.eave_h.is_finite() && m.ridge_h.is_finite()) {
        return false;
    }
    let Some(mut b) = axis_basis(frame, m.axis_rad as f64) else { return false };
    let Some((sc, wc, half_len, half_w)) = inscribed_rect(frame, &b) else { return false };

    let ox = b.origin[0] + b.u[0] * sc + b.n[0] * wc;
    let oz = b.origin[1] + b.u[1] * sc + b.n[1] * wc;
    b.origin = [ox, oz];

    let base = base_y(plan);
    let wall_top = base + plan.envelope.wall_top;
    let measured_rise = m.ridge_h as f64 - m.eave_h as f64;
    let rise = clamped_rise(plan, measured_rise, 0.8, 5.0);
    let slab = GABLE_SLAB_M;
    // Axis u is downslope: high (ridge) edge at s = -half_len, low eave at +half_len.
    let slope = rise / (2.0 * half_len);
    let oh_s = ROOF_EAVE_OVERHANG_M.min(half_len * 0.4).max(0.0);
    let oh_w = ROOF_RAKE_OVERHANG_M.min(half_w * 0.4).max(0.0);
    let y_hi = wall_top + rise + slope * oh_s;
    let y_lo = wall_top - slope * oh_s;
    let profile = vec![
        [-(half_len + oh_s), y_hi],
        [half_len + oh_s, y_lo],
        [half_len + oh_s, y_lo + slab],
        [-(half_len + oh_s), y_hi + slab],
    ];
    let infill = vec![
        [-half_len, wall_top - 0.01],
        [half_len, wall_top - 0.01],
        [-half_len, wall_top + rise - 0.02],
    ];
    if !profile.iter().all(|p| p[0].is_finite() && p[1].is_finite())
        || !infill.iter().all(|p| p[0].is_finite() && p[1].is_finite())
    {
        return false;
    }

    release_planned_parts(plan);
    strip_roof_for_pitched(plan);
    let kind = archetype_kind(plan);
    {
        let arch = ensure_archetype_object(plan);
        arch.insert("pitched".into(), json!(true));
        arch.insert("mansard".into(), json!(false));
        arch.insert("roofPlant".into(), json!(false));
    }
    ensure_roof_allowance(plan, rise + slab + 0.1);
    plan.materials.entry("pitchedRoof".into()).or_insert_with(|| "composition-shingle".into());

    let roof_meta = json!({
        "archetype": kind,
        "part": "roof-slope",
        "roof": true,
        "roofPlan": true,
        "measured": true,
    });
    plan.add_plate(
        &b,
        PartArgs {
            kind: "roof-slope".into(),
            slot: "pitchedRoof".into(),
            w0: -(half_w + oh_w),
            w1: half_w + oh_w,
            profile,
            cast_shadow: Some(true),
            receive_shadow: Some(true),
            meta: Some(roof_meta),
            ..Default::default()
        }
        .id("roof-plan:shed"),
    );
    let infill_meta = json!({
        "archetype": kind,
        "part": "gable-infill",
        "roof": true,
        "roofPlan": true,
        "measured": true,
    });
    plan.add_plate(
        &b,
        PartArgs {
            kind: "gable-infill".into(),
            slot: "wall".into(),
            w0: -half_w,
            w1: half_w,
            profile: infill,
            cast_shadow: Some(true),
            receive_shadow: Some(true),
            meta: Some(infill_meta),
            ..Default::default()
        }
        .id("roof-plan:shed-infill"),
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elevation::Envelope;
    use crate::frame::{footprint_frame, FrameOptions};
    use crate::js::JExt;
    use std::sync::Mutex;

    static SWITCH_LOCK: Mutex<()> = Mutex::new(());

    struct SwitchGuard {
        prev: bool,
    }
    impl Drop for SwitchGuard {
        fn drop(&mut self) {
            set_enabled(self.prev);
        }
    }

    fn lock_switch() -> std::sync::MutexGuard<'static, ()> {
        SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn test_frame_plan_with_archetype() -> (Frame, Plan) {
        let polygon = vec![P2::new(0.0, 0.0), P2::new(12.0, 0.0), P2::new(12.0, 9.0), P2::new(0.0, 9.0)];
        let frame = footprint_frame(&polygon, 0, &FrameOptions::default()).unwrap();
        let mut plan = Plan::empty();
        plan.base_y = 0.0;
        plan.height = 9.0;
        plan.envelope = Envelope {
            wall_top: 9.0,
            roof_top: 9.7,
            height: 9.0,
            height_delta: 0.7,
            roof_plant_allowance: 3.0,
            wall_thickness: 0.3,
            floor_level: 0.0,
        };
        plan.materials.insert("wall".into(), "brick-running-bond".into());
        plan.materials.insert("roof".into(), "asphalt-roof".into());
        plan.materials.insert("pitchedRoof".into(), "composition-shingle".into());
        plan.materials.insert("trim".into(), "cast-stone".into());

        let b = &frame.plan_bounds;
        // wall, flat roof slab, parapet, coping
        plan.add_box(&frame.basis, PartArgs::new("wall", "wall", b.min_x, b.max_x, 0.0, 9.0, 0.0, 0.3));
        plan.add_prism(PartArgs {
            kind: "roof-slab".into(),
            slot: "roof".into(),
            points: frame.polygon.clone(),
            y0: 8.7,
            y1: 9.0,
            receive_shadow: Some(true),
            ..Default::default()
        });
        plan.add_box(&frame.basis, PartArgs::new("parapet", "wall", b.min_x, b.max_x, 9.0, 9.6, b.max_z - 0.3, b.max_z));
        plan.add_box(&frame.basis, PartArgs::new("coping", "trim", b.min_x, b.max_x, 9.6, 9.7, b.max_z - 0.3, b.max_z));
        plan.extra.insert(
            "archetype".into(),
            json!({ "kind": "bay-window-apartment", "pitched": true, "mansard": true, "roofPlant": true }),
        );
        (frame, plan)
    }

    fn add_pitched_archetype_parts(plan: &mut Plan) {
        let basis = Basis { origin: [6.0, 4.5], u: [1.0, 0.0], n: [0.0, 1.0] };
        plan.add_profile(
            &basis,
            PartArgs::profile(
                "roof-gable",
                "pitchedRoof",
                -5.0,
                5.0,
                vec![[-3.0, 9.0], [0.0, 11.0], [3.0, 9.0], [3.0, 9.1], [0.0, 11.1], [-3.0, 9.1]],
            )
            .meta(json!({ "part": "roof-slope", "roof": true })),
        );
        plan.add_profile(
            &basis,
            PartArgs::profile("gable", "wall", -0.12, 0.02, vec![[-4.0, 9.0], [4.0, 9.0], [0.0, 11.0]])
                .meta(json!({ "part": "gable-end", "roof": true })),
        );
        plan.add_box(&basis, PartArgs::new("chimney", "trim", 1.0, 1.6, 9.0, 12.0, -1.0, -0.4).meta(json!({ "part": "chimney", "roof": true })));
    }

    fn massing(form: RoofForm, eave: f32, ridge: f32, boxes: Vec<MassingBox>) -> BuildingMassing {
        let mut arr = [MassingBox::default(); 2];
        let mut count = 0usize;
        for b in boxes.into_iter().take(2) {
            arr[count] = b;
            count += 1;
        }
        BuildingMassing {
            form,
            eave_h: eave,
            ridge_h: ridge,
            axis_rad: 0.0,
            ridge_offset_m: 0.0,
            confidence: 0.9,
            boxes: arr,
            box_count: count as u8,
        }
    }

    fn snapshot(plan: &Plan) -> (String, J) {
        (format!("{:?}", plan.parts), J::Object(plan.extra.clone()))
    }

    fn assert_parts_finite(plan: &Plan) {
        use crate::elevation::Shape;
        for p in &plan.parts {
            assert!(p.s0.is_finite() && p.s1.is_finite() && p.y0.is_finite() && p.y1.is_finite() && p.w0.is_finite() && p.w1.is_finite(), "non-finite box bounds on {}", p.id);
            assert!(p.basis.origin[0].is_finite() && p.basis.origin[1].is_finite() && p.basis.u[0].is_finite() && p.basis.u[1].is_finite() && p.basis.n[0].is_finite() && p.basis.n[1].is_finite());
            assert!(p.basis.origin[0].abs() < 50.0 && p.basis.origin[1].abs() < 50.0);
            match &p.shape {
                Shape::Profile(pts) => {
                    for q in pts {
                        assert!(q[0].is_finite() && q[1].is_finite(), "non-finite profile point on {}", p.id);
                        assert!(q[0].abs() < 50.0 && q[1].abs() < 100.0);
                    }
                }
                Shape::Plate(pts) => {
                    for q in pts {
                        assert!(q[0].is_finite() && q[1].is_finite(), "non-finite plate point on {}", p.id);
                        assert!(q[0].abs() < 50.0 && q[1].abs() < 100.0);
                    }
                }
                Shape::Prism(pts) => {
                    for q in pts {
                        assert!(q.x.is_finite() && q.z.is_finite() && q.x.abs() < 100.0 && q.z.abs() < 100.0);
                    }
                }
                Shape::Box => {}
            }
        }
    }

    #[test]
    fn switch_off_leaves_plan_unchanged_and_cache_tag_empty() {
        let _g = lock_switch();
        let guard = SwitchGuard { prev: enabled() };
        set_enabled(false);
        assert!(!enabled());
        assert_eq!(cache_tag(), "");

        let (frame, mut plan) = test_frame_plan_with_archetype();
        add_pitched_archetype_parts(&mut plan);
        let before = snapshot(&plan);
        assert!(!apply(&mut plan, &frame, "__missing_record__"));
        assert_eq!(snapshot(&plan), before);
        drop(guard);
    }

    #[test]
    fn flat_massing_adds_measured_box_and_strips_pitched_parts() {
        let (frame, mut plan) = test_frame_plan_with_archetype();
        add_pitched_archetype_parts(&mut plan);
        let m = massing(
            RoofForm::Flat,
            9.0,
            9.0,
            vec![MassingBox { dx: 0.0, dz: 0.0, hx: 2.0, hz: 1.5, y0: 9.0, y1: 12.0, angle_rad: 0.0, kind: BOX_PENTHOUSE }],
        );
        assert!(apply_massing(&mut plan, &frame, &m));

        // Pitched/mansard archetype roof parts are gone; flat roof parts stay.
        assert!(!plan.parts.iter().any(|p| is_pitched_part(p)), "pitched parts must be removed");
        assert!(plan.parts.iter().any(|p| p.kind == "roof-slab"), "roof slab kept");
        assert!(plan.parts.iter().any(|p| p.kind == "parapet"), "parapet kept");
        assert!(plan.parts.iter().any(|p| p.kind == "coping"), "coping kept");

        let arch = plan.extra.get("archetype").unwrap();
        assert_eq!(arch.at("pitched"), Some(&json!(false)));
        assert_eq!(arch.at("mansard"), Some(&json!(false)));
        assert_eq!(arch.at("roofPlant"), Some(&json!(false)));

        let added: Vec<&Part> = plan.parts.iter().filter(|p| p.meta.truthy("roofPlan")).collect();
        assert!(!added.is_empty(), "measured box should be added");
        let enclosure = added
            .iter()
            .find(|p| matches!(p.kind.as_str(), "roof-penthouse" | "roof-bulkhead" | "roof-mechanical" | "roof-setback"))
            .expect("enclosure box");
        assert_eq!(enclosure.slot, "wall");
        assert!(enclosure.is_box());
        assert!((enclosure.y0 - (9.0 - BOX_ROOF_EMBED_M)).abs() < 1e-9);
        assert!(enclosure.y1 > enclosure.y0 + 2.0);
        // Corners lie inside the footprint.
        for s in [enclosure.s0, enclosure.s1] {
            for w in [enclosure.w0, enclosure.w1] {
                let (x, z) = enclosure.basis.at(s, w);
                assert!(frame.contains_point(x, z), "enclosure corner ({x},{z}) must be inside footprint");
            }
        }
        let cap = added.iter().find(|p| p.slot == "roof").expect("cap slab in roof slot");
        assert!(cap.y1 >= enclosure.y1 - 0.02);
        assert_parts_finite(&plan);

        // Deterministic on a fresh clone and idempotent on re-apply.
        let mut plan2 = test_frame_plan_with_archetype().1;
        add_pitched_archetype_parts(&mut plan2);
        assert!(apply_massing(&mut plan2, &frame, &m));
        assert_eq!(snapshot(&plan), snapshot(&plan2));
        let before = snapshot(&plan);
        assert!(apply_massing(&mut plan, &frame, &m));
        assert_eq!(snapshot(&plan), before);
    }

    #[test]
    fn gable_massing_builds_roof_and_gable_ends() {
        let (frame, mut plan) = test_frame_plan_with_archetype();
        add_pitched_archetype_parts(&mut plan);
        let m = massing(RoofForm::Gable, 9.0, 11.8, vec![]);
        assert!(apply_massing(&mut plan, &frame, &m));

        assert!(!plan.parts.iter().any(|p| p.kind == "roof-slab"), "flat slab removed");
        assert!(!plan.parts.iter().any(|p| p.kind == "parapet" || p.kind == "coping"), "parapet/coping removed");
        assert!(!plan.parts.iter().any(|p| p.kind == "chimney"), "chimney removed");
        assert!(plan.parts.iter().any(|p| p.kind == "wall"), "walls stay");

        let roof = plan.parts.iter().find(|p| p.kind == "roof-gable").expect("roof-gable part");
        assert_eq!(roof.slot, "pitchedRoof");
        let ends: Vec<&Part> = plan.parts.iter().filter(|p| matches!(p.kind.as_str(), "gable" | "gable-infill") && p.slot == "wall").collect();
        assert!(ends.len() >= 2, "both gable ends present, got {}", ends.len());

        let rise = 2.8;
        let expected_top = 9.0 + rise + GABLE_SLAB_M;
        assert!((roof.y1 - expected_top).abs() < 1e-3, "ridge top {} vs {}", roof.y1, expected_top);
        let arch = plan.extra.get("archetype").unwrap();
        assert_eq!(arch.at("pitched"), Some(&json!(true)));
        assert_parts_finite(&plan);

        // Idempotent and deterministic.
        let before = snapshot(&plan);
        assert!(apply_massing(&mut plan, &frame, &m));
        assert_eq!(snapshot(&plan), before);
        let mut fresh = test_frame_plan_with_archetype().1;
        assert!(apply_massing(&mut fresh, &frame, &m));
        assert_eq!(snapshot(&fresh), before);
    }

    #[test]
    fn shed_and_stepped_massing_are_handled() {
        let (frame, mut plan) = test_frame_plan_with_archetype();
        add_pitched_archetype_parts(&mut plan);
        let m = massing(RoofForm::Shed, 9.0, 11.0, vec![]);
        assert!(apply_massing(&mut plan, &frame, &m));
        assert!(plan.parts.iter().any(|p| p.kind == "roof-slope" && p.slot == "pitchedRoof"));
        assert!(plan.parts.iter().any(|p| p.kind == "gable-infill" && p.slot == "wall"));
        assert_parts_finite(&plan);

        let (frame2, mut plan2) = test_frame_plan_with_archetype();
        let m2 = massing(
            RoofForm::Stepped,
            9.0,
            12.0,
            vec![MassingBox { dx: 0.0, dz: 0.0, hx: 2.5, hz: 2.0, y0: 9.0, y1: 12.0, angle_rad: 0.0, kind: BOX_SETBACK }],
        );
        assert!(apply_massing(&mut plan2, &frame2, &m2));
        assert!(plan2.parts.iter().any(|p| p.kind == "roof-setback" && p.slot == "wall"));
        assert!(plan2.parts.iter().any(|p| p.kind == "roof-slab"));
        assert_eq!(plan2.extra.get("archetype").and_then(|a| a.at("roofPlant")), Some(&json!(false)));
        assert_parts_finite(&plan2);
    }

    #[test]
    fn missing_massing_and_low_confidence_leave_plan_unchanged() {
        let _g = lock_switch();
        let guard = SwitchGuard { prev: enabled() };
        set_enabled(true);

        let (frame, mut plan) = test_frame_plan_with_archetype();
        add_pitched_archetype_parts(&mut plan);
        let before = snapshot(&plan);
        assert!(!apply(&mut plan, &frame, "__no_such_building_record__"));
        assert_eq!(snapshot(&plan), before);

        let mut low = massing(
            RoofForm::Gable,
            9.0,
            11.5,
            vec![MassingBox { dx: 0.0, dz: 0.0, hx: 2.0, hz: 1.5, y0: 9.0, y1: 12.0, angle_rad: 0.0, kind: BOX_PENTHOUSE }],
        );
        low.confidence = 0.2;
        assert!(!apply_massing(&mut plan, &frame, &low));
        assert_eq!(snapshot(&plan), before);

        // Cache tag carries the table key (or no-table) while enabled.
        let table_tag = lidar_buildings::cache_tag();
        let tag = cache_tag();
        if table_tag.is_empty() {
            assert_eq!(tag, "lidar-roofs-v1:no-table");
        } else {
            assert_eq!(tag, format!("lidar-roofs-v1:{table_tag}"));
            assert!(tag.contains(&table_tag));
        }
        drop(guard);
        assert_eq!(cache_tag(), "");
    }

    #[test]
    fn box_shrinks_inside_rotated_footprint() {
        let (frame, mut plan) = test_frame_plan_with_archetype();
        // Box centred near the east edge, rotated and oversized: must fit inside.
        let m = massing(
            RoofForm::Flat,
            9.0,
            9.0,
            vec![MassingBox { dx: 4.5, dz: 0.0, hx: 4.0, hz: 4.0, y0: 9.0, y1: 11.0, angle_rad: 0.6, kind: BOX_MECHANICAL }],
        );
        // Centre (10.5, 4.5) is inside; shrink should keep a valid box.
        assert!(apply_massing(&mut plan, &frame, &m));
        let enclosure = plan
            .parts
            .iter()
            .find(|p| p.kind == "roof-mechanical" && p.slot == "plant")
            .expect("mechanical box");
        for s in [enclosure.s0, enclosure.s1] {
            for w in [enclosure.w0, enclosure.w1] {
                let (x, z) = enclosure.basis.at(s, w);
                assert!(frame.contains_point(x, z), "box corner ({x},{z}) must lie inside footprint");
            }
        }
        assert_parts_finite(&plan);
    }
}
