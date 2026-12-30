//! (`--stucco-front-profile`) What stands out of a stucco row house's front, as photographs show it.
//!
//! What a bay window that hangs over the street wall ends in below: the planner draws a plain slab
//! there, which from the walk, looking up, is one flat plate. Here the slab is a moulded band: a lip,
//! a fascia, a groove that keeps a line of shade, a smaller band under it, and a strip where the
//! underside meets the wall.
//!
//! The mouth of an open front stair: the planner stands two capped stubs, 16 cm wide and 26 cm deep,
//! against the wall on each side. None of the 19 fronts in the stucco home's photographs has them; the
//! wall runs down to the walk. They are left out (`stucco_row.rs`).
//!
//! Sizes: read off a photograph of a San Francisco stucco house's canted bay over its garage
//! (`l115846991`, stucco home's `refs/REFS.md`), scaled by the 2.44 m garage opening: fascia 75 mm,
//! groove 25 mm, lower band 40 mm, strip 60 mm. How far each stands out was judged, not measured.

use crate::elevation::{PartArgs, Plan};
use crate::frame::{Basis, P2};
use crate::js::*;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// (`--stucco-front-profile` / `--no-stucco-front-profile`) Off by default.
pub fn set(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Cache key suffix contributed to `eo_kit::rules_cache_tag()`.
pub fn cache_tag() -> &'static str {
    if enabled() { "stucco-front-profile-v1" } else { "" }
}

/// A band's foot and top over the bay's base, and how far it stands out of the bay's faces (m).
/// The first is the fascia, all that is drawn from afar.
const BANDS: [[f64; 3]; 4] = [[-0.080, -0.005, 0.070], [-0.005, 0.020, 0.045], [-0.105, -0.080, 0.030], [-0.145, -0.105, 0.045]];
/// The strip under the underside: height, and how far it stands out of the wall (m).
const STRIP_M: [f64; 2] = [0.060, 0.045];
/// The last level of detail the small bands are drawn at (0 near, 1 to about 170 m).
const FINE_LOD: u64 = 1;
/// Their kind: a `bay-sill` that is a box is the board inside a room's window, and drips.
const FINE_KIND: &str = "bay-foot";

/// Where the bay hangs: its wall, the stretch of it under the bay, and the height of the bay's base.
pub struct Under<'a> {
    pub basis: &'a Basis,
    pub s: [f64; 2],
    pub base_y: f64,
    /// How far a band may stand out of the bay's faces here (the building's line).
    pub room: f64,
    /// The lowest the strip may reach (a garage head under it).
    pub floor_y: f64,
}

/// Draws a bay's foot. `outline(d)` is the bay's plan with its faces `d` further out.
pub fn draw_bay_foot(plan: &mut Plan, at: &Under, outline: &dyn Fn(f64) -> Vec<P2>, meta: &J) {
    let fine = |on: bool| {
        let mut m = meta.clone();
        if on {
            crate::js::set(&mut m, "lod", json!(FINE_LOD));
        }
        Some(m)
    };
    for (i, [lo, hi, out]) in BANDS.into_iter().enumerate() {
        let points = outline(out.min(at.room.max(0.0)));
        let kind = if i > 0 { FINE_KIND } else { "bay-sill" };
        plan.add_prism(PartArgs { kind: kind.into(), slot: "trim".into(), points, y0: at.base_y + lo, y1: at.base_y + hi, meta: fine(i > 0), ..Default::default() });
    }
    let top = at.base_y + BANDS[3][0];
    if top - STRIP_M[0] > at.floor_y && at.s[1] - at.s[0] > 0.5 {
        plan.add_box(at.basis, PartArgs { meta: fine(true), ..PartArgs::new(FINE_KIND, "trim", at.s[0], at.s[1], top - STRIP_M[0], top, -0.01, STRIP_M[1]) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elevation::Shape;

    #[test]
    fn a_bays_foot_is_bands_that_touch_and_stay_inside_the_buildings_line() {
        let basis = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let outline = |d: f64| vec![P2::new(-d, -0.06), P2::new(0.5 - d, 0.65 + d), P2::new(4.5 + d, 0.65 + d), P2::new(5.0 + d, -0.06)];
        for (room, floor_y, count) in [(0.2, 2.3, 5), (0.04, 2.3, 5), (0.2, 2.45, 4)] {
            let mut plan = Plan::empty();
            draw_bay_foot(&mut plan, &Under { basis: &basis, s: [0.3, 4.7], base_y: 2.64, room, floor_y }, &outline, &json!({ "part": "canted-bay-sill" }));
            assert_eq!(plan.parts.len(), count);
            let mut heights: Vec<[f64; 2]> = plan.parts.iter().map(|p| [p.y0, p.y1]).collect();
            heights.sort_by(|a, b| a[0].total_cmp(&b[0]));
            assert!(heights.windows(2).all(|w| (w[0][1] - w[1][0]).abs() < 1e-9), "no gap and no overlap: {heights:?}");
            assert!((heights.last().expect("a band")[1] - 2.66).abs() < 1e-9, "up to where the wall over it starts");
            assert!(heights[0][0] >= floor_y);
            assert!(plan.parts.iter().all(|p| p.kind != "bay-sill" || !p.is_box()), "no box is taken for a room's window board");
            let reach = |p: &crate::elevation::Part| match &p.shape {
                Shape::Prism(points) => points.iter().map(|q| q.z).fold(0.0, f64::max) - 0.65,
                _ => 0.0,
            };
            assert!(plan.parts.iter().all(|p| reach(p) <= room + 1e-9));
            let far: Vec<_> = plan.parts.iter().filter(|p| p.meta.get("lod").is_none()).collect();
            assert!(far.len() == 1 && (reach(far[0]) - room.min(0.07)).abs() < 1e-9, "from afar the fascia alone");
        }
    }
}
