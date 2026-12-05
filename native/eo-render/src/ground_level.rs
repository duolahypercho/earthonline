//! (`--ground-level`, off by default; `--no-ground-level`: the 1:1 base as it
//! was) Houses that meet their street: the render side.
//!
//! * The planned fronts the street pass draws the front yards from
//!   (eo-street `grounding::YardFront`, installed here): for each house with a
//!   street front, the spans along its front edge kept in the walk's concrete
//!   (a driveway before each ground-storey garage door, as wide as the door and
//!   the SF standard driveway's wings, `driveway-width-sf-bsp` `wingEach`; a
//!   path before each entrance; the parts standing out of the front at the
//!   ground), from every wall facing the yard, projected onto the front line;
//!   and the planting elsewhere, a lawn and a bed or a strip planter alone, its
//!   tones from the record's seed. The street pass draws the planting as
//!   ground (`Layer::Ground`) at the yard's level, so the terrain's shader
//!   draws it with its CC0 grass scans (cc0.wgsl `cc0_ground_sets`: a green
//!   tone over luma 0.055 is the lawn cascade) and keeps its tone against the
//!   aerial survey's as a lawn's (`nt_lawn_keep`), not as a kit quad (no kit
//!   finish is grass). A bed is ground cover, a darker green.
//! * Before a shop (a ground storey in retail use) nothing: the walk's
//!   concrete runs to its bulkheads. The kit draws no yard dressing at all
//!   with the switch (eo-render `front_yard`: no slabs, kerb boxes or pads).
//!
//! Each lawn is a convex outline at one level with a preset and a wear value
//! (`LawnPreset`), so a turf can draw it later without re-planning.

use eo_kit::city::KitCity;
use eo_street::grounding::YardFront;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

/// Whether `--ground-level` is on (with `--front-walk-floor` and `--front-yards`).
pub fn on() -> bool {
    eo_street::grounding::ground_level()
}

/// eo-app's switch: `--ground-level` / `--no-ground-level` (the street's yards
/// and outline clip, the stucco rows' storeys, and the planned fronts' hook).
pub fn set(on: bool) {
    eo_street::grounding::set_ground_level(on);
    eo_kit::archetypes::stucco_row::set_ground_level_storeys(on);
    if on {
        eo_street::grounding::set_yard_front(Arc::new(yard_front));
    }
}

static CITY: OnceLock<Arc<KitCity>> = OnceLock::new();

/// The planner's city the fronts are planned from (tools and tests that build
/// their own; eo-app's comes from `kit::shared_kit_city`).
pub fn set_city(kc: Arc<KitCity>) {
    let _ = CITY.set(kc);
}

fn city() -> Option<Arc<KitCity>> {
    if let Some(c) = CITY.get() {
        return Some(c.clone());
    }
    // the kit city is spawned at load before the street tiles near the player are
    // drawn; wait for its build (none spawned: no planned fronts)
    crate::kit::shared_kit_city(std::time::Duration::from_secs(0), std::time::Duration::from_secs(900))
}

type Cache = RwLock<HashMap<u32, Option<Arc<YardFront>>>>;
static FRONTS: OnceLock<Cache> = OnceLock::new();

/// The planned front of building `b` (cached; None until the planner's city is built).
pub fn yard_front(b: u32) -> Option<Arc<YardFront>> {
    let cache = FRONTS.get_or_init(Default::default);
    if let Some(v) = cache.read().ok().and_then(|c| c.get(&b).cloned()) {
        return v;
    }
    let kc = city()?;
    let v = plan_front(&kc, b).map(Arc::new);
    if let Ok(mut c) = cache.write() {
        c.insert(b, v.clone());
    }
    v
}

/// How far the foundation slab's top lies under the floor with the switch (m;
/// kit.rs `SLAB_BELOW_FLOOR_M` without it): the street's paving ends a step
/// inside the outline at the walk's level (`frontageLiftM` over it), the slab
/// floors the recesses from there, so it lies just under the floor, not 3 cm
/// down (a lip into every recess and under every garage door).
pub const SLAB_BELOW_FLOOR_M: f64 = 0.008;

/// A part standing out of the front reaches the ground when its foot is within
/// this of the floor (m; as `front_yard`).
const GROUND_PART_M: f64 = 0.6;
/// A path is its door's width and this much either side (m; as `front_yard`).
const PATH_SIDE_M: f64 = 0.3;
/// A wall faces the yard when its outward normal is within this cosine of the front's.
const FACING_COS: f64 = 0.7;
/// Bed depth along the wall (m), from-to by seed. INFERRED from Sunset and
/// Richmond fronts (a planting strip about a metre deep along the wall).
const BED_DEPTH_M: (f64, f64) = (0.6, 1.0);
/// The share of houses whose yard (where deep enough) is a lawn; the others are a
/// paved apron and a strip planter (INFERRED from Sunset fronts, R1 and R2: many
/// fronts have no lawn at all).
const LAWN_SHARE: f64 = 0.6;

/// A lawn's preset (its tone; the turf will key on it): irrigated, worn or dry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LawnPreset {
    Irrigated,
    Worn,
    Dry,
}

impl LawnPreset {
    /// The lawn tone (sRGB), round the city's own yard green (ground2.rs `YARD`
    /// [74, 92, 56]), `wear` 0..1 within the preset. Each keeps green over red and
    /// blue as the terrain shader's lawn cascade reads a lawn (`cc0_ground_sets`).
    pub fn tone(self, wear: f64) -> [u8; 3] {
        let mix = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|k| (a[k] + (b[k] - a[k]) * wear).round().clamp(0.0, 255.0) as u8);
        match self {
            LawnPreset::Irrigated => mix([70.0, 94.0, 52.0], [78.0, 96.0, 56.0]),
            LawnPreset::Worn => mix([82.0, 98.0, 58.0], [92.0, 104.0, 64.0]),
            LawnPreset::Dry => mix([98.0, 108.0, 66.0], [104.0, 112.0, 70.0]),
        }
    }
}

/// A bed's tone (sRGB): dense ground cover (ivy, ice plant), a darker and more
/// saturated green than the lawn, lighter or darker by `k` 0..1. Bright enough
/// (luma over 0.06) that the terrain shader keeps it against the aerial survey's
/// colour as it keeps a lawn (`nt_lawn_keep`): the understorey's darker tone
/// (ground2.rs `CANOPY`) took the survey's colour at a wall's foot, a beige strip.
fn bed_tone(k: f64) -> [u8; 3] {
    let a = [54.0, 79.0, 44.0];
    let b = [62.0, 86.0, 50.0];
    [0, 1, 2].map(|i| (a[i] + (b[i] - a[i]) * k).round() as u8)
}

fn unit(seed: u32, salt: u32) -> f64 {
    let mut h = seed ^ salt.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h as f64 / u32::MAX as f64
}

fn wing_m() -> f64 {
    static W: OnceLock<f64> = OnceLock::new();
    *W.get_or_init(|| eo_data::DataPaths::discover().ok().and_then(|p| eo_data::CaStandards::load(&p).ok()).and_then(|ca| ca.metric_key("driveway-width-sf-bsp", "wingEach").ok()).unwrap_or(0.0))
}

/// The planned front of building `b`: a residential house with a street front
/// and no shop on its ground storey (None otherwise). The openings do not
/// depend on the floor's height, so the house is planned at a provisional 0.
pub fn plan_front(kc: &KitCity, b: u32) -> Option<YardFront> {
    if kc.excluded.contains(&(b as usize)) {
        return None;
    }
    let rec = kc.records.get(b as usize)?;
    let c = eo_kit::pipeline::classify_loaded(rec)?;
    if !crate::front_yard::RESIDENTIAL.contains(&c.archetype) || c.has_retail_ground {
        return None;
    }
    let planned = eo_kit::pipeline::plan_building(rec, &kc.world, b, 0.0)?;
    if !matches!(planned.front.source, "street" | "service") {
        return None;
    }
    let fi = eo_kit::pipeline::front_edge_index(&planned.frame, &planned.front);
    let e = planned.frame.edges.iter().find(|e| e.index == fi)?;
    let (o, u, n, len) = ([e.start.x, e.start.z], [e.u.x, e.u.z], [e.n.x, e.n.z], e.length);
    if len < 1.0 {
        return None;
    }
    let along = |p: [f64; 2]| (p[0] - o[0]) * u[0] + (p[1] - o[1]) * u[1];
    let plan = &planned.plan;
    let floor = plan.base_y + plan.storeys.first().map_or(0.0, |s| s.y0);
    let wing = wing_m();
    let mut hard: Vec<[f64; 2]> = vec![];
    // the ground storey's doors on every wall facing the yard, onto the front line
    for rec in &plan.edges {
        let Some(edge) = planned.frame.edges.iter().find(|x| x.index == rec.index) else { continue };
        if edge.n.x * n[0] + edge.n.z * n[1] < FACING_COS {
            continue;
        }
        for op in rec.openings.iter().filter(|op| op.storey == 0) {
            let side = match op.type_.as_str() {
                "roller" => wing,
                t if t.contains("entrance") || t.contains("door") || t.contains("gate") => PATH_SIDE_M,
                _ => continue,
            };
            let p0 = [edge.start.x + edge.u.x * op.s0, edge.start.z + edge.u.z * op.s0];
            let p1 = [edge.start.x + edge.u.x * op.s1, edge.start.z + edge.u.z * op.s1];
            let (a, b) = (along(p0), along(p1));
            hard.push([a.min(b) - side, a.max(b) + side]);
        }
    }
    // the parts standing out of the front at the ground (stoops, porches, bays to the ground)
    for p in plan.parts.iter().chain(&plan.stoop_parts) {
        if p.y0 > floor + GROUND_PART_M || p.y1 < floor - 0.5 {
            continue;
        }
        let pts: Vec<[f64; 2]> = match &p.shape {
            eo_kit::elevation::Shape::Prism(q) => q.iter().map(|q| [q.x, q.z]).collect(),
            eo_kit::elevation::Shape::Profile(prof) => {
                let (w0, w1) = prof.iter().fold((f64::MAX, f64::MIN), |(a, b), q| (a.min(q[0]), b.max(q[0])));
                [(p.s0, w0), (p.s1, w0), (p.s1, w1), (p.s0, w1)].iter().map(|&(s, w)| {
                    let (x, z) = p.basis.at(s, w);
                    [x, z]
                }).collect()
            }
            _ => [(p.s0, p.w0), (p.s1, p.w0), (p.s1, p.w1), (p.s0, p.w1)].iter().map(|&(s, w)| {
                let (x, z) = p.basis.at(s, w);
                [x, z]
            }).collect(),
        };
        // only what stands out in front of the front line
        let out = pts.iter().map(|q| (q[0] - o[0]) * n[0] + (q[1] - o[1]) * n[1]).fold(f64::MIN, f64::max);
        if out <= 0.02 {
            continue;
        }
        let (s0, s1) = pts.iter().map(|&q| along(q)).fold((f64::MAX, f64::MIN), |(a, b), s| (a.min(s), b.max(s)));
        hard.push([s0 - 0.1, s1 + 0.1]);
    }
    hard.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let seed = c.seed;
    let lawn = (unit(seed, 1) < LAWN_SHARE).then(|| {
        let r = unit(seed, 2);
        let preset = if r < 0.5 { LawnPreset::Irrigated } else if r < 0.85 { LawnPreset::Worn } else { LawnPreset::Dry };
        preset.tone(unit(seed, 3))
    });
    let bed = bed_tone(unit(seed, 4));
    let bed_depth = BED_DEPTH_M.0 + (BED_DEPTH_M.1 - BED_DEPTH_M.0) * unit(seed, 5);
    Some(YardFront { start: o, u, n, length: len, hard, lawn, bed, bed_depth })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every lawn preset and bed tone reads as a lawn to the terrain shader's set
    /// choice (green over red by 8 % and over blue by 20 % in linear light, luma
    /// over 0.055) and is kept whole against the aerial survey (`nt_turf_weight`'s
    /// lawn share 1: luma over 0.06).
    #[test]
    fn the_tones_pick_the_lawn_and_understorey_scans() {
        let lin = |c: [u8; 3]| c.map(|v| eo_data::roof_colours::srgb_to_linear(v as f32 / 255.0) as f64);
        let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for p in [LawnPreset::Irrigated, LawnPreset::Worn, LawnPreset::Dry] {
            for w in [0.0, 0.5, 1.0] {
                let c = lin(p.tone(w));
                assert!(c[1] > c[0] * 1.12 && c[1] > c[2] * 1.3 && luma(c) > 0.06, "{p:?} {w}: {c:?}");
            }
        }
        for k in [0.0, 0.5, 1.0] {
            let c = lin(bed_tone(k));
            assert!(c[1] > c[0] * 1.12 && c[1] > c[2] * 1.3 && luma(c) > 0.06, "bed {k}: {c:?}");
        }
    }
}
