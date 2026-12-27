//! Port of src/world/buildings/archetypes/victorian-row.js: the SF Victorian
//! row house (spec, projecting bay, stoop, bracketed cornice, window heads,
//! period paint). `plan.tints` goes into `plan.extra`.

use crate::classify::Classified;
use crate::elevation::{trim_profile_d, PartArgs, Plan};
use crate::frame::{Basis, Frame, P2};
use crate::js::*;
use crate::rng::Rng;

pub const VICTORIAN_ROW_VERSION: &str = "sf-archetype-victorian-row-v1";
const KIND: &str = "victorian-row";

const UPPER_STOREY_M: f64 = 3.45;
const GROUND_BONUS_M: f64 = 0.3;
const STOREY_FLOOR_M: f64 = 2.35;
const PARAPET_M: f64 = 0.82;
const COPING_M: f64 = 0.14;
const CORNICE_M: f64 = 0.52;
const STOOP_RISE_MIN: f64 = 0.85;
const STOOP_RISE_MAX: f64 = 1.5;
static FRONTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--victorian-fronts` (off by default): a Victorian's front reads as one from across a park:
/// a narrower, deeper bay with a belt and a sill band at every floor, porch columns under an
/// entablature, shingle courses in the gable and a sashed attic window (INFERRED from the city's
/// Steiner Street and Alamo Square rows).
pub fn set_fronts(on: bool) {
    FRONTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn fronts() -> bool {
    FRONTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Part of the kit tile cache key.
pub fn fronts_cache_tag() -> &'static str {
    if fronts() { "victorian-fronts-v1" } else { "" }
}

const BAY_PROJECTION_MIN: f64 = 0.56;
const BAY_PROJECTION_MAX: f64 = 0.84;
const ORIEL_MAX_M: f64 = 4.4;
const LEFTOVER_MIN_M: f64 = 1.7;
const ENTRY_W_MIN: f64 = 1.7;
const ENTRY_W_MAX: f64 = 2.55;
const END_PIER_M: f64 = 0.28;
const SIDEWALK_HEADROOM_M: f64 = 2.29;
pub(crate) const AT_GRADE_ALLOWANCE_M: f64 = 0.45;
pub(crate) const BRACKET_PITCH_M: f64 = 1.15;
const DENTIL_PITCH_M: f64 = 0.34;

/// The Queen Anne front gable (typology.rs on): the share of each variant
/// that carries one. Queen Anne (about 1880-1906) is the gabled style; a
/// Stick front sometimes has one, an Italianate (before 1880) has the flat
/// false front with its bracketed cornice (SF Planning, Historic Context
/// Statement, Victorian-era residential styles; Mullen, "Victorian
/// Houses", San Francisco Architectural Heritage).
fn gable_share(variant: &str) -> f64 {
    if crate::typology::detail_enabled() {
        return match variant {
            "queen-anne" => 0.88,
            "stick" => 0.52,
            "undated" => 0.56,
            "italianate" => 0.22,
            _ => 0.25,
        };
    }
    match variant {
        "queen-anne" => 0.85,
        "stick" => 0.35,
        "undated" => 0.4,
        _ => 0.0,
    }
}
/// The roof's pitch over the gable (rise over run): Queen Anne roofs are
/// steep, 10:12 to 12:12.
const GABLE_PITCH: [f64; 2] = [10.0 / 12.0, 12.0 / 12.0];
/// The widest front one gable spans (a 25-30 ft lot's house, with a little over).
const GABLE_MAX_FRONT_M: f64 = 11.0;
/// The row at 710-720 Steiner Street (the "Postcard Row" Painted Ladies,
/// Queen Anne houses built 1892-1896 by Matthew Kavanaugh; Wikipedia,
/// Painted ladies): drawn gabled whatever their variant.
pub(crate) const STEINER_ROW: [&str; 7] = ["261412887", "261412899", "261412879", "261412894", "261412900", "261412895", "261412896"];

const WALL_FINISHES: [&str; 6] = ["wood-siding", "wood-siding", "wood-siding", "wood-siding", "painted-stucco", "wood-siding"];
const TRIM_FINISHES: [&str; 5] = ["painted-white", "painted-white", "cast-stone-trim", "painted-white", "signal-red"];
const BAY_SHAPES: [&str; 5] = ["square", "square", "canted", "canted", "round"];

/// `--victorian-post-fix` state: 0 unset (read `EO_VICTORIAN_POST_FIX`), 1 off, 2 on.
static POST_FIX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `--no-victorian-post-fix` (the fix is on by default): the porch posts of a
/// Victorian stoop run from the stoop top to the hood over the door, on any
/// ground. Off restores the posts as they were, lifted twice by the building's
/// base height and so up to the roof line (frontage design v2, D1), for A/B.
/// Until eo-app wires the flag (frontage J1), `EO_VICTORIAN_POST_FIX=off` turns
/// it off.
pub fn set_post_fix(on: bool) {
    POST_FIX.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the porch post fix is on.
pub fn post_fix() -> bool {
    match POST_FIX.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("EO_VICTORIAN_POST_FIX").map(|v| v != "off").unwrap_or(true),
    }
}

/// The post fix's tag for the kit tile cache key (`rules_cache_tag`; empty off).
pub fn post_fix_cache_tag() -> &'static str {
    if post_fix() { "victorian-post-fix-v1" } else { "" }
}

/// `--victorian-clad-basement` state: 0 unset (read `EO_VICTORIAN_CLAD_BASEMENT`), 1 off, 2 on.
static CLAD_BASEMENT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `--no-victorian-clad-basement` (on by default): the raised basement under a
/// Victorian's street fronts (the plinth from the ground up to the main floor,
/// `floorLevel`) is clad in the house's own wall finish and paint, as the
/// storeys over it are. Off restores the bare cast-stone plinth, drawn as a
/// board-formed concrete wall (frontage before frames, defect 2), for A/B.
///
/// References: the raised basement is a defining San Francisco Victorian
/// trait (Duboce Park Landmark District designation 2011.0683L; SF Preservation
/// Bulletin 18), and three open photographs show it sided like the floors over
/// it, down to the walk or the yard: 1239-1245 Scott St (Wikimedia Commons,
/// Sanfranman59, CC BY-SA 4.0; a garage door cut into the sided basement),
/// Victorians in Noe Valley (Commons, Yaman32, CC BY-SA 3.0; siding under the
/// stair) and the Westerfeld House on Fulton St (HABS CA-2218-1, public
/// domain). No size changes, only the plinth's slot. Until eo-app wires the
/// flag (frontage J1), `EO_VICTORIAN_CLAD_BASEMENT=off` turns it off.
pub fn set_clad_basement(on: bool) {
    CLAD_BASEMENT.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the raised basement is clad in the wall finish.
pub fn clad_basement() -> bool {
    match CLAD_BASEMENT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("EO_VICTORIAN_CLAD_BASEMENT").map(|v| v != "off").unwrap_or(true),
    }
}

/// The cladding's tag for the kit tile cache key (`rules_cache_tag`; empty off).
pub fn clad_basement_cache_tag() -> &'static str {
    if clad_basement() { "victorian-clad-basement-v1" } else { "" }
}

/// The slot a street front's plinth (the raised basement) is drawn in: the
/// wall's with the cladding on; off, none (elevation.rs falls back to `base`).
fn basement_slot(clad: bool) -> Option<&'static str> {
    clad.then_some("wall")
}

fn pick<'a>(random: &mut Rng, list: &[&'a str]) -> &'a str {
    list[(list.len() - 1).min((random.next() * list.len() as f64).floor() as usize)]
}

fn storey_stack(height: f64, want_floor: f64) -> (Vec<f64>, f64, f64) {
    let roof_above = PARAPET_M + COPING_M;
    let floor_level = 0f64.max(want_floor.min(height - roof_above - STOREY_FLOOR_M));
    let usable = STOREY_FLOOR_M.max(height - roof_above - floor_level);
    let mut count = 1f64.max(js_round(usable / UPPER_STOREY_M));
    while count > 1.0 && (usable - GROUND_BONUS_M) / count < STOREY_FLOOR_M {
        count -= 1.0;
    }
    let upper = (usable - GROUND_BONUS_M) / count;
    let mut storeys = vec![upper + GROUND_BONUS_M];
    for _ in 1..count as usize {
        storeys.push(upper);
    }
    (storeys, floor_level, PARAPET_M)
}

/// The stack for a fixed storey count with the floor at `want_floor` (frontage
/// design v2, 3.6): the frontage's floor rise moves the floor, never the
/// building's storeys (its openings are the kit's own, planned at base 0 with
/// the archetype's floor, F0). The storeys share the height the floor leaves;
/// a floor that leaves less than a storey each is clamped to the highest that
/// fits (the frontage reads `floorLevel` back).
fn storey_stack_counted(height: f64, want_floor: f64, count: usize) -> (Vec<f64>, f64) {
    let roof_above = PARAPET_M + COPING_M;
    let count = count.max(1);
    let highest = height - roof_above - GROUND_BONUS_M - count as f64 * STOREY_FLOOR_M;
    let floor_level = 0f64.max(want_floor.min(highest));
    let usable = STOREY_FLOOR_M.max(height - roof_above - floor_level);
    let upper = (usable - GROUND_BONUS_M) / count as f64;
    let mut storeys = vec![upper + GROUND_BONUS_M];
    for _ in 1..count {
        storeys.push(upper);
    }
    (storeys, floor_level)
}

/// (widths, orielIndices, entryIndex)
fn front_bay_plan(front_length: f64, random: &mut Rng) -> (Vec<f64>, Vec<usize>, Option<usize>) {
    let available = 0f64.max(front_length - 2.0 * END_PIER_M);
    if available < 3.6 {
        return (vec![available], vec![0], Some(0));
    }
    let entry_w = ENTRY_W_MAX.min(ENTRY_W_MIN.max(available * 0.32));
    let rest = available - entry_w;
    let mut oriel_w = if fronts() { 3.3 } else { ORIEL_MAX_M }.min(rest);
    let mut leftover = rest - oriel_w;
    if leftover < LEFTOVER_MIN_M {
        oriel_w += leftover;
        leftover = 0.0;
    }
    let plain_count = if leftover > 0.0 { 1f64.max(js_round(leftover / 3.2)) } else { 0.0 };
    let plain_w = if plain_count > 0.0 { leftover / plain_count } else { 0.0 };
    let entry_first = random.next() < 0.5;
    let mut widths = vec![];
    let mut entry_index = None;
    let mut oriels = vec![];
    if entry_first {
        entry_index = Some(widths.len());
        widths.push(entry_w);
    }
    oriels.push(widths.len());
    widths.push(oriel_w);
    for _ in 0..plain_count as usize {
        widths.push(plain_w);
    }
    if !entry_first {
        entry_index = Some(widths.len());
        widths.push(entry_w);
    }
    (widths, oriels, entry_index)
}

pub fn spec(c: &Classified, frame: &Frame) -> J {
    let mut random = Rng::from_num(c.seed as f64);
    let wall = pick(&mut random, &WALL_FINISHES);
    let trim = crate::typology::period_trim(pick(&mut random, &TRIM_FINISHES));
    let bay_shape = pick(&mut random, &BAY_SHAPES);
    let projection = BAY_PROJECTION_MIN + random.next() * (BAY_PROJECTION_MAX - BAY_PROJECTION_MIN);
    let dentils = random.next() < 0.55;
    let stoop_wanted = STOOP_RISE_MIN + random.next() * (STOOP_RISE_MAX - STOOP_RISE_MIN);
    let retail = c.has_retail_ground;
    // (frontage design v2, 3.6) the frontage's floor rise R replaces the random
    // band, never adds to it; the band is still drawn so every later draw is
    // the same. The height is unchanged, so the roof stands at base_y + height.
    let fit = crate::frontage_fit::current(&c.record_id);
    let (own_storeys, own_floor, parapet) = storey_stack(c.height, if retail { 0.0 } else { stoop_wanted });
    let fit_floor = fit.as_ref().and_then(|f| f.floor_rise);
    let (storeys, floor_level) = match fit_floor {
        Some(r) => storey_stack_counted(c.height, r, own_storeys.len()),
        None => (own_storeys, own_floor),
    };
    let floor_clamped = fit_floor.is_some_and(|r| (r - floor_level).abs() > 1e-9);
    let storey_count = storeys.len();
    let front_length = {
        let l = frame.edge_for_role("front").map(|e| e.length).unwrap_or(0.0);
        if l != 0.0 && !l.is_nan() {
            l
        } else if c.frontage != 0.0 && !c.frontage.is_nan() {
            c.frontage
        } else {
            8.4
        }
    };
    let (widths, mut oriel_indices, entry_index) = front_bay_plan(front_length, &mut random);
    let mut bay_start: usize = if retail && storey_count > 1 { 1 } else { 0 };
    if let Some(ei) = entry_index {
        if oriel_indices.contains(&ei) {
            bay_start = bay_start.max(1);
        }
    }
    if bay_start as i64 > storey_count as i64 - 1 {
        oriel_indices.clear();
    }
    // The front gable (typology.rs on): the record's own row, else its variant's share.
    let key = c.record_id.strip_prefix("sf-building-").unwrap_or(&c.record_id);
    let mut gr = Rng::new(&format!("{}|victorian-gable", c.seed));
    let (g_roll, g_pitch) = (gr.next(), gr.next());
    // the front's true width (the plan is drawn at the ground scale, heights are not): one house's
    // front gable spans one lot, at most about 36 ft (GABLE_MAX_FRONT_M); a wider front is a row of them, not one.
    let width = front_length / eo_data::groundscale::resolve().unwrap_or(1.0);
    let max_gable_front = if crate::typology::detail_enabled() { 14.0 } else { GABLE_MAX_FRONT_M };
    let gable = crate::typology::enabled()
        && storey_count >= 2
        && front_length >= 4.5
        && width <= max_gable_front
        && !retail
        && (STEINER_ROW.contains(&key) || g_roll < gable_share(&c.variant));
    let gable_meta = if gable {
        json!({ "rise": 0.5 * width * (GABLE_PITCH[0] + (GABLE_PITCH[1] - GABLE_PITCH[0]) * g_pitch) })
    } else {
        J::Null
    };
    let ground = if retail { "storefront" } else { "entrance" };
    let bays: Vec<J> = widths
        .iter()
        .enumerate()
        .map(|(index, width)| {
            let mut per = Map::new();
            for s in 0..storey_count {
                let v = if oriel_indices.contains(&index) && s >= bay_start {
                    "blind"
                } else if s == 0 {
                    if Some(index) == entry_index {
                        ground
                    } else if retail {
                        "storefront"
                    } else {
                        "punched"
                    }
                } else {
                    "punched"
                };
                per.insert(s.to_string(), json!(v));
            }
            json!({ "width": width, "storeys": per, "mullions": 1 })
        })
        .collect();
    let sill_courses: Vec<J> = (1..storey_count)
        .map(|s| json!({ "atStorey": s, "height": 0.16, "projection": 0.09, "profile": "stepped", "slot": "trim" }))
        .collect();
    let ornate = |with_entry: bool| {
        let mut entrance = json!({ "width": 1.15, "height": 2.38, "recess": 0.36, "transom": 0.42, "leaf": "single-glass", "frameWidth": 0.08 });
        if !retail {
            set(&mut entrance, "canopy", json!({ "projection": 1.22, "thickness": 0.16, "overhang": 0.34, "rods": false, "slot": "trim" }));
        }
        let cornice_h = if crate::typology::detail_enabled() { 0.62 } else { CORNICE_M };
        let cornice_p = if crate::typology::detail_enabled() { 0.56 } else { 0.3 };
        let mut e = json!({
            "bayWidth": 3.3,
            "window": "punched",
            "endPier": END_PIER_M,
            "pierMin": 0.55,
            "align": "start",
            "reveal": if crate::typology::detail_enabled() { 0.27 } else { 0.22 },
            "windowSpec": { "sillHeight": 0.82, "headClear": 0.44, "widthRatio": 0.52, "frameWidth": 0.075, "frameDepth": 0.09, "mullions": 1, "transoms": 0 },
            "entranceSpec": entrance,
            "storefrontSpec": { "pier": if retail { 0.18 } else { 0.7 }, "stallRiser": 0.42, "headClear": 0.55, "mullionSpacing": 1.3, "transom": 0.42 },
            "sill": { "height": 0.11, "projection": 0.075, "overhang": 0.11, "profile": "sloped" },
            "surround": { "width": 0.16, "projection": 0.055, "slot": "trim" },
            "stringCourses": sill_courses.clone(),
            "cornice": { "height": cornice_h, "projection": cornice_p, "profile": "ogee", "slot": "trim" },
            "cornerReturns": { "width": 0.32, "projection": 0.06, "slot": "trim" },
            "downpipes": false,
            "sillSlot": "trim",
        });
        if with_entry {
            set(&mut e, "bays", json!(bays.clone()));
        }
        // (`--victorian-clad-basement`) the raised basement under a street front in the wall's finish
        if let Some(slot) = basement_slot(clad_basement()) {
            set(&mut e, "plinthSlot", json!(slot));
        }
        e
    };
    let mut spec = json!({
        "id": format!("sf-archetype-{}", c.seed),
        "seed": c.seed,
        "height": c.height,
        "storeys": storeys.iter().map(|h| json!({ "height": h, "use": "residential" })).collect::<Vec<_>>(),
        "floorLevel": floor_level,
        "wallThickness": 0.3,
        "parapet": { "height": parapet, "thickness": 0.3 },
        "coping": { "height": COPING_M, "overhang": 0.07, "profile": "flat" },
        "materials": {
            "wall": wall,
            "trim": trim,
            "base": "cast-stone",
            "bulkhead": "cast-stone",
            "glass": "glass-clear",
            "doorGlass": "glass-clear",
            "frame": trim,
            "door": trim,
            "parapet": wall,
            "coping": "cast-stone",
            "storefront": "painted-steel-light",
            "recess": wall,
            "roof": "asphalt-roof",
        },
        "elevations": {
            "front": ornate(true),
            "front-secondary": ornate(false),
            "left": { "window": "blind", "cornice": false },
            "right": { "window": "blind", "cornice": false },
            "back": {
                "window": "punched",
                "ground": "punched",
                "bayWidth": 3.4,
                "endPier": 0.4,
                "windowSpec": { "sillHeight": 0.9, "headClear": 0.5, "widthRatio": 0.46, "mullions": 0 },
                "sill": { "height": 0.08, "projection": 0.05, "overhang": 0.06, "profile": "sloped" },
                "cornice": { "height": 0.24, "projection": 0.14, "profile": "flat", "slot": "trim" },
                "downpipes": "corners",
            },
            "default": { "window": "blind", "cornice": false },
        },
        // a gable stands over the roof's plane: the build clamp's allowance above it (mesh.rs `Clamp`).
        "roof": if gable { json!({ "slab": 0.3, "plantAllowance": gable_meta.num("rise").max(3.0) + 0.5 }) } else { json!({ "slab": 0.3 }) },
        "archetype": {
            "kind": KIND,
            "version": VICTORIAN_ROW_VERSION,
            "bayShape": bay_shape,
            "projection": projection,
            "orielIndices": oriel_indices,
            "entryIndex": entry_index,
            "bayStartStorey": bay_start,
            "dentils": dentils,
            "corniceHeight": if crate::typology::detail_enabled() { 0.62 } else { CORNICE_M },
            "stoopRise": floor_level,
            "retail": retail,
            "wall": wall,
            "trim": trim,
            "gable": gable_meta,
            // a house of the Postcard Row: its place in the row (its own pastel, period_paint.rs).
            "postcard": STEINER_ROW.iter().position(|id| *id == key).filter(|_| crate::typology::enabled()).map(|i| json!(i)).unwrap_or(J::Null),
        },
    });
    if gable {
        // the gable's roof (a dark composition shingle, toward the measured roof colour).
        set(obj_mut(&mut spec, "materials"), "pitchedRoof", json!("composition-shingle"));
    }
    if let Some(f) = &fit {
        let m = obj_mut(&mut spec, "archetype");
        // the frontage draws the stoop and its porch posts (FrontageFit::suppress)
        set(m, "frontageStoop", json!(f.suppress.stoop));
        // the fit's floor rise did not fit under the height (the frontage reads it back)
        set(m, "frontageFloorClamped", json!(floor_clamped));
    }
    spec
}

fn bay_plan_polygon(basis: &Basis, shape: &str, s0: f64, s1: f64, p: f64) -> Vec<P2> {
    let [ox, oz] = basis.origin;
    let [ux, uz] = basis.u;
    let [nx, nz] = basis.n;
    let at = |s: f64, w: f64| P2 { x: ox + ux * s + nx * w, z: oz + uz * s + nz * w };
    let width = s1 - s0;
    if shape == "round" {
        let h = width / 2.0;
        let radius = (p * p + h * h) / (2.0 * p);
        let centre_w = p - radius;
        let half = (h / radius).min(1.0).asin();
        let segments = 8;
        return (0..=segments)
            .map(|i| {
                let a = -half + (2.0 * half * i as f64) / segments as f64;
                at(s0 + h + a.sin() * radius, centre_w + a.cos() * radius)
            })
            .collect();
    }
    if shape == "canted" {
        let cant = 0.62f64.min(width * 0.24);
        return vec![at(s0, 0.0), at(s0 + cant, p), at(s1 - cant, p), at(s1, 0.0)];
    }
    vec![at(s0, 0.0), at(s0, p), at(s1, p), at(s1, 0.0)]
}

fn vic_face_basis(basis: &Basis, a: [f64; 2], b: [f64; 2]) -> (f64, Basis) {
    let [ox, oz] = basis.origin;
    let [ux, uz] = basis.u;
    let [nx, nz] = basis.n;
    let ds = b[0] - a[0];
    let dw = b[1] - a[1];
    let length = ds.hypot(dw).max(1e-6);
    let ts = ds / length;
    let tw = dw / length;
    (
        length,
        Basis {
            origin: [ox + ux * a[0] + nx * a[1], oz + uz * a[0] + nz * a[1]],
            u: [ux * ts + nx * tw, uz * ts + nz * tw],
            n: [ux * -tw + nx * ts, uz * -tw + nz * ts],
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn bay_front_sash(plan: &mut Plan, basis: &Basis, edge: usize, s0: f64, s1: f64, y0: f64, y1: f64, w: f64, kind: &str) {
    let detail_on = crate::typology::detail_enabled();
    let f = 0.075;
    let wf0 = w - 0.02;
    let wf1 = if detail_on { w + 0.076 } else { w + 0.045 };
    let meta = json!({ "archetype": kind });
    let b = |s0: f64, s1: f64, y0: f64, y1: f64, w0: f64, w1: f64| {
        PartArgs::new("bay-sash", "frame", s0, s1, y0, y1, w0, w1).edge(edge).meta(meta.clone())
    };
    plan.add_box(basis, b(s0, s0 + f, y0, y1, wf0, wf1));
    plan.add_box(basis, b(s1 - f, s1, y0, y1, wf0, wf1));
    plan.add_box(basis, b(s0, s1, y1 - f, y1, wf0, wf1));
    plan.add_box(basis, b(s0, s1, y0, y0 + f, wf0, wf1));
    // The bay's front lights: a timber-era bay front is two or three tall
    // sashes of about 0.8-1.0 m between posts (typology.rs on), else one
    // light with a meeting stile.
    let lights = if crate::typology::enabled() { ((s1 - s0) / 0.95).round().clamp(1.0, 3.0) as usize } else { 1 };
    if lights > 1 {
        // the posts are kept a rung further than the sash (lod.rs drops `bay-sash` past 65 m).
        for k in 1..lights {
            let x = s0 + (s1 - s0) * k as f64 / lights as f64;
            plan.add_box(basis, PartArgs::new("bay-post", "frame", x - 0.06, x + 0.06, y0, y1, wf0, wf1 + 0.01).edge(edge).meta(meta.clone()));
        }
        // the meeting rails of the double-hung sashes.
        let rail = y0 + (y1 - y0) * 0.55;
        plan.add_box(basis, b(s0, s1, rail - 0.025, rail + 0.025, wf0 + 0.01, wf1 - 0.01));
    } else {
        let mid = (s0 + s1) / 2.0;
        plan.add_box(basis, b(mid - 0.026, mid + 0.026, y0, y1, wf0 + 0.01, wf1 - 0.01));
        if detail_on && y1 - y0 >= 1.1 {
            let rail = y0 + (y1 - y0) * 0.55;
            plan.add_box(basis, b(s0 + f * 0.5, s1 - f * 0.5, rail - 0.022, rail + 0.022, wf0 + 0.01, wf1 - 0.012));
        }
    }
    if detail_on && y1 - y0 >= 1.55 {
        let tr = y1 - (y1 - y0) * 0.24;
        plan.add_box(basis, b(s0 + f * 0.5, s1 - f * 0.5, tr - 0.018, tr + 0.018, wf0 + 0.012, wf1 - 0.015));
    }
    plan.add_box(
        basis,
        PartArgs::new("glass", "glass", s0 + f * 0.5, s1 - f * 0.5, y0 + f * 0.5, y1 - f * 0.5, w + 0.004, w + 0.014)
            .edge(edge)
            .meta(meta.clone())
            .shadow(false),
    );
    if detail_on && s1 - s0 >= 0.45 && y1 - y0 >= 0.9 {
        let h = ((edge as u64).wrapping_mul(0x9e37_79b9)
            ^ ((s0 * 100.0).round() as i64 as u64).wrapping_mul(0x517c_c1b7)
            ^ ((y0 * 100.0).round() as i64 as u64).wrapping_mul(0x2545_f491))
            >> 8;
        if h % 5 < 2 {
            plan.materials.entry("glassBlind".into()).or_insert_with(|| "glass-louvre".into());
            plan.materials.entry("glassShade".into()).or_insert_with(|| "glass-dark".into());
            let slot = if (h & 4) == 0 { "glassBlind" } else { "glassShade" };
            let drop = 0.36 + ((h >> 3) % 4) as f64 * 0.11;
            let by1 = y1 - f * 0.7;
            let by0 = (by1 - (y1 - y0 - f * 1.4) * drop).max(y0 + f * 0.8);
            if by1 - by0 > 0.22 {
                plan.add_box(
                    basis,
                    PartArgs::new("window-blind", slot, s0 + f * 0.75, s1 - f * 0.75, by0, by1, w + 0.015, w + 0.021)
                        .edge(edge)
                        .shadow(false)
                        .meta(json!({ "archetype": kind, "part": "bay-blind", "faces": 1 })),
                );
            }
        }
    }
}

pub fn detail(plan: &mut Plan, frame: &Frame, spec: &J) {
    let Some(meta) = spec.get_nn("archetype") else { return };
    let Some(front) = frame.edge_for_role("front") else { return };
    let base_y = if plan.base_y.is_nan() { 0.0 } else { plan.base_y };
    let Some(rec) = plan.edges.iter().position(|e| e.index == front.index) else { return };
    let basis = front.basis;
    let kind = meta.s("kind").unwrap_or(KIND).to_string();
    let wall_top = plan.envelope.wall_top + base_y;
    let cornice_bottom = wall_top - meta.num("corniceHeight");
    let n = plan.storeys.len();
    let bay_shape = meta.s("bayShape").unwrap_or("").to_string();
    let oriel_indices: Vec<usize> =
        meta.arr("orielIndices").map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as usize).collect()).unwrap_or_default();

    // -- The projecting bay
    let start_storey = (meta.num("bayStartStorey") as i64).min(n as i64 - 1).max(0) as usize;
    let bay_y0 = plan.storeys[start_storey].y0 + base_y;
    let bay_y1 = cornice_bottom - 0.06;
    let allow = 0.2f64.max(if bay_y0 - base_y < SIDEWALK_HEADROOM_M { front.allowance.min(AT_GRADE_ALLOWANCE_M) } else { front.allowance });
    let want = meta.num("projection");
    let p = if fronts() { want.max(0.78) } else { want }.min(allow - 0.12);
    let cap_p = (p + 0.1).min(allow - 0.01);
    let apron_p = (p + 0.08).min(allow - 0.01);
    for &index in &oriel_indices {
        let Some(bay) = plan.edges[rec].bays.get(index).cloned() else { continue };
        if bay.width < 1.1 || bay_y1 - bay_y0 < 1.6 {
            continue;
        }
        let inset = 0.16f64.min(bay.width * 0.06);
        let s0 = bay.s0 + inset;
        let s1 = bay.s1 - inset;
        plan.add_prism(PartArgs {
            kind: "oriel".into(),
            slot: "wall".into(),
            points: bay_plan_polygon(&basis, &bay_shape, s0, s1, p),
            y0: bay_y0,
            y1: bay_y1,
            cast_shadow: Some(true),
            receive_shadow: Some(true),
            meta: Some(json!({ "archetype": kind, "shape": bay_shape, "edge": front.index })),
            ..Default::default()
        });
        if fronts() {
            // a belt under each floor's windows and a sill band, round the bay's canted faces
            for st in plan.storeys.clone().into_iter().skip(start_storey) {
                for (lo, hi, out, part) in [(-0.14, 0.06, 0.09, "bay-belt"), (0.72, 0.86, 0.07, "bay-sill"), (2.55, 2.68, 0.06, "bay-hood")] {
                    let (y0, y1) = (st.y0 + base_y + lo, st.y0 + base_y + hi);
                    if y0 < bay_y0 - 0.2 || y1 > bay_y1 {
                        continue;
                    }
                    plan.add_prism(PartArgs {
                        kind: part.into(),
                        slot: "trim".into(),
                        points: bay_plan_polygon(&basis, &bay_shape, s0 - out, s1 + out, (p + out).min(allow - 0.02)),
                        y0,
                        y1,
                        cast_shadow: Some(true),
                        receive_shadow: Some(true),
                        meta: Some(json!({ "archetype": kind, "part": part, "edge": front.index })),
                        ..Default::default()
                    });
                }
            }
        }
        plan.add_profile(&basis, PartArgs::profile("oriel-cap", "trim", s0 - 0.07, s1 + 0.07, trim_profile_d("ogee", cap_p, 0.26, bay_y1)).edge(front.index));
        let apron_h = 0.2f64.min(0f64.max(plan.storeys[start_storey].y0 + 0.08));
        if apron_h > 0.1 {
            plan.add_profile(
                &basis,
                PartArgs::profile("oriel-apron", "trim", s0 - 0.07, s1 + 0.07, trim_profile_d("stepped", apron_p, apron_h, bay_y0 - apron_h)).edge(front.index),
            );
        }
        let glass_inset = if bay_shape == "canted" {
            0.62f64.min((s1 - s0) * 0.24) + 0.12
        } else if bay_shape == "round" {
            (s1 - s0) * 0.3
        } else {
            0.18
        };
        for i in start_storey..n {
            let (sy0, sy1) = (plan.storeys[i].y0, plan.storeys[i].y1);
            let wy0 = sy0 + base_y + 0.78;
            let wy1 = (sy1 + base_y - 0.4).min(bay_y1 - 0.25);
            if wy1 - wy0 < 0.9 {
                continue;
            }
            let gs0 = s0 + glass_inset;
            let gs1 = s1 - glass_inset;
            if gs1 - gs0 < 0.6 {
                continue;
            }
            bay_front_sash(plan, &basis, front.index, gs0, gs1, wy0, wy1, p, &kind);
            if crate::typology::detail_enabled() {
                // Molded sill & projecting hood cornice on bay front window
                plan.add_box(
                    &basis,
                    PartArgs::new("sill", "trim", gs0 - 0.07, gs1 + 0.07, wy0 - 0.09, wy0 + 0.01, p - 0.01, p + 0.10)
                        .edge(front.index)
                        .meta(json!({ "archetype": kind })),
                );
                plan.add_profile(
                    &basis,
                    PartArgs::profile("window-head", "trim", gs0 - 0.10, gs1 + 0.10, trim_profile_d("cove", 0.11, 0.15, wy1 + 0.03))
                        .edge(front.index)
                        .meta(json!({ "archetype": kind, "face": "bay-front" })),
                );
            }
            if bay_shape == "canted" && crate::typology::detail_enabled() {
                // Angled double-hung cheek sashes & glass on both splayed sides of canted Victorian bays
                let cant = 0.62f64.min((s1 - s0) * 0.24);
                for (a, b) in [([s0, 0.0], [s0 + cant, p]), ([s1 - cant, p], [s1, 0.0])] {
                    let (clen, cbasis) = vic_face_basis(&basis, a, b);
                    let cm = (clen * 0.14).min(0.11);
                    if clen - 2.0 * cm >= 0.34 {
                        bay_front_sash(plan, &cbasis, front.index, cm, clen - cm, wy0, wy1, 0.0, &kind);
                        plan.add_box(
                            &cbasis,
                            PartArgs::new("sill", "trim", cm - 0.04, clen - cm + 0.04, wy0 - 0.08, wy0 + 0.01, -0.01, 0.09)
                                .edge(front.index)
                                .meta(json!({ "archetype": kind, "face": "cheek" })),
                        );
                        plan.add_box(
                            &cbasis,
                            PartArgs::new("window-head", "trim", cm - 0.05, clen - cm + 0.05, wy1 + 0.02, wy1 + 0.13, -0.01, 0.08)
                                .edge(front.index)
                                .meta(json!({ "archetype": kind, "face": "cheek" })),
                        );
                    }
                }
            } else if bay_shape == "square" {
                if crate::typology::detail_enabled() && p >= 0.42 {
                    // Framed double-hung cheek sashes on both sides of square Victorian bays
                    for (a, b) in [([s0, 0.0], [s0, p]), ([s1, p], [s1, 0.0])] {
                        let (clen, cbasis) = vic_face_basis(&basis, a, b);
                        let cs0 = 0.12;
                        let cs1 = clen - 0.08;
                        if cs1 - cs0 >= 0.24 {
                            bay_front_sash(plan, &cbasis, front.index, cs0, cs1, wy0, wy1, 0.0, &kind);
                            plan.add_box(
                                &cbasis,
                                PartArgs::new("sill", "trim", cs0 - 0.04, cs1 + 0.04, wy0 - 0.08, wy0 + 0.01, -0.01, 0.09)
                                    .edge(front.index)
                                    .meta(json!({ "archetype": kind, "face": "cheek" })),
                            );
                            plan.add_box(
                                &cbasis,
                                PartArgs::new("window-head", "trim", cs0 - 0.04, cs1 + 0.04, wy1 + 0.02, wy1 + 0.12, -0.01, 0.08)
                                    .edge(front.index)
                                    .meta(json!({ "archetype": kind, "face": "cheek" })),
                            );
                        }
                    }
                } else {
                    for (c0, c1) in [(s0 - 0.014, s0 - 0.004), (s1 + 0.004, s1 + 0.014)] {
                        plan.add_box(
                            &basis,
                            PartArgs::new("glass", "glass", c0, c1, wy0, wy1, 0.16, p - 0.09)
                                .edge(front.index)
                                .shadow(false)
                                .meta(json!({ "archetype": kind, "face": "cheek" })),
                        );
                    }
                }
            }
        }
    }

    // -- The stoop
    let entry = plan.apertures.iter().find(|a| a.f("edge").map(|e| e as usize) == Some(front.index)).cloned();
    let stoop_rise = meta.num("stoopRise");
    if let Some(entry) = entry.filter(|_| !meta.truthy("frontageStoop")) {
        if stoop_rise > 0.55 {
            let es0 = entry.num("s0");
            let es1 = entry.num("s1");
            // The kit's aperture y0 is `op.y0 + baseY`; the port's aperture
            // record leaves it out, so read it from the opening record, whose
            // y0 already holds base_y (elevation.rs `OpeningRecord`). Adding
            // base_y again ran the porch posts up to the roof line on any
            // ground above 0 (`--no-victorian-post-fix` restores it, for A/B).
            let id = entry.s("id").unwrap_or("");
            let op_y0 = plan.edges[rec].openings.iter().find(|o| o.id == id).map(|o| o.y0).unwrap_or(f64::NAN);
            let lift_again = if post_fix() { 0.0 } else { base_y };
            let entry_y0 = entry.f("y0").unwrap_or(op_y0 + lift_again);
            let rise = stoop_rise;
            let steps = 3f64.max(js_round(rise / 0.175));
            let riser = rise / steps;
            let going = 0.27;
            let run = 1.15f64.min(steps * going).min(0.2f64.max(front.allowance.min(AT_GRADE_ALLOWANCE_M)) - 0.05);
            let step_going = run / steps;
            let width = 1.3f64.max((es1 - es0) + 0.26);
            let mid = (es0 + es1) / 2.0;
            let ss0 = mid - width / 2.0;
            let ss1 = mid + width / 2.0;
            let feet = crate::typology::wall_feet();
            let stoop_foot = if feet { base_y - crate::typology::WALL_FOOT_BELOW_FLOOR_M } else { base_y };
            let mut stair = vec![[-0.05, stoop_foot]];
            for i in 0..steps as usize {
                let fi = i as f64;
                let step_bot = if i == 0 { stoop_foot } else { base_y + fi * riser };
                stair.push([run - fi * step_going, step_bot]);
                stair.push([run - fi * step_going, base_y + (fi + 1.0) * riser]);
            }
            stair.push([-0.05, base_y + rise]);
            plan.add_profile(
                &basis,
                PartArgs::profile("stoop", "base", ss0, ss1, stair).edge(front.index).meta(if feet {
                    json!({ "archetype": kind, "belowFloor": true })
                } else {
                    json!({ "archetype": kind })
                }),
            );
            if crate::typology::detail_enabled() {
                // Overhanging cast-stone step treads on Victorian stoop stairs
                for i in 0..steps as usize {
                    let fi = i as f64;
                    let ty = base_y + (fi + 1.0) * riser;
                    let w1 = run - fi * step_going + 0.025;
                    let w0 = (run - (fi + 1.0) * step_going).max(-0.04);
                    plan.add_box(
                        &basis,
                        PartArgs::new("stoop-tread", "trim", ss0 + 0.12, ss1 - 0.12, ty - 0.035, ty + 0.008, w0, w1)
                            .edge(front.index)
                            .meta(json!({ "archetype": kind, "part": "stoop-tread" })),
                    );
                }
            }
            let rail_top = base_y + rise + 0.92;
            let cheek = vec![[-0.05, stoop_foot], [run, stoop_foot], [run, base_y + 0.9], [run * 0.18, rail_top], [-0.05, rail_top]];
            for cs in [ss0, ss1 - 0.14] {
                plan.add_profile(
                    &basis,
                    PartArgs::profile("stoop-cheek", "trim", cs, cs + 0.14, cheek.clone()).edge(front.index).meta(if feet {
                        json!({ "archetype": kind, "belowFloor": true })
                    } else {
                        json!({ "archetype": kind })
                    }),
                );
                if crate::typology::detail_enabled() {
                    // Molded newel post & cap at foot of stoop cheek + wrought-iron handrail bar above cheek
                    plan.add_box(
                        &basis,
                        PartArgs::new("stoop-cheek", "trim", cs - 0.03, cs + 0.17, base_y + 0.86, base_y + 1.04, run - 0.18, run + 0.02)
                            .edge(front.index)
                            .meta(json!({ "archetype": kind, "part": "newel-cap" })),
                    );
                    let hr = vec![
                        [run - 0.06, base_y + 1.02],
                        [run * 0.14, rail_top + 0.12],
                        [-0.04, rail_top + 0.12],
                        [-0.04, rail_top + 0.165],
                        [run * 0.14, rail_top + 0.165],
                        [run - 0.06, base_y + 1.065],
                    ];
                    plan.add_profile(
                        &basis,
                        PartArgs::profile("stoop-rail", "metal", cs + 0.045, cs + 0.095, hr)
                            .edge(front.index)
                            .meta(json!({ "archetype": kind, "part": "stoop-rail" })),
                    );
                }
            }
            let hood_top = entry_y0 + 2.38 + 0.42 + 0.15;
            if fronts() {
                // columns with a base and a capital at the porch's corners, under an entablature
                for ps in [ss0 - 0.04, ss1 - 0.18] {
                    for (y0, y1, grow) in [(base_y + rise, base_y + rise + 0.28, 0.05), (base_y + rise + 0.28, hood_top - 0.2, 0.0), (hood_top - 0.2, hood_top, 0.07)] {
                        plan.add_box(
                            &basis,
                            PartArgs::new("porch-column", "trim", ps - grow, ps + 0.22 + grow, y0, y1, run - 0.3 - grow, run - 0.08 + grow)
                                .edge(front.index)
                                .shadow(true)
                                .meta(json!({ "archetype": kind, "part": "porch-post" })),
                        );
                    }
                }
                plan.add_box(
                    &basis,
                    PartArgs::new("porch-entablature", "trim", ss0 - 0.16, ss1 + 0.12, hood_top, hood_top + 0.36, -0.02, run + 0.04)
                        .edge(front.index)
                        .shadow(true)
                        .meta(json!({ "archetype": kind, "part": "porch-roof" })),
                );
            }
            for ps in [ss0 + 0.05, ss1 - 0.17] {
                if fronts() {
                    break;
                }
                plan.add_box(
                    &basis,
                    PartArgs::new("canopy-rod", "trim", ps, ps + 0.12, base_y + rise, hood_top, run - 0.24, run - 0.12)
                        .edge(front.index)
                        .meta(json!({ "archetype": kind, "part": "porch-post" })),
                );
            }
        }
    }

    // -- Bracketed cornice and decorated window heads
    let mut street_edges = vec![front];
    street_edges.extend(frame.edges_for_role("front-secondary"));
    let dentils = meta.truthy("dentils");
    for edge in street_edges {
        let Some(r) = plan.edges.iter().position(|e| e.index == edge.index) else { continue };
        if edge.party || edge.length < 1.2 {
            continue;
        }
        let eb = edge.basis;
        let detail_on = crate::typology::detail_enabled();
        let bracket_depth = if detail_on { 0.48f64.min((edge.allowance - 0.02).max(0.26)) } else { 0.26 };
        let bracket_count = 2f64.max(js_round(edge.length / BRACKET_PITCH_M));
        let bracket_pitch = edge.length / bracket_count;
        for i in 0..=bracket_count as usize {
            let s = i as f64 * bracket_pitch;
            plan.add_box(
                &eb,
                PartArgs::new("cornice-bracket", "trim", s - 0.085, s + 0.085, cornice_bottom - 0.46, cornice_bottom + 0.02, -0.01, bracket_depth)
                    .edge(edge.index)
                    .shadow(true)
                    .meta(json!({ "archetype": kind })),
            );
            plan.add_box(
                &eb,
                PartArgs::new("cornice-bracket", "trim", s - 0.12, s + 0.12, cornice_bottom - 0.58, cornice_bottom - 0.44, -0.01, bracket_depth * 0.62)
                    .edge(edge.index)
                    .shadow(detail_on)
                    .meta(json!({ "archetype": kind })),
            );
        }
        if dentils {
            let dentil_count = 2f64.max(js_round(edge.length / DENTIL_PITCH_M));
            let pitch = edge.length / dentil_count;
            for i in 0..dentil_count as usize {
                let s = (i as f64 + 0.5) * pitch;
                plan.add_box(
                    &eb,
                    PartArgs::new("dentil", "trim", s - 0.085, s + 0.085, cornice_bottom - 0.74, cornice_bottom - 0.6, -0.01, if detail_on { 0.18f64.min((edge.allowance - 0.02).max(0.13)) } else { 0.13 })
                        .edge(edge.index)
                        .shadow(false)
                        .meta(json!({ "archetype": kind })),
                );
            }
        }
        let ops: Vec<(f64, f64, f64)> = plan.edges[r]
            .openings
            .iter()
            .filter(|op| op.type_ == "punched" && !(edge.index == front.index && oriel_indices.contains(&op.bay)))
            .map(|op| (op.s0, op.s1, op.y1))
            .collect();
        let head_proj = if detail_on { 0.24f64.min((edge.allowance - 0.02).max(0.19)) } else { 0.19 };
        for (s0, s1, y1) in ops {
            plan.add_profile(
                &eb,
                PartArgs::profile("window-head", "trim", s0 - 0.24, s1 + 0.24, trim_profile_d("cove", head_proj, if detail_on { 0.24 } else { 0.21 }, y1 + 0.16))
                    .edge(edge.index)
                    .shadow(true)
                    .meta(json!({ "archetype": kind })),
            );
        }
    }
    // -- The Queen Anne front gable: the gable end over the cornice and the
    // pitched roof behind it running back over the lot.
    if let Some(rise) = meta.get_nn("gable").and_then(|g| g.f("rise")).filter(|r| *r > 0.5) {
        let l = front.length;
        let [ox, oz] = basis.origin;
        let [nx, nz] = basis.n;
        let depth = frame.polygon.iter().map(|p| -((p.x - ox) * nx + (p.z - oz) * nz)).fold(0.0f64, f64::max).max(2.0);
        let y0 = wall_top;
        let eave = 0.28;
        // the roof: a prism over the depth, its rakes past the gable end.
        plan.add_plate(
            &basis,
            PartArgs {
                kind: "roof-gable".into(),
                slot: "pitchedRoof".into(),
                edge: Some(front.index),
                profile: vec![[-eave, y0 - 0.12], [l + eave, y0 - 0.12], [l / 2.0, y0 + rise + 0.16]],
                w0: -depth + 0.3,
                w1: -0.04,
                cast_shadow: Some(true),
                receive_shadow: Some(true),
                meta: Some(json!({ "archetype": kind, "part": "gable-roof", "roof": true })),
                ..Default::default()
            },
        );
        // the gable end in the wall's finish, a little proud of the front.
        plan.add_plate(
            &basis,
            PartArgs {
                kind: "gable".into(),
                slot: "wall".into(),
                edge: Some(front.index),
                profile: vec![[0.0, y0], [l, y0], [l / 2.0, y0 + rise]],
                w0: -0.06,
                w1: 0.12,
                cast_shadow: Some(true),
                receive_shadow: Some(true),
                meta: Some(json!({ "archetype": kind, "part": "gable-end", "roof": true })),
                ..Default::default()
            },
        );
        // its trim: a frieze board along the foot, raking bargeboards, attic window, and brick chimney.
        plan.add_box(&basis, PartArgs::new("gable-frieze", "trim", 0.0, l, y0, y0 + 0.24, 0.1, 0.2).edge(front.index).meta(json!({ "archetype": kind, "roof": true })));
        if crate::typology::detail_enabled() {
            // Projecting raking bargeboards framing the Queen Anne front gable slopes
            let b_thk = 0.20;
            plan.add_plate(
                &basis,
                PartArgs {
                    kind: "gable-rake".into(),
                    slot: "trim".into(),
                    edge: Some(front.index),
                    profile: vec![
                        [-eave, y0 - 0.12],
                        [l / 2.0, y0 + rise + 0.18],
                        [l + eave, y0 - 0.12],
                        [l + eave - b_thk, y0 - 0.12],
                        [l / 2.0, y0 + rise + 0.18 - b_thk * 1.25],
                        [-eave + b_thk, y0 - 0.12],
                    ],
                    w0: 0.06,
                    w1: 0.22,
                    cast_shadow: Some(true),
                    receive_shadow: Some(true),
                    meta: Some(json!({ "archetype": kind, "part": "bargeboard", "roof": true })),
                    ..Default::default()
                },
            );
            // Rooftop masonry chimney with cap behind the gable ridge
            let ch_w = -depth * 0.36;
            let ch_s = l * 0.72;
            let cw = basis.origin[0] + basis.u[0] * ch_s + basis.n[0] * ch_w;
            let cz = basis.origin[1] + basis.u[1] * ch_s + basis.n[1] * ch_w;
            if frame.signed_distance(cw, cz) < -0.6 {
                let ch_top = (y0 + rise + 0.55).min(y0 + rise + 0.45);
                plan.add_box(
                    &basis,
                    PartArgs::new("chimney", "base", ch_s - 0.32, ch_s + 0.32, y0, ch_top, ch_w - 0.28, ch_w + 0.28)
                        .edge(front.index)
                        .shadow(true)
                        .receive(true)
                        .meta(json!({ "archetype": kind, "part": "chimney", "roof": true })),
                );
                plan.add_box(
                    &basis,
                    PartArgs::new("chimney", "coping", ch_s - 0.38, ch_s + 0.38, ch_top - 0.04, ch_top + 0.08, ch_w - 0.34, ch_w + 0.34)
                        .edge(front.index)
                        .shadow(true)
                        .meta(json!({ "archetype": kind, "part": "chimney-cap", "roof": true })),
                );
            }
        }
        let ww = 0.9f64.min(l * 0.18);
        let wy0 = y0 + 0.55;
        let wy1 = (y0 + rise * 0.62).min(wy0 + 1.5);
        if wy1 - wy0 > 0.7 {
            let m = l / 2.0;
            plan.add_box(&basis, PartArgs::new("gable-window-frame", "frame", m - ww / 2.0 - 0.08, m + ww / 2.0 + 0.08, wy0 - 0.08, wy1 + 0.08, 0.1, 0.16).edge(front.index).meta(json!({ "archetype": kind, "roof": true })));
            plan.add_box(
                &basis,
                PartArgs::new("glass", "glass", m - ww / 2.0, m + ww / 2.0, wy0, wy1, 0.16, 0.175).edge(front.index).shadow(false).meta(json!({ "archetype": kind, "face": "gable", "roof": true })),
            );
            if fronts() {
                // sashes, the meeting rail and a half-drawn pale blind: a window, not a black hole
                let part = json!({ "archetype": kind, "part": "gable-sash", "roof": true });
                let mid = (wy0 + wy1) / 2.0;
                for (a, b, c, d, w1) in [(m - 0.025, m + 0.025, wy0, wy1, 0.19), (m - ww / 2.0, m + ww / 2.0, mid - 0.03, mid + 0.03, 0.195), (m - ww / 2.0 - 0.1, m + ww / 2.0 + 0.1, wy0 - 0.14, wy0 - 0.04, 0.24), (m - ww / 2.0 - 0.1, m + ww / 2.0 + 0.1, wy1 + 0.06, wy1 + 0.18, 0.24)] {
                    plan.add_box(&basis, PartArgs::new("gable-sash", "trim", a, b, c, d, 0.16, w1).edge(front.index).meta(part.clone()));
                }
                plan.add_box(&basis, PartArgs::new("gable-blind", "frame", m - ww / 2.0, m + ww / 2.0, wy1 - (wy1 - wy0) * 0.38, wy1, 0.175, 0.178).edge(front.index).shadow(false).meta(part.clone()));
            }
        }
        if fronts() {
            // shingle courses across the gable, each casting its own thin shadow
            let mut y = y0 + 0.2;
            while y < y0 + rise - 0.35 {
                let half = (l / 2.0) * (1.0 - (y - y0) / rise) - 0.22;
                if half > 0.25 {
                    let (a, b) = (l / 2.0 - half, l / 2.0 + half);
                    let attic = (y > wy0 - 0.2 && y < wy1 + 0.2).then_some((l / 2.0 - ww / 2.0 - 0.14, l / 2.0 + ww / 2.0 + 0.14));
                    let spans = attic.map_or(vec![(a, b)], |(c, d)| vec![(a, c), (d, b)]);
                    for (a, b) in spans.into_iter().filter(|(a, b)| b - a > 0.2) {
                        plan.add_box(&basis, PartArgs::new("gable-shingles", "trim", a, b, y, y + 0.05, 0.06, 0.1).edge(front.index).shadow(true).meta(json!({ "archetype": kind, "part": "shingle-course", "roof": true })));
                    }
                }
                y += 0.24;
            }
        }
        plan.extra.insert("archetype".into(), json!({ "kind": kind, "pitched": true }));
    }
    // (`--victorian-detail`, victorian_ornament.rs) accent paint, porch joinery, casings, curtains
    if super::victorian_ornament::enabled() {
        super::victorian_ornament::add(plan, frame, meta);
    }
    let postcard = meta.at("postcard").and_then(|v| v.as_u64()).map(|i| i as usize);
    let tints = super::period_paint::period_paint_tints_at(&plan.seed, plan.material("wall"), postcard).unwrap_or_else(|| json!({}));
    plan.extra.insert("tints".into(), tints);
}
