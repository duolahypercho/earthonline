//! (`--front-yards`, eo-street `grounding::front_yards`; with `--front-walk-floor`,
//! and `--frontage-paths` for 4K CC0 masonry entry paths, recessed storefront vestibules,
//! beveled path curbing, and narrow between-building side passages)
//!
//! A building's street-to-door frontage and narrow side passages, dressed from what the kit
//! planned for its front:
//!
//! * a driveway in front of each garage door (a `roller` opening), as wide as
//!   the door and the SF standard driveway's wings (`driveway-width-sf-bsp`
//!   `wingEach`), in weathered 4K concrete;
//! * an entry path in front of each entrance, from the wall (or the stoop's
//!   foot) to the back of walk — under `--frontage-paths`, dressed in varied 4K CC0
//!   San Francisco brick, flagstone, paver, or broom-finish concrete framed by
//!   grounded beveled stone border curbs and a doorway threshold apron;
//! * under `--frontage-paths`, recessed commercial/mixed-use storefront entry
//!   vestibules paved in 4K terracotta/flagstone tiles from the sidewalk to the
//!   recessed sill;
//! * under `--frontage-paths`, narrow terrain-conforming side passages (`0.75..3.6 m`)
//!   between adjacent buildings connecting the back of walk into side-yard/service
//!   walkways, with deterministic `b < neighbor` ownership and beveled wall-edge curbs;
//! * elsewhere (not before a shop) a planting bed along the wall, raised in a
//!   concrete/stone kerb, and where the yard is deep enough a lawn before it.
//!
//! `--plain-front-paths` (with `--frontage-paths`, off by default) lays a house's path as San
//! Francisco's are: poured concrete level with the ground beside it, from the wall to one
//! straight edge at the walk. No wall stone or block underfoot, no kerbs beside it; brick
//! paths stay brick. The concrete is the sidewalk's own scan in the sidewalk's own colour
//! ([`POURED`]). The driveway is the same concrete: without the switch both wear
//! `deck-concrete`, which is a parking garage's floor (dark, with its stalls' oil and tyres).
//!
//! Only on private ground (never inside the street's right of way or inside a
//! neighboring building). Default `medium` keeps `--frontage-paths` OFF (`0.000 ms`,
//! exact baseline kit tile cache key).

use eo_kit::pipeline::Planned;
use eo_street::{Layer, StreetWorld};
use glam::Vec3;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::Vertex;

/// Command-line switches controlling 4K CC0 frontage entry paths, recessed storefront
/// vestibules, beveled path curbing, and narrow between-building side passages.
pub const SWITCHES: &[&str] = &["--frontage-paths", "--no-frontage-paths"];

static FRONTAGE_PATHS: AtomicBool = AtomicBool::new(false);

/// Whether `--frontage-paths` is active (`false` on default `medium`, `true` in `--play-look`).
pub fn frontage_paths() -> bool {
    FRONTAGE_PATHS.load(Ordering::Relaxed)
}

/// Set whether `--frontage-paths` is active.
pub fn set_frontage_paths(on: bool) {
    FRONTAGE_PATHS.store(on, Ordering::Relaxed);
}

/// Last explicit `--[no-]frontage-paths` choice in `args`, if any.
pub fn frontage_paths_last_given(args: &[String]) -> Option<bool> {
    let mut out = None;
    for a in args {
        match a.as_str() {
            "--frontage-paths" => out = Some(true),
            "--no-frontage-paths" => out = Some(false),
            _ => {}
        }
    }
    out
}

/// `--plain-front-paths` / `--no-plain-front-paths` (the last wins, off by default).
pub const PLAIN_SWITCHES: [&str; 2] = ["--plain-front-paths", "--no-plain-front-paths"];

static PLAIN_PATHS: AtomicBool = AtomicBool::new(false);

/// Whether `--plain-front-paths` is on.
pub fn plain_paths() -> bool {
    PLAIN_PATHS.load(Ordering::Relaxed)
}

/// Before any kit tile is cooked.
pub fn set_plain_paths(on: bool) {
    PLAIN_PATHS.store(on, Ordering::Relaxed);
}

/// The kit finish of a house's poured concrete: a slot of its own behind the kit's palette
/// (authored.rs), there only with `--plain-front-paths`, so that every other finish keeps its number.
pub const POURED: &str = "poured-concrete";

/// Whether the kit's palette and the city's shader hold [`POURED`].
pub(crate) fn poured() -> bool {
    #[cfg(test)]
    if let Some(forced) = POURED_FORCED.with(|f| f.get()) {
        return forced;
    }
    plain_paths()
}

#[cfg(test)]
thread_local! {
    /// (tests) The finish for the palettes and shaders this thread builds.
    pub(crate) static POURED_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn plain_paths_asked(args: &[String]) -> bool {
    args.iter().rev().find(|a| PLAIN_SWITCHES.contains(&a.as_str())).is_some_and(|a| a == PLAIN_SWITCHES[0])
}

/// Apply `--[no-]frontage-paths`, `--[no-]plain-front-paths` and `--[no-]fit-front-to-slope` from command-line arguments
/// (each `false` when omitted).
pub fn set_frontage_paths_from_args(args: &[String]) {
    set_plain_paths(plain_paths_asked(args));
    crate::front_fit::set_from_args(args);
    set_frontage_paths(frontage_paths_last_given(args).unwrap_or(false));
}

/// The house archetypes whose yards are dressed (their fronts have private yards
/// or driveways: commercial rows meet the walk at the property line).
pub const RESIDENTIAL: &[&str] = &["stucco-row", "victorian-row", "edwardian-flats", "cottage-garage"];

/// Stations along the front (m) and the march out to the walk (m).
const STATION_M: f64 = 0.5;
const MARCH_M: f64 = 0.1;
/// Past the walk's search the yard is left as it is (m): the street pass's yard
/// reach plus the property-line reach (`frontage_depth`).
const SEARCH_M: f64 = eo_street::mesh::FRONT_YARD_REACH_M + 8.0;
/// A path is its door's width and this much either side (m).
const PATH_SIDE_M: f64 = 0.3;
/// A part standing out of the front reaches the ground when its foot is within
/// this of the building's ground floor (m): bays on upper floors leave the ground
/// under them free; stoops, ground bays and porches take it.
const GROUND_PART_M: f64 = 0.6;
/// The planting bed: depth from the wall (m), kerb height and thickness (m),
/// and the shallowest yard that takes a bed (m).
const BED_DEPTH_M: f64 = 1.0;
const BED_KERB_H_M: f64 = 0.15;
const BED_KERB_W_M: f64 = 0.12;
const BED_MIN_YARD_M: f64 = 1.4;
/// The lawn before the bed: the shallowest yard that takes one (m) and the
/// concrete margin kept between it and the walk (m).
const LAWN_MIN_YARD_M: f64 = 2.6;
const LAWN_WALK_MARGIN_M: f64 = 0.3;
/// Soft areas stop this far off a driveway or path (m).
const SOFT_INSET_M: f64 = 0.1;
/// Lift over the street pass's paving (m): clears it without reading as a step.
const PAVE_LIFT_M: f64 = 0.014;
const LAWN_LIFT_M: f64 = 0.018;
/// Path border curbing (`--frontage-paths`): low beveled architectural edge (m).
const PATH_KERB_H_M: f64 = 0.056;
const PATH_KERB_W_M: f64 = 0.072;
/// Narrow between-building side passage bounds (`--frontage-paths`, m).
const PASSAGE_MIN_W_M: f64 = 0.72;
const PASSAGE_MAX_W_M: f64 = 5.20;
const PASSAGE_FULL_PAVE_MAX_W_M: f64 = 1.90;
const PASSAGE_GARDEN_WALK_W_M: f64 = 1.28;
const PASSAGE_WALL_CLEAR_M: f64 = 0.06;
const PASSAGE_MAX_DEPTH_M: f64 = 12.0;
const PASSAGE_STEP_M: f64 = 0.75;
const PASSAGE_MAX_STEP_DY_M: f64 = 0.42;
/// Lift over open terrain (`--one-ground` / `ground_overlay`) so the paved passage slab
/// stays crisp above interpolated grass triangles without clipping.
const PASSAGE_GROUND_LIFT_M: f64 = 0.036;
/// Narrower pieces are dropped (m).
const MIN_PIECE_M: f64 = 0.3;

/// The kit finish each piece is drawn in, and its tint (multiplied with the
/// finish's own colour): weathered, matte, routed to 4K CC0 PBR materials in `cc0.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Finish {
    /// Legacy baseline finishes (unchanged when `--frontage-paths` is off)
    Driveway,
    Path,
    Kerb,
    Soil,
    Lawn,
    /// (`--frontage-paths`) 4K CC0 masonry, stone, paver, concrete & soil upgrades
    RichDriveway,
    BrickPath,
    BrickBuffPath,
    FlagstonePath,
    PaverPath,
    ConcretePath,
    VestibuleTile,
    StoneKerb,
    GardenSoil,
    /// (`--plain-front-paths`) a house's driveway and path: outdoor concrete in the walk's own tone
    Poured,
}

impl Finish {
    pub fn material(self) -> &'static str {
        match self {
            Finish::Driveway | Finish::Path | Finish::Kerb => "concrete-precast",
            Finish::Soil | Finish::Lawn => "membrane-roof",
            Finish::RichDriveway | Finish::ConcretePath => "deck-concrete",
            Finish::BrickPath => "brick-running-bond",
            Finish::BrickBuffPath => "brick-buff",
            Finish::FlagstonePath => "limestone-ashlar",
            Finish::PaverPath => "painted-block",
            Finish::VestibuleTile => "terracotta",
            Finish::StoneKerb => "cast-stone",
            Finish::Poured => POURED,
            Finish::GardenSoil => "asphalt-roof",
        }
    }

    fn tint(self) -> u32 {
        match self {
            Finish::Driveway => 0xc4c4c0,
            Finish::Path => 0xdedcd6,
            Finish::Kerb => 0xd2d0ca,
            Finish::Soil => 0x5e6e3e,
            Finish::Lawn => 0x7a9050,
            Finish::RichDriveway => 0xbab8b2,
            Finish::BrickPath => 0xd6c8be,
            Finish::BrickBuffPath => 0xdad2c4,
            Finish::FlagstonePath => 0xd0cbc0,
            Finish::PaverPath => 0xcbc7bf,
            Finish::ConcretePath => 0xd5d2ca,
            Finish::VestibuleTile => 0xd4c6b6,
            Finish::StoneKerb => 0xd2cfc8,
            Finish::GardenSoil => 0x483b2f,
            // the walk as it is drawn on a clear day (look.rs `CONCRETE_AGED_ALBEDO` under weathering.rs
            // `WALK_TINT_CLEAR`) over the finish's own #9a968f: in photographs of Sunset fronts
            // driveway and walk are one tone (within a tenth in sun)
            Finish::Poured => 0xfff8e5,
        }
    }
}

/// One quad of front-yard or between-building path dressing: its corners (world x, y, z) and its normal.
#[derive(Clone, Debug)]
pub struct Quad {
    pub finish: Finish,
    pub corners: [[f64; 3]; 4],
    pub normal: [f64; 3],
}

/// A building's front-yard and side-passage dressing.
#[derive(Clone, Debug, Default)]
pub struct YardDressing {
    pub quads: Vec<Quad>,
    /// garage doors on the front, and those given a driveway
    pub garages: usize,
    pub driveways: usize,
    /// entrances on the front, and those given a path
    pub entries: usize,
    pub paths: usize,
    /// narrow between-building side passages dressed (`--frontage-paths`)
    pub side_passages: usize,
    /// recessed commercial storefront entry vestibules dressed (`--frontage-paths`)
    pub vestibules: usize,
    /// (`--fit-front-to-slope`) the most a driveway stands over the paving at its door (m)
    pub apron_rise_m: f64,
    /// the front's length given a bed, and a lawn (m)
    pub bed_m: f64,
    pub lawn_m: f64,
    /// the front's length with a yard to dress (m)
    pub yard_m: f64,
}

/// (`--plain-front-paths`) A house's path or driveway without the wall materials and the garage floor.
fn plain_finish(f: Finish) -> Finish {
    match f {
        Finish::FlagstonePath | Finish::PaverPath | Finish::ConcretePath | Finish::RichDriveway => Finish::Poured,
        f => f,
    }
}

fn wing_m() -> f64 {
    static W: OnceLock<f64> = OnceLock::new();
    *W.get_or_init(|| {
        eo_data::DataPaths::discover().ok().and_then(|p| eo_data::CaStandards::load(&p).ok()).and_then(|ca| ca.metric_key("driveway-width-sf-bsp", "wingEach").ok()).unwrap_or(0.0)
    })
}

/// Deterministic path material selection per San Francisco archetype and building hash.
fn path_finish_for(archetype: &str, b: u32, is_passage: bool) -> Finish {
    let h = b.wrapping_mul(0x9e37_79b1) ^ (b >> 13);
    if is_passage {
        return match h % 4 {
            0 => Finish::ConcretePath,
            1 => Finish::PaverPath,
            2 => Finish::BrickPath,
            _ => Finish::FlagstonePath,
        };
    }
    match archetype {
        "victorian-row" | "edwardian-flats" => match h % 4 {
            0 => Finish::BrickPath,
            1 => Finish::FlagstonePath,
            2 => Finish::BrickBuffPath,
            _ => Finish::PaverPath,
        },
        "cottage-garage" | "stucco-row" => match h % 4 {
            0 => Finish::PaverPath,
            1 => Finish::ConcretePath,
            2 => Finish::FlagstonePath,
            _ => Finish::BrickBuffPath,
        },
        _ => match h % 3 {
            0 => Finish::VestibuleTile,
            1 => Finish::FlagstonePath,
            _ => Finish::BrickBuffPath,
        },
    }
}

/// Whether the street pass paved (x, z) as sidewalk concrete (the walk, the frontage, the yard).
fn yard_paving(sw: &StreetWorld, x: f64, z: f64) -> Option<f64> {
    (sw.paved_layer_at(x, z) == Some(Layer::Sidewalk)).then(|| sw.paved_at(x, z)).flatten()
}

/// Walkable surface height inside a narrow between-building passage and whether it rests
/// on sidewalk paving (`true`) or open terrain (`false`, using the exact rendered ground
/// elevation `open_ground_at().max(drawn_open_ground())` so `--one-ground` grass never buries it).
fn passage_surface(sw: &StreetWorld, x: f64, z: f64) -> Option<(f64, bool)> {
    if let Some(layer) = sw.paved_layer_at(x, z) {
        if layer == Layer::Sidewalk {
            return sw.paved_at(x, z).map(|y| (y, true));
        }
        // Never draw a walkway across a roadway carriageway or kerb apron.
        return None;
    }
    let y = sw.open_ground_at(x, z).max(sw.drawn_open_ground(x, z));
    y.is_finite().then_some((y, false))
}

/// True if `(x, z)` is clear of every building other than `b` and safely outside the public street right of way.
fn private_clear(sw: &StreetWorld, b: u32, x: f64, z: f64) -> bool {
    if sw.buildings.at(x, z).is_some_and(|k| k != b) {
        return false;
    }
    let tol = 0.025;
    let in_row = (0..4).all(|k| {
        let a = k as f64 * std::f64::consts::FRAC_PI_2;
        sw.in_right_of_way(x + tol * a.cos(), z + tol * a.sin())
    });
    !in_row
}

/// The front-yard and between-building path dressing of planned building `b`
/// (its kit record index, as the street pass's building index numbers it).
pub fn plan(planned: &Planned, sw: &StreetWorld, b: u32) -> Option<YardDressing> {
    let rich = frontage_paths();
    let is_res = RESIDENTIAL.contains(&planned.classified.archetype);
    let plain = rich && is_res && plain_paths();
    if !eo_street::grounding::front_yards() || (!is_res && !rich) {
        return None;
    }
    // (`--ground-level`) the street pass draws the yard from the planned front
    // (eo-render `ground_level`): no kit slabs, kerb boxes or pads
    if crate::ground_level::on() {
        return None;
    }
    if !matches!(planned.front.source, "street" | "service") {
        return None;
    }
    let fi = eo_kit::pipeline::front_edge_index(&planned.frame, &planned.front);
    let e = planned.frame.edges.iter().find(|e| e.index == fi)?;
    let (o, u, n, len) = ([e.start.x, e.start.z], [e.u.x, e.u.z], [e.n.x, e.n.z], e.length);
    if len < 1.0 {
        return None;
    }
    let at = |s: f64, w: f64| [o[0] + u[0] * s + n[0] * w, o[1] + u[1] * s + n[1] * w];
    let plan = &planned.plan;
    let floor = plan.base_y + plan.storeys.first().map_or(0.0, |s| s.y0);

    // What stands out of the front at the ground: the spans it covers and how far out.
    let mut stand: Vec<(f64, f64, f64)> = vec![];
    for p in plan.parts.iter().chain(&plan.stoop_parts) {
        if p.edge != Some(fi) || p.y0 > floor + GROUND_PART_M || p.y1 < floor - 0.5 {
            continue;
        }
        let pts: Vec<[f64; 2]> = match &p.shape {
            eo_kit::elevation::Shape::Prism(q) => q.iter().map(|q| [q.x, q.z]).collect(),
            eo_kit::elevation::Shape::Profile(prof) => {
                let (w0, w1) = prof.iter().fold((f64::MAX, f64::MIN), |(a, b), q| (a.min(q[0]), b.max(q[0])));
                [(p.s0, w0), (p.s1, w0), (p.s1, w1), (p.s0, w1)].iter().map(|&(s, w)| { let (x, z) = p.basis.at(s, w); [x, z] }).collect()
            }
            _ => [(p.s0, p.w0), (p.s1, p.w0), (p.s1, p.w1), (p.s0, p.w1)].iter().map(|&(s, w)| { let (x, z) = p.basis.at(s, w); [x, z] }).collect(),
        };
        let local: Vec<(f64, f64)> = pts.iter().map(|q| ((q[0] - o[0]) * u[0] + (q[1] - o[1]) * u[1], (q[0] - o[0]) * n[0] + (q[1] - o[1]) * n[1])).collect();
        let out = local.iter().map(|l| l.1).fold(f64::MIN, f64::max);
        if out <= 0.02 {
            continue;
        }
        let (s0, s1) = local.iter().fold((f64::MAX, f64::MIN), |(a, b), l| (a.min(l.0), b.max(l.0)));
        stand.push((s0, s1, out));
    }
    // how far out the ground is taken at station s
    let taken = |s0: f64, s1: f64| stand.iter().filter(|t| t.0 < s1 && t.1 > s0).map(|t| t.2).fold(0.0f64, f64::max);

    // The yard at each station: how far out the house's own paving runs, to the street's
    // right of way (its property line, or its walk) (None: no yard).
    let stations = (len / STATION_M).ceil().max(1.0) as usize;
    let ds: Vec<f64> = (0..=stations).map(|k| len * k as f64 / stations as f64).collect();
    let depth: Vec<Option<f64>> = ds
        .iter()
        .map(|&s| {
            let mut w = MARCH_M * 0.5;
            while w < SEARCH_M {
                let [x, z] = at(s, w);
                if sw.in_right_of_way(x, z) {
                    if plain {
                        let (mut lo, mut hi) = ((w - MARCH_M).max(0.0), w);
                        for _ in 0..5 {
                            let mid = (lo + hi) * 0.5;
                            let [x, z] = at(s, mid);
                            if sw.in_right_of_way(x, z) { hi = mid } else { lo = mid }
                        }
                        return (lo > MIN_PIECE_M).then_some(lo);
                    }
                    // the last sample outside it
                    return (w - MARCH_M > MIN_PIECE_M).then_some(w - MARCH_M);
                }
                if yard_paving(sw, x, z).is_none() || sw.buildings.at(x, z).is_some_and(|k| k != b) {
                    return None;
                }
                w += MARCH_M;
            }
            None
        })
        .collect();

    let mut d = YardDressing::default();
    let mut quads = vec![];
    let paving = |s: f64, w: f64| -> Option<f64> {
        let [x, z] = at(s, w);
        sw.paved_at(x, z)
    };

    // Hard spans along the front: driveways before garage doors, entry paths / vestibules before entrances.
    let wing = wing_m();
    let path_fin = if rich { path_finish_for(planned.classified.archetype, b, false) } else { Finish::Path };
    let path_fin = if plain { plain_finish(path_fin) } else { path_fin };
    let drive_fin = if rich { Finish::RichDriveway } else { Finish::Driveway };
    let drive_fin = if plain { plain_finish(drive_fin) } else { drive_fin };
    // (from, to, finish, and a driveway's garage door)
    let mut hard: Vec<(f64, f64, Finish, Option<(f64, f64)>)> = vec![];
    if let Some(rec) = plan.edges.iter().find(|r| r.index == fi) {
        for op in rec.openings.iter().filter(|op| op.storey == 0) {
            match op.type_.as_str() {
                "roller" if is_res => {
                    d.garages += 1;
                    hard.push(((op.s0 - wing).max(0.0), (op.s1 + wing).min(len), drive_fin, Some((op.s0, op.s1))));
                }
                "entrance" => {
                    d.entries += 1;
                    let pad = if is_res { PATH_SIDE_M } else { 0.22 };
                    let fin = if !is_res || planned.classified.has_retail_ground {
                        if rich { Finish::VestibuleTile } else { Finish::Path }
                    } else {
                        path_fin
                    };
                    hard.push(((op.s0 - pad).max(0.0), (op.s1 + pad).min(len), fin, None));
                }
                _ => {}
            }
        }
    }
    hard.sort_by(|a, b| a.0.total_cmp(&b.0));
    // a driveway wins over a path where they meet
    for k in 1..hard.len() {
        if hard[k].0 < hard[k - 1].1 {
            if hard[k - 1].3.is_some() {
                hard[k].0 = hard[k - 1].1;
            } else {
                hard[k - 1].1 = hard[k].0;
            }
        }
    }

    // One flat piece between s0 and s1 from w0 out to the yard's depth less `margin`, lifted.
    let piece = |quads: &mut Vec<Quad>, s0: f64, s1: f64, w0: f64, margin: f64, lift: f64, f: Finish| -> f64 {
        let mut drawn = 0.0;
        for k in 0..stations {
            let (a, b_s) = (ds[k].max(s0), ds[k + 1].min(s1));
            if b_s - a < 1e-3 {
                continue;
            }
            let (Some(da), Some(db)) = (depth[k], depth[k + 1]) else { continue };
            // (`--plain-front-paths`) paving runs under what stands on it, out to the walk's own line
            let whole = plain && f != Finish::Lawn;
            let out = |s: f64| da + (db - da) * (s - ds[k]) / (ds[k + 1] - ds[k]) - margin;
            let (wa, wb) = if whole { (out(a), out(b_s)) } else { (da.min(db) - margin, da.min(db) - margin) };
            let w0 = w0.max(if whole { 0.0 } else { taken(a, b_s) } + 0.02);
            if wa.min(wb) - w0 < MIN_PIECE_M {
                continue;
            }
            let c = [(a, w0), (b_s, w0), (b_s, wb), (a, wa)];
            let mut corners = [[0.0; 3]; 4];
            let mut ok = true;
            for (i, &(s, w)) in c.iter().enumerate() {
                let [x, z] = at(s, w);
                match paving(s, w) {
                    Some(y) => corners[i] = [x, y + lift, z],
                    None => ok = false,
                }
            }
            if !ok {
                continue;
            }
            quads.push(Quad { finish: f, corners, normal: [0.0, 1.0, 0.0] });
            drawn += b_s - a;
        }
        drawn
    };

    // How far out the yard runs at any station, between the two it lies between.
    let depth_at = |s: f64| -> Option<f64> {
        let k = ((s / len * stations as f64) as usize).min(stations - 1);
        let (da, db) = (depth[k]?, depth[k + 1]?);
        Some(da + (db - da) * ((s - ds[k]) / (ds[k + 1] - ds[k])).clamp(0.0, 1.0))
    };
    for &(s0, s1, f, door) in &hard {
        // (`--fit-front-to-slope`) a driveway level at its door and warped down to the walk
        let fitted = door.filter(|_| crate::front_fit::on()).and_then(|door| {
            let leaf_w = crate::front_fit::leaf_face(planned, fi, door.0, door.1);
            crate::front_fit::apron(&mut quads, &at, &paving, &depth_at, &crate::front_fit::Drive { span: (s0, s1), door, leaf_w, floor }, f)
        });
        if let Some((_, most)) = fitted {
            d.apron_rise_m = d.apron_rise_m.max(most);
        }
        let m = if fitted.is_some() { s1 - s0 } else { piece(&mut quads, s0, s1, 0.0, 0.0, PAVE_LIFT_M, f) };
        if m > MIN_PIECE_M {
            if door.is_some() {
                d.driveways += 1;
            } else if f == Finish::VestibuleTile {
                d.vestibules += 1;
                d.paths += 1;
            } else {
                d.paths += 1;
            }
            // (`--frontage-paths`) Frame every entry path & storefront vestibule with grounded low beveled
            // stone border curbs on both flanks plus a threshold landing pad right at the door/stoop foot.
            if rich && !plain && door.is_none() {
                let w_start = taken(s0, s1) + 0.02;
                for k in 0..stations {
                    let (sa, sb) = (ds[k].max(s0), ds[k + 1].min(s1));
                    if sb - sa < 0.08 {
                        continue;
                    }
                    let (Some(da), Some(db)) = (depth[k], depth[k + 1]) else { continue };
                    let w_end = da.min(db);
                    if w_end - w_start < MIN_PIECE_M {
                        continue;
                    }
                    if (sa - s0).abs() < 0.04 {
                        kerb_box_sized(&mut quads, &at, &paving, sa, (sa + PATH_KERB_W_M).min(sb), w_start, w_end, PATH_KERB_H_M, Finish::StoneKerb, u, n);
                    }
                    if (sb - s1).abs() < 0.04 {
                        kerb_box_sized(&mut quads, &at, &paving, (sb - PATH_KERB_W_M).max(sa), sb, w_start, w_end, PATH_KERB_H_M, Finish::StoneKerb, u, n);
                    }
                    // Doorway / stoop-foot stone threshold landing pad (`0.42 m` deep)
                    let apron_w1 = (w_start + 0.42).min(w_end);
                    if apron_w1 - w_start > 0.16 && f != Finish::FlagstonePath {
                        let ac = [(sa, w_start), (sb, w_start), (sb, apron_w1), (sa, apron_w1)];
                        let mut corners = [[0.0; 3]; 4];
                        let mut ok = true;
                        for (i, &(s, w)) in ac.iter().enumerate() {
                            let [x, z] = at(s, w);
                            match paving(s, w) {
                                Some(y) => corners[i] = [x, y + PAVE_LIFT_M + 0.005, z],
                                None => ok = false,
                            }
                        }
                        if ok {
                            quads.push(Quad { finish: Finish::FlagstonePath, corners, normal: [0.0, 1.0, 0.0] });
                        }
                    }
                }
            }
        }
    }

    // Soft spans (planting beds & front lawns — residential fronts only, never before a shop).
    if is_res {
        let mut soft: Vec<(f64, f64)> = vec![];
        let mut s = 0.0;
        for &(a, b_s, ..) in &hard {
            if a - s > MIN_PIECE_M {
                soft.push((s, a));
            }
            s = s.max(b_s);
        }
        if len - s > MIN_PIECE_M {
            soft.push((s, len));
        }
        if planned.classified.has_retail_ground {
            soft.clear();
        }
        d.yard_m = (0..stations).filter(|&k| depth[k].is_some() && depth[k + 1].is_some()).map(|k| ds[k + 1] - ds[k]).sum();
        let soil_fin = if rich { Finish::GardenSoil } else { Finish::Soil };
        let kerb_fin = if rich { Finish::StoneKerb } else { Finish::Kerb };
        for (a, b_s) in soft {
            let (a, b_s) = (if a > 0.0 { a + SOFT_INSET_M } else { a }, if b_s < len { b_s - SOFT_INSET_M } else { b_s });
            if b_s - a < MIN_PIECE_M {
                continue;
            }
            for k in 0..stations {
                let (sa, sb) = (ds[k].max(a), ds[k + 1].min(b_s));
                if sb - sa < 1e-3 {
                    continue;
                }
                let (Some(da), Some(db)) = (depth[k], depth[k + 1]) else { continue };
                let yard = da.min(db);
                if yard < BED_MIN_YARD_M {
                    continue;
                }
                let w_in = taken(sa, sb) + 0.02;
                let bed_out = (w_in + BED_DEPTH_M).min(yard - LAWN_WALK_MARGIN_M.max(0.35));
                if bed_out - w_in < MIN_PIECE_M {
                    continue;
                }
                // the bed: its fill a little under the kerb's top, the kerb on its outer side and ends
                let fill = [(sa, w_in), (sb, w_in), (sb, bed_out - BED_KERB_W_M), (sa, bed_out - BED_KERB_W_M)];
                let mut fill_c = [[0.0; 3]; 4];
                let mut ok = true;
                for (i, &(s, w)) in fill.iter().enumerate() {
                    let [x, z] = at(s, w);
                    match paving(s, w) {
                        Some(y) => fill_c[i] = [x, y + BED_KERB_H_M - 0.03, z],
                        None => ok = false,
                    }
                }
                if !ok {
                    continue;
                }
                quads.push(Quad { finish: soil_fin, corners: fill_c, normal: [0.0, 1.0, 0.0] });
                kerb_box_sized(&mut quads, &at, &paving, sa, sb, bed_out - BED_KERB_W_M, bed_out, BED_KERB_H_M, kerb_fin, u, n);
                if (sa - a).abs() < 1e-6 {
                    kerb_box_sized(&mut quads, &at, &paving, sa, sa + BED_KERB_W_M, w_in, bed_out - BED_KERB_W_M, BED_KERB_H_M, kerb_fin, u, n);
                }
                if (sb - b_s).abs() < 1e-6 {
                    kerb_box_sized(&mut quads, &at, &paving, sb - BED_KERB_W_M, sb, w_in, bed_out - BED_KERB_W_M, BED_KERB_H_M, kerb_fin, u, n);
                }
                d.bed_m += sb - sa;
                // the lawn before it
                if yard >= LAWN_MIN_YARD_M {
                    let m = piece(&mut quads, sa, sb, bed_out + SOFT_INSET_M, LAWN_WALK_MARGIN_M, LAWN_LIFT_M, Finish::Lawn);
                    d.lawn_m += m;
                }
            }
        }
    }

    // (`--frontage-paths`) Small paved side-yard / service passages BETWEEN adjacent SF buildings!
    // Probes both flanks (`left: s < 0`, `right: s > len`) for a narrow `0.72..3.60 m` corridor
    // bounded by a neighboring building `nb` (`b < nb` deterministic single-owner tie-break so each
    // inter-building path is built once) and paves a terrain-conforming 4K CC0 walkway with beveled
    // stone wall-edge border curbs cleanly from the back of the sidewalk right into the passage.
    if rich {
        let pass_fin = path_finish_for(planned.classified.archetype, b ^ 0x55a5, true);
        for side_dir in [-1.0f64, 1.0f64] {
            let s_edge = if side_dir < 0.0 { 0.0 } else { len };
            // Probe laterally behind the front wall line at three depths so stepped-back
            // adjacent buildings and notched SF bay corners are detected cleanly. Track
            // `self_extent` so the clear air gap starts strictly outside building `b`'s own bay.
            let mut gap_start = 0.0f64;
            let mut gap_end = 0.0f64;
            let mut neighbor_id = None;
            for probe_w in [-0.35f64, -1.60, -3.20] {
                let mut self_ext = 0.0f64;
                let mut probe = 0.15;
                while probe <= PASSAGE_MAX_W_M + 2.80 {
                    let s = s_edge + side_dir * probe;
                    let [px, pz] = at(s, probe_w);
                    if let Some(hit) = sw.buildings.at(px, pz) {
                        if hit == b {
                            self_ext = probe;
                        } else {
                            gap_start = self_ext;
                            gap_end = probe;
                            neighbor_id = Some(hit);
                            break;
                        }
                    }
                    probe += 0.15;
                }
                if neighbor_id.is_some() {
                    break;
                }
            }
            let Some(nb) = neighbor_id else { continue };
            let gw = gap_end - gap_start;
            if gw < PASSAGE_MIN_W_M || gw > PASSAGE_MAX_W_M || b >= nb {
                continue;
            }
            // Narrow gangways (`<= 1.90 m`) pave wall-to-wall with `0.06 m` wall clearance;
            // wider side yards (`1.90..5.20 m`) get a centered `1.28 m` stone-curbed garden walkway
            // leaving crisp SF side-yard grass strips along both house foundations.
            let (s_a, s_b) = if gw <= PASSAGE_FULL_PAVE_MAX_W_M {
                (s_edge + side_dir * (gap_start + PASSAGE_WALL_CLEAR_M), s_edge + side_dir * (gap_end - PASSAGE_WALL_CLEAR_M))
            } else {
                let mid = s_edge + side_dir * (0.5 * (gap_start + gap_end));
                let half_w = 0.5 * PASSAGE_GARDEN_WALK_W_M;
                (mid - half_w, mid + half_w)
            };
            let (ps0, ps1) = (s_a.min(s_b), s_a.max(s_b));
            if ps1 - ps0 < 0.55 {
                continue;
            }
            // Ensure the walkway never clips building `b` itself either (important for notched bays).
            let pass_elev_info = |s: f64, w: f64| -> Option<(f64, bool)> {
                let [x, z] = at(s, w);
                if sw.buildings.at(x, z).is_some() || !private_clear(sw, b, x, z) {
                    return None;
                }
                passage_surface(sw, x, z)
            };
            // Connect cleanly all the way out to the back edge of the public sidewalk (even across
            // a front setback lawn), stopping strictly outside the street right of way.
            let mut w_front = 0.0f64;
            let mut wm = MARCH_M;
            while wm < SEARCH_M {
                let [mx, mz] = at(0.5 * (ps0 + ps1), wm);
                if sw.in_right_of_way(mx, mz) {
                    w_front = (wm - MARCH_M).max(0.0);
                    break;
                }
                if passage_surface(sw, mx, mz).is_none() || sw.buildings.at(mx, mz).is_some() {
                    break;
                }
                w_front = wm;
                wm += MARCH_M;
            }
            let pass_kerb_base = |s: f64, w: f64| -> Option<f64> {
                pass_elev_info(s, w).map(|(y, is_paving)| if is_paving { y } else { y + 0.018 })
            };
            // March from `w_front` back into the gap between the two buildings up to `-PASSAGE_MAX_DEPTH_M`.
            let mut cur_w = w_front;
            let mut segs_drawn = 0usize;
            let mut prev_y: Option<f64> = None;
            while cur_w > -PASSAGE_MAX_DEPTH_M + 0.1 {
                let next_w = (cur_w - PASSAGE_STEP_M).max(-PASSAGE_MAX_DEPTH_M);
                // Ensure both sides and center remain unobstructed between the buildings.
                let corners_sw = [(ps0, next_w), (ps1, next_w), (ps1, cur_w), (ps0, cur_w)];
                let mut corners = [[0.0; 3]; 4];
                let mut ok = true;
                let mut mean_y = 0.0;
                for (i, &(s, w)) in corners_sw.iter().enumerate() {
                    let [x, z] = at(s, w);
                    if let Some((y, is_paving)) = pass_elev_info(s, w) {
                        let lift = if is_paving { PAVE_LIFT_M + 0.004 } else { PASSAGE_GROUND_LIFT_M };
                        corners[i] = [x, y + lift, z];
                        mean_y += y;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    if segs_drawn == 0 && cur_w > -2.0 {
                        cur_w -= 0.25;
                        continue;
                    }
                    break;
                }
                mean_y *= 0.25;
                if let Some(py) = prev_y {
                    if (mean_y - py).abs() > PASSAGE_MAX_STEP_DY_M {
                        break;
                    }
                }
                prev_y = Some(mean_y);
                quads.push(Quad { finish: pass_fin, corners, normal: [0.0, 1.0, 0.0] });
                // Low beveled cast-stone border curbs hugging both flanks of the passage
                kerb_box_sized(&mut quads, &at, &pass_kerb_base, ps0, ps0 + PATH_KERB_W_M, next_w, cur_w, PATH_KERB_H_M, Finish::StoneKerb, u, n);
                kerb_box_sized(&mut quads, &at, &pass_kerb_base, ps1 - PATH_KERB_W_M, ps1, next_w, cur_w, PATH_KERB_H_M, Finish::StoneKerb, u, n);
                segs_drawn += 1;
                cur_w = next_w;
            }
            if segs_drawn > 0 {
                d.side_passages += 1;
            }
        }
    }

    if quads.is_empty() && !is_res {
        return None;
    }
    d.quads = quads;
    Some(d)
}

/// A kerb box from s0 to s1 and w0 to w1, `height` over the paving/ground: its top and four sides.
#[allow(clippy::too_many_arguments)]
fn kerb_box_sized(
    quads: &mut Vec<Quad>,
    at: &dyn Fn(f64, f64) -> [f64; 2],
    surface: &dyn Fn(f64, f64) -> Option<f64>,
    s0: f64,
    s1: f64,
    w0: f64,
    w1: f64,
    height: f64,
    finish: Finish,
    u: [f64; 2],
    n: [f64; 2],
) {
    if s1 - s0 < 0.02 || w1 - w0 < 0.02 {
        return;
    }
    let c = [(s0, w0), (s1, w0), (s1, w1), (s0, w1)];
    let mut base = [[0.0; 3]; 4];
    for (i, &(s, w)) in c.iter().enumerate() {
        let [x, z] = at(s, w);
        let Some(y) = surface(s, w) else { return };
        base[i] = [x, y - 0.02, z];
    }
    let top = base.map(|p| [p[0], p[1] + 0.02 + height, p[2]]);
    quads.push(Quad { finish, corners: top, normal: [0.0, 1.0, 0.0] });
    // sides: (corner a, corner b, outward normal)
    for (a, b, nn) in [(0usize, 1usize, [-n[0], -n[1]]), (1, 2, [u[0], u[1]]), (2, 3, [n[0], n[1]]), (3, 0, [-u[0], -u[1]])] {
        quads.push(Quad { finish, corners: [base[b], base[a], top[a], top[b]], normal: [nn[0], 0.0, nn[1]] });
    }
}

/// The dressing as kit pack triangles, one split per finish (`(first index,
/// count, palette index)`), its vertices appended to `verts` (indices local to
/// `vertex_start`, the building's first vertex). The bounds grow round it.
pub fn emit(d: &YardDressing, palette_index: &HashMap<String, u8>, vertex_start: u32, verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, splits: &mut Vec<(u32, u32, u8)>, mn: &mut [f32; 3], mx: &mut [f32; 3]) {
    let mut by: std::collections::BTreeMap<Finish, Vec<&Quad>> = std::collections::BTreeMap::new();
    for q in &d.quads {
        by.entry(q.finish).or_default().push(q);
    }
    for (f, qs) in by {
        let Some(&pal) = palette_index.get(f.material()) else { continue };
        // a kit vertex's colour holds red in its low byte (as `cook_tile` packs a tint)
        let rgb = f.tint();
        let color = ((rgb >> 16) & 255) | (((rgb >> 8) & 255) << 8) | ((rgb & 255) << 16) | ((pal as u32) << 24);
        let split_start = indices.len() as u32;
        for q in qs {
            let normal = eo_assets::glb::pack_normal(Vec3::new(q.normal[0] as f32, q.normal[1] as f32, q.normal[2] as f32));
            let first = verts.len() as u32 - vertex_start;
            for c in &q.corners {
                let p = [c[0] as f32, c[1] as f32, c[2] as f32];
                for a in 0..3 {
                    mn[a] = mn[a].min(p[a]);
                    mx[a] = mx[a].max(p[a]);
                }
                verts.push(Vertex { pos: p, normal, color });
            }
            // both faces (the kit's slabs are drawn either way)
            indices.extend_from_slice(&[first, first + 1, first + 2, first, first + 2, first + 3, first, first + 2, first + 1, first, first + 3, first + 2]);
        }
        let count = indices.len() as u32 - split_start;
        if count > 0 {
            splits.push((split_start, count, pal));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontage_paths_switch_defaults_off_and_last_flag_wins() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(frontage_paths_last_given(&s(&[])), None);
        assert_eq!(frontage_paths_last_given(&s(&["--frontage-paths"])), Some(true));
        assert_eq!(frontage_paths_last_given(&s(&["--frontage-paths", "--no-frontage-paths"])), Some(false));
        assert_eq!(frontage_paths_last_given(&s(&["--no-frontage-paths", "--frontage-paths"])), Some(true));
    }

    #[test]
    fn plain_paths_are_off_the_last_switch_wins_and_brick_stays() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(!plain_paths_asked(&s(&[])));
        assert!(plain_paths_asked(&s(&["--no-plain-front-paths", "--plain-front-paths"])));
        assert!(!plain_paths_asked(&s(&["--plain-front-paths", "--no-plain-front-paths", "--frontage-paths"])));
        for archetype in RESIDENTIAL {
            for b in 0..64 {
                let was = path_finish_for(archetype, b, false);
                let now = plain_finish(was);
                assert!(matches!(now, Finish::Poured | Finish::BrickPath | Finish::BrickBuffPath), "{archetype} {was:?} {now:?}");
                assert_eq!(was == now, matches!(was, Finish::BrickPath | Finish::BrickBuffPath));
            }
        }
    }

    /// The poured concrete has the walk's scan and, channel by channel, the walk's clear-day colour, and
    /// it is not the finish a garage's floor is known by.
    #[test]
    fn poured_concrete_has_the_walks_albedo() {
        let lin = |rgb: u32| [16, 8, 0].map(|k| eo_look::math::srgb_to_linear(f64::from((rgb >> k) & 255) / 255.0));
        let specs = eo_assets::kit::KitLibrary::load().unwrap().specs;
        let own = eo_assets::kit::hex_to_linear(specs["deck-concrete"].p["color"].as_str().unwrap()).unwrap();
        let t = lin(Finish::Poured.tint());
        for k in 0..3 {
            let (path, walk) = (own[k] * t[k], crate::look::CONCRETE_AGED_ALBEDO * crate::weathering::WALK_TINT_CLEAR[k]);
            assert!((path / walk - 1.0).abs() < 0.02, "channel {k}: path {path:.4}, walk {walk:.4}");
        }
        let c = crate::cc0::kit_class(POURED).unwrap();
        assert_eq!((c.a, c.mode), ("dirty_concrete", crate::cc0::MODE_NATURAL));
        assert_ne!(Finish::Poured.material(), Finish::RichDriveway.material());
    }

    /// The five places where cc0.wgsl knows a garage's floor by its scan leave the poured finish out,
    /// and every other finish on that scan in: of the kit's materials the poured one alone is drawn in
    /// the scan's own colours. Without the switch no module's text knows of it.
    #[test]
    fn a_garages_floor_stays_one_and_a_poured_path_is_none() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        use crate::look::{self, ShaderFeatures};
        let forced = |on: bool, f: &dyn Fn() -> String| {
            POURED_FORCED.with(|s| s.set(Some(on)));
            let src = f();
            POURED_FORCED.with(|s| s.set(None));
            src
        };
        let full = ShaderFeatures { aaa_buildings: look::AAA_DETAIL, supermarket: true, physical_materials: true, weather_fx: true, ..ShaderFeatures::NONE };
        for class in [look::CITY_GENERAL] {
            let city = || look::with_shader_features(full, || look::city_shader_source_class(class));
            let (on, off) = (forced(true, &city), forced(false, &city));
            assert!(!off.contains("poured_path"));
            assert_eq!(on.matches("!poured_path").count(), 5);
            let plain: Vec<&str> = on.lines().filter(|l| !l.contains("let poured_path =") && !l.contains("(front_yard.rs `POURED`)")).collect();
            let back = plain.join("\n").replace("(layer == CC0_L_DIRTY_CONCRETE && !poured_path)", "layer == CC0_L_DIRTY_CONCRETE").replace(" && !poured_path", "");
            assert_eq!(back.trim_end(), off.lines().collect::<Vec<_>>().join("\n").trim_end(), "nothing else differs");
            for (label, src) in [("on", &on), ("off", &off)] {
                let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
                let info = wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{label}: {e:?}"));
                #[cfg(target_os = "macos")]
                {
                    use wgpu::naga::back::msl;
                    let opts = msl::Options { lang_version: (2, 4), ..Default::default() };
                    msl::write_string(&module, &info, &opts, &msl::PipelineOptions::default()).unwrap_or_else(|e| panic!("{label} (msl): {e:?}"));
                }
                #[cfg(not(target_os = "macos"))]
                let _ = info;
            }
        }
        // cars, people and props carry cc0.wgsl too: their text is the same with the switch
        let agents = || look::with_shader_features(full, || look::agent_shader_source(crate::ambient::ShaderLevels::Plane, look::ShadowLevels::Near, false));
        for (label, src) in [("props", &crate::props::prop_draw_source as &dyn Fn() -> String), ("cars and people", &agents), ("the far city", &look::city_shader_source_far)] {
            let (on, off) = (forced(true, src), forced(false, src));
            assert!(on == off && !on.contains("poured_path"), "{label}");
        }
        // the kit's materials on this scan: garages under paint, the poured finish alone in its own colours
        let lib = eo_assets::kit::KitLibrary::load().unwrap();
        let mut names: Vec<&str> = lib.specs.keys().map(String::as_str).collect();
        names.push(POURED);
        let own: Vec<(&str, bool)> = names.into_iter().filter_map(|n| crate::cc0::kit_class(n).filter(|c| c.a == "dirty_concrete" || c.b == Some("dirty_concrete")).map(|c| (n, c.mode == crate::cc0::MODE_NATURAL))).collect();
        assert!(own.contains(&("deck-concrete", false)) && own.contains(&(POURED, true)), "{own:?}");
        assert!(own.iter().all(|(n, natural)| *natural == (*n == POURED)), "{own:?}");
    }

    /// The finish is one more slot at the palette's end, on the deck's kit maps, and only with the switch.
    #[test]
    fn the_poured_finish_moves_no_other() {
        let lib = eo_assets::kit::KitLibrary::load().unwrap();
        let palette = |on: bool| {
            POURED_FORCED.with(|f| f.set(Some(on)));
            let mut mt = crate::authored::MaterialTable::new();
            let (base, names) = mt.register_kit_palette(&lib);
            POURED_FORCED.with(|f| f.set(None));
            (mt, base as usize, names)
        };
        let ((off, _, was), (on, base, now)) = (palette(false), palette(true));
        assert!(!was.iter().any(|n| n == POURED));
        assert_eq!(now[..was.len()], was[..]);
        assert_eq!(now[was.len()..], [POURED]);
        assert_eq!(on.layers.len(), off.layers.len(), "no kit map of its own");
        assert_eq!(bytemuck::cast_slice::<_, u8>(&on.gpu[..off.gpu.len()]), bytemuck::cast_slice::<_, u8>(&off.gpu));
        let deck = now.iter().position(|n| n == "deck-concrete").unwrap();
        assert_eq!(bytemuck::bytes_of(&on.gpu[base + was.len()]), bytemuck::bytes_of(&on.gpu[base + deck]));
        assert_eq!(on.by_name(POURED), Some((base + was.len()) as u32));
    }

    #[test]
    fn every_finish_maps_to_real_4k_cc0_kit_class() {
        for f in [
            Finish::Driveway,
            Finish::Path,
            Finish::Kerb,
            Finish::Soil,
            Finish::Lawn,
            Finish::RichDriveway,
            Finish::BrickPath,
            Finish::BrickBuffPath,
            Finish::FlagstonePath,
            Finish::PaverPath,
            Finish::ConcretePath,
            Finish::VestibuleTile,
            Finish::StoneKerb,
            Finish::GardenSoil,
            Finish::Poured,
        ] {
            assert!(crate::cc0::kit_class(f.material()).is_some(), "{f:?} -> {} must map to a 4K CC0 class", f.material());
        }
    }
}
