//! (`--house-plans`, with `--enterable-houses`) A walk-in house laid out from a
//! floor-plan template (eo-kit `house_plans`): its rooms' partitions, their
//! doors standing open and the template's stairs, fitted to the house.
//!
//! The fit is piecewise linear on each axis of the front door's basis (s along
//! the front wall, w out of it), so walls stay straight and rooms stay whole:
//!
//! * across, the template's entry column (the void of its stair porch, or its
//!   front doorway) lands on the house's door recess, and its party walls on the
//!   outline's extent, mirrored if the template's entry is on the other side;
//! * back, the front face lands on the wall face (w = 0), the front edge of the
//!   room behind the porch on the leaf, and the rear wall on the outline's rear.
//!
//! The house's own outline, recess and leaf stay the shell; a partition that
//! falls in the recess or outside the outline is left out. The template's
//! porch flight is the house's porch steps; its other flights are rebuilt to
//! the house's storey heights. A template that cannot be fitted (no entry
//! column, a stretch past 2:1, a flight that does not fit) leaves the open plan.
//!
//! A `fixed` plan is never stretched: it is shifted (and mirrored) so its door
//! meets the house's, or refused by named rules (`fixed_fit`).

use crate::enterable::{
    ArchedPassage, BasisBox, BathVault, BayGlassFacet, CHEEK_M, CeilingFixture, ColoredBox, CovedRoom, ExitWay,
    FloorMaterial, Interior, PlanDoor, PlanFlight, PlanRoom, SkyCutout, eo_player_free_point_in_ring,
    area, clip, house_interior_detail, storey_floors, subtract_rect,
};
use eo_kit::doors::FrontDoor;
use eo_kit::elevation::{Part, Shape};
use eo_kit::house_plans::{EntryDoor, HousePlan, Room};

/// The plan raster's cell (m): partitions are 0.12 m, so three cells across.
const CELL_M: f64 = 0.04;
/// A doorway's cut runs this far past each face of its wall (m).
const DOOR_CUT_M: f64 = 0.06;
/// How far under the floor above a storey's walls stop (m): below the near pack's 0.2 m slab.
const UNDER_SLAB_M: f64 = 0.21;
/// The leaves' thickness (m), and how far they stop short of the head of the storey.
const LEAF_M: f64 = 0.04;
const DOOR_HEAD_M: f64 = 2.03;
/// The steepest flight a fit may make: risers to 0.196 m (7 3/4 in), treads from 0.22 m
/// (8 5/8 in: the period's steeper service stairs; the body's step needs 0.2 m).
const MAX_RISER_M: f64 = 0.196;
const MIN_TREAD_M: f64 = 0.22;
/// A fit may stretch an axis segment to this ratio at most, and squeeze it to `MIN_SQUEEZE`
/// (a 3 m bedroom keeps its code 2.13 m).
const MAX_STRETCH: f64 = 2.0;
const MIN_SQUEEZE: f64 = 0.72;
/// A fitted flight, landing or hall narrower than this (m) is no fit: the body is 0.70 m across.
const MIN_CLEAR_M: f64 = 0.80;
/// Each house's walls take one of the template's finishes; without a finish, warm white.
const DEFAULT_WALL_RGB: u32 = 0xe9dfc7;

/// A monotone piecewise-linear map from plan metres to basis metres.
struct Knots(Vec<(f64, f64)>);

impl Knots {
    fn new(mut k: Vec<(f64, f64)>) -> Option<Self> {
        k.dedup_by(|b, a| (b.0 - a.0).abs() < 1e-6);
        if k.len() < 2 {
            return None;
        }
        let rising = k[1].1 > k[0].1;
        for w in k.windows(2) {
            let (dx, dv) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            if dx <= 1e-6 || (dv > 0.0) != rising || dv.abs() < 1e-6 {
                return None;
            }
            let ratio = dv.abs() / dx;
            // a short segment (a party wall's band) may take any stretch
            if dx > 0.5 && !(MIN_SQUEEZE..=MAX_STRETCH).contains(&ratio) {
                return None;
            }
        }
        Some(Self(k))
    }

    fn at(&self, x: f64) -> f64 {
        let k = &self.0;
        let i = k.windows(2).position(|w| x <= w[1].0).unwrap_or(k.len() - 2);
        let (a, b) = (k[i], k[i + 1]);
        a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
    }
}

/// One rule a `fixed` plan fails on a house. `rule` is stable, so misses can be counted.
#[derive(Clone, Debug, PartialEq)]
pub struct Miss {
    pub rule: &'static str,
    pub subject: String,
    pub wanted: f64,
    pub got: f64,
}

impl std::fmt::Display for Miss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): wanted {:.2}, got {:.2}", self.rule, self.subject, self.wanted, self.got)
    }
}

fn miss(out: &mut Vec<Miss>, rule: &'static str, subject: &str, wanted: f64, got: f64) {
    out.push(Miss { rule, subject: subject.to_string(), wanted, got });
}

/// A `fixed` plan's place on a house: `s = x + shift` (x from the far side when
/// mirrored) and `w = -y`.
struct FixedFit {
    shift: f64,
    mirror: bool,
    /// The house's panes as (s0, s1, w0, w1, y0, y1).
    panes: Vec<[f64; 6]>,
}

/// Whether a room of a plan that is not `fixed` gets a ceiling fitting (and so, under
/// `--interior-light`, a lamp): not a stair, a closet too small for one or a room too low.
pub(crate) fn ceiling_light(kind: &str, area: f64, height: f64) -> bool {
    let least = if matches!(kind, "landing" | "entry") { 0.85 } else { 1.8 };
    kind != "stair" && area >= least && height > 2.1
}

/// Whether a plan part is a window pane on the outside of the house.
fn is_window_glass(part: &Part, floor: f64) -> bool {
    let is_door_glass = part.meta.get("close").and_then(|v| v.as_str()) == Some("door")
        || part.meta.get("part").and_then(|v| v.as_str()) == Some("door-lite")
        || part.kind == "door-leaf"
        || part.kind == "transom-glass";
    let is_glass_slot = part.kind == "glass" || part.slot == "glass" || part.slot == "glassBlock";
    !is_door_glass && part.y1 > floor + 0.45 && part.y1 - part.y0 >= 0.35 && is_glass_slot
}

/// A part's box on the door's basis: (s0, s1, w0, w1, y0, y1).
fn sw_box(part: &Part, bs: &eo_kit::frame::Basis) -> [f64; 6] {
    let mut b = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, part.y0, part.y1];
    for (ps, pw) in [(part.s0, part.w0), (part.s1, part.w0), (part.s1, part.w1), (part.s0, part.w1)] {
        let (x, z) = part.basis.at(ps, pw);
        let (dx, dz) = (x - bs.origin[0], z - bs.origin[1]);
        let (s, w) = (dx * bs.u[0] + dz * bs.u[1], dx * bs.n[0] + dz * bs.n[1]);
        b = [b[0].min(s), b[1].max(s), b[2].min(w), b[3].max(w), b[4], b[5]];
    }
    b
}

/// The house's real openings besides its front door where the plan goes outside: the garage
/// door, and another door leaf standing where one of the plan's doorways does.
fn other_doorways(hp: &HousePlan, plan: &eo_kit::elevation::Plan, door: &FrontDoor, fit: &FixedFit, garage: Option<&BasisBox>) -> Vec<[f64; 6]> {
    let mut out: Vec<[f64; 6]> = garage.map(|g| [g.s0, g.s1, g.w0, g.w1, g.y0, g.y1]).into_iter().collect();
    let leaves: Vec<[f64; 6]> = plan
        .parts
        .iter()
        .filter(|p| p.kind == "door-leaf" && p.meta.get("aperture").and_then(|v| v.as_str()) != Some(door.aperture.as_str()))
        .map(|p| sw_box(p, &door.basis))
        .collect();
    for d in hp.levels.iter().flat_map(|l| &l.doors).filter(|d| d.from == "outside" || d.to == "outside") {
        let x = if fit.mirror { hp.front_width_m - d.at[0] } else { d.at[0] };
        let (s, w) = (x + fit.shift, -d.at[1]);
        out.extend(leaves.iter().filter(|b| ((b[0] + b[1]) / 2.0 - s).abs() < d.width_m / 2.0 + 0.3 && ((b[2] + b[3]) / 2.0 - w).abs() < 0.6));
    }
    out
}

/// An exit's frame and the plain leaf's thickness (m).
const FRAME_M: f64 = 0.05;
const EXIT_LEAF_M: f64 = 0.045;
/// A panel door's parts (m). Stiles and top rail 4 13/16 in, bottom rail 8 1/2 in
/// (issuu.com/doordepot/docs/stilechoice_brochure), flat panel 11/16 in thick
/// (trustile.com, NR_Ext_MDF_Panel.pdf). Not found: the rails between, and the step of the
/// moulding round a panel; chosen.
const STILE_M: f64 = 0.122;
const BOTTOM_RAIL_M: f64 = 0.216;
const MIDDLE_RAIL_M: f64 = 0.100;
const PANEL_M: f64 = 0.0175;
const MOULDING_M: f64 = 0.010;
const PANELS: usize = 5;
/// A knob: how far it stands off the leaf's face, and its radius (m; 2 1/8 in across, not found, chosen).
pub(crate) const KNOB_OUT_M: f64 = 0.062;
const KNOB_R_M: f64 = 0.027;
/// The finish of an exit's leaf and of its knob: smooth paint and dark bronze. The front door's own
/// finish may be a siding's scan, whose boards lie across a leaf like the wall of a shed. The paint
/// after the `@` multiplies the finish's own colour: the leaf reflects about 0.55 of the light.
const EXIT_LEAF_FINISH: (&str, &str) = ("exitLeaf", "painted-white@e1e1de");
const EXIT_KNOB_FINISH: (&str, &str) = ("exitKnob", "anodized-aluminium@ffe0b4");
/// The outside stair's paint: old off-white boards, and treads in a deck paint 0.44 times as bright
/// (linear), slightly green, as in a photograph of painted wood back stairs (Ildar Sagdejev, CC BY-SA 4.0,
/// commons.wikimedia.org/wiki/File:2009-01-26_Durham_back_yard.jpg). The boards' own 0.49 is chosen.
const EXIT_BOARD_FINISH: (&str, &str) = ("exitBoard", "painted-white@d3d5d3");
const EXIT_TREAD_FINISH: (&str, &str) = ("exitTread", "painted-white@8d9593");
/// Stairs outside an exit (m), California Residential Code 2022: riser at most 7 3/4 in
/// (R311.7.5.1), tread at least 10 in (R311.7.5.2), landing 36 in (R311.3, R311.7.6), a flight
/// rising at most 12 ft 7 in between landings (R311.7.3), a handrail from four risers
/// (R311.7.8) 34-38 in above the nosings, a guard 42 in above a 30 in drop (R312).
const RISER_M: f64 = 0.196;
const TREAD_M: f64 = 0.27;
const LANDING_M: f64 = 0.914;
const STAIR_HALF_M: f64 = 0.457;
const FLUSH_M: f64 = 0.038;
const FLIGHT_RISE_M: f64 = 3.835;
const HANDRAIL_RISERS: usize = 4;
const HANDRAIL_M: f64 = 0.914;
const GUARD_DROP_M: f64 = 0.762;
const GUARD_M: f64 = 1.07;
/// Dressed softwood sections (US Voluntary Product Standard PS 20): a 2x board's thickness,
/// 1x riser board, 4x4 post, 2x2 baluster, 2x4 rail on edge, 2x12 stringer, 2x6 cap laid flat
/// over a landing's rail and posts. Balusters leave gaps under the 4 in sphere of R312.1.3.
const BOARD_M: f64 = 0.038;
const RISER_BOARD_M: f64 = 0.019;
const POST_M: f64 = 0.089;
const BALUSTER_M: f64 = 0.038;
const BALUSTER_STEP_M: f64 = 0.139;
const RAIL_M: f64 = 0.089;
const CAP_M: f64 = 0.140;
/// How far a cap runs past the last post it covers (chosen).
const CAP_NOSE_M: f64 = 0.012;
const STRINGER_M: f64 = 0.286;

/// Whether any plan in play can cut an exit, so that houses without one cook as before.
pub(crate) fn exit_plans() -> bool {
    fixed_plans().iter().any(|p| p.needs.as_ref().is_some_and(|n| n.exits.iter().any(|x| x.part.is_some())))
}

/// The `fixed` plans houses can take in this run; none with the plans switched off.
pub(crate) fn fixed_plans() -> Vec<&'static HousePlan> {
    if !(house_interior_detail() && crate::enterable::house_plans()) {
        return vec![];
    }
    eo_kit::house_plans::fixed_in_play(eo_kit::house_plans::all(), eo_kit::house_plans::asked_plan().as_deref())
}

pub(crate) fn add_exits(inner: &mut Interior, plan: &eo_kit::elevation::Plan, ring: &[[f64; 2]], ground: &dyn Fn(f64, f64) -> f64) -> Vec<Miss> {
    match inner.template.and_then(|id| eo_kit::house_plans::all().iter().find(|p| p.id == id)) {
        Some(hp) => add_plan_exits(hp, inner, plan, ring, ground),
        None => vec![],
    }
}

/// How far the house's own wall may stand from a plan's back wall and still take its windows (m).
const BACK_WALL_REACH_M: f64 = 0.6;

/// The windows the `fixed` plan of `inner` has in its back wall, by the edge of the house's
/// frame each stands on. None for a plan that names none, or that leaves storeys above it.
fn back_windows(planned: &eo_kit::pipeline::Planned, inner: &Interior, base_y: f64) -> std::collections::BTreeMap<usize, Vec<eo_kit::pipeline::WallWindow>> {
    let mut walls = std::collections::BTreeMap::<usize, Vec<_>>::new();
    let (Some(pose), Some(hp)) = (&inner.plan_pose, inner.template.and_then(|id| eo_kit::house_plans::all().iter().find(|p| p.id == id))) else {
        return walls;
    };
    if hp.levels.len() != planned.plan.storeys.len() {
        return walls;
    }
    for (storey, (lv, st)) in hp.levels.iter().zip(&planned.plan.storeys).enumerate() {
        for w in lv.windows.iter().filter(|w| w.wall == "back") {
            let Some(&x) = w.at.first() else { continue };
            let q = pose.to_world(storey, [x, hp.depth_m, 0.0]);
            // the wall there: as wide as the window, running the way the front does, on no street
            let edge = planned
                .frame
                .edges
                .iter()
                .filter(|e| e.role == "back")
                .filter_map(|e| {
                    let b = e.basis;
                    let (dx, dz) = (q[0] - b.origin[0], q[2] - b.origin[1]);
                    let (s, out) = (dx * b.u[0] + dz * b.u[1], dx * b.n[0] + dz * b.n[1]);
                    let along = (b.u[0] * pose.basis.u[0] + b.u[1] * pose.basis.u[1]).abs();
                    let behind = b.n[0] * pose.basis.n[0] + b.n[1] * pose.basis.n[1] < 0.0;
                    let over = s > w.width_m / 2.0 && s < e.length - w.width_m / 2.0;
                    (along > 0.98 && behind && over && out.abs() < BACK_WALL_REACH_M).then_some((out.abs(), e.index, s))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, edge, s)) = edge else { continue };
            let up = q[1] - base_y - st.y0;
            walls.entry(edge).or_default().push(eo_kit::pipeline::WallWindow { storey, s, width: w.width_m, sill: up + w.sill_m, head: up + w.head_m });
        }
    }
    walls
}

/// `planned`, or the same building with the back windows of the `fixed` plan it takes in place
/// of its archetype's: rooms, furniture and back doors are laid out for those. Any other
/// building comes back untouched.
pub fn with_back_windows(kc: &eo_kit::city::KitCity, b: u32, base_y: f64, planned: eo_kit::pipeline::Planned) -> eo_kit::pipeline::Planned {
    let names = |p: &HousePlan| p.archetype == planned.classified.archetype && p.levels.iter().any(|l| l.windows.iter().any(|w| w.wall == "back"));
    if crate::enterable::furnished_building() == Some(b) || !fixed_plans().into_iter().any(names) {
        return planned;
    }
    let (Some(rec), Some(door)) = (kc.records.get(b as usize), crate::shopfront_door::street_door(&planned)) else { return planned };
    let ring = eo_street::grounding::open_ring(&rec.polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
    let walls = back_windows(&planned, &crate::enterable::interior_of(&planned, &door, base_y, &ring, b), base_y);
    if walls.is_empty() {
        return planned;
    }
    eo_kit::pipeline::plan_building_with(rec, &kc.world, b, base_y, &walls).unwrap_or(planned)
}

/// The span of `part`'s own s that an exit's hole takes, if the part stands in that wall.
fn in_exit_wall(part: &Part, x: &ExitWay) -> Option<(f64, f64)> {
    let along = part.basis.u[0] * x.basis.u[0] + part.basis.u[1] * x.basis.u[1];
    let (mx, mz) = part.basis.at((part.s0 + part.s1) / 2.0, (part.w0 + part.w1) / 2.0);
    let w = (mx - x.basis.origin[0]) * x.basis.n[0] + (mz - x.basis.origin[1]) * x.basis.n[1];
    if !matches!(part.shape, Shape::Box) || along.abs() < 0.98 || w < -x.wall_m - 0.15 || w > 0.45 {
        return None;
    }
    let s_of = |s: f64| {
        let (px, pz) = x.basis.at(s, 0.0);
        (px - part.basis.origin[0]) * part.basis.u[0] + (pz - part.basis.origin[1]) * part.basis.u[1]
    };
    let (a, b) = (s_of(-x.half_w), s_of(x.half_w));
    let (lo, hi) = (a.min(b), a.max(b));
    (part.s1 > lo && part.s0 < hi).then_some((lo, hi))
}

/// Cuts each of a `fixed` plan's exits that names a leaf, where `ground` lets a body out:
/// the interior's walls open, and `inner.exits` gets the doorway and its stairs. Every
/// refused exit is returned by rule.
pub fn add_plan_exits(
    hp: &HousePlan,
    inner: &mut Interior,
    plan: &eo_kit::elevation::Plan,
    ring: &[[f64; 2]],
    ground: &dyn Fn(f64, f64) -> f64,
) -> Vec<Miss> {
    let mut misses = vec![];
    let Some(pose) = inner.plan_pose.clone() else { return misses };
    let front = pose.basis;
    let wall_m = plan.envelope.wall_thickness.max(0.15);
    for need in hp.needs.iter().flat_map(|n| &n.exits) {
        let Some(part) = &need.part else { continue };
        let half_w = need.width_m / 2.0;
        let q = pose.to_world(need.level, [need.at[0], need.at[1], 0.0]);
        let (p, floor) = ([q[0], q[2]], q[1]);
        // the outline's edge it stands on
        let edge = (0..ring.len())
            .filter_map(|i| {
                let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                let len = dx.hypot(dz);
                let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / (len * len).max(1e-12)).clamp(0.0, 1.0);
                let foot = [a[0] + dx * t, a[1] + dz * t];
                (len > 2.0 * half_w).then(|| ((p[0] - foot[0]).hypot(p[1] - foot[1]), foot, [dx / len, dz / len]))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, origin, mut u)) = edge else {
            miss(&mut misses, "exit_missing", &need.id, 2.0 * half_w, 0.0);
            continue;
        };
        let mut n = [-u[1], u[0]];
        if eo_player_free_point_in_ring([origin[0] + n[0] * 0.05, origin[1] + n[1] * 0.05], ring) {
            n = [-n[0], -n[1]];
        }
        // the same handedness as the front door's basis, so faces point out
        if (u[0] * n[1] - u[1] * n[0]) * (front.u[0] * front.n[1] - front.u[1] * front.n[0]) < 0.0 {
            u = [-u[0], -u[1]];
        }
        let align = (u[0] * front.u[0] + u[1] * front.u[1]).abs();
        if align > 0.01 && align < 0.99 {
            miss(&mut misses, "exit_angle", &need.id, 1.0, align);
            continue;
        }
        let basis = eo_kit::frame::Basis { origin, u, n };
        // lowest and highest ground over a stretch out from the wall
        let span = |w0: f64, w1: f64| {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            let count = ((w1 - w0) / 0.15).ceil().max(1.0) as usize;
            for i in 0..=count {
                for s in [-STAIR_HALF_M, -STAIR_HALF_M / 2.0, 0.0, STAIR_HALF_M / 2.0, STAIR_HALF_M] {
                    let (x, z) = basis.at(s, w0 + (w1 - w0) * i as f64 / count as f64);
                    let y = ground(x, z);
                    (lo, hi) = (lo.min(y), hi.max(y));
                }
            }
            (lo, hi)
        };
        let boxed = |s0: f64, s1: f64, y0: f64, y1: f64, w0: f64, w1: f64| BasisBox { basis, s0, s1, y0, y1, w0, w1 };
        let (near_lo, near_hi) = span(0.05, LANDING_M);
        let (mut threshold, mut inside, mut steps, mut guards) = (floor, vec![], vec![], vec![]);
        if near_hi > floor + FLUSH_M {
            // the yard is higher: climb to it indoors, where the house owns the ground
            threshold = near_hi;
            let count = ((near_hi - floor) / RISER_M).ceil().max(1.0);
            let n_up = count as usize;
            for i in 1..=n_up {
                let far = -wall_m - (n_up - i) as f64 * TREAD_M;
                inside.push(boxed(-STAIR_HALF_M, STAIR_HALF_M, floor, floor + (near_hi - floor) * i as f64 / count, far - TREAD_M, far));
            }
            inside.push(boxed(-STAIR_HALF_M, STAIR_HALF_M, floor, threshold, -wall_m, 0.0));
        } else if near_lo < floor - FLUSH_M {
            let sides = [-STAIR_HALF_M - BALUSTER_M, STAIR_HALF_M];
            let posts = [-STAIR_HALF_M - POST_M, STAIR_HALF_M];
            // the stair the plan asks for, or else the other kind
            let straight = stair(basis, floor, near_hi, &sides, &posts, 0.0, ring, ground);
            let turning = || along_stair(hp, need, &pose, plan, basis, wall_m, floor, near_hi, ring, ground);
            let built = match straight {
                Ok((s, g, _)) if need.along_wall => turning().or(Ok((s, g))),
                Ok((s, g, _)) => Ok((s, g)),
                Err(_) if need.along_wall => turning(),
                Err(run) => turning().map_err(|_| Miss { rule: "exit_room", subject: need.id.clone(), wanted: run, got: 0.0 }),
            };
            match built {
                Ok((s, g)) => (steps, guards) = (s, g),
                Err(m) => {
                    misses.push(m);
                    continue;
                }
            }
        }
        let head = threshold + need.head_m;
        let ceiling = floor + hp.levels[need.level].height_m - 0.05;
        if head > ceiling {
            miss(&mut misses, "exit_drop", &need.id, ceiling - need.head_m, threshold);
            continue;
        }
        let mid = -wall_m / 2.0;
        let way = ExitWay {
            part: part.clone(),
            level: need.level,
            basis,
            half_w,
            y0: threshold,
            y1: head,
            wall_m,
            leaf: boxed(
                -half_w + FRAME_M,
                half_w - FRAME_M,
                threshold + 0.01,
                head - FRAME_M,
                mid - EXIT_LEAF_M / 2.0,
                mid + EXIT_LEAF_M / 2.0,
            ),
            knob: knob_at(hp, part, &pose, &basis, half_w - FRAME_M, threshold),
            steps,
            guards,
        };
        let meets = |p: &Part| p.y1 > way.y0 && p.y0 < way.y1 && in_exit_wall(p, &way).is_some();
        if plan.parts.iter().any(|p| is_window_glass(p, floor) && meets(p)) {
            miss(&mut misses, "exit_blocked", &need.id, 0.0, 1.0);
            continue;
        }
        if !plan.parts.iter().any(|p| p.kind == "wall" && meets(p)) {
            miss(&mut misses, "exit_wall", &need.id, 1.0, 0.0);
            continue;
        }
        // open the plan's own walls and trim, and line the way from them to the shell
        let reach = wall_m.max(hp.exterior_wall_m) + 0.35;
        let corners = [(-half_w, -reach), (half_w, 0.0)].map(|(s, w)| {
            let (x, z) = basis.at(s, w);
            let (dx, dz) = (x - front.origin[0], z - front.origin[1]);
            [dx * front.u[0] + dz * front.u[1], dx * front.n[0] + dz * front.n[1]]
        });
        let [a, b] = corners;
        let hole = [a[0].min(b[0]), a[0].max(b[0]), a[1].min(b[1]), a[1].max(b[1]), way.y0 - 0.05, way.y1];
        let open = |bx: &BasisBox| -> Vec<BasisBox> {
            let same = (bx.basis.u[0] - front.u[0]).abs() < 1e-9 && (bx.basis.origin[0] - front.origin[0]).abs() < 1e-9;
            if !same {
                return vec![*bx];
            }
            minus3([bx.s0, bx.s1, bx.w0, bx.w1, bx.y0, bx.y1], hole)
                .into_iter()
                .map(|r| BasisBox { basis: front, s0: r[0], s1: r[1], w0: r[2], w1: r[3], y0: r[4], y1: r[5] })
                .collect()
        };
        inner.walls = inner.walls.iter().flat_map(&open).collect();
        inner.trim_boxes = inner.trim_boxes.iter().flat_map(|t| open(&t.bx).into_iter().map(|bx| ColoredBox { bx, rgb: t.rgb })).collect();
        for s in [-half_w - REVEAL_M, half_w] {
            inner.walls.push(boxed(s, s + REVEAL_M, way.y0, way.y1, -reach, -wall_m));
        }
        inner.walls.push(boxed(-half_w, half_w, way.y1, way.y1 + REVEAL_M, -reach, -wall_m));
        inner.steps.extend(inside);
        inner.exits.push(way);
    }
    misses
}

/// Where an exit's knob goes (s, y): at the handle of its part, on the leaf with room for its rose.
fn knob_at(hp: &HousePlan, part: &str, pose: &crate::enterable::PlanPose, basis: &eo_kit::frame::Basis, half: f64, threshold: f64) -> [f64; 2] {
    let Some(p) = hp.parts.iter().find(|p| p.id == part) else { return [half - STILE_M / 2.0, threshold + 0.914] };
    let q = pose.to_world(p.level, p.handle);
    let s = (q[0] - basis.origin[0]) * basis.u[0] + (q[2] - basis.origin[1]) * basis.u[1];
    let edge = half - STILE_M / 2.0;
    // the hand's place may be off the leaf's edge stile (a slide's, or the middle): the knob is on the stile next to it
    [if s < 0.0 { -edge } else { edge }, threshold + p.handle[2].clamp(0.8, 1.2)]
}

/// The side of a moulding's box where it meets a rail or a stile: below, above, at the leaf's
/// start or at its end. From there it slopes down to the panel.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bead {
    Below,
    Above,
    Start,
    End,
}

/// The boxes of a panel door in the place of the plain slab `l`: two stiles, a top and a bottom
/// rail, thin flat panels between rails, and a step of moulding round each. A slab too small for
/// them stays as it is.
pub(crate) fn panel_door(l: &BasisBox) -> Vec<BasisBox> {
    door_parts(l).into_iter().map(|p| p.0).collect()
}

/// `panel_door`'s boxes, and of each that is a moulding which side of it is the high one.
fn door_parts(l: &BasisBox) -> Vec<(BasisBox, Option<Bead>)> {
    // `a` runs along the leaf, `t` through it: an open leaf stands across its basis
    let along_s = l.s1 - l.s0 >= l.w1 - l.w0;
    let ([a0, a1], [t0, t1]) = if along_s { ([l.s0, l.s1], [l.w0, l.w1]) } else { ([l.w0, l.w1], [l.s0, l.s1]) };
    let rails = STILE_M + BOTTOM_RAIL_M + MIDDLE_RAIL_M * (PANELS - 1) as f64;
    let high = (l.y1 - l.y0 - rails) / PANELS as f64;
    if a1 - a0 < 3.0 * STILE_M || high < 0.1 || t1 - t0 < PANEL_M + 0.008 {
        return vec![(*l, None)];
    }
    let mid = (t0 + t1) / 2.0;
    let piece = |a: [f64; 2], y: [f64; 2], thick: f64| {
        let t = [mid - thick / 2.0, mid + thick / 2.0];
        let (s, w) = if along_s { (a, t) } else { (t, a) };
        BasisBox { basis: l.basis, s0: s[0], s1: s[1], y0: y[0], y1: y[1], w0: w[0], w1: w[1] }
    };
    let (full, step) = (t1 - t0, (t1 - t0 + PANEL_M) / 2.0);
    let (b0, b1) = (a0 + STILE_M, a1 - STILE_M);
    let mut out: Vec<(BasisBox, Option<Bead>)> =
        [piece([a0, b0], [l.y0, l.y1], full), piece([b1, a1], [l.y0, l.y1], full), piece([b0, b1], [l.y0, l.y0 + BOTTOM_RAIL_M], full)].map(|b| (b, None)).to_vec();
    let mut y = l.y0 + BOTTOM_RAIL_M;
    for i in 0..PANELS {
        let top = if i + 1 == PANELS { l.y1 - STILE_M } else { y + high };
        let m = MOULDING_M;
        out.push((piece([b0 + m, b1 - m], [y + m, top - m], PANEL_M), None));
        out.extend([(piece([b0, b1], [y, y + m], step), Some(Bead::Below)), (piece([b0, b1], [top - m, top], step), Some(Bead::Above))]);
        out.push((piece([b0, b0 + m], [y + m, top - m], step), Some(Bead::Start)));
        out.push((piece([b1 - m, b1], [y + m, top - m], step), Some(Bead::End)));
        let rail = if i + 1 == PANELS { l.y1 } else { top + MIDDLE_RAIL_M };
        out.push((piece([b0, b1], [top, rail], full), None));
        y = rail;
    }
    out
}

/// An exit's leaf, closed: a panel door whose mouldings slope from the rails' face to the panel's,
/// so that light from a side falls on one of them and leaves the other dark. (As steps of 5 mm
/// they showed as pairs of thin lines.) Two that meet in a corner run into each other: a mitre.
fn draw_leaf(plan: &mut eo_kit::elevation::Plan, x: &ExitWay) {
    use eo_kit::elevation::PartArgs;
    let (bs, slot) = (&x.basis, EXIT_LEAF_FINISH.0);
    let [face, panel] = [(x.leaf.w1 - x.leaf.w0) / 2.0, PANEL_M / 2.0];
    let mid = (x.leaf.w0 + x.leaf.w1) / 2.0;
    for (l, bead) in door_parts(&x.leaf) {
        // the moulding's section: across it from its high side to its low one, on both faces
        let wedge = |high: f64, low: f64| [[mid - face, high], [mid + face, high], [mid + panel, low], [mid - panel, low]];
        match bead {
            None => {
                plan.add_box(bs, PartArgs::new("exit-leaf", slot, l.s0, l.s1, l.y0, l.y1, l.w0, l.w1));
            }
            Some(Bead::Below) => {
                plan.add_profile(bs, PartArgs::profile("exit-leaf", slot, l.s0, l.s1, wedge(l.y0, l.y1).to_vec()));
            }
            Some(Bead::Above) => {
                plan.add_profile(bs, PartArgs::profile("exit-leaf", slot, l.s0, l.s1, wedge(l.y1, l.y0).to_vec()));
            }
            Some(side) => {
                let ends = if side == Bead::Start { [l.s0, l.s1] } else { [l.s1, l.s0] };
                let mut points = wedge(ends[0], ends[1]).map(|[w, s]| bs.at(s, w)).map(|(px, pz)| eo_kit::frame::P2::new(px, pz)).to_vec();
                // a prism this thin takes its faces' outside from the way its outline runs
                let turn: f64 = (0..4).map(|i| (points[i], points[(i + 1) % 4])).map(|(a, b)| a.x * b.z - b.x * a.z).sum();
                if turn > 0.0 {
                    points.reverse();
                }
                plan.add_prism(PartArgs { kind: "exit-leaf".into(), slot: slot.into(), points, y0: l.y0 - MOULDING_M, y1: l.y1 + MOULDING_M, ..Default::default() });
            }
        }
    }
}

/// A knob on each face of an exit's leaf: a rose, a neck and a round of three discs.
fn draw_knobs(plan: &mut eo_kit::elevation::Plan, x: &ExitWay) {
    // (radius, from and to off the face), all inside KNOB_OUT_M
    let discs = [(KNOB_R_M, 0.0, 0.005), (0.4 * KNOB_R_M, 0.005, 0.030), (0.82 * KNOB_R_M, 0.030, 0.037), (KNOB_R_M, 0.037, 0.050), (0.78 * KNOB_R_M, 0.050, 0.058)];
    let [s, y] = x.knob;
    for (face, out) in [(x.leaf.w1, 1.0), (x.leaf.w0, -1.0)] {
        for (r, a, b) in discs {
            let ring = (0..16).map(|k| (f64::from(k) * std::f64::consts::TAU / 16.0).sin_cos()).map(|(sn, cs)| [s + r * cs, y + r * sn]).collect();
            let (w0, w1) = (face + out * a, face + out * b);
            plan.add_plate(&x.basis, eo_kit::elevation::PartArgs { profile: ring, ..eo_kit::elevation::PartArgs::new("exit-leaf", EXIT_KNOB_FINISH.0, 0.0, 0.0, 0.0, 0.0, w0, w1) });
        }
    }
}

type Stair = (Vec<BasisBox>, Vec<BasisBox>);

/// The stair down to a lower yard, running out along `basis`' n from its origin: a landing,
/// treads (and landings between flights) and posts, with a rail at each s of `rails` where
/// one is needed and posts at each s of `posts`. Also its run. Err(run) when it would enter the house; `inset` keeps that
/// test off a wall the stair runs along.
#[allow(clippy::too_many_arguments)]
fn stair(
    basis: eo_kit::frame::Basis,
    floor: f64,
    near_hi: f64,
    rails: &[f64],
    posts: &[f64],
    inset: f64,
    ring: &[[f64; 2]],
    ground: &dyn Fn(f64, f64) -> f64,
) -> Result<(Vec<BasisBox>, Vec<BasisBox>, f64), f64> {
    let across = [-STAIR_HALF_M, -STAIR_HALF_M / 2.0, 0.0, STAIR_HALF_M / 2.0, STAIR_HALF_M];
    // lowest and highest ground over a stretch of the way
    let span = |w0: f64, w1: f64| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let count = ((w1 - w0) / 0.15).ceil().max(1.0) as usize;
        for i in 0..=count {
            for s in across {
                let (x, z) = basis.at(s, w0 + (w1 - w0) * i as f64 / count as f64);
                let y = ground(x, z);
                (lo, hi) = (lo.min(y), hi.max(y));
            }
        }
        (lo, hi)
    };
    let boxed = |s0: f64, s1: f64, y0: f64, y1: f64, w0: f64, w1: f64| BasisBox { basis, s0, s1, y0, y1, w0, w1 };
    let (mut steps, mut guards) = (vec![], vec![]);
    // the last riser ends on the highest ground at the foot
    let mut foot = near_hi.min(floor);
    // (from, to, height) of the top landing, the treads and any landing between flights
    let walking = |foot: f64| {
        let count = ((floor - foot) / RISER_M).ceil().max(1.0) as usize;
        let rise = (floor - foot) / count as f64;
        let flight = ((FLIGHT_RISE_M / rise.max(1e-6)).floor() as usize).max(1);
        let (mut out, mut w) = (vec![(0.0, LANDING_M, floor)], LANDING_M);
        for i in 1..count {
            let length = if i % flight == 0 { LANDING_M } else { TREAD_M };
            out.push((w, w + length, floor - i as f64 * rise));
            w += length;
        }
        (out, w, count, rise)
    };
    for _ in 0..2 {
        let run = walking(foot).1;
        foot = span(run, run + 0.3).1.min(floor);
    }
    let (treads, run, count, rise) = walking(foot);
    // nothing may stand in another part of the house
    let samples = ((run / 0.15).ceil() as usize).max(1);
    let in_house = (0..=samples).any(|i| {
        across.iter().any(|&s| {
            let (x, z) = basis.at(s.clamp(-STAIR_HALF_M + inset, STAIR_HALF_M - inset), 0.05 + (run - 0.05) * i as f64 / samples as f64);
            eo_player_free_point_in_ring([x, z], ring)
        })
    });
    if in_house {
        return Err(run);
    }
    let base = span(0.05, run + 0.3).0 - 0.1;
    let railed = count >= HANDRAIL_RISERS || floor - base - 0.1 > GUARD_DROP_M;
    for (i, &(w0, w1, y)) in treads.iter().enumerate() {
        steps.push(boxed(-STAIR_HALF_M, STAIR_HALF_M, y - BOARD_M, y, w0, w1));
        // the riser board below this level's far edge
        let below = if i + 1 < treads.len() { y - rise } else { base };
        steps.push(boxed(-STAIR_HALF_M, STAIR_HALF_M, below, y - BOARD_M, w1 - RISER_BOARD_M, w1));
        if railed {
            let height = if w1 - w0 > 0.5 { GUARD_M } else { HANDRAIL_M };
            for &s0 in rails {
                guards.push(boxed(s0, s0 + BALUSTER_M, y, y + height, w0, w1));
            }
        }
        // posts to the ground at the corners of the landings and the foot
        let corners = if w1 - w0 > 0.5 { vec![w0, w1] } else if i + 1 == treads.len() { vec![w1] } else { vec![] };
        for w in corners {
            let w = w.max(POST_M);
            // a landing's posts end under the cap (`draw_stair`), the one at the foot stands free
            let cap = if w1 - w0 > 0.5 { BOARD_M } else { 0.0 };
            for &s0 in posts {
                guards.push(boxed(s0, s0 + POST_M, base, if railed { y + GUARD_M - cap } else { y }, w - POST_M, w));
            }
        }
    }
    Ok((steps, guards, run))
}

/// A landing at the door and the flight along the wall, to whichever side holds it: within the
/// house's width, clear of its windows and of its other ways out.
#[allow(clippy::too_many_arguments)]
fn along_stair(
    hp: &HousePlan,
    need: &eo_kit::house_plans::NeedExit,
    pose: &crate::enterable::PlanPose,
    plan: &eo_kit::elevation::Plan,
    basis: eo_kit::frame::Basis,
    wall_m: f64,
    floor: f64,
    near_hi: f64,
    ring: &[[f64; 2]],
    ground: &dyn Fn(f64, f64) -> f64,
) -> Result<Stair, Miss> {
    let (u, n) = (basis.u, basis.n);
    let local = |x: f64, z: f64| {
        let (dx, dz) = (x - basis.origin[0], z - basis.origin[1]);
        [dx * u[0] + dz * u[1], dx * n[0] + dz * n[1]]
    };
    let (lo, hi) = ring.iter().map(|p| local(p[0], p[1])[0]).fold((f64::INFINITY, f64::NEG_INFINITY), |a, s| (a.0.min(s), a.1.max(s)));
    // what the stair may not stand before: (what, s0, s1, y0, y1, how far out it needs)
    let mut keep: Vec<(&str, [f64; 4], f64)> = vec![];
    for part in plan.parts.iter().filter(|p| matches!(p.shape, Shape::Box) && is_window_glass(p, floor)) {
        let b = sw_box(part, &basis);
        if b[2] > -wall_m - 0.3 && b[3] < 0.4 {
            keep.push(("window", [b[0], b[1], b[4], b[5]], 0.3));
        }
    }
    for other in hp.needs.iter().flat_map(|x| &x.exits).filter(|x| x.id != need.id) {
        let q = pose.to_world(other.level, [other.at[0], other.at[1], 0.0]);
        let [s, w] = local(q[0], q[2]);
        if w.abs() < 0.5 {
            // the middle of the door, which a body needs
            keep.push((other.id.as_str(), [s - 0.35, s + 0.35, q[1], q[1] + other.head_m], LANDING_M));
        }
    }
    let mut refused = Miss { rule: "exit_room", subject: need.id.clone(), wanted: 0.0, got: 0.0 };
    let sides = if hi >= -lo { [1.0, -1.0] } else { [-1.0, 1.0] };
    for d in sides {
        let (ox, oz) = basis.at(-d * STAIR_HALF_M, STAIR_HALF_M);
        // the same handedness as the wall's own basis
        let flight = eo_kit::frame::Basis { origin: [ox, oz], u: [-d * n[0], -d * n[1]], n: [d * u[0], d * u[1]] };
        let outer = if d > 0.0 { -STAIR_HALF_M - BALUSTER_M } else { STAIR_HALF_M };
        // no posts on the wall side: a ledger holds it there
        let post = if d > 0.0 { -STAIR_HALF_M - POST_M } else { STAIR_HALF_M };
        let (steps, mut guards, run) = match stair(flight, floor, near_hi, &[outer], &[post], 0.03, ring, ground) {
            Ok(built) => built,
            Err(run) => {
                (refused.rule, refused.wanted, refused.got) = ("exit_room", run, 0.0);
                continue;
            }
        };
        let end = d * (run - STAIR_HALF_M);
        let start = -d * (STAIR_HALF_M + POST_M);
        if let Some(out) = [end, start].into_iter().find(|s| *s > hi + 1e-6 || *s < lo - 1e-6) {
            (refused.rule, refused.wanted, refused.got) = ("exit_width", out.abs(), if out > 0.0 { hi } else { -lo });
            continue;
        }
        // the landing's first post stands beside it, not under it: a door below keeps its width
        for g in guards.iter_mut().filter(|g| g.s1 - g.s0 > BALUSTER_M + 0.01 && g.w0.abs() < 1e-9) {
            (g.w0, g.w1) = (-POST_M, 0.0);
        }
        if guards.iter().any(|g| g.s1 - g.s0 <= BALUSTER_M + 0.01) {
            // the landing's end, away from the flight
            let (ex, ez) = flight.at(-STAIR_HALF_M, 0.0);
            let across = eo_kit::frame::Basis { origin: [ex, ez], u: [-flight.n[0], -flight.n[1]], n: flight.u };
            guards.push(BasisBox { basis: across, s0: -BALUSTER_M, s1: 0.0, y0: floor, y1: floor + GUARD_M, w0: 0.0, w1: 2.0 * STAIR_HALF_M });
        }
        let hit = keep.iter().find(|(_, k, reach)| {
            steps.iter().chain(&guards).any(|b| {
                let corners = [(b.s0, b.w0), (b.s1, b.w0), (b.s1, b.w1), (b.s0, b.w1)].map(|(s, w)| {
                    let (x, z) = b.basis.at(s, w);
                    local(x, z)
                });
                let (s0, s1) = corners.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, c| (a.0.min(c[0]), a.1.max(c[0])));
                let w0 = corners.iter().map(|c| c[1]).fold(f64::INFINITY, f64::min);
                s0 < k[1] - 1e-6 && s1 > k[0] + 1e-6 && b.y0 < k[3] - 1e-6 && b.y1 > k[2] + 1e-6 && w0 < *reach - 1e-6
            })
        });
        if let Some((what, k, _)) = hit {
            refused = Miss { rule: "exit_blocked", subject: format!("{} by {what}", need.id), wanted: 0.0, got: k[0] };
            continue;
        }
        return Ok((steps, guards));
    }
    Err(refused)
}

/// Where the cap board over a landing's guard starts and ends: over every post that stands in line
/// with it, and, at the landing's closed end, from the side of the cap it meets there.
fn cap_span(g: &BasisBox, posts: &[&BasisBox]) -> (f64, f64) {
    let (mut w0, mut w1) = (g.w0, g.w1);
    if let Some(p) = posts.iter().find(|p| p.basis != g.basis) {
        // the closed end runs from the wall to the outer side, where the posts are
        let lap = (CAP_M - BALUSTER_M) / 2.0;
        if p.s0 < 0.0 { w0 += lap } else { w1 -= lap }
        return (w0, w1);
    }
    for p in posts.iter().filter(|p| p.s0 < g.s1 && p.s1 > g.s0) {
        if (p.w1 - g.w0).abs() < 1e-9 { w0 = p.w0 - CAP_NOSE_M }
        if (p.w1 - g.w1).abs() < 1e-9 { w1 = p.w1 + CAP_NOSE_M }
    }
    (w0, w1)
}

/// A wood stair as parts: the boards and risers, two stringers, and along each side the posts,
/// sloped rail and balusters that stand where `guards` collides. Open below.
fn draw_stair(plan: &mut eo_kit::elevation::Plan, x: &ExitWay) {
    use eo_kit::elevation::PartArgs;
    // out of the footprint and below the floor: said, or the clamp pulls it in
    let meta = |w: f64| serde_json::json!({ "projection": w + 1.0, "belowFloor": true });
    for b in x.steps.iter().chain(x.guards.iter().filter(|b| b.s1 - b.s0 > BALUSTER_M + 0.01)) {
        // a level's own board is a tread; the boards on edge under it are risers, and the posts are paint
        let tread = b.w1 - b.w0 > 2.0 * RISER_BOARD_M && b.s1 - b.s0 > 2.0 * POST_M;
        let slot = if tread { EXIT_TREAD_FINISH.0 } else { EXIT_BOARD_FINISH.0 };
        plan.add_box(&b.basis, PartArgs::new("stoop-step", slot, b.s0, b.s1, b.y0, b.y1, b.w0, b.w1).meta(meta(b.w1)));
    }
    // the height at the far end of the level starting at w0: the next one's, down a stair
    let treads: Vec<&BasisBox> = x.steps.iter().filter(|b| b.w1 - b.w0 > 2.0 * RISER_BOARD_M).collect();
    let slope = |w1: f64, y: f64, long: bool| {
        if long { y } else { treads.iter().find(|t| (t.w0 - w1).abs() < 1e-6).map_or(y, |t| t.y1) }
    };
    for t in &treads {
        let (y, end) = (t.y1, slope(t.w1, t.y1, t.w1 - t.w0 > 0.5));
        for s0 in [-STAIR_HALF_M, STAIR_HALF_M - BOARD_M] {
            let side = vec![[t.w0, y - STRINGER_M], [t.w0, y - BOARD_M], [t.w1, end - BOARD_M], [t.w1, end - STRINGER_M]];
            plan.add_profile(&t.basis, PartArgs::profile("stoop-step", EXIT_BOARD_FINISH.0, s0, s0 + BOARD_M, side).meta(meta(t.w1)));
        }
    }
    let posts: Vec<&BasisBox> = x.guards.iter().filter(|b| b.s1 - b.s0 > BALUSTER_M + 0.01).collect();
    for g in x.guards.iter().filter(|b| b.s1 - b.s0 <= BALUSTER_M + 0.01) {
        let long = g.w1 - g.w0 > 0.5;
        let (y, end, mut height) = (g.y0, slope(g.w1, g.y0, long), g.y1 - g.y0);
        if long {
            let (w0, w1) = cap_span(g, &posts);
            let (mid, top) = ((g.s0 + g.s1) / 2.0, y + height);
            let cap = PartArgs::new("exit-guard", EXIT_TREAD_FINISH.0, mid - CAP_M / 2.0, mid + CAP_M / 2.0, top - BOARD_M, top, w0, w1);
            plan.add_box(&g.basis, cap.meta(meta(w1)));
            height -= BOARD_M;
        }
        let rail = vec![[g.w0, y + height - RAIL_M], [g.w0, y + height], [g.w1, end + height], [g.w1, end + height - RAIL_M]];
        plan.add_profile(&g.basis, PartArgs::profile("exit-guard", EXIT_BOARD_FINISH.0, g.s0, g.s1, rail).meta(meta(g.w1)));
        let mut w = g.w0 + BALUSTER_M;
        while w < g.w1 - BALUSTER_M / 2.0 {
            let top = y + (end - y) * (w - g.w0) / (g.w1 - g.w0) + height - RAIL_M;
            let picket = PartArgs::new("exit-guard", EXIT_BOARD_FINISH.0, g.s0, g.s1, y - BOARD_M, top, w - BALUSTER_M / 2.0, w + BALUSTER_M / 2.0);
            plan.add_box(&g.basis, picket.meta(meta(g.w1)));
            w += BALUSTER_STEP_M;
        }
    }
}

/// Cuts the exits out of the shell's parts and adds their frames, panelled leaves, stairs and
/// guards. The cut parts keep their material and weathering; a plan without exits is untouched.
pub(crate) fn cut_exit_parts(plan: &mut eo_kit::elevation::Plan, exits: &[ExitWay]) {
    use eo_kit::elevation::PartArgs;
    if !exits.is_empty() {
        for (slot, finish) in [EXIT_LEAF_FINISH, EXIT_KNOB_FINISH, EXIT_BOARD_FINISH, EXIT_TREAD_FINISH] {
            plan.materials.insert(slot.into(), finish.into());
        }
    }
    for x in exits {
        let old = std::mem::take(&mut plan.parts);
        for part in old {
            let Some((lo, hi)) = in_exit_wall(&part, x).filter(|_| part.y1 > x.y0 && part.y0 < x.y1) else {
                plan.parts.push(part);
                continue;
            };
            let (a, b) = (lo.max(part.s0), hi.min(part.s1));
            let pieces = [
                (part.s0, a, part.y0, part.y1),
                (b, part.s1, part.y0, part.y1),
                (a, b, part.y0, x.y0),
                (a, b, x.y1, part.y1),
            ];
            for (i, (s0, s1, y0, y1)) in pieces.into_iter().enumerate() {
                if s1 - s0 > 1e-3 && y1 - y0 > 1e-3 {
                    let mut piece = part.clone();
                    (piece.id, piece.s0, piece.s1, piece.y0, piece.y1) = (format!("{}:exit:{i}", part.id), s0, s1, y0, y1);
                    plan.parts.push(piece);
                }
            }
        }
        let h = x.half_w;
        for (s0, s1, y0, y1) in [(-h, -h + FRAME_M, x.y0, x.y1), (h - FRAME_M, h, x.y0, x.y1), (-h + FRAME_M, h - FRAME_M, x.y1 - FRAME_M, x.y1)] {
            plan.add_box(&x.basis, PartArgs::new("door-frame", "frame", s0, s1, y0, y1, -x.wall_m, 0.0));
        }
        draw_leaf(plan, x);
        draw_knobs(plan, x);
        draw_stair(plan, x);
    }
}

/// The parts of the shell that are its outer walls, and the lining a bay window brings along
/// for a house without rooms of its own (it stood 6 mm proud of the room's wall as a panel).
const SHELL_KINDS: [&str; 6] = ["wall", "plinth", "spandrel", "bulkhead", "blank-panel", "bay-liner"];
/// The thinnest a wall of the shell gets where a room stands behind it (m).
const SHELL_MIN_M: f64 = 0.02;
/// The room side of a bay's head: how far it hangs under the street's paint, and how far its
/// edge stays behind the bay's face (m).
const BAY_SOFFIT_M: f64 = 0.004;
const BAY_SOFFIT_IN_M: f64 = 0.012;
/// How far over a bay's inside board a piece of the front may end and still be what was left of
/// the window the bay stands in for: the wall under it and its rain sill (m).
const LEDGE_M: f64 = 0.12;
/// The most the board goes up to the sill of the panes, and how far it laps over that (m).
const BOARD_UP_M: f64 = 0.06;
const BOARD_LAP_M: f64 = 0.002;
/// How far a bay's board may run on beyond its outer panes to meet the board at the wall (m).
const BOARD_END_M: f64 = 0.4;
/// The slot of the kit's plaster for the inside of a bay.
const ROOM_PLASTER: &str = "interiorPlaster";

/// A `fixed` plan keeps its size, and a house's walls are seldom quite where the plan has them:
/// a party wall runs askew, a lot is a few centimetres narrow. There the back of the facade
/// stood in the room, with the street's paint on it, and hid the room's wall, its baseboard and
/// the pictures on it. Where a room with the lining of its walls reaches into a wall of the
/// shell, the wall's back gives way. Its front stays one piece where it was, so the street sees
/// the same face (a wall left under 0.22 m thick loses its 2 cm edge bevel, mesh.rs `emit_box`).
/// A bay's head that hangs over a room gets the room's plaster under it, not the street's paint.
/// Under a bay's window the front keeps no ledge of its own (`level_bay_boards`).
/// Returns how many parts gave way; a building without a `fixed` plan is untouched.
pub(crate) fn clear_rooms(plan: &mut eo_kit::elevation::Plan, inner: &Interior) -> usize {
    let Some(pose) = &inner.plan_pose else { return 0 };
    let mut cleared = level_bay_boards(plan, inner, &pose.basis);
    let soffits: Vec<_> = plan.parts.iter().filter(|_| plan.materials.contains_key(ROOM_PLASTER)).filter_map(|p| bay_soffit(p, inner)).collect();
    if !plan.parts.iter().any(|p| p.kind == "bay-soffit") {
        plan.parts.extend(soffits);
    }
    for part in std::mem::take(&mut plan.parts) {
        // the rooms that reach into it: (s0, s1, w0, w1, y0, y1) on the part's own basis
        let mut rooms: Vec<[f64; 6]> = vec![];
        if part.is_box() && SHELL_KINDS.contains(&part.kind.as_str()) {
            for r in &inner.rooms {
                let (y0, y1) = (r.floor_y - 0.02, r.ceiling_y + 0.02);
                if part.y1 <= y0 || part.y0 >= y1 {
                    continue;
                }
                let mut b = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, y0, y1];
                for (s, w) in [(0, 2), (1, 2), (1, 3), (0, 3)] {
                    let (x, z) = pose.basis.at(r.rect[s], r.rect[w]);
                    let (dx, dz) = (x - part.basis.origin[0], z - part.basis.origin[1]);
                    let (ps, pw) = (dx * part.basis.u[0] + dz * part.basis.u[1], dx * part.basis.n[0] + dz * part.basis.n[1]);
                    b = [b[0].min(ps - LINER_M), b[1].max(ps + LINER_M), b[2].min(pw), b[3].max(pw + LINER_M), y0, y1];
                }
                // a room behind this stretch of the wall, reaching into it
                if b[0] < part.s1 && b[1] > part.s0 && b[2] < part.w0 && b[3] > part.w0 + 1e-6 {
                    rooms.push(b);
                }
            }
        }
        let reach = rooms.iter().map(|b| b[3]).fold(f64::NEG_INFINITY, f64::max).min(part.w1 - SHELL_MIN_M);
        if rooms.is_empty() || reach <= part.w0 {
            plan.parts.push(part);
            continue;
        }
        cleared += 1;
        let mut back = vec![[part.s0, part.s1, part.w0, reach, part.y0, part.y1]];
        for b in &rooms {
            back = back.into_iter().flat_map(|a| minus3(a, [b[0], b[1], f64::NEG_INFINITY, f64::INFINITY, b[4], b[5]])).collect();
        }
        let mut front = part.clone();
        front.w0 = reach;
        plan.parts.push(front);
        for (i, [s0, s1, w0, w1, y0, y1]) in back.into_iter().enumerate() {
            if s1 - s0 > 1e-3 && y1 - y0 > 1e-3 {
                let mut piece = part.clone();
                (piece.id, piece.s0, piece.s1, piece.w0, piece.w1, piece.y0, piece.y1) = (format!("{}:back:{i}", part.id), s0, s1, w0, w1, y0, y1);
                // on no edge, or the street's stains and sill marks would count it as one more wall
                (piece.kind, piece.edge) = ("wall-back".into(), None);
                plan.parts.push(piece);
            }
        }
    }
    cleared
}

/// A bay stands in for the window its front had, and that window's wall and rain sill stayed: they
/// ended 6 cm over the bay's painted board, a ledge of street stucco and stone in the room. Under
/// a board that reaches into a room they end at its underside, and the board goes up to the sill of
/// its panes, where the lining of the window's hole lies (its apron follows). The same window's
/// head hung as far under the lining of the bay's: over the hole its wall starts inside that lining
/// and its bead and stone are gone. All of it is behind the bay, so the street sees none of it.
/// The kit's board ends at the wall's face; what the bay has behind it lies 3 cm lower, or is open
/// down to the room's floor. One more board of the same paint fills it to the panes (`bay_seat`).
/// Returns how many parts gave way.
fn level_bay_boards(plan: &mut eo_kit::elevation::Plan, inner: &Interior, pose: &eo_kit::frame::Basis) -> usize {
    use eo_kit::elevation::Shape;
    let on = |bs: &eo_kit::frame::Basis, (x, z): (f64, f64)| {
        let (dx, dz) = (x - bs.origin[0], z - bs.origin[1]);
        [dx * bs.u[0] + dz * bs.u[1], dx * bs.n[0] + dz * bs.n[1]]
    };
    let boards: Vec<Part> = plan
        .parts
        .iter()
        .filter(|p| p.kind == "bay-sill" && p.is_box())
        .filter(|p| {
            let [s, w] = on(pose, p.basis.at((p.s0 + p.s1) / 2.0, p.w0 + 1e-3));
            inner.rooms.iter().any(|r| s > r.rect[0] && s < r.rect[1] && w > r.rect[2] && w < r.rect[3] && p.y0 > r.floor_y && p.y1 < r.ceiling_y)
        })
        .cloned()
        .collect();
    // what stays of a part, as [s0, s1, y0, y1]
    let keep = |plan: &mut eo_kit::elevation::Plan, part: &Part, pieces: Vec<[f64; 4]>| {
        for (i, [s0, s1, y0, y1]) in pieces.into_iter().filter(|p| p[1] - p[0] > 1e-3 && p[3] - p[2] > 1e-3).enumerate() {
            let mut piece = part.clone();
            if i > 0 {
                piece.id = format!("{}:beside:{i}", part.id);
            }
            (piece.s0, piece.s1, piece.y0, piece.y1) = (s0, s1, y0, y1);
            plan.parts.push(piece);
        }
    };
    let mut cleared = 0;
    for board in &boards {
        let same = |p: &Part| (0..2).all(|i| (p.basis.origin[i] - board.basis.origin[i]).abs() < 1e-6 && (p.basis.u[i] - board.basis.u[i]).abs() < 1e-9);
        let panes = |beside: f64, from: f64| -> Vec<&Part> {
            plan.parts
                .iter()
                .filter(|p| p.kind == "glass" && p.is_box() && p.y0 > board.y1 - 0.02 && p.y0 <= board.y1 + BOARD_UP_M)
                .filter(|p| {
                    let [s, w] = on(&board.basis, p.basis.at((p.s0 + p.s1) / 2.0, p.w0));
                    s > board.s0 - beside && s < board.s1 + beside && w > from && w < MAX_REVEAL_M
                })
                .collect()
        };
        let sill = panes(0.0, board.w0).iter().map(|p| p.y0).fold(f64::INFINITY, f64::min);
        // a bay is wider than the hole in the wall: its side panes stand beside the board
        let room_side = |p: &Part| [p.s0, p.s1].map(|s| on(&board.basis, p.basis.at(s, p.w0 - BOARD_LAP_M)));
        let seat = bay_seat(board, panes(BOARD_END_M, board.w1).into_iter().map(room_side).collect());
        // the lining under the hole's head: the one flat piece of it, over the board
        let head = plan
            .parts
            .iter()
            .find(|p| p.kind == "bay-liner" && p.is_box() && same(p) && p.y0 > board.y1 + 0.5 && p.y1 - p.y0 < BOARD_UP_M && p.s0 < board.s1 && p.s1 > board.s0 && p.s1 - p.s0 > 0.5)
            .cloned();
        let up = if sill.is_finite() { (sill + BOARD_LAP_M - board.y1).max(0.0) } else { 0.0 };
        let under = board.y0 + up;
        for mut part in std::mem::take(&mut plan.parts) {
            if part.id == board.id {
                (part.y0, part.y1) = (part.y0 + up, part.y1 + up);
                plan.parts.push(part);
                continue;
            }
            let across = part.s0 < board.s1 && part.s1 > board.s0 && part.w0 < board.w1 && part.w1 > board.w0;
            if !across || !same(&part) {
                plan.parts.push(part);
                continue;
            }
            if let Some(h) = head.as_ref().filter(|h| {
                // under the lining, or the old window's moulding on the street's side of it
                let under = part.y0 < h.y0 - 1e-6;
                let moulding = part.kind != "wall" && part.w1 > 0.0 && part.y0 < h.y1 + LEDGE_M;
                part.id != h.id && part.slot != "glass" && part.w1 <= LEDGE_M && part.y0 >= h.y0 - LEDGE_M && (under || moulding) && part.s0 < h.s1 && part.s1 > h.s0
            }) {
                let start = if part.kind == "wall" && part.is_box() { (h.y0 + h.y1) / 2.0 } else { f64::INFINITY };
                let over = [part.s0.max(h.s0), part.s1.min(h.s1), start, part.y1];
                let beside = [[part.s0, h.s0, part.y0, part.y1], [h.s1, part.s1, part.y0, part.y1]];
                cleared += 1;
                keep(plan, &part, vec![over, beside[0], beside[1]]);
                continue;
            }
            // the apron nailed under the board
            if part.kind == "trim" && part.is_box() && (part.y1 - board.y0).abs() < 1e-6 && part.s0 >= board.s0 && part.s1 <= board.s1 {
                part.y1 = under;
                plan.parts.push(part);
                continue;
            }
            let ledge = part.y1 > board.y1 + 1e-6 && part.y1 <= board.y1 + LEDGE_M && part.w1 <= LEDGE_M && part.slot != "glass";
            let pieces: Vec<[f64; 4]> = match part.shape {
                Shape::Box if ledge => minus3([part.s0, part.s1, part.w0, part.w1, part.y0, part.y1], [board.s0, board.s1, f64::NEG_INFINITY, f64::INFINITY, under, f64::INFINITY])
                    .into_iter()
                    .map(|b| [b[0], b[1], b[4], b[5]])
                    .collect(),
                // a rain sill, drawn along the wall by its outline: only what is beside the board stays
                Shape::Profile(_) if ledge && part.y0 > board.y0 - LEDGE_M => vec![[part.s0, board.s0, part.y0, part.y1], [board.s1, part.s1, part.y0, part.y1]],
                _ => {
                    plan.parts.push(part);
                    continue;
                }
            };
            cleared += 1;
            keep(plan, &part, pieces);
        }
        let id = format!("{}:seat", board.id);
        if let Some(points) = seat.filter(|_| plan.parts.iter().all(|p| p.id != id)) {
            plan.add_prism(eo_kit::elevation::PartArgs {
                kind: board.kind.clone(),
                slot: board.slot.clone(),
                id: Some(id),
                points,
                y0: under,
                y1: board.y1 + up,
                meta: Some(board.meta.clone()),
                ..Default::default()
            });
        }
    }
    cleared
}

/// The outline of the board between a bay's inner board and its panes, whose room sides are given
/// as [start, end] in the board's (s, w): along the panes, corner to corner, and back at the
/// board's outer edge. None where the panes do not stand before the board.
fn bay_seat(board: &eo_kit::elevation::Part, mut panes: Vec<[[f64; 2]; 2]>) -> Option<Vec<eo_kit::frame::P2>> {
    for p in &mut panes {
        if p[0][0] > p[1][0] {
            p.reverse();
        }
    }
    panes.sort_by(|a, b| (a[0][0] + a[1][0]).total_cmp(&(b[0][0] + b[1][0])));
    let (first, last) = (panes.first()?, panes.last()?);
    // where the line of a pane meets the board's edge; straight back from its end if it never does
    let foot = |end: [f64; 2], other: [f64; 2]| {
        let (ds, dw) = (end[0] - other[0], end[1] - other[1]);
        let run = if dw < -1e-6 { ds / dw * (board.w1 - end[1]) } else { f64::INFINITY };
        [end[0] + if run.abs() <= BOARD_END_M { run } else { 0.0 }, board.w1]
    };
    let mut line = vec![foot(first[0], first[1])];
    if (line[0][0] - first[0][0]).abs() < 1e-9 {
        line.push(first[0]);
    }
    for pair in panes.windows(2) {
        let ([a, b], [c, d]) = (pair[0], pair[1]);
        let (u, v) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
        let cross = u[0] * v[1] - u[1] * v[0];
        let t = ((c[0] - a[0]) * v[1] - (c[1] - a[1]) * v[0]) / cross;
        let corner = [a[0] + u[0] * t, a[1] + u[1] * t];
        // panes in one line, or two that meet far from both: straight from one to the other
        if cross.abs() < 1e-6 || (corner[0] - b[0]).hypot(corner[1] - b[1]) > BOARD_END_M {
            line.extend([b, c]);
        } else {
            line.push(corner);
        }
    }
    let end = foot(last[1], last[0]);
    if (end[0] - last[1][0]).abs() < 1e-9 {
        line.push(last[1]);
    }
    line.push(end);
    let deep = line.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max) - board.w1;
    if deep < 0.02 || line.iter().any(|p| p[1] < board.w1 - 1e-9) {
        return None;
    }
    Some(line.into_iter().map(|[s, w]| board.basis.at(s, w)).map(|(x, z)| eo_kit::frame::P2::new(x, z)).collect())
}

/// The plaster under a bay's head, where the head hangs between head height and the ceiling of
/// a room: the head's own outline a little smaller, so that no edge of it reaches the street.
fn bay_soffit(part: &eo_kit::elevation::Part, inner: &Interior) -> Option<eo_kit::elevation::Part> {
    use eo_kit::elevation::Shape;
    let Shape::Prism(points) = &part.shape else { return None };
    if part.kind != "bay" || part.slot == "glass" || !part.bottom_cap || points.len() < 3 {
        return None;
    }
    // over a room's upper half, no higher than just above its ceiling (a bay's apron starts lower)
    if !inner.rooms.iter().any(|r| part.y0 > (r.floor_y + r.ceiling_y) / 2.0 && part.y0 < r.ceiling_y + 0.05) {
        return None;
    }
    let n = points.len() as f64;
    let (cx, cz) = (points.iter().map(|p| p.x).sum::<f64>() / n, points.iter().map(|p| p.z).sum::<f64>() / n);
    // a bay drawn as a ring around its room side has its own lining under its head
    let ring: Vec<[f64; 2]> = points.iter().map(|p| [p.x, p.z]).collect();
    if !eo_player_free_point_in_ring([cx, cz], &ring) {
        return None;
    }
    let shrunk = points.iter().map(|p| {
        let (dx, dz) = (p.x - cx, p.z - cz);
        let k = 1.0 - (BAY_SOFFIT_IN_M / dx.hypot(dz).max(1e-6)).min(1.0);
        eo_kit::frame::P2::new(cx + dx * k, cz + dz * k)
    });
    let mut out = part.clone();
    out.shape = Shape::Prism(shrunk.collect());
    (out.id, out.kind, out.slot) = (format!("{}:soffit", part.id), "bay-soffit".into(), ROOM_PLASTER.into());
    (out.y0, out.y1) = (part.y0 - BAY_SOFFIT_M, part.y0 + BAY_SOFFIT_M / 2.0);
    // on no edge, or the street's stains and sill marks would count it as part of the wall
    (out.edge, out.top_cap, out.fenestration) = (None, false, None);
    Some(out)
}

/// Whether the `fixed` plan `hp` fits behind `door`, on the building's own floor and outline.
pub fn fits_behind(hp: &HousePlan, planned: &eo_kit::pipeline::Planned, door: &FrontDoor) -> bool {
    let floor = if planned.plan.base_y.is_finite() { planned.plan.base_y } else { 0.0 };
    let outline = planned.frame.source_polygon.as_ref().unwrap_or(&planned.frame.polygon);
    let ring: Vec<[f64; 2]> = outline.iter().map(|p| [p.x, p.z]).collect();
    fixed_fit(hp, planned, door, floor, &ring).is_ok()
}

/// Where a `fixed` plan goes, or every rule the preferred attempt fails. The plan's
/// entry is its entry level's doorway from "outside".
fn fixed_fit(hp: &HousePlan, planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]]) -> Result<FixedFit, Vec<Miss>> {
    let plan = &planned.plan;
    let needs = hp.needs.clone().unwrap_or_default();
    let bs = door.basis;
    let sw = |x: f64, z: f64| {
        let (dx, dz) = (x - bs.origin[0], z - bs.origin[1]);
        [dx * bs.u[0] + dz * bs.u[1], dx * bs.n[0] + dz * bs.n[1]]
    };
    let (ys, entry) = storey_floors(plan, door, floor);
    let mut early = vec![];
    let under = hp.leaves_storeys_above() && hp.levels.len() < ys.len() && entry < hp.levels.len();
    if hp.levels.len() != ys.len() && !under {
        miss(&mut early, "storeys", &hp.id, hp.levels.len() as f64, ys.len() as f64);
        return Err(early);
    }
    let Some(way_in) = hp.levels[entry].doors.iter().find(|d| d.from == "outside" || d.to == "outside") else {
        miss(&mut early, "entry_door", &hp.id, 1.0, 0.0);
        return Err(early);
    };
    let outline: Vec<[f64; 2]> = ring.iter().map(|p| sw(p[0], p[1])).collect();
    let smin = outline.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let smax = outline.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let depth = -outline.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    // the house's panes as (s0, s1, w0, w1, y0, y1)
    let panes: Vec<[f64; 6]> = plan
        .parts
        .iter()
        .filter(|p| matches!(p.shape, Shape::Box) && is_window_glass(p, floor))
        .map(|part| sw_box(part, &bs))
        .collect();
    let s_door = (door.s0 + door.s1) / 2.0;
    let door_depth = -(door.w0 + door.w1) / 2.0;
    let pw = hp.front_width_m;
    let attempt = |mirror: bool| -> (f64, Vec<Miss>) {
        let mut out = vec![];
        let mx = |x: f64| if mirror { pw - x } else { x };
        let want = needs.clear_width_m.unwrap_or(pw);
        if smax - smin + 1e-6 < want {
            miss(&mut out, "clear_width", &hp.id, want, smax - smin);
        }
        let want = needs.clear_depth_m.unwrap_or(hp.depth_m);
        if depth + 1e-6 < want {
            miss(&mut out, "clear_depth", &hp.id, want, depth);
        }
        if let Some([lo, hi]) = needs.sill_m {
            let sill = door.y0 - 0.02 - floor;
            if sill < lo - 1e-6 || sill > hi + 1e-6 {
                miss(&mut out, "sill_height", &way_in.id, if sill < lo { lo } else { hi }, sill);
            }
        }
        let [lo, hi] = needs.door_depth_m.unwrap_or([-0.3, 0.3]);
        let deeper = door_depth - way_in.at[1];
        if deeper < lo - 1e-6 || deeper > hi + 1e-6 {
            miss(&mut out, "door_depth", &way_in.id, way_in.at[1] + if deeper < lo { lo } else { hi }, door_depth);
        }
        // as near the middle of the outline as the door's allowed offset lets it be
        let [lo, hi] = needs.door_offset_m.unwrap_or([-0.05, 0.05]);
        let at_door = s_door - mx(way_in.at[0]);
        let shift = at_door - (at_door - ((smin + smax) / 2.0 - pw / 2.0)).clamp(lo, hi);
        for (k, lv) in hp.levels.iter().enumerate() {
            let height = ys.get(k + 1).map_or_else(|| plan.storeys.get(k).map_or(2.7, |s| s.height), |next| next - ys[k]);
            if height + 0.05 < lv.height_m {
                miss(&mut out, "storey_height", &format!("level {k}"), lv.height_m, height);
            }
            for room in &lv.rooms {
                for r in room.all_rects() {
                    let (a, b) = (mx(r[0]) + shift, mx(r[2]) + shift);
                    let (s0, s1, w0, w1) = (a.min(b) + 0.01, a.max(b) - 0.01, -r[3] + 0.01, -r[1] - 0.01);
                    let kept = clip(&clip(&clip(&clip(&outline, &|p| p[0] - s0), &|p| s1 - p[0]), &|p| p[1] - w0), &|p| w1 - p[1]);
                    let (want, got) = ((s1 - s0) * (w1 - w0), area(&kept));
                    if got + 0.01 < want {
                        miss(&mut out, "outline", &room.id, want, got);
                    }
                }
            }
        }
        for o in &needs.openings {
            let (s, w, y) = (mx(o.at[0]) + shift, -o.at[1], ys[o.level.min(ys.len() - 1)]);
            // the panes making up this window, as one span along its wall
            let (mut lo, mut hi, mut sill, mut head) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            let mut along = s;
            for p in &panes {
                let front = p[1] - p[0] >= p[3] - p[2];
                let (a0, a1, across, here, there) = if front { (p[0], p[1], (p[2] + p[3]) / 2.0, s, w) } else { (p[2], p[3], (p[0] + p[1]) / 2.0, w, s) };
                if (across - there).abs() <= o.position_tolerance_m
                    && ((a0 + a1) / 2.0 - here).abs() <= o.width_m / 2.0 + o.position_tolerance_m
                    && p[4] < y + o.head_m
                    && p[5] > y + o.sill_m
                {
                    along = here;
                    lo = lo.min(a0);
                    hi = hi.max(a1);
                    sill = sill.min(p[4] - y);
                    head = head.max(p[5] - y);
                }
            }
            if hi <= lo {
                miss(&mut out, "window_missing", &o.id, o.width_m, 0.0);
                continue;
            }
            if ((lo + hi) / 2.0 - along).abs() > o.position_tolerance_m {
                miss(&mut out, "window_position", &o.id, along, (lo + hi) / 2.0);
            }
            for (rule, want, got) in [("window_width", o.width_m, hi - lo), ("window_sill", o.sill_m, sill), ("window_head", o.head_m, head)] {
                if (want - got).abs() > o.size_tolerance_m {
                    miss(&mut out, rule, &o.id, want, got);
                }
            }
        }
        for x in &needs.exits {
            let p = [mx(x.at[0]) + shift, -x.at[1]];
            let nearest = (0..outline.len())
                .map(|i| {
                    let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
                    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy).max(1e-12)).clamp(0.0, 1.0);
                    (p[0] - a[0] - dx * t).hypot(p[1] - a[1] - dy * t)
                })
                .fold(f64::INFINITY, f64::min);
            if nearest > x.position_tolerance_m {
                miss(&mut out, "exit_missing", &x.id, x.position_tolerance_m, nearest);
            }
        }
        (shift, out)
    };
    // the side the door is on first, as for a stretched plan
    let preferred = (way_in.at[0] > pw / 2.0) != (s_door > (smin + smax) / 2.0);
    let tries = if needs.mirror.unwrap_or(true) { vec![preferred, !preferred] } else { vec![false] };
    let mut first = None;
    for mirror in tries {
        let (shift, misses) = attempt(mirror);
        if misses.is_empty() {
            return Ok(FixedFit { shift, mirror, panes });
        }
        first.get_or_insert(misses);
    }
    Err(first.unwrap_or_default())
}

/// The outline's crossings of a line of constant w (`along_w` false) or of constant s, as
/// (lowest, highest) of the other coordinate; None where it misses.
fn crossings(ring: &[[f64; 2]], s_of: &dyn Fn([f64; 2]) -> f64, w_of: &dyn Fn([f64; 2]) -> f64, at: f64, constant_w: bool) -> Option<(f64, f64)> {
    let mut xs = vec![];
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let (ka, kb, va, vb) = if constant_w { (w_of(a), w_of(b), s_of(a), s_of(b)) } else { (s_of(a), s_of(b), w_of(a), w_of(b)) };
        if (ka > at) != (kb > at) {
            xs.push(va + (vb - va) * (at - ka) / (kb - ka));
        }
    }
    (xs.len() >= 2).then(|| xs.iter().fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v))))
}

/// The outline's main body as a box (s0, s1, rear w): back from the front, the span across
/// that every depth shares, as long as it keeps 85 % of the front's width (a narrower rear
/// wing is left as open floor), and the shallowest rear across it; so a fitted room lies
/// inside the outline however it jogs.
fn inner_box(ring: &[[f64; 2]], s_of: &dyn Fn([f64; 2]) -> f64, w_of: &dyn Fn([f64; 2]) -> f64) -> Option<(f64, f64, f64)> {
    inner_box_for(ring, s_of, w_of, house_interior_detail())
}

fn inner_box_for(ring: &[[f64; 2]], s_of: &dyn Fn([f64; 2]) -> f64, w_of: &dyn Fn([f64; 2]) -> f64, wide_front: bool) -> Option<(f64, f64, f64)> {
    let (smin, smax) = ring.iter().map(|p| s_of(*p)).fold((f64::MAX, f64::MIN), |a, v| (a.0.min(v), a.1.max(v)));
    let rear_over = |s0: f64, s1: f64| -> Option<f64> {
        let mut rear = f64::MIN;
        let mut s = s0;
        while s <= s1 + 1e-9 {
            rear = rear.max(crossings(ring, s_of, w_of, s, false)?.0);
            s += 0.25;
        }
        Some(rear)
    };
    let quarter = (smax - smin) / 4.0;
    let deepest = rear_over(smin + quarter, smax - quarter)?;
    // On SF row houses with a projecting front bay (0.6-1.5 m ahead of the entry wall),
    // sampling only w = -0.3 locks onto the narrow bay instead of the full main-body width.
    let (mut front_w, mut front) = (-0.3, crossings(ring, s_of, w_of, -0.3, true)?);
    if wide_front {
        for probe in [-0.8, -1.3, -1.8] {
            if probe <= deepest + 2.0 {
                break;
            }
            if let Some(span) = crossings(ring, s_of, w_of, probe, true)
                && (span.1 - span.0) > (front.1 - front.0) + 0.15
            {
                front_w = probe;
                front = span;
            }
        }
    }
    let keep = 0.85 * (front.1 - front.0);
    let (mut lo, mut hi) = front;
    let mut body_rear = deepest;
    let mut w = front_w - 0.25;
    while w >= deepest + 0.3 {
        let (a, b) = crossings(ring, s_of, w_of, w, true)?;
        if b.min(hi) - a.max(lo) < keep {
            body_rear = w + 0.25;
            break;
        }
        lo = lo.max(a);
        hi = hi.min(b);
        w -= 0.25;
    }
    (hi - lo > 3.0).then_some(())?;
    Some((lo, hi, rear_over(lo + 0.3, hi - 0.3)?.max(body_rear)))
}

/// Locate the stair-porch entry void on level `entry` for Tunnel Entry plans where a habitable
/// front room (e.g. L1 `living`) spans over the front tunnel vestibule and `entry_void` starts
/// further back (e.g. `y = 2.15`).
fn entry_stair_void<'a>(hp: &'a HousePlan, entry: usize) -> Option<&'a Room> {
    let lv = hp.levels.get(entry)?;
    if entry > 0 {
        if let Some(prev) = hp.levels.get(entry - 1) {
            if let Some(st) = prev
                .stairs
                .iter()
                .filter(|st| st.to_level.unwrap_or(entry) == entry)
                .find(|st| st.upper_void.as_deref() == Some("entry_void") || st.id == "s01")
                && let Some(vid) = st.upper_void.as_deref()
                && let Some(r) = lv.rooms.iter().find(|r| r.id == vid)
            {
                return Some(r);
            }
        }
    }
    lv.rooms.iter().find(|r| r.id == "entry_void")
}

/// For Tunnel Entry plans (where a habitable non-void L1 room spans over a covered ground-floor
/// tunnel vestibule ahead of `entry_void`), returns the plan-y where the open stair void begins
/// (e.g. `2.15 m` on `sunset-doelger-master`; `None` on open-stair plans where a void/recess
/// reaches the street front).
fn tunnel_void_front_y(hp: &HousePlan, entry: usize) -> Option<f64> {
    if entry == 0 {
        return None;
    }
    let lv = hp.levels.get(entry)?;
    let front = hp.exterior_wall_m + 0.5;
    let r = entry_stair_void(hp, entry)?;
    if r.rect[1] <= front {
        return None;
    }
    let (x0, x1) = (r.rect[0], r.rect[2]);
    let has_front_void = lv.rooms.iter().any(|q| q.is_void() && q.rect[1] < front && q.rect[0] < x1 - 0.05 && q.rect[2] > x0 + 0.05);
    if has_front_void {
        return None;
    }
    Some(r.rect[1])
}

/// The template's entry column on its entry level: the x span the way in takes from the
/// street, and how far back the room behind it starts (where the house's leaf goes).
fn entry_column(hp: &HousePlan, entry: usize) -> Option<(f64, f64, f64)> {
    let lv = hp.levels.get(entry)?;
    let front = hp.exterior_wall_m + 0.5;
    let behind_void = |x0: f64, x1: f64, min_y: f64| -> Option<(f64, f64, f64)> {
        let behind = lv
            .rooms
            .iter()
            .filter(|q| !q.is_void())
            .flat_map(|q| q.all_rects())
            .filter(|rc| rc[0] < x1 - 0.05 && rc[2] > x0 + 0.05 && rc[1] >= min_y - 0.05)
            .map(|rc| rc[1])
            .fold(f64::MAX, f64::min);
        (behind < hp.depth_m).then_some((x0, x1, behind))
    };
    // 1. Open front stair porch: void rooms starting right at the street front (`rect[1] < front`).
    if let Some(r) = lv.rooms.iter().filter(|r| r.is_void() && r.rect[1] < front).min_by(|a, b| a.rect[1].total_cmp(&b.rect[1])) {
        let (x0, x1) = (r.rect[0], r.rect[2]);
        let void_end = lv
            .rooms
            .iter()
            .filter(|q| q.is_void() && q.rect[0] < x1 - 0.05 && q.rect[2] > x0 + 0.05 && q.rect[1] < hp.depth_m * 0.5)
            .map(|q| q.rect[3])
            .fold(r.rect[3], f64::max);
        return behind_void(x0, x1, void_end);
    }
    // 2. Tunnel Entry plan (`sunset-doelger-master`): upper living spans over the tunnel vestibule
    //    at the street front (`y = 0.28..2.15`) and `entry_void` starts behind it (`y = 2.15..5.75`).
    if let Some(r) = entry_stair_void(hp, entry) {
        let (x0, x1) = (r.rect[0], r.rect[2]);
        if let Some(col) = behind_void(x0, x1, r.rect[3]) {
            return Some(col);
        }
    }
    // 3. A front doorway from the street on this level.
    let d = lv.doors.iter().find(|d| (d.from == "outside" || d.to == "outside") && d.at[1] < front && d.kind != "vehicle")?;
    Some((d.at[0] - d.width_m / 2.0, d.at[0] + d.width_m / 2.0, hp.exterior_wall_m))
}

fn rect_contains(r: [f64; 4], x: f64, y: f64) -> bool {
    x >= r[0] - 1e-3 && x <= r[2] + 1e-3 && y >= r[1] - 1e-3 && y <= r[3] + 1e-3
}

/// The doorway's cut through its wall, in plan metres (x0, y0, x1, y1).
fn door_cut(d: &eo_kit::house_plans::Door) -> [f64; 4] {
    let (f0, f1) = (d.wall_faces_m[0].min(d.wall_faces_m[1]), d.wall_faces_m[0].max(d.wall_faces_m[1]));
    let (f0, f1) = if f1 - f0 < 1e-3 { (d.at[if d.axis == "x" { 0 } else { 1 }] - 0.08, d.at[if d.axis == "x" { 0 } else { 1 }] + 0.08) } else { (f0, f1) };
    let half = d.width_m / 2.0;
    if d.axis == "x" {
        [f0 - DOOR_CUT_M, d.at[1] - half, f1 + DOOR_CUT_M, d.at[1] + half]
    } else {
        [d.at[0] - half, f0 - DOOR_CUT_M, d.at[0] + half, f1 + DOOR_CUT_M]
    }
}

/// `partitions(hp, level, false)`, worked out once per template and level (it depends on
/// nothing of the house).
fn partitions_cached(hp: &HousePlan, level: usize) -> std::sync::Arc<Vec<[f64; 4]>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(String, usize), Arc<Vec<[f64; 4]>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (hp.id.clone(), level);
    if let Some(v) = cache.lock().ok().and_then(|c| c.get(&key).cloned()) {
        return v;
    }
    let v = Arc::new(partitions(hp, level, false));
    if let Ok(mut c) = cache.lock() {
        c.insert(key, v.clone());
    }
    v
}

/// The lines between which a level's walls are laid out on one axis (0 across, 1 back), and the
/// middles between them. A stretched template's are `CELL_M` apart. A `fixed` plan's walls stand where
/// its rooms end, to the millimetre: what hangs on a wall is a centimetre deep, and half a cell buried
/// it or let it float. `fine` adds the cells to them, for a wall that also follows the house's outline.
fn wall_lines(hp: &HousePlan, k: usize, cuts: &[[f64; 4]], axis: usize, fine: bool) -> (Vec<f64>, Vec<f64>) {
    let size = [hp.front_width_m, hp.depth_m][axis];
    let n = (size / CELL_M).ceil() as usize;
    if !hp.fixed {
        return ((0..=n).map(|i| i as f64 * CELL_M).collect(), (0..n).map(|i| (i as f64 + 0.5) * CELL_M).collect());
    }
    let ext = hp.exterior_wall_m;
    let mut at: Vec<f64> = hp.levels[k].rooms.iter().flat_map(|r| r.all_rects()).chain(cuts.iter().copied()).flat_map(|r| [r[axis], r[axis + 2]]).collect();
    at.extend([0.0, ext, size - ext, size]);
    at.extend((0..if fine { n } else { 0 }).map(|i| i as f64 * CELL_M));
    at.retain(|v| (0.0..=size).contains(v));
    at.sort_by(f64::total_cmp);
    at.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    let mid = at.windows(2).map(|p| (p[0] + p[1]) / 2.0).collect();
    (at, mid)
}

/// The partitions of one level: the cells inside the outer walls that no room covers (and,
/// with `cut_doors`, no doorway), merged into rectangles (plan metres).
fn partitions(hp: &HousePlan, level: usize, cut_doors: bool) -> Vec<[f64; 4]> {
    let lv = &hp.levels[level];
    let (w, d, ext) = (hp.front_width_m, hp.depth_m, hp.exterior_wall_m);
    let cuts: Vec<[f64; 4]> = if cut_doors { lv.doors.iter().map(door_cut).collect() } else { vec![] };
    let ((xs, mid_x), (ys, mid_y)) = (wall_lines(hp, level, &cuts, 0, false), wall_lines(hp, level, &cuts, 1, false));
    let (nx, ny) = (mid_x.len(), mid_y.len());
    let mut wall = vec![false; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let (x, y) = (mid_x[i], mid_y[j]);
            if x < ext || x > w - ext || y < ext || y > d - ext {
                continue; // the outer walls: the house's own shell
            }
            if lv.rooms.iter().any(|r| r.all_rects().any(|rc| rect_contains(rc, x, y))) || cuts.iter().any(|c| rect_contains(*c, x, y)) {
                continue;
            }
            wall[j * nx + i] = true;
        }
    }
    let mut out = merge_cells(&wall, &xs, &ys);
    // a sliver of a cell or two (a rounding at a corner) is no wall
    out.retain(|r| (r[2] - r[0]).min(r[3] - r[1]) >= 0.06 || (r[2] - r[0]).max(r[3] - r[1]) >= 0.3);
    out
}

/// Wall cells between the lines `xs` and `ys` merged into (x0, y0, x1, y1) rectangles.
fn merge_cells(wall: &[bool], xs: &[f64], ys: &[f64]) -> Vec<[f64; 4]> {
    let (nx, ny) = (xs.len() - 1, ys.len() - 1);
    // greedy rectangles: along a row, then down while the whole run is wall
    let mut used = vec![false; nx * ny];
    let mut out = vec![];
    for j in 0..ny {
        for i in 0..nx {
            if !wall[j * nx + i] || used[j * nx + i] {
                continue;
            }
            let mut i1 = i;
            while i1 + 1 < nx && wall[j * nx + i1 + 1] && !used[j * nx + i1 + 1] {
                i1 += 1;
            }
            let mut j1 = j;
            while j1 + 1 < ny && (i..=i1).all(|q| wall[(j1 + 1) * nx + q] && !used[(j1 + 1) * nx + q]) {
                j1 += 1;
            }
            for jj in j..=j1 {
                for q in i..=i1 {
                    used[jj * nx + q] = true;
                }
            }
            out.push([xs[i], ys[j], xs[i1 + 1], ys[j1 + 1]]);
        }
    }
    out
}

/// Outer-wall lining and reveal thicknesses (m).
const LINER_M: f64 = 0.04;
const REVEAL_M: f64 = 0.02;
/// The deepest window reveal built; a pane farther from the plan's wall keeps the wall.
const MAX_REVEAL_M: f64 = 1.0;

/// The parts of box `a` (s0, s1, w0, w1, y0, y1) outside box `h`.
fn minus3(a: [f64; 6], h: [f64; 6]) -> Vec<[f64; 6]> {
    if (0..3).any(|i| a[2 * i + 1] <= h[2 * i] || a[2 * i] >= h[2 * i + 1]) {
        return vec![a];
    }
    let mut out: Vec<[f64; 6]> =
        minus([a[0], a[1], a[2], a[3]], [h[0], h[1], h[2], h[3]]).into_iter().map(|r| [r[0], r[1], r[2], r[3], a[4], a[5]]).collect();
    let (s0, s1, w0, w1) = (a[0].max(h[0]), a[1].min(h[1]), a[2].max(h[2]), a[3].min(h[3]));
    if a[4] < h[4] {
        out.push([s0, s1, w0, w1, a[4], h[4]]);
    }
    if a[5] > h[5] {
        out.push([s0, s1, w0, w1, h[5], a[5]]);
    }
    out
}

/// How far a ceiling pocket stands into the room before a window taller than the ceiling.
const POCKET_M: f64 = 0.25;

/// The plan wall a pane of the house stands before: whether it runs along s, the pane's span
/// on it, the wall's inner face, the pane's near face and whether the wall is the high side.
fn pane_wall(hp: &HousePlan, fit: &FixedFit, p: [f64; 6]) -> Option<(bool, [f64; 2], f64, f64, bool)> {
    let (pw, pd, ext) = (hp.front_width_m, hp.depth_m, hp.exterior_wall_m);
    let (s_in, w_in) = ([fit.shift + ext, fit.shift + pw - ext], [-pd + ext, -ext]);
    let [s0, s1, w0, w1, ..] = p;
    // along the wall it faces, and across it
    let front_or_back = s1 - s0 >= w1 - w0;
    let (a0, a1, d0, d1) = if front_or_back { (s0, s1, w0, w1) } else { (w0, w1, s0, s1) };
    let (along_span, wall_span) = if front_or_back { (s_in, w_in) } else { (w_in, s_in) };
    let span = [a0.max(along_span[0]), a1.min(along_span[1])];
    if span[1] - span[0] < 0.1 {
        return None;
    }
    let high = (d0 + d1) / 2.0 > (wall_span[0] + wall_span[1]) / 2.0;
    let (inner, face) = if high { (wall_span[1], d0) } else { (wall_span[0], d1) };
    let deep = if high { face - inner } else { inner - face };
    (-ext..=MAX_REVEAL_M).contains(&deep).then_some((front_or_back, span, inner, face, high))
}

/// A `fixed` plan's own outer walls on level `k`, as (s0, s1, w0, w1, y0, y1): the band of
/// `exterior_wall_m`, kept out of the facade's thickness but for a lining, holed where the
/// house's panes, doors (`doorways`, boxes as the panes) and front door stand, each hole lined out to them.
/// `outlines`, in (s, w): the surveyed footprint and the one the kit's walls stand on. A row front is
/// rebuilt flat where the survey has a bay, so a wall kept clear of the survey alone fills the
/// facade there and lies in the plane of its paint.
#[allow(clippy::too_many_arguments)]
fn outer_walls(
    hp: &HousePlan,
    k: usize,
    fit: &FixedFit,
    doorways: &[[f64; 6]],
    outlines: [&[[f64; 2]]; 2],
    facade_m: f64,
    door: &FrontDoor,
    y0: f64,
    top: f64,
    ceiling: f64,
) -> Vec<[f64; 6]> {
    let (pw, pd, ext, shift) = (hp.front_width_m, hp.depth_m, hp.exterior_wall_m, fit.shift);
    let mx = |x: f64| if fit.mirror { pw - x } else { x };
    let ((xs, mid_x), (ys, mid_y)) = (wall_lines(hp, k, &[], 0, true), wall_lines(hp, k, &[], 1, true));
    let (nx, ny) = (mid_x.len(), mid_y.len());
    let lv = &hp.levels[k];
    let clear_of = |p: [f64; 2], outline: &[[f64; 2]]| {
        (0..outline.len()).all(|i| {
            let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy).max(1e-12)).clamp(0.0, 1.0);
            (p[0] - a[0] - dx * t).hypot(p[1] - a[1] - dy * t) >= facade_m + CELL_M / 2.0
        })
    };
    let mut wall = vec![false; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let (x, y) = (mid_x[i], mid_y[j]);
            if !(x < ext || x > pw - ext || y < ext || y > pd - ext)
                || lv.rooms.iter().any(|r| r.all_rects().any(|rc| rect_contains(rc, x, y)))
            {
                continue;
            }
            let lining = lv.rooms.iter().any(|r| {
                r.all_rects().any(|rc| (x - x.clamp(rc[0], rc[2])).hypot(y - y.clamp(rc[1], rc[3])) <= LINER_M)
            });
            let at = [mx(x) + shift, -y];
            wall[j * nx + i] = outlines.iter().all(|o| eo_player_free_point_in_ring(at, o) && (lining || clear_of(at, o)));
        }
    }
    let mut boxes: Vec<[f64; 6]> = merge_cells(&wall, &xs, &ys)
        .into_iter()
        .map(|r| {
            let (a, b) = (mx(r[0]) + shift, mx(r[2]) + shift);
            [a.min(b), a.max(b), -r[3], -r[1], y0, top]
        })
        .collect();
    let mut holes: Vec<[f64; 6]> = vec![];
    // the recess is outdoors below its head, and the house's door stands in it
    let w_leaf = (door.w0 + door.w1) / 2.0;
    let (r0, r1) = (door.recess_s0 - CHEEK_M, door.recess_s1 + CHEEK_M);
    let head = door.y1 + 0.2;
    if y0 < head {
        holes.push([r0, r1, w_leaf, 1e3, y0 - 1.0, head]);
        holes.push([door.s0, door.s1, -ext - 0.001, 1e3, y0 - 1.0, door.y1]);
    }
    for p in fit.panes.iter().chain(doorways) {
        let [.., py0, py1] = *p;
        // a pane wholly above the ceiling keeps the wall: nobody sees into the space there
        if py1 <= y0 || py0 >= ceiling.min(top) {
            continue;
        }
        let Some((front_or_back, [a0, a1], inner, pane_face, high)) = pane_wall(hp, fit, *p) else { continue };
        let deep = if high { pane_face - inner } else { inner - pane_face };
        let boxed = |a: [f64; 2], d: [f64; 2], y: [f64; 2]| {
            if front_or_back { [a[0], a[1], d[0], d[1], y[0], y[1]] } else { [d[0], d[1], a[0], a[1], y[0], y[1]] }
        };
        let through = if high { [inner - 0.001, 1e3] } else { [-1e3, inner + 0.001] };
        holes.push(boxed([a0, a1], through, [py0, py1]));
        if deep > 0.001 {
            let d = [inner.min(pane_face), inner.max(pane_face)];
            let y = [py0.max(y0), py1.min(top)];
            boxes.push(boxed([a0 - REVEAL_M, a0], d, y));
            boxes.push(boxed([a1, a1 + REVEAL_M], d, y));
            // a doorway keeps a clear threshold
            if py0 > y0 + 0.05 {
                boxes.push(boxed([a0 - REVEAL_M, a1 + REVEAL_M], d, [py0 - REVEAL_M, py0]));
            }
            boxes.push(boxed([a0 - REVEAL_M, a1 + REVEAL_M], d, [py1, py1 + REVEAL_M]));
        }
    }
    for h in &holes {
        boxes = boxes.into_iter().flat_map(|b| minus3(b, *h)).collect();
    }
    // the way through to a door standing at or beyond the wall's inner face: cheeks, lid, leaf wall
    if y0 < head && w_leaf <= -ext + 0.001 {
        let (ytop, back) = (head.min(top), w_leaf - LINER_M);
        if w_leaf < -ext - 0.001 {
            boxes.push([r0 - LINER_M, r0, back, -ext, y0, ytop]);
            boxes.push([r1, r1 + LINER_M, back, -ext, y0, ytop]);
            if head < top {
                boxes.push([r0, r1, back, -ext, head, head + LINER_M]);
            }
        }
        boxes.push([r0, door.s0, back, w_leaf, y0, ytop]);
        boxes.push([door.s1, r1, back, w_leaf, y0, ytop]);
        if door.y1 < ytop {
            boxes.push([door.s0, door.s1, back, w_leaf, door.y1, ytop]);
        }
    }
    boxes.retain(|b| (0..3).all(|i| b[2 * i + 1] - b[2 * i] > 0.002));
    boxes
}

/// The parts of box `a` (s0, s1, w0, w1) outside box `b`.
fn minus(a: [f64; 4], b: [f64; 4]) -> Vec<[f64; 4]> {
    if a[1] <= b[0] || a[0] >= b[1] || a[3] <= b[2] || a[2] >= b[3] {
        return vec![a];
    }
    let mut out = vec![];
    if a[0] < b[0] {
        out.push([a[0], b[0], a[2], a[3]]);
    }
    if a[1] > b[1] {
        out.push([b[1], a[1], a[2], a[3]]);
    }
    let (s0, s1) = (a[0].max(b[0]), a[1].min(b[1]));
    if a[2] < b[2] {
        out.push([s0, s1, a[2], b[2]]);
    }
    if a[3] > b[3] {
        out.push([s0, s1, b[3], a[3]]);
    }
    out
}

fn hex_rgb(h: &str) -> Option<u32> {
    u32::from_str_radix(h.trim_start_matches('#'), 16).ok()
}

/// A room's floor finish. With `named` (a `fixed` plan) a wood the plan names holds in any kind of room.
fn classify_floor(floor_desc: Option<&str>, kind: &str, named: bool) -> FloorMaterial {
    let s = floor_desc.unwrap_or("").to_ascii_lowercase();
    if named && (s.contains("fir") || s.contains("oak")) {
        return if s.contains("fir") { FloorMaterial::FirHardwood } else { FloorMaterial::OakHardwood };
    }
    if s.contains("concrete") || matches!(kind, "garage" | "utility") {
        FloorMaterial::SealedConcrete
    } else if s.contains("hexagonal") || kind == "bath" {
        FloorMaterial::CeramicTile
    } else if s.contains("linoleum") || kind == "kitchen" {
        FloorMaterial::KitchenTile
    } else if s.contains("quarry") || s.contains("terrazzo") || s.contains("terracotta") || matches!(kind, "entry" | "landing" | "patio") {
        FloorMaterial::QuarryTile
    } else if s.contains("fir") {
        FloorMaterial::FirHardwood
    } else {
        FloorMaterial::OakHardwood
    }
}

/// Subtract open intervals `cuts` from `[a0, a1]`, keeping pieces at least `min_len` long.
fn subtract_intervals(a0: f64, a1: f64, cuts: &[(f64, f64)], min_len: f64) -> Vec<(f64, f64)> {
    let mut segs = vec![(a0, a1)];
    for &(c0, c1) in cuts {
        let (lo, hi) = (c0.min(c1), c0.max(c1));
        let mut next = Vec::with_capacity(segs.len() + 1);
        for (s0, s1) in segs {
            if hi <= s0 || lo >= s1 {
                next.push((s0, s1));
            } else {
                if lo > s0 + min_len {
                    next.push((s0, lo));
                }
                if hi < s1 - min_len {
                    next.push((hi, s1));
                }
            }
        }
        segs = next;
    }
    segs.into_iter().filter(|(s0, s1)| s1 - s0 >= min_len).collect()
}

/// `planned`'s interior from a template, or None (the open plan then).
pub fn plan_interior(planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], building: u32) -> Option<Interior> {
    fit(planned, door, floor, ring, building).ok()
}

/// Why a house keeps the open plan (diagnostics and tests), or None when a template fits.
pub fn open_plan_reason(planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], building: u32) -> Option<String> {
    fit(planned, door, floor, ring, building).err()
}

fn fit(planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], building: u32) -> Result<Interior, String> {
    let (ys, _) = storey_floors(&planned.plan, door, floor);
    let ring_s = |p: [f64; 2]| (p[0] - door.basis.origin[0]) * door.basis.u[0] + (p[1] - door.basis.origin[1]) * door.basis.u[1];
    let ring_w = |p: [f64; 2]| (p[0] - door.basis.origin[0]) * door.basis.n[0] + (p[1] - door.basis.origin[1]) * door.basis.n[1];
    let asked: Vec<&'static HousePlan> = eo_kit::house_plans::asked_plan()
        .map_or_else(Vec::new, |id| eo_kit::house_plans::asked_plans(eo_kit::house_plans::all(), &id, ys.len()));
    let boxed_in = inner_box(ring, &ring_s, &ring_w);
    if asked.is_empty() && boxed_in.is_none() {
        return Err("no inner box in the outline".to_string());
    }
    let seed = eo_kit::rng::hash_seed(&format!("house-plan {building}"));
    let archetype = planned.classified.archetype;
    let prefer_tunnel = if archetype == "stucco-row" && ys.len() == 2 {
        let has_tunnel_shell = eo_kit::doors::entry_gate(&planned.plan).is_some()
            || planned.plan.parts.iter().any(|p| p.kind == "gate-picket" || p.meta.get("gate_aperture").is_some())
            || door.recess_depth() >= 4.9;
        let is_featured = planned.classified.record_id == "sf-building-ds91422" && has_tunnel_shell;
        Some(is_featured || has_tunnel_shell)
    } else {
        None
    };
    let mut tried = boxed_in.map_or_else(Vec::new, |(smin, smax, wrear)| {
        eo_kit::house_plans::candidates_for(eo_kit::house_plans::all(), archetype, ys.len(), smax - smin, -wrear, seed, prefer_tunnel)
    });
    tried.retain(|p| !asked.iter().any(|a| a.id == p.id));
    tried.splice(0..0, asked);
    // each plan only at the street door it asks for
    let this_door = |d: Option<FrontDoor>| d.map(|d| d.aperture == door.aperture && d.edge == door.edge);
    let at_front = this_door(eo_kit::doors::front_door(&planned.plan)).unwrap_or(true);
    let at_shop = this_door(crate::shopfront_door::walk_in_door(planned).or_else(|| crate::shopfront_door::shopfront_door(&planned.plan))).unwrap_or(false);
    let way = |p: &HousePlan| match p.entry_door() {
        EntryDoor::Front => at_front,
        EntryDoor::Shop => at_shop,
    };
    tried.retain(|p| way(p) && p.goes_into(archetype, &planned.classified.record_id));
    if tried.is_empty() {
        return Err(format!("no {archetype} template of {} storeys", ys.len()));
    }
    let mut why = vec![];
    for hp in tried {
        match fit_template(hp, planned, door, floor, ring, seed) {
            Ok(inner) => return Ok(inner),
            Err(e) => why.push(e),
        }
    }
    Err(why.join("; "))
}

/// `hp` fitted to a planned building with its front door, or why it does not fit.
pub fn fit_template(hp: &'static HousePlan, planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], seed: u32) -> Result<Interior, String> {
    let mut inner = fit_rooms(hp, planned, door, floor, ring, seed)?;
    open_doorway_front(&mut inner.walls, &planned.plan, door);
    // (a `fixed` plan closes itself: its own shell and test)
    if !hp.fixed {
        let skins = party_skins(&inner.rooms, &planned.plan, door);
        inner.walls.extend(skins);
        let lines = lot_sides(&inner.rooms, &planned.plan, door, ring);
        inner.walls.extend(lines);
    }
    Ok(inner)
}

/// No wall of the rooms stands before a door's transom: behind the facade's line but before a
/// recessed shop door, it ran across the porch, and the street saw its plaster through nothing.
fn open_doorway_front(walls: &mut Vec<BasisBox>, plan: &eo_kit::elevation::Plan, door: &FrontDoor) {
    let (a, b) = (door.s0 - 0.09, door.s1 + 0.09);
    let transom = plan.parts.iter().filter(|p| p.kind == "transom-glass" && p.is_box() && p.basis.origin == door.basis.origin && p.basis.u == door.basis.u && p.s1 > door.s0 && p.s0 < door.s1 && p.y0 < door.y1 + 0.5);
    let Some(head) = transom.map(|p| p.y1 + 0.08).reduce(f64::max) else { return };
    let mut pieces = vec![];
    walls.retain(|w| {
        let before = w.basis.origin == door.basis.origin && w.basis.u == door.basis.u && (w.w0 > door.w1 + 0.02 || w.y1 - w.y0 < 0.1 && w.w1 > door.w1 + 0.1) && w.s1 > a && w.s0 < b && w.y0 < head;
        if before {
            if w.s0 < a {
                pieces.push(BasisBox { s1: a, ..*w });
            }
            if w.s1 > b {
                pieces.push(BasisBox { s0: b, ..*w });
            }
            if w.y1 > head {
                pieces.push(BasisBox { s0: w.s0.max(a), s1: w.s1.min(b), y0: head, ..*w });
            }
        }
        !before
    });
    walls.extend(pieces);
}

/// The party walls of the rooms: a row house's sides are the neighbours' and its kit draws
/// nothing there, so a room's outermost side was open to the street past every reveal (rays,
/// daylight and the eye at a window's edge). A thin wall just outside each outermost room
/// side, from under its floor to over its ceiling, to the front face where the room is at the
/// front; none where the house has glass there.
fn party_skins(rooms: &[crate::enterable::PlanRoom], plan: &eo_kit::elevation::Plan, door: &FrontDoor) -> Vec<BasisBox> {
    const THICK: f64 = 0.04;
    let bs = door.basis;
    let glass: Vec<([f64; 2], [f64; 2], [f64; 2])> = plan.parts.iter().filter(|p| p.kind.contains("glass")).map(|p| {
        let points: Vec<(f64, f64)> = match &p.shape {
            eo_kit::elevation::Shape::Prism(q) => q.iter().map(|q| (q.x, q.z)).collect(),
            _ => vec![p.basis.at(p.s0, p.w0), p.basis.at(p.s1, p.w1), p.basis.at(p.s0, p.w1), p.basis.at(p.s1, p.w0)],
        };
        let along = |axis: [f64; 2]| points.iter().map(|&(x, z)| (x - bs.origin[0]) * axis[0] + (z - bs.origin[1]) * axis[1]).fold([f64::MAX, f64::MIN], |m, v| [m[0].min(v), m[1].max(v)]);
        (along(bs.u), along(bs.n), [p.y0, p.y1])
    }).collect();
    let mut out = vec![];
    for room in rooms {
        let [s0, s1, w0, w1] = room.rect;
        let level = || rooms.iter().filter(|r| r.storey == room.storey);
        let least = level().map(|r| r.rect[0]).fold(f64::MAX, f64::min);
        let most = level().map(|r| r.rect[1]).fold(f64::MIN, f64::max);
        let front = if w1 > -0.45 { -0.02 } else { w1 };
        let (y0, y1) = (room.floor_y - 0.3, room.ceiling_y + 0.3);
        for (at_edge, a, b) in [(s0 - least < 0.05, s0 - THICK, s0), (most - s1 < 0.05, s1, s1 + THICK)] {
            let glazed = glass.iter().any(|(s, w, y)| s[1] > a - 0.1 && s[0] < b + 0.1 && w[1] > w0 && w[0] < front && y[1] > room.floor_y && y[0] < room.ceiling_y);
            if at_edge && !glazed {
                out.push(BasisBox { basis: bs, s0: a, s1: b, y0, y1, w0, w1: front });
            }
        }
    }
    out
}

/// The party walls on the lot's own lines, and the ground under the front: where a front stands
/// oblique to the street door, the wedge between the front rooms and the facade had neither.
/// A side line with glass on it (a detached house's side window) gets none.
fn lot_sides(rooms: &[crate::enterable::PlanRoom], plan: &eo_kit::elevation::Plan, door: &FrontDoor, ring: &[[f64; 2]]) -> Vec<BasisBox> {
    const THICK: f64 = 0.03;
    let bs = door.basis;
    let Some(ground) = rooms.iter().filter(|r| r.storey == 0).map(|r| r.floor_y).reduce(f64::min) else { return vec![] };
    let top = rooms.iter().map(|r| r.ceiling_y).fold(ground, f64::max);
    let inward = |mid: [f64; 2], n: [f64; 2]| {
        let c = ring.iter().fold([0.0; 2], |a, p| [a[0] + p[0] / ring.len() as f64, a[1] + p[1] / ring.len() as f64]);
        if (c[0] - mid[0]) * n[0] + (c[1] - mid[1]) * n[1] >= 0.0 { 1.0 } else { -1.0 }
    };
    // the share of a line a..b in the entry recess, from the leaf out to the street
    let in_recess = |a: [f64; 2], b: [f64; 2]| -> Option<(f64, f64)> {
        let along = |p: [f64; 2], v: [f64; 2]| (p[0] - bs.origin[0]) * v[0] + (p[1] - bs.origin[1]) * v[1];
        let (sa, sb, wa, wb) = (along(a, bs.u), along(b, bs.u), along(a, bs.n), along(b, bs.n));
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        for (from, to) in [(sa - door.recess_s0, sb - door.recess_s0), (door.recess_s1 - sa, door.recess_s1 - sb), (wa - door.w0, wb - door.w0)] {
            match (from >= 0.0, to >= 0.0) {
                (true, true) => {}
                (false, false) => return None,
                (false, true) => t0 = t0.max(from / (from - to)),
                (true, false) => t1 = t1.min(from / (from - to)),
            }
        }
        (t1 > t0).then_some((t0, t1))
    };
    let over_recess = rooms.iter().map(|r| r.floor_y).filter(|y| *y > door.y0 + 1.0).fold(f64::MAX, f64::min);
    let mut out = vec![];
    for (i, &a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        if len < 0.3 {
            continue;
        }
        let u = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        // the lot's sides run from the street back
        if (u[0] * bs.n[0] + u[1] * bs.n[1]).abs() < 0.8 {
            continue;
        }
        let n = [-u[1], u[0]];
        let side = inward([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0], n);
        let glazed = plan.parts.iter().filter(|p| p.kind.contains("glass") && p.y1 > ground && p.y0 < top).any(|p| {
            let (x, z) = p.basis.at((p.s0 + p.s1) / 2.0, (p.w0 + p.w1) / 2.0);
            let (along, off) = ((x - a[0]) * u[0] + (z - a[1]) * u[1], (x - a[0]) * n[0] + (z - a[1]) * n[1]);
            along > 0.0 && along < len && off.abs() < 0.2
        });
        if !glazed {
            let basis = eo_kit::frame::Basis { origin: a, u, n };
            let (w0, w1) = if side > 0.0 { (0.0, THICK) } else { (-THICK, 0.0) };
            let mut wall = |s0: f64, s1: f64, y0: f64| {
                if s1 - s0 > 0.01 && y0 < top {
                    out.push(BasisBox { basis, s0, s1, y0, y1: top + 0.3, w0, w1 });
                }
            };
            // a lot that steps back beside its door has a side line down the middle of the
            // recess: the way in stays open, and the wall stands on the storey over it
            match in_recess(a, b) {
                Some((t0, t1)) => {
                    wall(0.0, t0 * len, ground - 0.3);
                    wall(t0 * len, t1 * len, over_recess);
                    wall(t1 * len, len, ground - 0.3);
                }
                None => wall(0.0, len, ground - 0.3),
            }
        }
    }
    // the slab under the front rooms, on to the front of the lot
    let front = ring.iter().map(|p| (p[0] - bs.origin[0]) * bs.n[0] + (p[1] - bs.origin[1]) * bs.n[1]).fold(0.0, f64::max);
    for r in rooms.iter().filter(|r| r.storey == 0 && r.rect[3] > -0.45) {
        out.push(BasisBox { basis: bs, s0: r.rect[0], s1: r.rect[1], y0: ground - 0.3, y1: ground - 0.02, w0: r.rect[3] - 0.05, w1: front });
    }
    out
}

fn fit_rooms(hp: &'static HousePlan, planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], seed: u32) -> Result<Interior, String> {
    let plan = &planned.plan;
    let bs = door.basis;
    let s_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.u[0] + (p[1] - bs.origin[1]) * bs.u[1];
    let w_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.n[0] + (p[1] - bs.origin[1]) * bs.n[1];
    let (mut ys, entry) = storey_floors(plan, door, floor);
    let house_storeys = ys.len();
    if hp.fixed {
        // the storeys over it are not the plan's
        ys.truncate(hp.levels.len());
    }
    let (pw, pd) = (hp.front_width_m, hp.depth_m);
    let (rs0, rs1) = (door.recess_s0, door.recess_s1);
    let w_leaf = (door.w0 + door.w1) / 2.0;
    let (across, back, mirror, fixed) = if hp.fixed {
        let fit = fixed_fit(hp, planned, door, floor, ring)
            .map_err(|m| format!("{}: {}", hp.id, m.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")))?;
        // unit slopes: a shift along the front, and depth as drafted
        let across = Knots::new(vec![(0.0, fit.shift), (pw, fit.shift + pw)]).ok_or_else(|| format!("{}: no width", hp.id))?;
        let back = Knots::new(vec![(0.0, 0.0), (pd, -pd)]).ok_or_else(|| format!("{}: no depth", hp.id))?;
        (across, back, fit.mirror, Some(fit))
    } else {
        let (smin, smax, wrear) = inner_box(ring, &|p| s_of(p), &|p| w_of(p)).ok_or_else(|| format!("{}: no inner box in the outline", hp.id))?;
        let (xc0, xc1, y_leaf) = entry_column(hp, entry).ok_or_else(|| format!("{}: no entry column on level {entry}", hp.id))?;
        // A tunnel-entry template (where upper L1 living spans over the street-front vestibule ahead of
        // the stair lightwell) requires an exterior shell whose steps actually start behind a flat
        // vestibule; fitting it onto an open sidewalk stair would place the L1 floor across the risers.
        if tunnel_void_front_y(hp, entry).is_some() {
            let first_step_w = door.steps.iter().map(|st| st.w1).fold(f64::NEG_INFINITY, f64::max);
            if first_step_w > -1.2 {
                return Err(format!("{}: tunnel plan needs flat vestibule before first step (w1={first_step_w:.2})", hp.id));
            }
        }
        // the template mirrored so its entry column is on the door's side of the house
        let mirror = ((xc0 + xc1) / 2.0 > pw / 2.0) != ((rs0 + rs1) / 2.0 > (smin + smax) / 2.0);
        let (c0, c1) = if mirror { (pw - xc1, pw - xc0) } else { (xc0, xc1) };
        // a column against a party wall: the template's outer wall band beside it goes where the
        // recess's own cheek stands, wherever the outline's inner box ends
        let smin = if c0 < 0.5 { smin.min(rs0 - c0) } else { smin };
        let smax = if pw - c1 < 0.5 { smax.max(rs1 + (pw - c1)) } else { smax };
        let across = Knots::new(vec![(0.0, smin), (c0, rs0), (c1, rs1), (pw, smax)])
            .ok_or_else(|| format!("{}: across, column {c0:.2}..{c1:.2} of {pw:.1} onto recess {:.2}..{:.2} of {smin:.2}..{smax:.2}", hp.id, rs0, rs1))?;
        let back = if y_leaf > 1.0 && w_leaf < -0.5 {
            Knots::new(vec![(0.0, 0.0), (y_leaf, w_leaf), (pd, wrear)])
        } else {
            Knots::new(vec![(0.0, 0.0), (pd, wrear)])
        }
        .ok_or_else(|| format!("{}: back, entry {y_leaf:.2} of {pd:.1} onto leaf {w_leaf:.2} of {wrear:.2}", hp.id))?;
        (across, back, mirror, None)
    };
    let mx = |x: f64| if mirror { pw - x } else { x };
    // plan rect (x0, y0, x1, y1) -> basis (s0, s1, w0, w1)
    let to_basis = |r: [f64; 4]| -> [f64; 4] {
        let (sa, sb) = (across.at(mx(r[0])), across.at(mx(r[2])));
        let (wa, wb) = (back.at(r[1]), back.at(r[3]));
        [sa.min(sb), sa.max(sb), wa.min(wb), wa.max(wb)]
    };
    let inside = |s: f64, w: f64| {
        let (x, z) = bs.at(s, w);
        eo_player_free_point_in_ring([x, z], ring)
    };
    let w_void_front = tunnel_void_front_y(hp, entry).filter(|_| !hp.fixed).map(|y_vf| back.at(y_vf));
    let recess_l0 = [rs0 - CHEEK_M, rs1 + CHEEK_M, w_leaf, 1.0];
    let recess_upper = [rs0 - CHEEK_M, rs1 + CHEEK_M, w_leaf, w_void_front.unwrap_or(1.0)];
    let recess_at = |y_val: f64| if entry > 0 && y_val >= ys[entry] - 0.10 { recess_upper } else { recess_l0 };
    let head = door.y1 + 0.2;
    let roof_underside_y = plan
        .parts
        .iter()
        .filter(|p| p.kind == "roof-slab")
        .map(|p| p.y0)
        .fold(f64::INFINITY, f64::min);
    let roof_top_y_raw = plan
        .parts
        .iter()
        .filter(|p| p.kind == "roof-slab")
        .map(|p| p.y1)
        .fold(f64::NEG_INFINITY, f64::max);
    let tops: Vec<f64> = (0..ys.len())
        .map(|k| {
            let mut top = ys.get(k + 1).copied().unwrap_or_else(|| ys[k] + plan.storeys.get(k).map_or(2.7, |s| s.height));
            if k + 1 == ys.len() && roof_underside_y.is_finite() && roof_underside_y > ys[k] + 2.20 {
                top = top.min(roof_underside_y - 0.02);
            }
            top
        })
        .collect();
    let roof_top_y = if roof_top_y_raw.is_finite() {
        roof_top_y_raw
    } else {
        tops.last().copied().unwrap_or(floor + 5.8) + 0.30
    };
    let mut out = Interior { template: Some(hp.id.as_str()), ..Default::default() };
    let detail_on = house_interior_detail();
    let is_doelger = eo_kit::house_plans::is_doelger_plan(&hp.id);
    // Locate the ground-floor front garage roller-door opening first so we can keep the
    // garage bay aligned with the real exterior door (no interior partition slicing across it!).
    if detail_on {
        for part in &plan.parts {
            if part.kind != "roller-door" || part.y0 > floor + 1.0 {
                continue;
            }
            let (mut s0, mut s1, mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for &(ps, pw) in &[(part.s0, part.w0), (part.s1, part.w0), (part.s1, part.w1), (part.s0, part.w1)] {
                let (x, z) = part.basis.at(ps, pw);
                let s = s_of([x, z]);
                let w = w_of([x, z]);
                s0 = s0.min(s);
                s1 = s1.max(s);
                w0 = w0.min(w);
                w1 = w1.max(w);
            }
            if s1.is_finite() && (s1 - s0) > 1.8 {
                out.garage_opening = Some(BasisBox { basis: bs, s0, s1, y0: floor, y1: part.y1, w0, w1 });
                break;
            }
        }
    }
    // If storey 0 has a front garage + adjacent front storage room separated by a partition that
    // falls across or within 0.45 m of the real exterior garage opening, merge storage into one
    // unified open Sunset concrete garage bay (eliminating any wall/oak floor slicing the opening).
    let merged_garage: Option<(String, String, [f64; 4])> = if detail_on
        && !is_doelger
        && !hp.fixed
        && let Some(go) = &out.garage_opening
        && let Some(lv0) = hp.levels.first()
    {
        let garage_room = lv0.rooms.iter().find(|r| r.kind == "garage" && !r.is_void());
        garage_room.and_then(|gr| {
            let gr_b = to_basis(gr.rect);
            lv0.rooms.iter().find_map(|st| {
                if st.id == gr.id || st.kind != "storage" || st.is_void() {
                    return None;
                }
                let st_b = to_basis(st.rect);
                // Must sit side-by-side at the front of storey 0 (similar front/rear depth).
                let same_band = (st_b[2] - gr_b[2]).abs() < 0.6 && (st_b[3] - gr_b[3]).abs() < 0.6;
                let seam_s = if st_b[0] >= gr_b[1] - 0.35 && st_b[0] <= gr_b[1] + 0.35 {
                    Some((gr_b[1] + st_b[0]) * 0.5)
                } else if gr_b[0] >= st_b[1] - 0.35 && gr_b[0] <= st_b[1] + 0.35 {
                    Some((st_b[1] + gr_b[0]) * 0.5)
                } else {
                    None
                };
                if same_band && let Some(seam) = seam_s && seam >= go.s0 - 0.45 && seam <= go.s1 + 0.45 {
                    Some((
                        gr.id.clone(),
                        st.id.clone(),
                        [gr_b[0].min(st_b[0]), gr_b[1].max(st_b[1]), gr_b[2].min(st_b[2]), gr_b[3].max(st_b[3])],
                    ))
                } else {
                    None
                }
            })
        })
    } else {
        None
    };
    // (`--house-interior-detail`) Real SF Sunset / Marina row houses open their main living room
    // across the full front bay width beside the entry stair (no dead front coat-closet wall slicing
    // through the center front bay window). When a front `living` room sits beside an adjacent front
    // `storage`/`entry` column (e.g. `coat` + `foyer` on `sunset-classic`), fold that column into
    // one grand full-bay living room while preserving all surrounding walls and doorways cleanly.
    struct MergedLiving {
        living_id: String,
        absorbed: Vec<String>,
        union: [f64; 4],
        seam_s: f64,
        col_s: [f64; 2],
        col_w: [f64; 2],
    }
    let merged_living: Option<MergedLiving> = if detail_on
        && !is_doelger
        && !hp.fixed
        && let Some(lve) = hp.levels.get(entry)
    {
        lve.rooms
            .iter()
            .find(|r| r.kind == "living" && !r.is_void() && to_basis(r.rect)[3] > -1.2)
            .and_then(|lv_r| {
                let lv_b = to_basis(lv_r.rect);
                // Look for an adjacent column on either the high-s or low-s side of `living`.
                for high_side in [true, false] {
                    let seam_edge = if high_side { lv_b[1] } else { lv_b[0] };
                    let mut side_rooms: Vec<(&Room, [f64; 4])> = Vec::new();
                    for cand in lve.rooms.iter().filter(|r| !r.is_void() && r.id != lv_r.id && matches!(r.kind.as_str(), "storage" | "entry")) {
                        let cb = to_basis(cand.rect);
                        let touches_seam = if high_side {
                            (cb[0] - seam_edge).abs() <= 0.35
                        } else {
                            (cb[1] - seam_edge).abs() <= 0.35
                        };
                        let in_front_band = cb[3] <= lv_b[3] + 0.25 && cb[2] >= lv_b[2] - 0.55;
                        let reasonable_w = (cb[1] - cb[0]) >= 0.65 && (cb[1] - cb[0]) <= 2.40;
                        if touches_seam && in_front_band && reasonable_w {
                            side_rooms.push((cand, cb));
                        }
                    }
                    if side_rooms.is_empty() {
                        continue;
                    }
                    let has_front_storage = side_rooms.iter().any(|(r, cb)| r.kind == "storage" && cb[3] >= lv_b[3] - 0.35);
                    if !has_front_storage {
                        continue;
                    }
                    let col_s0 = side_rooms.iter().map(|(_, b)| b[0]).fold(f64::INFINITY, f64::min);
                    let col_s1 = side_rooms.iter().map(|(_, b)| b[1]).fold(f64::NEG_INFINITY, f64::max);
                    let col_w0 = side_rooms.iter().map(|(_, b)| b[2]).fold(f64::INFINITY, f64::min);
                    let col_w1 = side_rooms.iter().map(|(_, b)| b[3]).fold(f64::NEG_INFINITY, f64::max);
                    // Side rooms must share the same column width and span from the front wall back to living's rear.
                    let aligned_col = side_rooms.iter().all(|(_, b)| (b[0] - col_s0).abs() < 0.25 && (b[1] - col_s1).abs() < 0.25);
                    let spans_band = col_w1 >= lv_b[3] - 0.35 && col_w0 <= lv_b[2] + 0.55;
                    let absorbed: Vec<String> = side_rooms.iter().map(|(r, _)| r.id.clone()).collect();
                    let linked = lve.doors.iter().any(|d| {
                        (d.from == lv_r.id && absorbed.iter().any(|a| a == &d.to))
                            || (d.to == lv_r.id && absorbed.iter().any(|a| a == &d.from))
                    });
                    if aligned_col && spans_band && linked {
                        let seam_s = if high_side { (lv_b[1] + col_s0) * 0.5 } else { (col_s1 + lv_b[0]) * 0.5 };
                        let union = [lv_b[0].min(col_s0), lv_b[1].max(col_s1), lv_b[2], lv_b[3]];
                        return Some(MergedLiving {
                            living_id: lv_r.id.clone(),
                            absorbed,
                            union,
                            seam_s,
                            col_s: [col_s0, col_s1],
                            col_w: [col_w0, col_w1],
                        });
                    }
                }
                None
            })
    } else {
        None
    };
    let finish = (!hp.finishes.is_empty()).then(|| &hp.finishes[(seed >> 8) as usize % hp.finishes.len()]);
    out.wall_rgb = finish
        .and_then(|f| f.by_kind.get("living").or_else(|| f.by_kind.values().next()))
        .and_then(|k| k.wall_color_srgb.as_deref())
        .and_then(hex_rgb)
        .unwrap_or(DEFAULT_WALL_RGB);
    let boxed = |r: [f64; 4], y0: f64, y1: f64| BasisBox { basis: bs, s0: r[0], s1: r[1], y0, y1, w0: r[2], w1: r[3] };
    // a box less the recess where the recess stands (below its head)
    let less_recess = |r: [f64; 4], y: f64| -> Vec<[f64; 4]> {
        let rec = recess_at(y);
        if y >= head || r[1] <= rec[0] || r[0] >= rec[1] || r[3] <= rec[2] || r[2] >= rec[3] {
            return vec![r];
        }
        let mut parts = vec![];
        if r[0] < rec[0] {
            parts.push([r[0], rec[0], r[2], r[3]]);
        }
        if r[1] > rec[1] {
            parts.push([rec[1], r[1], r[2], r[3]]);
        }
        let (a, b) = (r[0].max(rec[0]), r[1].min(rec[1]));
        if r[2] < rec[2] {
            parts.push([a, b, r[2], rec[2]]);
        }
        if r[3] > rec[3] {
            parts.push([a, b, rec[3], r[3]]);
        }
        parts
    };
    let centre_in = |r: [f64; 4]| inside((r[0] + r[1]) / 2.0, (r[2] + r[3]) / 2.0);
    // (`--doelger-blueprint`) If `stucco_row.rs` cut a recessed garage-side vestibule door in the
    // tunnel cheek wall (`kind == "vestibule-door"`), snap the template's `tunnel_vestibule <-> garage`
    // doorway onto that exact opening so the interactive closed door leaf & trim sit 100% flush.
    let vestibule_door_box: Option<[f64; 6]> = plan
        .parts
        .iter()
        .find(|p| !hp.fixed && p.kind == "vestibule-door" && p.is_box())
        .and_then(|part| {
            let (mut s0, mut s1, mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for &(ps, pw) in &[(part.s0, part.w0), (part.s1, part.w0), (part.s1, part.w1), (part.s0, part.w1)] {
                let (x, z) = part.basis.at(ps, pw);
                s0 = s0.min(s_of([x, z]));
                s1 = s1.max(s_of([x, z]));
                w0 = w0.min(w_of([x, z]));
                w1 = w1.max(w_of([x, z]));
            }
            (s1.is_finite() && w1.is_finite() && w1 - w0 >= 0.55).then_some([s0, s1, w0, w1, part.y0, part.y1])
        });
    // a doorway in the basis at its real width (the fit may squeeze a wall, never a door below
    // its drafted width): (s0, s1, w0, w1) through its wall, its middle, and whether it is passed along s
    let opening = |d: &eo_kit::house_plans::Door| -> ([f64; 4], [f64; 2], bool) {
        let along_s = d.axis == "x";
        if along_s
            && (d.from == "tunnel_vestibule" || d.to == "tunnel_vestibule")
            && let Some([vs0, vs1, vw0, vw1, _, _]) = vestibule_door_box
        {
            let s_mid = (vs0 + vs1) * 0.5;
            let w_lo = vw0 - 0.03;
            let w_hi = vw1 + 0.03;
            let w_mid = (w_lo + w_hi) * 0.5;
            return ([s_mid - 0.06 - DOOR_CUT_M, s_mid + 0.06 + DOOR_CUT_M, w_lo, w_hi], [s_mid, w_mid], true);
        }
        let c = [across.at(mx(d.at[0])), back.at(d.at[1])];
        let (f0, f1) = (d.wall_faces_m[0].min(d.wall_faces_m[1]), d.wall_faces_m[0].max(d.wall_faces_m[1]));
        let mid = if along_s { d.at[0] } else { d.at[1] };
        let (f0, f1) = if f1 - f0 < 1e-3 { (mid - 0.08, mid + 0.08) } else { (f0, f1) };
        let half = d.width_m / 2.0;
        if along_s {
            let (a, b) = (across.at(mx(f0)), across.at(mx(f1)));
            let (l0, l1) = (back.at(d.at[1] - half), back.at(d.at[1] + half));
            // Keep hinged single-leaf interior doors at authentic US residential millwork width
            // (0.76–0.86 m = 30"–34"), never stretched by lot scale; wide archways keep planned span.
            let width = if hp.fixed {
                d.width_m
            } else if d.width_m <= 1.15 {
                d.width_m.clamp(0.76, 0.86)
            } else {
                (l1 - l0).abs().max(d.width_m)
            };
            ([a.min(b) - DOOR_CUT_M, a.max(b) + DOOR_CUT_M, c[1] - width / 2.0, c[1] + width / 2.0], c, true)
        } else {
            let (a, b) = (back.at(f0), back.at(f1));
            let (l0, l1) = (across.at(mx(d.at[0] - half)), across.at(mx(d.at[0] + half)));
            let width = if hp.fixed {
                d.width_m
            } else if d.width_m <= 1.15 {
                d.width_m.clamp(0.76, 0.86)
            } else {
                (l1 - l0).abs().max(d.width_m)
            };
            ([c[0] - width / 2.0, c[0] + width / 2.0, a.min(b) - DOOR_CUT_M, a.max(b) + DOOR_CUT_M], c, false)
        }
    };
    let outline_sw: Vec<[f64; 2]> = ring.iter().map(|p| [s_of(*p), w_of(*p)]).collect();
    let drawn_sw: Vec<[f64; 2]> = planned.frame.polygon.iter().map(|p| [p.x, p.z]).map(|p| [s_of(p), w_of(p)]).collect();
    let outlines = [&outline_sw[..], if drawn_sw.len() < 3 { &outline_sw[..] } else { &drawn_sw[..] }];
    out.plan_pose = fixed.as_ref().map(|f| crate::enterable::PlanPose { basis: bs, shift: f.shift, mirror, width: pw, floors: ys.clone() });
    out.panes = fixed.as_ref().map_or_else(Vec::new, |f| {
        let lined = f.panes.iter().filter(|p| p[5] > ys[0] && pane_wall(hp, f, **p).is_some());
        lined.map(|p| boxed([p[0], p[1], p[2], p[3]], p[4], p[5])).collect()
    });
    let doorways = fixed.as_ref().map_or_else(Vec::new, |f| other_doorways(hp, plan, door, f, out.garage_opening.as_ref()));
    // a `fixed` plan's ceiling stands at its own height, not the house storey's
    let ceiling_at = |k: usize| {
        let last = k + 1 == house_storeys;
        let house = if last { tops[k] - 0.02 } else { tops[k] - UNDER_SLAB_M };
        if hp.fixed { house.min(ys[k] + hp.levels[k].height_m - if last { 0.0 } else { UNDER_SLAB_M }) } else { house }
    };
    for (k, &y) in ys.iter().enumerate() {
        // under a floor above, the walls stop beneath its slab (the near pack draws it 0.2 m thick):
        // a wall's top flush with the floor would fight it in depth
        let top = if k + 1 < house_storeys { tops[k] - UNDER_SLAB_M } else { tops[k] };
        let lv = &hp.levels[k];
        let holes: Vec<[f64; 4]> = lv.doors.iter().map(|d| opening(d).0).collect();
        let mut wall_holes = holes.clone();
        // Interior courtyard / lightwell windows (`Level.windows` facing an interior open-sky room
        // such as `center_patio` or `entry_void`): cut the full-height partition and replace with
        // floor-to-sill apron, head-to-ceiling header, transparent glass (`out.windows`), and
        // divided-light painted wood sash mullions.
        let mut interior_win_pieces: Vec<([f64; 4], f64, f64, bool)> = Vec::new();
        for wd in &lv.windows {
            let Some(faces) = wd.faces.as_deref().filter(|f| *f != "outside") else { continue };
            let Some(&at0) = wd.at.first() else { continue };
            if wd.width_m <= 0.25 {
                continue;
            }
            let along_s = wd.wall == "left" || wd.wall == "right";
            let (f0, f1) = if wd.wall_faces_m[1] > wd.wall_faces_m[0] + 1e-3 {
                (wd.wall_faces_m[0], wd.wall_faces_m[1])
            } else {
                let rm = lv.rooms.iter().find(|r| r.id == wd.room);
                let fm = lv.rooms.iter().find(|r| r.id == faces);
                match (rm, fm) {
                    (Some(r), Some(f)) => match wd.wall.as_str() {
                        "left" => (f.rect[2].min(r.rect[0]), r.rect[0].max(f.rect[2])),
                        "right" => (r.rect[2].min(f.rect[0]), f.rect[0].max(r.rect[2])),
                        "front" => (f.rect[3].min(r.rect[1]), r.rect[1].max(f.rect[3])),
                        "back" => (r.rect[3].min(f.rect[1]), f.rect[1].max(r.rect[3])),
                        _ => continue,
                    },
                    _ => continue,
                }
            };
            let half = wd.width_m * 0.5;
            let (win_rect, cut_rect) = if along_s {
                let (sa, sb) = (across.at(mx(f0)), across.at(mx(f1)));
                let (wa, wb) = (back.at(at0 - half), back.at(at0 + half));
                let wr = [sa.min(sb), sa.max(sb), wa.min(wb), wa.max(wb)];
                (wr, [wr[0] - DOOR_CUT_M, wr[1] + DOOR_CUT_M, wr[2], wr[3]])
            } else {
                let (wa, wb) = (back.at(f0), back.at(f1));
                let (sa, sb) = (across.at(mx(at0 - half)), across.at(mx(at0 + half)));
                let wr = [sa.min(sb), sa.max(sb), wa.min(wb), wa.max(wb)];
                (wr, [wr[0], wr[1], wr[2] - DOOR_CUT_M, wr[3] + DOOR_CUT_M])
            };
            let wy0 = (y + wd.sill_m).clamp(y + 0.05, top - 0.50);
            let wy1 = (y + wd.head_m).clamp(wy0 + 0.30, top - 0.06);
            wall_holes.push(cut_rect);
            interior_win_pieces.push((win_rect, wy0, wy1, along_s));
        }
        if k == entry
            && let Some(ml) = &merged_living
        {
            // Cut away the dividing wall between `living` and the merged front `coat`/`foyer`
            // column (even when the rasterized partition continues past `living` into `dining`/`linen`),
            // plus any internal partition inside the absorbed column (e.g. `coat <-> foyer`).
            wall_holes.push([ml.seam_s - 0.16, ml.seam_s + 0.16, ml.union[2] - 0.04, ml.union[3] + 0.08]);
            wall_holes.push([ml.col_s[0] - 0.06, ml.col_s[1] + 0.06, ml.col_w[0] + 0.10, ml.col_w[1] - 0.10]);
        }
        for &r in partitions_cached(hp, k).iter() {
            for b in less_recess(to_basis(r), y) {
                let mut pieces = vec![b];
                for h in &wall_holes {
                    pieces = pieces.into_iter().flat_map(|p| minus(p, *h)).collect();
                }
                for b in pieces {
                    if k == 0
                        && let Some((_, _, union)) = &merged_garage
                        && b[0] > union[0] + 0.08
                        && b[1] < union[1] - 0.08
                        && b[2] > union[2] - 0.20
                        && b[3] < union[3] + 0.20
                    {
                        continue;
                    }
                    if (b[1] - b[0]).min(b[3] - b[2]) > 0.02 && (b[1] - b[0]).max(b[3] - b[2]) > 0.08 && centre_in(b) {
                        out.walls.push(boxed(b, y - 0.02, top));
                    }
                }
            }
        }
        if let Some(fit) = &fixed {
            for b in outer_walls(hp, k, fit, &doorways, outlines, plan.envelope.wall_thickness, door, y - 0.02, top, ceiling_at(k)) {
                out.walls.push(boxed([b[0], b[1], b[2], b[3]], b[4], b[5]));
            }
        }
        let detail = house_interior_detail();
        let ceil_y = ceiling_at(k);
        let default_ceil_rgb = 0xfaf4e8;
        let default_trim_rgb = 0xf5ecdd;
        // Re-emit interior courtyard window aprons, headers, transparent glass apertures & wood sash trim.
        for &(wr, wy0, wy1, along_s) in &interior_win_pieces {
            for piece in less_recess(wr, y) {
                if !centre_in(piece) {
                    continue;
                }
                if wy0 > y + 0.02 {
                    out.walls.push(boxed(piece, y - 0.02, wy0));
                }
                if wy1 + 0.02 < top {
                    out.walls.push(boxed(piece, wy1, top));
                }
                if detail {
                    out.windows.push(boxed(piece, wy0, wy1));
                    let fw = 0.052;
                    let mid_y = wy0 + (wy1 - wy0) * 0.52;
                    let (span, sill_box, head_box, meet_box, jamb_a, jamb_b, mullion_opt) = if along_s {
                        let sp = piece[3] - piece[2];
                        let s0 = piece[0] - 0.015;
                        let s1 = piece[1] + 0.015;
                        let wm = (piece[2] + piece[3]) * 0.5;
                        (
                            sp,
                            [s0 - 0.02, s1 + 0.02, piece[2], piece[3]],
                            [s0, s1, piece[2], piece[3]],
                            [piece[0] + 0.01, piece[1] - 0.01, piece[2] + fw, piece[3] - fw],
                            [s0, s1, piece[2], piece[2] + fw],
                            [s0, s1, piece[3] - fw, piece[3]],
                            (sp >= 0.95).then_some([piece[0] + 0.01, piece[1] - 0.01, wm - 0.018, wm + 0.018]),
                        )
                    } else {
                        let sp = piece[1] - piece[0];
                        let w0 = piece[2] - 0.015;
                        let w1 = piece[3] + 0.015;
                        let sm = (piece[0] + piece[1]) * 0.5;
                        (
                            sp,
                            [piece[0], piece[1], w0 - 0.02, w1 + 0.02],
                            [piece[0], piece[1], w0, w1],
                            [piece[0] + fw, piece[1] - fw, piece[2] + 0.01, piece[3] - 0.01],
                            [piece[0], piece[0] + fw, w0, w1],
                            [piece[1] - fw, piece[1], w0, w1],
                            (sp >= 0.95).then_some([sm - 0.018, sm + 0.018, piece[2] + 0.01, piece[3] - 0.01]),
                        )
                    };
                    let _ = span;
                    out.trim_boxes.push(ColoredBox { bx: boxed(sill_box, wy0 - 0.025, wy0 + 0.028), rgb: default_trim_rgb });
                    out.trim_boxes.push(ColoredBox { bx: boxed(head_box, wy1 - fw, wy1 + 0.015), rgb: default_trim_rgb });
                    out.trim_boxes.push(ColoredBox { bx: boxed(jamb_a, wy0, wy1), rgb: default_trim_rgb });
                    out.trim_boxes.push(ColoredBox { bx: boxed(jamb_b, wy0, wy1), rgb: default_trim_rgb });
                    out.trim_boxes.push(ColoredBox { bx: boxed(meet_box, mid_y - 0.018, mid_y + 0.018), rgb: default_trim_rgb });
                    if let Some(mb) = mullion_opt {
                        out.trim_boxes.push(ColoredBox { bx: boxed(mb, wy0 + fw, wy1 - fw), rgb: default_trim_rgb });
                    }
                }
            }
        }
        for r in lv.rooms.iter().filter(|r| !r.is_void()) {
            if k == 0 && merged_garage.as_ref().is_some_and(|(_, st_id, _)| r.id == *st_id) {
                continue;
            }
            if k == entry && merged_living.as_ref().is_some_and(|ml| ml.absorbed.iter().any(|a| a == &r.id)) {
                continue;
            }
            let rects: Vec<[f64; 4]> = if k == 0 && let Some((gr_id, _, union)) = &merged_garage && r.id == *gr_id {
                vec![*union]
            } else if k == entry && let Some(ml) = &merged_living && r.id == ml.living_id {
                vec![ml.union]
            } else {
                r.all_rects().map(to_basis).collect()
            };
            let kf = finish.and_then(|f| f.by_kind.get(&r.kind));
            let floor_mat = classify_floor(kf.and_then(|f| f.floor.as_deref()), &r.kind, hp.fixed);
            let wall_rgb = kf.and_then(|f| f.wall_color_srgb.as_deref()).and_then(hex_rgb).unwrap_or(out.wall_rgb);
            let ceiling_rgb = kf.and_then(|f| f.ceiling_color_srgb.as_deref()).and_then(hex_rgb).unwrap_or(default_ceil_rgb);
            let trim_rgb = kf.and_then(|f| f.base_trim_color_srgb.as_deref()).and_then(hex_rgb).unwrap_or(default_trim_rgb);
            let trim_height_m = kf.and_then(|f| f.base_trim_height_m).unwrap_or(if matches!(r.kind.as_str(), "garage" | "utility" | "stair" | "patio") { 0.0 } else { 0.095 });
            let rec_k = recess_at(y);
            for (ri, &rect) in rects.iter().enumerate() {
                let porch = rect[0] >= rec_k[0] - 0.05 && rect[1] <= rec_k[1] + 0.05 && rect[2] >= rec_k[2] - 0.05 && rect[3] <= rec_k[3] + 0.05 && y < head;
                let src_rect = if ri == 0 { r.rect } else { r.extra_rects[ri - 1] };
                if !porch && matches!(r.kind.as_str(), "hall" | "stair" | "landing") && (rect[1] - rect[0]).min(rect[3] - rect[2]) < MIN_CLEAR_M.min((src_rect[2] - src_rect[0]).min(src_rect[3] - src_rect[1]) - 0.01) {
                    return Err(format!("{}: L{k} {} {} squeezed to {:.2} m", hp.id, r.kind, r.id, (rect[1] - rect[0]).min(rect[3] - rect[2])));
                }
                let room_id = if ri == 0 { r.id.clone() } else { format!("{}_wing_{ri}", r.id) };
                let room_rec = PlanRoom {
                    storey: k,
                    id: room_id,
                    kind: r.kind.clone(),
                    rect,
                    floor_y: y,
                    ceiling_y: ceil_y,
                    floor_mat,
                    wall_rgb,
                    ceiling_rgb,
                    trim_rgb,
                    trim_height_m,
                };
                // Open internal seam intervals shared with sibling rects of the same multi-rect room.
                let seam_cuts_s = |s_wall: f64| -> Vec<(f64, f64)> {
                    rects
                        .iter()
                        .enumerate()
                        .filter(|&(oj, o)| oj != ri && ((o[0] - s_wall).abs() < 0.06 || (o[1] - s_wall).abs() < 0.06))
                        .map(|(_, o)| (o[2] - 0.02, o[3] + 0.02))
                        .collect()
                };
                let seam_cuts_w = |w_wall: f64| -> Vec<(f64, f64)> {
                    rects
                        .iter()
                        .enumerate()
                        .filter(|&(oj, o)| oj != ri && ((o[2] - w_wall).abs() < 0.06 || (o[3] - w_wall).abs() < 0.06))
                        .map(|(_, o)| (o[0] - 0.02, o[1] + 0.02))
                        .collect()
                };
                if detail && !porch && r.kind != "stair" && !r.is_open_sky() {
                    let area = (rect[1] - rect[0]).max(0.0) * (rect[3] - rect[2]).max(0.0);
                    // Baseboards along the 4 inner walls, clipped cleanly at every doorway opening & L-seam.
                    if trim_height_m > 0.01 {
                        let thick = 0.018;
                        let pad = 0.03;
                        let cuts_on_s = |s_wall: f64| -> Vec<(f64, f64)> {
                            let mut c: Vec<(f64, f64)> = holes.iter().filter(|h| h[0] <= s_wall + 0.16 && h[1] >= s_wall - 0.16).map(|h| (h[2] - pad, h[3] + pad)).collect();
                            c.extend(seam_cuts_s(s_wall));
                            c
                        };
                        let cuts_on_w = |w_wall: f64| -> Vec<(f64, f64)> {
                            let mut c: Vec<(f64, f64)> = holes.iter().filter(|h| h[2] <= w_wall + 0.16 && h[3] >= w_wall - 0.16).map(|h| (h[0] - pad, h[1] + pad)).collect();
                            c.extend(seam_cuts_w(w_wall));
                            c
                        };
                        for (s0, s1, w_lo, w_hi, cuts) in [
                            (rect[0], rect[0] + thick, rect[2], rect[3], cuts_on_s(rect[0])),
                            (rect[1] - thick, rect[1], rect[2], rect[3], cuts_on_s(rect[1])),
                        ] {
                            for (a, b) in subtract_intervals(w_lo, w_hi, &cuts, 0.12) {
                                let bx = [s0, s1, a, b];
                                if less_recess(bx, y).len() == 1 && centre_in(bx) {
                                    out.trim_boxes.push(ColoredBox { bx: boxed(bx, y, y + trim_height_m), rgb: trim_rgb });
                                }
                            }
                        }
                        let merged_rear_step = (k == entry && ri == 0)
                            .then_some(merged_living.as_ref())
                            .flatten()
                            .filter(|ml| ml.living_id == r.id && ml.col_w[0] < rect[2] - 0.04);
                        let mut rear_w_runs: Vec<(f64, f64, f64, f64)> = Vec::new();
                        if let Some(ml) = merged_rear_step {
                            if ml.col_s[0] > rect[0] + 0.12 {
                                rear_w_runs.push((rect[2], rect[2] + thick, rect[0], ml.col_s[0]));
                            }
                            if rect[1] > ml.col_s[1] + 0.12 {
                                rear_w_runs.push((rect[2], rect[2] + thick, ml.col_s[1], rect[1]));
                            }
                            rear_w_runs.push((ml.col_w[0], ml.col_w[0] + thick, ml.col_s[0], ml.col_s[1]));
                        } else {
                            rear_w_runs.push((rect[2], rect[2] + thick, rect[0], rect[1]));
                        }
                        rear_w_runs.push((rect[3] - thick, rect[3], rect[0], rect[1]));
                        for (w0, w1, s_lo, s_hi) in rear_w_runs {
                            let cuts = cuts_on_w(w0);
                            for (a, b) in subtract_intervals(s_lo, s_hi, &cuts, 0.12) {
                                let bx = [a, b, w0, w1];
                                if less_recess(bx, y).len() == 1 && centre_in(bx) {
                                    out.trim_boxes.push(ColoredBox { bx: boxed(bx, y, y + trim_height_m), rgb: trim_rgb });
                                }
                            }
                        }
                    }
                    // 1940s SF deep coved plaster ceiling cornices (`ceiling_cove_m`, +0.14 m curved cove)
                    // or period crown moulding along the ceiling perimeter in habitable rooms.
                    if let Some(cove_raw) = r.ceiling_cove_m
                        && ceil_y - y > 2.2
                    {
                        let cove_drop = cove_raw.clamp(0.06, 0.24);
                        let crown_y = ceil_y - cove_drop;
                        out.coved_rooms.push(CovedRoom { rect, ceiling_y: ceil_y, cove_drop_m: cove_drop, crown_y });
                        // Picture-rail bead at the base of the cove + 4-band concave plaster quarter-round cove.
                        let emit_cove_band = |proj: f64, by0: f64, by1: f64, rgb: u32, trim_boxes: &mut Vec<ColoredBox>| {
                            for (s0, s1, s_wall) in [(rect[0], rect[0] + proj, rect[0]), (rect[1] - proj, rect[1], rect[1])] {
                                for (a, b) in subtract_intervals(rect[2], rect[3], &seam_cuts_s(s_wall), 0.10) {
                                    let bx = [s0, s1, a, b];
                                    if less_recess(bx, by0).len() == 1 && centre_in(bx) {
                                        trim_boxes.push(ColoredBox { bx: boxed(bx, by0, by1), rgb });
                                    }
                                }
                            }
                            for (w0, w1, w_wall) in [(rect[2], rect[2] + proj, rect[2]), (rect[3] - proj, rect[3], rect[3])] {
                                for (a, b) in subtract_intervals(rect[0], rect[1], &seam_cuts_w(w_wall), 0.10) {
                                    let bx = [a, b, w0, w1];
                                    if less_recess(bx, by0).len() == 1 && centre_in(bx) {
                                        trim_boxes.push(ColoredBox { bx: boxed(bx, by0, by1), rgb });
                                    }
                                }
                            }
                        };
                        emit_cove_band(0.022, crown_y - 0.024, crown_y, trim_rgb, &mut out.trim_boxes);
                        let steps = 4usize;
                        for ci in 0..steps {
                            let t0 = ci as f64 / steps as f64;
                            let t1 = (ci + 1) as f64 / steps as f64;
                            let by0 = crown_y + cove_drop * (t0 * std::f64::consts::FRAC_PI_2).sin();
                            let by1 = crown_y + cove_drop * (t1 * std::f64::consts::FRAC_PI_2).sin();
                            let proj = (0.024 + cove_drop * (1.0 - (t1 * std::f64::consts::FRAC_PI_2).cos())).min(cove_drop + 0.02);
                            if by1 > by0 + 0.005 {
                                emit_cove_band(proj, by0, by1, out.wall_rgb, &mut out.trim_boxes);
                            }
                        }
                    } else if matches!(r.kind.as_str(), "living" | "dining" | "bedroom" | "hall" | "entry" | "landing") && ceil_y - y > 2.2 {
                        let ch = 0.062;
                        let cp = 0.030;
                        let merged_rear_step = (k == entry && ri == 0)
                            .then_some(merged_living.as_ref())
                            .flatten()
                            .filter(|ml| ml.living_id == r.id && ml.col_w[0] < rect[2] - 0.04);
                        for (s0, s1, s_wall) in [(rect[0], rect[0] + cp, rect[0]), (rect[1] - cp, rect[1], rect[1])] {
                            for (a, b) in subtract_intervals(rect[2], rect[3], &seam_cuts_s(s_wall), 0.08) {
                                let bx = [s0, s1, a, b];
                                if less_recess(bx, ceil_y - ch).len() == 1 && centre_in(bx) {
                                    out.trim_boxes.push(ColoredBox { bx: boxed(bx, ceil_y - ch, ceil_y), rgb: trim_rgb });
                                }
                            }
                        }
                        let mut w_runs: Vec<(f64, f64, f64, f64, f64)> = vec![(rect[3] - cp, rect[3], rect[0] + cp, rect[1] - cp, rect[3])];
                        if let Some(ml) = merged_rear_step {
                            if ml.col_s[0] > rect[0] + cp + 0.04 {
                                w_runs.push((rect[2], rect[2] + cp, rect[0] + cp, ml.col_s[0], rect[2]));
                            }
                            if rect[1] - cp > ml.col_s[1] + 0.04 {
                                w_runs.push((rect[2], rect[2] + cp, ml.col_s[1], rect[1] - cp, rect[2]));
                            }
                            w_runs.push((ml.col_w[0], ml.col_w[0] + cp, ml.col_s[0], ml.col_s[1], ml.col_w[0]));
                        } else {
                            w_runs.push((rect[2], rect[2] + cp, rect[0] + cp, rect[1] - cp, rect[2]));
                        }
                        for (w0, w1, s_lo, s_hi, w_wall) in w_runs {
                            for (a, b) in subtract_intervals(s_lo, s_hi, &seam_cuts_w(w_wall), 0.08) {
                                let bx = [a, b, w0, w1];
                                if less_recess(bx, ceil_y - ch).len() == 1 && centre_in(bx) {
                                    out.trim_boxes.push(ColoredBox { bx: boxed(bx, ceil_y - ch, ceil_y), rgb: trim_rgb });
                                }
                            }
                        }
                    }
                    // Iconic 1940s SF Split Bath: barrel-vaulted tub alcove + tiled walk-in shower curb.
                    if ri == 0 && (r.id == "bath_main" || (is_doelger && r.kind == "bath" && area >= 2.2)) && ceil_y - y > 2.2 {
                        let span_s = rect[1] - rect[0];
                        let span_w = rect[3] - rect[2];
                        if span_s >= 1.25 && span_w >= 1.50 {
                            let door_low_s = lv.doors.iter().find(|d| d.from == r.id || d.to == r.id).is_some_and(|d| {
                                let (_, dc, _) = opening(d);
                                dc[0] < (rect[0] + rect[1]) * 0.5
                            });
                            let tub_d = 0.80_f64.min(span_w * 0.40);
                            let tub_rect = [rect[0], rect[1], rect[3] - tub_d, rect[3]];
                            let shwr_s = 0.88_f64.min(span_s * 0.52);
                            let shwr_w = 0.88_f64.min((span_w - tub_d - 0.16).max(0.60));
                            let shower_rect = if door_low_s {
                                [rect[1] - shwr_s, rect[1], rect[2], rect[2] + shwr_w]
                            } else {
                                [rect[0], rect[0] + shwr_s, rect[2], rect[2] + shwr_w]
                            };
                            out.bath_vaults.push(BathVault { tub_rect, shower_rect, floor_y: y, ceiling_y: ceil_y });
                            // Curved plaster barrel vault over the 5-ft soaking tub alcove (`0.34 m` arch spring drop).
                            let vault_drop = 0.34_f64.min((ceil_y - y - 2.15).max(0.18));
                            let v_steps = 5usize;
                            let half_span = (tub_rect[1] - tub_rect[0]) * 0.5;
                            for vi in 0..v_steps {
                                let t0 = vi as f64 / v_steps as f64;
                                let t1 = (vi + 1) as f64 / v_steps as f64;
                                let by0 = ceil_y - vault_drop * (1.0 - (t0 * std::f64::consts::FRAC_PI_2).sin());
                                let by1 = ceil_y - vault_drop * (1.0 - (t1 * std::f64::consts::FRAC_PI_2).sin());
                                let inset = half_span * 0.42 * (1.0 - (t1 * std::f64::consts::FRAC_PI_2).cos());
                                if inset > 0.02 && by1 > by0 + 0.005 {
                                    out.trim_boxes.push(ColoredBox {
                                        bx: boxed([tub_rect[0], tub_rect[0] + inset, tub_rect[2], tub_rect[3]], by0, by1),
                                        rgb: out.wall_rgb,
                                    });
                                    out.trim_boxes.push(ColoredBox {
                                        bx: boxed([tub_rect[1] - inset, tub_rect[1], tub_rect[2], tub_rect[3]], by0, by1),
                                        rgb: out.wall_rgb,
                                    });
                                }
                            }
                            // Plaster alcove face arch reveal framing the tub opening.
                            out.trim_boxes.push(ColoredBox {
                                bx: boxed([tub_rect[0], tub_rect[1], tub_rect[2], tub_rect[2] + 0.07], ceil_y - 0.14, ceil_y),
                                rgb: out.wall_rgb,
                            });
                            // Tiled shower curb (`0.12 m` high) + tiled wing partition separating tub & shower.
                            let curb_h = 0.12;
                            let curb_t = 0.085;
                            let open_s = if door_low_s { shower_rect[0] } else { shower_rect[1] - curb_t };
                            out.trim_boxes.push(ColoredBox {
                                bx: boxed([open_s, open_s + curb_t, shower_rect[2], shower_rect[3]], y, y + curb_h),
                                rgb: trim_rgb,
                            });
                            out.trim_boxes.push(ColoredBox {
                                bx: boxed([shower_rect[0], shower_rect[1], shower_rect[3] - curb_t, shower_rect[3]], y, y + curb_h),
                                rgb: trim_rgb,
                            });
                            let wing_y1 = (y + 2.15).min(ceil_y);
                            out.trim_boxes.push(ColoredBox {
                                bx: boxed([shower_rect[0], shower_rect[1], shower_rect[3], shower_rect[3] + 0.085], y, wing_y1),
                                rgb: trim_rgb,
                            });
                        }
                    }
                    // Ceiling luminaires: architectural 2x2 recessed LED cans in spacious Sunset living rooms
                    // (matching real renovated SF Sunset ceilings), single centered luminaire elsewhere.
                    // (a `fixed` plan brings its own fittings)
                    if !hp.fixed && ceiling_light(&r.kind, area, ceil_y - y) {
                        let span_s = rect[1] - rect[0];
                        let span_w = rect[3] - rect[2];
                        if r.kind == "living" && span_s >= 4.2 && span_w >= 4.0 {
                            for fs_u in [0.27, 0.73] {
                                for fw_u in [0.28, 0.72] {
                                    let (fs, fw) = (rect[0] + span_s * fs_u, rect[2] + span_w * fw_u);
                                    if inside(fs, fw) {
                                        let (fx, fz) = bs.at(fs, fw);
                                        out.fixtures.push(CeilingFixture { pos: [fx, ceil_y, fz], radius: 0.11, kind: 0 });
                                    }
                                }
                            }
                        } else {
                            let (ms, mw) = ((rect[0] + rect[1]) * 0.5, (rect[2] + rect[3]) * 0.5);
                            if inside(ms, mw) {
                                let (fx, fz) = bs.at(ms, mw);
                                let kind = match r.kind.as_str() {
                                    "kitchen" | "bath" | "laundry" => 1,
                                    "garage" | "utility" | "storage" => 2,
                                    _ => 0,
                                };
                                let radius = if matches!(r.kind.as_str(), "living" | "dining") { 0.22 } else if matches!(r.kind.as_str(), "bedroom" | "kitchen" | "garage") { 0.18 } else { 0.14 };
                                out.fixtures.push(CeilingFixture { pos: [fx, ceil_y, fz], radius, kind });
                            }
                        }
                    }
                }
                out.rooms.push(room_rec);
            }
        }
        for d in &lv.doors {
            if k == 0
                && let Some((gr_id, st_id, _)) = &merged_garage
                && ((d.from == *gr_id && d.to == *st_id) || (d.from == *st_id && d.to == *gr_id))
            {
                continue;
            }
            if k == entry
                && let Some(ml) = &merged_living
                && (d.from == ml.living_id || ml.absorbed.iter().any(|a| a == &d.from))
                && (d.to == ml.living_id || ml.absorbed.iter().any(|a| a == &d.to))
            {
                continue;
            }
            let (hole, c, along_s) = opening(d);
            let width = if along_s { hole[3] - hole[2] } else { hole[1] - hole[0] };
            let remap = |id: &str| -> String {
                if k == 0 && let Some((gr_id, st_id, _)) = &merged_garage && id == st_id {
                    gr_id.clone()
                } else if k == entry && let Some(ml) = &merged_living && ml.absorbed.iter().any(|a| a == id) {
                    ml.living_id.clone()
                } else {
                    id.to_string()
                }
            };
            out.doors.push(PlanDoor { storey: k, from: remap(&d.from), to: remap(&d.to), at: c, along_s, width });
            // Interior doorway casings, headers & 1940s SF arched/scalloped plaster archways.
            let is_void_passage = d.kind == "open_passage" && (d.from.contains("void") || d.to.contains("void"));
            if detail
                && d.from != "outside"
                && d.to != "outside"
                && d.from != "entry_bottom"
                && d.to != "entry_bottom"
                && !is_void_passage
                && !d.from.contains("recess")
                && !d.to.contains("recess")
            {
                if d.style.as_deref() == Some("arched") {
                    let wall_thick = ((if along_s { hole[1] - hole[0] } else { hole[3] - hole[2] }) - 2.0 * DOOR_CUT_M).max(0.10);
                    let arch_top_y = if width >= 1.8 { (y + 2.42).min(top - 0.14) } else { (y + 2.22).min(top - 0.14) };
                    let scalloped = width >= 1.8;
                    if arch_top_y > y + 1.85 {
                        out.arched_passages.push(ArchedPassage {
                            basis: bs,
                            center_sw: c,
                            along_s,
                            width,
                            y0: y,
                            y1: arch_top_y,
                            wall_thick,
                            scalloped,
                        });
                        let (w_lo, w_hi, l_lo, l_hi) = if along_s {
                            (c[0] - wall_thick * 0.5, c[0] + wall_thick * 0.5, hole[2], hole[3])
                        } else {
                            (c[1] - wall_thick * 0.5, c[1] + wall_thick * 0.5, hole[0], hole[1])
                        };
                        let make_span = |a_lo: f64, a_hi: f64, t_pad: f64| -> [f64; 4] {
                            if along_s {
                                [w_lo - t_pad, w_hi + t_pad, a_lo, a_hi]
                            } else {
                                [a_lo, a_hi, w_lo - t_pad, w_hi + t_pad]
                            }
                        };
                        // Full header wall from arch crown up to ceiling.
                        if arch_top_y + 0.01 < top {
                            for piece in less_recess(make_span(l_lo, l_hi, 0.0), arch_top_y) {
                                if centre_in(piece) {
                                    out.trim_boxes.push(ColoredBox { bx: boxed(piece, arch_top_y, top), rgb: out.wall_rgb });
                                }
                            }
                        }
                        // Sculpted 7-step elliptical plaster arch shoulders (plus stepped Art Deco reveal if scalloped).
                        let arch_rise = (width * 0.16).clamp(0.22, 0.42).min((arch_top_y - y - 1.92).max(0.18));
                        let spring_y = arch_top_y - arch_rise;
                        let half_w = (l_hi - l_lo) * 0.5;
                        let steps = 7usize;
                        for ai in 0..steps {
                            let t0 = ai as f64 / steps as f64;
                            let t1 = (ai + 1) as f64 / steps as f64;
                            let by0 = spring_y + arch_rise * (t0 * std::f64::consts::FRAC_PI_2).sin();
                            let by1 = spring_y + arch_rise * (t1 * std::f64::consts::FRAC_PI_2).sin();
                            let shoulder = half_w * (1.0 - (t0 * std::f64::consts::FRAC_PI_2).cos());
                            let trim_shoulder = half_w - (half_w - shoulder).max(0.0);
                            let reach = if scalloped { trim_shoulder * 0.62 } else { trim_shoulder * 0.82 };
                            if reach > 0.015 && by1 > by0 + 0.005 {
                                for piece in less_recess(make_span(l_lo, l_lo + reach, 0.0), by0) {
                                    if centre_in(piece) {
                                        out.trim_boxes.push(ColoredBox { bx: boxed(piece, by0, by1), rgb: out.wall_rgb });
                                    }
                                }
                                for piece in less_recess(make_span(l_hi - reach, l_hi, 0.0), by0) {
                                    if centre_in(piece) {
                                        out.trim_boxes.push(ColoredBox { bx: boxed(piece, by0, by1), rgb: out.wall_rgb });
                                    }
                                }
                                if scalloped {
                                    // Proud stepped plaster scallop bead along the arch curve.
                                    let bead = 0.036;
                                    for piece in less_recess(make_span(l_lo + reach - bead, l_lo + reach + 0.015, 0.022), by0) {
                                        if centre_in(piece) {
                                            out.trim_boxes.push(ColoredBox { bx: boxed(piece, by0, by1), rgb: out.wall_rgb });
                                        }
                                    }
                                    for piece in less_recess(make_span(l_hi - reach - 0.015, l_hi - reach + bead, 0.022), by0) {
                                        if centre_in(piece) {
                                            out.trim_boxes.push(ColoredBox { bx: boxed(piece, by0, by1), rgb: out.wall_rgb });
                                        }
                                    }
                                }
                            }
                        }
                        if scalloped {
                            // Stepped Art Deco plaster pilasters framing the left and right jambs of the dining archway.
                            for &(step_w, step_proud) in &[(0.06, 0.018), (0.03, 0.032)] {
                                for jbox in [make_span(l_lo - step_w, l_lo, step_proud), make_span(l_hi, l_hi + step_w, step_proud)] {
                                    for piece in less_recess(jbox, y) {
                                        if centre_in(piece) {
                                            out.trim_boxes.push(ColoredBox { bx: boxed(piece, y, spring_y + 0.04), rgb: out.wall_rgb });
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let is_vest_door = !hp.fixed && k == 0 && along_s && (d.from == "tunnel_vestibule" || d.to == "tunnel_vestibule");
                    let head_y = if is_vest_door && let Some([_, _, _, _, _, vy1]) = vestibule_door_box {
                        (vy1 + 0.03).min(top - 0.05)
                    } else {
                        (y + DOOR_HEAD_M).min(top - 0.10)
                    };
                    if head_y > y + 1.8 {
                        let cw = 0.085;
                        let proud = 0.022;
                        let trim_rgb = default_trim_rgb;
                        let (w_lo, w_hi, l_lo, l_hi) = if along_s {
                            (hole[0] + DOOR_CUT_M - proud, hole[1] - DOOR_CUT_M + proud, hole[2], hole[3])
                        } else {
                            (hole[2] + DOOR_CUT_M - proud, hole[3] - DOOR_CUT_M + proud, hole[0], hole[1])
                        };
                        let casing_boxes = if along_s {
                            [
                                [w_lo, w_hi, l_lo - cw, l_lo],
                                [w_lo, w_hi, l_hi, l_hi + cw],
                                [w_lo, w_hi, l_lo - cw, l_hi + cw],
                            ]
                        } else {
                            [
                                [l_lo - cw, l_lo, w_lo, w_hi],
                                [l_hi, l_hi + cw, w_lo, w_hi],
                                [l_lo - cw, l_hi + cw, w_lo, w_hi],
                            ]
                        };
                        // a "plain" doorway: plastered, or cased by an item of the plan's own
                        let cased = d.style.as_deref() != Some("plain");
                        for (ci, cb) in casing_boxes.into_iter().enumerate().filter(|_| cased) {
                            let (y0, y1) = if ci < 2 { (y, head_y + cw) } else { (head_y, head_y + cw) };
                            let pieces = if is_vest_door { vec![cb] } else { less_recess(cb, y0) };
                            for piece in pieces {
                                if centre_in(piece) {
                                    out.trim_boxes.push(ColoredBox { bx: boxed(piece, y0, y1), rgb: trim_rgb });
                                }
                            }
                        }
                        // Header wall lintel panel above the doorway up to the ceiling so doorways have real headers!
                        let wall_span = if along_s {
                            [hole[0] + DOOR_CUT_M, hole[1] - DOOR_CUT_M, l_lo, l_hi]
                        } else {
                            [l_lo, l_hi, hole[2] + DOOR_CUT_M, hole[3] - DOOR_CUT_M]
                        };
                        if head_y + 0.02 < top {
                            let pieces = if is_vest_door { vec![wall_span] } else { less_recess(wall_span, head_y) };
                            for piece in pieces {
                                if centre_in(piece) {
                                    out.trim_boxes.push(ColoredBox { bx: boxed(piece, head_y, top), rgb: out.wall_rgb });
                                }
                            }
                        }
                    }
                }
            }
        }
        // the rooms' doors, open flat against the wall beside the doorway, hinged on the side
        // nearer the room's corner so the leaf folds out of the way
        let room = |id: &str| lv.rooms.iter().find(|r| r.id == id);
        // (a template's `entry` door is its front door: the house's own leaf at the back of the porch
        // is that, so the template's stands open without a leaf)
        for d in lv.doors.iter().filter(|d| d.swings() && d.kind != "entry" && d.from != "entry_bottom" && d.to != "entry_bottom") {
            if k == 0
                && let Some((gr_id, st_id, _)) = &merged_garage
                && ((d.from == *gr_id && d.to == *st_id) || (d.from == *st_id && d.to == *gr_id))
            {
                continue;
            }
            if k == entry
                && let Some(ml) = &merged_living
                && (d.from == ml.living_id || ml.absorbed.iter().any(|a| a == &d.from))
                && (d.to == ml.living_id || ml.absorbed.iter().any(|a| a == &d.to))
            {
                continue;
            }
            let (Some(_), Some(_)) = (room(&d.from), room(&d.to)) else { continue };
            let Some(into) = d.swing_into.as_deref().and_then(room).or_else(|| room(&d.to)) else { continue };
            // an open leaf never stands across a hall, a landing or an entry: it swings into the room
            let way = |r: &Room| matches!(r.kind.as_str(), "hall" | "landing" | "entry" | "stair");
            let other = if into.id == d.from { room(&d.to) } else { room(&d.from) };
            let (first, second) = match other {
                Some(o) if way(into) && !way(o) => (o, Some(into)),
                Some(o) => (into, Some(o)),
                None => (into, None),
            };
            let (hole, c, along_s) = opening(d);
            // the other doorways of this floor with the way through each: a leaf must stand clear of them
            let ways: Vec<[f64; 4]> = lv
                .doors
                .iter()
                .filter(|o| !std::ptr::eq(*o, d))
                .map(|o| {
                    let (h, _, a) = opening(o);
                    if a { [h[0] - 0.6, h[1] + 0.6, h[2], h[3]] } else { [h[0], h[1], h[2] - 0.6, h[3] + 0.6] }
                })
                .collect();
            let clear = |b: &[f64; 4]| !ways.iter().any(|w| b[1] > w[0] && b[0] < w[1] && b[3] > w[2] && b[2] < w[3]);
            // the middle of the other doorways of a room
            let others = |r: &Room| -> Vec<[f64; 2]> { lv.doors.iter().filter(|o| !std::ptr::eq(*o, d) && (o.from == r.id || o.to == r.id)).map(|o| opening(o).1).collect() };
            // the preferred room and hinge first, then the other hinge, then the other room; one that parts a
            // narrow hall only if no other is clear; none clear: no leaf
            let closest_rect_basis = |r: &Room| -> [f64; 4] {
                r.all_rects()
                    .map(to_basis)
                    .min_by(|a, b| {
                        let da = (c[0].clamp(a[0], a[1]) - c[0]).hypot(c[1].clamp(a[2], a[3]) - c[1]);
                        let db = (c[0].clamp(b[0], b[1]) - c[0]).hypot(c[1].clamp(b[2], b[3]) - c[1]);
                        da.total_cmp(&db)
                    })
                    .unwrap_or_else(|| to_basis(r.rect))
            };
            let mut tries = vec![];
            for r in std::iter::once(first).chain(second) {
                let rb = closest_rect_basis(r);
                let pref = leaf_box(hole, c, along_s, rb, None);
                let lat = if along_s { (pref[2] + pref[3]) / 2.0 } else { (pref[0] + pref[1]) / 2.0 };
                let mid = if along_s { (hole[2] + hole[3]) / 2.0 } else { (hole[0] + hole[1]) / 2.0 };
                for b in [pref, leaf_box(hole, c, along_s, rb, Some(lat < mid))] {
                    tries.push((b, way(r) && leaf_parts_a_hall(b, c, along_s, rb, &others(r))));
                }
            }
            tries.retain(|(b, _)| clear(b));
            let Some((b, _)) = tries.iter().find(|t| !t.1).or(tries.first()).copied() else { continue };
            let is_vest_door = !hp.fixed && k == 0 && along_s && (d.from == "tunnel_vestibule" || d.to == "tunnel_vestibule");
            let h = if is_vest_door && let Some([_, _, _, _, _, vy1]) = vestibule_door_box {
                (vy1 - y + 0.03).clamp(1.85, top - y - 0.05)
            } else {
                (DOOR_HEAD_M - 0.02).min(top - y - 0.1)
            };
            if (is_vest_door || less_recess(b, y).len() == 1) && centre_in(b) {
                if detail {
                    // (`--house-interior-detail`) Build every interior room door CLOSED in its frame
                    // with exact hinge pivot & clear swing direction so `HouseInteraction` animates
                    // it smoothly open/closed with real blocking collision and brass lever handles!
                    let half_t = LEAF_M * 0.5;
                    let pad = if is_vest_door { 0.004 } else { 0.012 };
                    let (closed_rect, hinge_sw, latch_sw, open_far_sw, leaf_w) = if along_s {
                        let w0 = hole[2] + pad;
                        let w1 = hole[3] - pad;
                        let lw = (w1 - w0).max(0.45);
                        let bm = (b[2] + b[3]) * 0.5;
                        let hinge_high = (bm - w1).abs() < (bm - w0).abs();
                        let (hw, lw_far) = if hinge_high { (w1, w0) } else { (w0, w1) };
                        let open_far_s = if (b[0] - c[0]).abs() > (b[1] - c[0]).abs() { b[0] } else { b[1] };
                        ([c[0] - half_t, c[0] + half_t, w0, w1], [c[0], hw], [c[0], lw_far], [open_far_s, hw], lw)
                    } else {
                        let s0 = hole[0] + pad;
                        let s1 = hole[1] - pad;
                        let lw = (s1 - s0).max(0.45);
                        let bm = (b[0] + b[1]) * 0.5;
                        let hinge_high = (bm - s1).abs() < (bm - s0).abs();
                        let (hs, ls_far) = if hinge_high { (s1, s0) } else { (s0, s1) };
                        let open_far_w = if (b[2] - c[1]).abs() > (b[3] - c[1]).abs() { b[2] } else { b[3] };
                        ([s0, s1, c[1] - half_t, c[1] + half_t], [hs, c[1]], [ls_far, c[1]], [hs, open_far_w], lw)
                    };
                    let (hx, hz) = bs.at(hinge_sw[0], hinge_sw[1]);
                    let (lx, lz) = bs.at(latch_sw[0], latch_sw[1]);
                    let (ox, oz) = bs.at(open_far_sw[0], open_far_sw[1]);
                    let v_closed = glam::DVec3::new(lx - hx, 0.0, lz - hz).normalize_or(glam::DVec3::X);
                    let v_open = glam::DVec3::new(ox - hx, 0.0, oz - hz).normalize_or(glam::DVec3::Z);
                    let max_rad = 93.0_f64.to_radians();
                    let dot_pos = (glam::DQuat::from_rotation_y(max_rad) * v_closed).dot(v_open);
                    let dot_neg = (glam::DQuat::from_rotation_y(-max_rad) * v_closed).dot(v_open);
                    let swing_rad = if dot_pos >= dot_neg { max_rad } else { -max_rad };
                    let closed_yaw = v_closed.z.atan2(v_closed.x);
                    let leaf_h = (h - 0.01).max(1.60);
                    let mid_y = y + 0.01 + leaf_h * 0.5;
                    let (cx_w, cz_w) = ((hx + lx) * 0.5, (hz + lz) * 0.5);
                    let handle_frac = 0.87;
                    let handle_world = [
                        hx + (lx - hx) * handle_frac,
                        y + 0.93,
                        hz + (lz - hz) * handle_frac,
                    ];
                    let remap = |id: &str| -> String {
                        if k == 0 && let Some((gr_id, st_id, _)) = &merged_garage && id == st_id {
                            gr_id.clone()
                        } else if k == entry && let Some(ml) = &merged_living && ml.absorbed.iter().any(|a| a == id) {
                            ml.living_id.clone()
                        } else {
                            id.to_string()
                        }
                    };
                    out.interactive_doors.push(crate::enterable::InteractiveDoor {
                        id: format!("L{k}_{}", d.id),
                        storey: k,
                        from: remap(&d.from),
                        to: remap(&d.to),
                        closed_box: boxed(closed_rect, y + 0.01, y + h),
                        hinge: [hx, y + 0.01, hz],
                        closed_centre: [cx_w, mid_y, cz_w],
                        half: [leaf_w * 0.5, leaf_h * 0.5, half_t],
                        closed_yaw: -closed_yaw,
                        swing_rad,
                        handle_world,
                        along_s,
                        width: leaf_w,
                        height: leaf_h,
                    });
                } else {
                    out.leaves.push(boxed(b, y + 0.01, y + h));
                }
            }
        }
    }
    // the template's flights but the porch's (the house's own porch steps), to the house's storeys
    let detail = house_interior_detail();
    let mut wells: Vec<Vec<[f64; 4]>> = vec![vec![]; ys.len()];
    for (k, lv) in hp.levels.iter().enumerate() {
        for st in &lv.stairs {
            let lo = st.rises_from_level.unwrap_or(k);
            let hi = st.to_level.unwrap_or(lo + 1);
            if hi >= ys.len() || hi != lo + 1 {
                continue;
            }
            let b = to_basis(st.rect);
            let overlap = (b[1].min(recess_l0[1]) - b[0].max(recess_l0[0])).max(0.0) * (b[3].min(recess_l0[3]) - b[2].max(recess_l0[2])).max(0.0);
            if overlap > 0.3 * (b[1] - b[0]) * (b[3] - b[2]) {
                continue; // the porch's flight
            }
            let rise = ys[hi] - ys[lo];
            if rise < 1.0 {
                continue;
            }
            let n = (st.risers as f64).max((rise / MAX_RISER_M).ceil());
            let riser = rise / n;
            // the way the flight rises in the basis: along s (plan x, mirrored) or w (plan y: back is -w)
            let along_s = st.run.ends_with('x');
            let plus = st.run.starts_with('+');
            let rising_up_s = if along_s { plus != mirror } else { false };
            let rising_up_w = if along_s { false } else { !plus };
            let length = if along_s { b[1] - b[0] } else { b[3] - b[2] };
            // a squeezed flight may run on into its bottom landing, leaving 1 m to stand at its foot
            let landing = st
                .bottom_landing
                .as_deref()
                .and_then(|id| hp.levels[lo].rooms.iter().find(|r: &&Room| r.id == id))
                .map(|r| to_basis(r.rect));
            let spare = landing.map_or(0.0, |l| ((if along_s { l[1] - l[0] } else { l[3] - l[2] }) - 1.0).max(0.0));
            let tread = length / (n - 1.0);
            let tread = if tread < MIN_TREAD_M { (length + spare) / (n - 1.0) } else { tread };
            if tread < MIN_TREAD_M {
                // the house's storeys need a steeper flight than code allows here
                return Err(format!("{}: flight {} {n} risers of {riser:.3} m on a {length:.2} m run (+{spare:.2} m of landing)", hp.id, st.id));
            }
            let tread = tread.min(0.30);
            // the flight ends at the top landing's edge (the far end along its rise)
            let top_edge = if along_s { if rising_up_s { b[1] } else { b[0] } } else if rising_up_w { b[3] } else { b[2] };
            let sign = if along_s { if rising_up_s { 1.0 } else { -1.0 } } else if rising_up_w { 1.0 } else { -1.0 };
            // n - 1 treads up to the edge, and the last riser's top: a tread flush with the floor above, under it
            for i in 1..=(n as usize) {
                let (far, near) = (top_edge - sign * (n - i as f64 - 1.0) * tread, top_edge - sign * (n - i as f64) * tread);
                let (a, c) = (far.min(near), far.max(near));
                let r = if along_s { [a, c, b[2], b[3]] } else { [b[0], b[1], a, c] };
                let step_top = ys[lo] + i as f64 * riser;
                out.steps.push(boxed(r, ys[lo], step_top));
                if detail {
                    // Crafted staircase: crisp warm-white painted riser/carriage + overhanging honey-oak bullnose tread.
                    let tread_t = 0.036;
                    let nosing = 0.022;
                    let nose_near = near - sign * nosing;
                    let (ta, tc) = (far.min(nose_near), far.max(nose_near));
                    let tread_r = if along_s { [ta, tc, b[2], b[3]] } else { [b[0], b[1], ta, tc] };
                    out.stair_risers.push(ColoredBox { bx: boxed(r, ys[lo], step_top - tread_t), rgb: 0xf2ece0 });
                    out.stair_treads.push(ColoredBox { bx: boxed(tread_r, step_top - tread_t, step_top), rgb: 0xd0a77a });
                    // Wall-mounted honey-oak handrail segment along one side wall + bronze bracket every 4th step.
                    let rail_y = step_top + 0.88;
                    let rail_r = if along_s {
                        [a, c, b[2] + 0.04, b[2] + 0.09]
                    } else {
                        [b[0] + 0.04, b[0] + 0.09, a, c]
                    };
                    out.wood_trim.push(ColoredBox { bx: boxed(rail_r, rail_y, rail_y + 0.052), rgb: 0xc29362 });
                    if i % 4 == 2 {
                        let brk_r = if along_s {
                            [a + 0.08, (a + 0.14).min(c), b[2], b[2] + 0.07]
                        } else {
                            [b[0], b[0] + 0.07, a + 0.08, (a + 0.14).min(c)]
                        };
                        out.brass_boxes.push(ColoredBox { bx: boxed(brk_r, rail_y - 0.06, rail_y + 0.01), rgb: 0x3f3a35 });
                    }
                }
            }
            // the way on and off it: 0.75 m before the first riser, 0.55 m past the top edge, mid-width
            let foot_along = top_edge - sign * ((n - 1.0) * tread + 0.75);
            let head_along = top_edge + sign * 0.55;
            let mid = if along_s { (b[2] + b[3]) / 2.0 } else { (b[0] + b[1]) / 2.0 };
            let point = |a: f64| if along_s { [a, mid] } else { [mid, a] };
            // the foot inside the landing, a body's width from its walls
            let foot = landing.map_or(point(foot_along), |l| {
                let p = point(foot_along);
                let inset = |lo: f64, hi: f64, v: f64| if hi - lo > 0.72 { v.clamp(lo + 0.36, hi - 0.36) } else { (lo + hi) / 2.0 };
                [inset(l[0], l[1], p[0]), inset(l[2], l[3], p[1])]
            });
            out.flights.push(PlanFlight {
                lo,
                hi,
                bottom: st.bottom_landing.clone().or_else(|| st.from_room.clone()).unwrap_or_default(),
                top: st.top_landing.clone().unwrap_or_default(),
                foot,
                head: point(head_along),
            });
            // the hole in the floor above: the template's void over the flight, else the flight
            let void = st
                .upper_void
                .as_deref()
                .and_then(|id| hp.levels[hi].rooms.iter().find(|r: &&Room| r.id == id))
                .map_or(st.rect, |r| r.rect);
            let void_b = to_basis(void);
            wells[hi].push(void_b);
            // Enclosed stairwell safety guardrail / solid half-wall on any open edge of the upper well
            // (never an unguarded drop!) that is not already closed by a partition wall or stair exit.
            if detail {
                let y_hi = ys[hi];
                let guard_h = 0.96;
                let guard_t = 0.08;
                let candidates_edges = [
                    // (edge_rect, is_exit)
                    ([void_b[0] - guard_t, void_b[0], void_b[2], void_b[3]], along_s && !rising_up_s),
                    ([void_b[1], void_b[1] + guard_t, void_b[2], void_b[3]], along_s && rising_up_s),
                    ([void_b[0], void_b[1], void_b[2] - guard_t, void_b[2]], !along_s && !rising_up_w),
                    ([void_b[0], void_b[1], void_b[3], void_b[3] + guard_t], !along_s && rising_up_w),
                ];
                let open_guards: Vec<[f64; 4]> = candidates_edges
                    .into_iter()
                    .filter(|&(er, is_exit)| {
                        !is_exit
                            && centre_in(er)
                            && !out.walls.iter().any(|w| {
                                w.y0 <= y_hi + 0.15
                                    && w.y1 >= y_hi + 0.85
                                    && w.s1 > er[0] - 0.14
                                    && w.s0 < er[1] + 0.14
                                    && w.w1 > er[2] - 0.14
                                    && w.w0 < er[3] + 0.14
                            })
                    })
                    .map(|(er, _)| er)
                    .collect();
                for er in open_guards {
                    out.walls.push(boxed(er, y_hi, y_hi + guard_h - 0.04));
                    out.trim_boxes.push(ColoredBox { bx: boxed(er, y_hi, y_hi + guard_h - 0.04), rgb: out.wall_rgb });
                    out.wood_trim.push(ColoredBox {
                        bx: boxed([er[0] - 0.015, er[1] + 0.015, er[2] - 0.015, er[3] + 0.015], y_hi + guard_h - 0.04, y_hi + guard_h),
                        rgb: 0xc29362,
                    });
                }
            }
        }
    }
    // Collect open-sky patio/lightwell shafts & skylights on the top storey into `out.sky_cutouts`,
    // cutting open the ceiling slab above them and emitting crisp stucco patio parapet walls & skylight curbs.
    if let Some((top_k, top_lv)) = hp.levels.iter().enumerate().last() {
        let top_y = ys[top_k];
        let top_ceil_y = tops[top_k] - 0.02;
        for r in top_lv.rooms.iter().filter(|r| r.is_open_sky()) {
            for rc in r.all_rects() {
                let br = to_basis(rc);
                out.sky_cutouts.push(SkyCutout { rect: br, is_skylight: false, frosted: false, roof_y: roof_top_y });
                if r.is_void() {
                    wells[top_k].push(br);
                }
                if detail {
                    // Crisp stucco lightwell/patio parapet walls rising from ceiling line above the roof deck + coping cap.
                    let pt = 0.12;
                    let para_top = roof_top_y + 0.38;
                    let coping_top = para_top + 0.06;
                    let rim = [
                        [br[0] - pt, br[0], br[2] - pt, br[3] + pt],
                        [br[1], br[1] + pt, br[2] - pt, br[3] + pt],
                        [br[0], br[1], br[2] - pt, br[2]],
                        [br[0], br[1], br[3], br[3] + pt],
                    ];
                    for rb in rim {
                        if para_top > top_ceil_y + 0.02 {
                            out.trim_boxes.push(ColoredBox { bx: boxed(rb, top_ceil_y, para_top), rgb: out.wall_rgb });
                        }
                        out.trim_boxes.push(ColoredBox {
                            bx: boxed([rb[0] - 0.02, rb[1] + 0.02, rb[2] - 0.02, rb[3] + 0.02], para_top, coping_top),
                            rgb: 0xf5ecdd,
                        });
                    }
                    // Patio base flash curb along bottom of open-sky courtyard walls (terracotta deck edge).
                    if !r.is_void() {
                        let ct = 0.03;
                        for cb in [
                            [br[0], br[0] + ct, br[2], br[3]],
                            [br[1] - ct, br[1], br[2], br[3]],
                            [br[0], br[1], br[2], br[2] + ct],
                            [br[0], br[1], br[3] - ct, br[3]],
                        ] {
                            if centre_in(cb) {
                                out.trim_boxes.push(ColoredBox { bx: boxed(cb, top_y, top_y + 0.08), rgb: 0xd8cbb4 });
                            }
                        }
                    }
                }
            }
        }
        for sk in &top_lv.skylights {
            let br = to_basis(sk.rect);
            if br[1] - br[0] < 0.20 || br[3] - br[2] < 0.20 {
                continue;
            }
            out.sky_cutouts.push(SkyCutout { rect: br, is_skylight: true, frosted: sk.frosted, roof_y: roof_top_y });
            if detail {
                // Painted plaster skylight light-shaft walls, ceiling trim collar, and slender steel roof mullions.
                let st_t = 0.06;
                let curb_top = roof_top_y + 0.16;
                let shaft = [
                    [br[0] - st_t, br[0], br[2] - st_t, br[3] + st_t],
                    [br[1], br[1] + st_t, br[2] - st_t, br[3] + st_t],
                    [br[0], br[1], br[2] - st_t, br[2]],
                    [br[0], br[1], br[3], br[3] + st_t],
                ];
                for sb in shaft {
                    if curb_top > top_ceil_y + 0.02 {
                        out.trim_boxes.push(ColoredBox { bx: boxed(sb, top_ceil_y, curb_top), rgb: out.wall_rgb });
                    }
                    out.trim_boxes.push(ColoredBox { bx: boxed(sb, top_ceil_y - 0.035, top_ceil_y + 0.015), rgb: 0xf5ecdd });
                }
                // Dark-metal skylight frame & cross mullion at the top curb.
                for mb in [
                    [br[0], br[0] + 0.035, br[2], br[3]],
                    [br[1] - 0.035, br[1], br[2], br[3]],
                    [br[0], br[1], br[2], br[2] + 0.035],
                    [br[0], br[1], br[3] - 0.035, br[3]],
                ] {
                    out.brass_boxes.push(ColoredBox { bx: boxed(mb, curb_top - 0.02, curb_top + 0.03), rgb: 0x3f3a35 });
                }
                let mid_s = (br[0] + br[1]) * 0.5;
                let mid_w = (br[2] + br[3]) * 0.5;
                if br[3] - br[2] > br[1] - br[0] {
                    out.brass_boxes.push(ColoredBox { bx: boxed([br[0], br[1], mid_w - 0.016, mid_w + 0.016], curb_top - 0.01, curb_top + 0.025), rgb: 0x3f3a35 });
                } else {
                    out.brass_boxes.push(ColoredBox { bx: boxed([mid_s - 0.016, mid_s + 0.016, br[2], br[3]], curb_top - 0.01, curb_top + 0.025), rgb: 0x3f3a35 });
                }
            }
        }
    }
    // floors: the outline (clipped flush to the straightened front wall `w <= -0.02` when
    // `doelger_active()` so raw surveyed front-bay jogs never poke floor/ceiling wedges through
    // the underside of a curved Doelger barrel bay; walk-in bay polygons are appended cleanly
    // below), less the recess below its head (respecting tunnel overhangs), less the wells.
    let s_of2 = |p: [f64; 2]| s_of(p);
    let w_of2 = |p: [f64; 2]| w_of(p);
    let base_poly: Vec<[f64; 2]> = if !hp.fixed && (eo_kit::house_plans::doelger_active() || is_doelger) {
        let clipped = clip(ring, &|p| -0.02 - w_of(p));
        if clipped.len() >= 3 && area(&clipped) > 4.0 { clipped } else { ring.to_vec() }
    } else {
        ring.to_vec()
    };
    // nor past the walls the kit draws (`drawn_front`)
    let base_poly = match crate::enterable::drawn_front(ring, &planned.frame.polygon, &w_of2) {
        Some(limit) => {
            let cut = clip(&base_poly, &|p| limit - w_of(p));
            if cut.len() >= 3 && area(&cut) > 4.0 { cut } else { base_poly }
        }
        None => base_poly,
    };
    for (k, y) in ys.iter().enumerate() {
        let mut polys = vec![base_poly.clone()];
        if *y < head {
            polys = polys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, recess_at(*y))).collect();
        }
        for r in &wells[k] {
            polys = polys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, *r)).collect();
        }
        out.floors.push((*y, polys));
        if detail {
            let ceil_y = ceiling_at(k);
            let mut cpolys = vec![base_poly.clone()];
            if ceil_y < head + 0.05 {
                // On tunnel-entry ground floor (`k == 0`), keep the covered tunnel vestibule ceiling
                // intact under L1 living room while opening the entry stair lightwell (`recess_upper`).
                let ceil_rec = if k == 0 && w_void_front.is_some() { recess_upper } else { recess_at(ceil_y) };
                cpolys = cpolys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, ceil_rec)).collect();
            }
            if let Some(upper_wells) = wells.get(k + 1) {
                for r in upper_wells {
                    cpolys = cpolys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, *r)).collect();
                }
            }
            if k + 1 == ys.len() {
                for sc in &out.sky_cutouts {
                    cpolys = cpolys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, sc.rect)).collect();
                }
            }
            if let Some(fit) = &fixed {
                // a window taller than the ceiling gets a lined pocket up to its head
                for p in &fit.panes {
                    let [.., py0, py1] = *p;
                    if !(py0 < ceil_y && py1 > ceil_y - 0.01 && py0 >= *y - 0.05) {
                        continue;
                    }
                    let Some((front_or_back, [a0, a1], inner, face, high)) = pane_wall(hp, fit, *p) else { continue };
                    let room = if high { inner - POCKET_M } else { inner + POCKET_M };
                    let (d0, d1) = (room.min(face).min(inner), room.max(face).max(inner));
                    let at = |a: [f64; 2], d: [f64; 2]| if front_or_back { [a[0], a[1], d[0], d[1]] } else { [d[0], d[1], a[0], a[1]] };
                    cpolys = cpolys.iter().flat_map(|c| subtract_rect(c, &s_of2, &w_of2, at([a0, a1], [d0, d1]))).collect();
                    let lid = py1 + REVEAL_M;
                    let end = if high { [room - REVEAL_M, room] } else { [room, room + REVEAL_M] };
                    out.walls.push(boxed(at([a0 - REVEAL_M, a1 + REVEAL_M], [d0, d1]), lid, lid + REVEAL_M));
                    out.walls.push(boxed(at([a0 - REVEAL_M, a0], [d0, d1]), ceil_y, lid));
                    out.walls.push(boxed(at([a1, a1 + REVEAL_M], [d0, d1]), ceil_y, lid));
                    out.walls.push(boxed(at([a0, a1], end), ceil_y, lid));
                }
                // where the ceiling drops under the floor above, close the sides of the stair's opening
                if let Some(upper) = wells.get(k + 1) {
                    let slab = tops[k] - UNDER_SLAB_M;
                    if slab - ceil_y > 0.01 {
                        for r in upper {
                            for side in [
                                [r[0] - REVEAL_M, r[0], r[2], r[3]],
                                [r[1], r[1] + REVEAL_M, r[2], r[3]],
                                [r[0], r[1], r[2] - REVEAL_M, r[2]],
                                [r[0], r[1], r[3], r[3] + REVEAL_M],
                            ] {
                                out.walls.push(boxed(side, ceil_y, slab));
                            }
                        }
                    }
                }
            }
            out.ceilings.push((ceil_y, 0xfaf4e8, cpolys));
        }
    }
    // Warm recessed porch ceiling luminaire right over the front door landing, plus exterior
    // window & projecting curved/canted bay glass harvesting (both `Shape::Box` and `Shape::Prism`),
    // plus walkable projecting bay floor & ceiling soffit.
    if detail {
        if !hp.fixed {
            let (px, pz) = bs.at((door.s0 + door.s1) * 0.5, w_leaf + 0.48);
            out.fixtures.push(CeilingFixture { pos: [px, door.y1 + 0.14, pz], radius: 0.14, kind: 3 });
        }
        for part in &plan.parts {
            if !is_window_glass(part, floor) {
                continue;
            }
            match &part.shape {
                Shape::Prism(pts) if pts.len() >= 3 && (part.kind == "bay" || part.kind == "glass") => {
                    // Curved / moderne projecting bay glass prism: extract every outward-facing facet edge
                    // (skipping the rear chord along the wall face `w <= 0.02`) into `bay_glass_facets`.
                    let mut open = pts.clone();
                    if open.len() >= 2 && (open[0].x - open.last().unwrap().x).hypot(open[0].z - open.last().unwrap().z) < 1e-6 {
                        open.pop();
                    }
                    let n = open.len();
                    if n < 3 {
                        continue;
                    }
                    let (cx, cz) = open.iter().fold((0.0, 0.0), |(ax, az), p| (ax + p.x / n as f64, az + p.z / n as f64));
                    for ei in 0..n {
                        let (a, b) = (open[ei], open[(ei + 1) % n]);
                        let (wa, wb) = (w_of([a.x, a.z]), w_of([b.x, b.z]));
                        if wa <= 0.02 && wb <= 0.02 {
                            continue; // rear chord along the front wall plane
                        }
                        let (dx, dz) = (b.x - a.x, b.z - a.z);
                        let len = dx.hypot(dz);
                        if len < 0.05 {
                            continue;
                        }
                        let (mut nx, mut nz) = (-dz / len, dx / len);
                        let (mx_e, mz_e) = ((a.x + b.x) * 0.5, (a.z + b.z) * 0.5);
                        if (mx_e - cx) * nx + (mz_e - cz) * nz < 0.0 {
                            nx = -nx;
                            nz = -nz;
                        }
                        out.bay_glass_facets.push(BayGlassFacet {
                            p0: [a.x, a.z],
                            p1: [b.x, b.z],
                            y0: part.y0,
                            y1: part.y1,
                            outward_xz: [nx, nz],
                        });
                    }
                }
                Shape::Box => {
                    let aligned = (part.basis.u[0] * bs.u[0] + part.basis.u[1] * bs.u[1]).abs() >= 0.98;
                    let meta_bay = part.meta.get("part").and_then(|v| v.as_str()).is_some_and(|s| s.contains("bay"));
                    let wm_part = (part.w0 + part.w1) * 0.5;
                    let (mx_p, mz_p) = part.basis.at((part.s0 + part.s1) * 0.5, wm_part);
                    let w_mid_door = w_of([mx_p, mz_p]);
                    if !aligned || meta_bay || w_mid_door > 0.05 {
                        // Angled canted-bay or projecting barrel-bay glass pane -> exact world facet.
                        let (x0, z0) = part.basis.at(part.s0, wm_part);
                        let (x1, z1) = part.basis.at(part.s1, wm_part);
                        if (x1 - x0).hypot(z1 - z0) > 0.15 {
                            out.bay_glass_facets.push(BayGlassFacet {
                                p0: [x0, z0],
                                p1: [x1, z1],
                                y0: part.y0,
                                y1: part.y1,
                                outward_xz: part.basis.n,
                            });
                        }
                    } else {
                        let (mut s0, mut s1, mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                        for &(ps, pw) in &[(part.s0, part.w0), (part.s1, part.w0), (part.s1, part.w1), (part.s0, part.w1)] {
                            let (x, z) = part.basis.at(ps, pw);
                            let s = s_of([x, z]);
                            let w = w_of([x, z]);
                            s0 = s0.min(s);
                            s1 = s1.max(s);
                            w0 = w0.min(w);
                            w1 = w1.max(w);
                        }
                        if s1.is_finite() && w1.is_finite() && (s1 - s0).max(w1 - w0) > 0.35 {
                            out.windows.push(BasisBox { basis: bs, s0, s1, y0: part.y0, y1: part.y1, w0, w1 });
                        }
                    }
                }
                _ => {}
            }
        }
        // Walkable projecting bay-window floor, oak finish, knee sill & recessed ceiling soffit
        // matched flush to the exterior projecting bay depth (`Level.bays` + actual `bay_glass_facets`).
        for (k, lv) in hp.levels.iter().enumerate() {
            if k >= ys.len() || lv.bays.is_empty() {
                continue;
            }
            let y = ys[k];
            let ceil_y = if k + 1 < ys.len() { tops[k] - UNDER_SLAB_M } else { tops[k] - 0.02 };
            for bay in &lv.bays {
                if bay.wall != "front" || bay.depth_m <= 0.15 {
                    continue;
                }
                let sa = across.at(mx(bay.span_m[0]));
                let sb = across.at(mx(bay.span_m[1]));
                let (mut bs0, mut bs1) = (sa.min(sb), sa.max(sb));
                // Match actual exterior bay glass projection so floor & soffit never poke outside stucco!
                let mut ext_w_max: f64 = 0.0;
                let mut ext_s0 = f64::INFINITY;
                let mut ext_s1 = f64::NEG_INFINITY;
                for f in &out.bay_glass_facets {
                    if f.y1 > y + 0.4 && f.y0 < ceil_y {
                        let (fa_s, fa_w) = (s_of(f.p0), w_of(f.p0));
                        let (fb_s, fb_w) = (s_of(f.p1), w_of(f.p1));
                        let f_s0 = fa_s.min(fb_s);
                        let f_s1 = fa_s.max(fb_s);
                        if f_s1 > bs0 - 0.4 && f_s0 < bs1 + 0.4 && fa_w.max(fb_w) > 0.12 {
                            ext_w_max = ext_w_max.max(fa_w.max(fb_w));
                            ext_s0 = ext_s0.min(f_s0);
                            ext_s1 = ext_s1.max(f_s1);
                        }
                    }
                }
                if ext_w_max <= 0.12 {
                    continue; // no projecting exterior bay shell on this facade
                }
                if ext_s1 > ext_s0 + 0.8 {
                    bs0 = ext_s0 + 0.06;
                    bs1 = ext_s1 - 0.06;
                }
                let depth = (ext_w_max - 0.06).min(bay.depth_m).max(0.10);
                let span = bs1 - bs0;
                if span < 0.8 {
                    continue;
                }
                let pt = |s: f64, w: f64| -> [f64; 2] {
                    let (x, z) = bs.at(s, w);
                    [x, z]
                };
                let bay_poly: Vec<[f64; 2]> = if bay.kind == "curved-5" {
                    let mut p = vec![pt(bs0, -0.28), pt(bs0, -0.02)];
                    let segs = 5usize;
                    let r_corner = (depth * 0.90).min(span * 0.25);
                    for si in 0..=segs {
                        let ang = std::f64::consts::PI * (1.0 - si as f64 / segs as f64);
                        let s_pos = if si as f64 / segs as f64 <= 0.5 {
                            bs0 + r_corner + r_corner * ang.cos()
                        } else {
                            bs1 - r_corner + r_corner * ang.cos()
                        };
                        let w_pos = depth * ang.sin().powf(0.85);
                        p.push(pt(s_pos.clamp(bs0, bs1), w_pos));
                    }
                    p.push(pt(bs1, -0.02));
                    p.push(pt(bs1, -0.28));
                    p
                } else {
                    let cant = (depth * 0.85).min(span * 0.22);
                    vec![
                        pt(bs0, -0.28),
                        pt(bs0, -0.02),
                        pt(bs0 + cant, depth),
                        pt(bs1 - cant, depth),
                        pt(bs1, -0.02),
                        pt(bs1, -0.28),
                    ]
                };
                out.floors[k].1.push(bay_poly.clone());
                let soffit_y = (y + bay.head_m + 0.14).min(ceil_y);
                out.ceilings.push((soffit_y, 0xfaf4e8, vec![bay_poly]));
                // Oak bay floor finish strip + crisp painted bay window sill shelf inside the bay.
                let inset_s = (depth * 0.55).min(span * 0.18);
                let bay_floor_rect = [bs0 + inset_s, bs1 - inset_s, -0.28, depth - 0.03];
                if bay_floor_rect[1] - bay_floor_rect[0] > 0.4 {
                    out.rooms.push(PlanRoom {
                        storey: k,
                        id: format!("{}_bay_floor", bay.room),
                        kind: "living".into(),
                        rect: bay_floor_rect,
                        floor_y: y,
                        ceiling_y: soffit_y,
                        floor_mat: FloorMaterial::OakHardwood,
                        wall_rgb: out.wall_rgb,
                        ceiling_rgb: 0xfaf4e8,
                        trim_rgb: 0xf5ecdd,
                        trim_height_m: 0.095,
                    });
                    let sill_y = (y + bay.sill_m).clamp(y + 0.35, soffit_y - 0.50);
                    out.trim_boxes.push(ColoredBox {
                        bx: boxed([bay_floor_rect[0], bay_floor_rect[1], depth - 0.16, depth], sill_y - 0.035, sill_y),
                        rgb: 0xf5ecdd,
                    });
                }
            }
        }
    }
    Ok(out)
}

/// A door's leaf, open flat into the room `into` (basis rect), standing beside the doorway
/// `hole` (middle `c`; passed along s or w), hinged on the jamb nearer the room's side wall so it
/// folds against it (basis metres).
fn leaf_box(hole: [f64; 4], c: [f64; 2], along_s: bool, into: [f64; 4], hinge: Option<bool>) -> [f64; 4] {
    // lateral: across the passage; axial: along it
    let (lat0, lat1, room_lat0, room_lat1) = if along_s { (hole[2], hole[3], into[2], into[3]) } else { (hole[0], hole[1], into[0], into[1]) };
    let (wall_c, room_c) = if along_s { (c[0], (into[0] + into[1]) / 2.0) } else { (c[1], (into[2] + into[3]) / 2.0) };
    let length = (lat1 - lat0) - LEAF_M;
    let high = hinge.unwrap_or((room_lat1 - lat1) < (lat0 - room_lat0));
    let (l0, l1) = if high { (lat1, lat1 + LEAF_M) } else { (lat0 - LEAF_M, lat0) };
    let (a0, a1) = if room_c > wall_c { (wall_c, wall_c + length) } else { (wall_c - length, wall_c) };
    if along_s {
        [a0, a1, l0, l1]
    } else {
        [l0, l1, a0, a1]
    }
}

/// Room to pass an open leaf's free edge (m): the body is 0.70 m across.
const PAST_LEAF_M: f64 = 0.75;

/// Whether the open leaf `b` ([`leaf_box`]) of the doorway with middle `c` stands across the hall
/// `into` between that doorway and another of the hall's (`others`, their middles): whoever comes
/// from there and opens it has the leaf before the doorway.
fn leaf_parts_a_hall(b: [f64; 4], c: [f64; 2], along_s: bool, into: [f64; 4], others: &[[f64; 2]]) -> bool {
    let (lat, a0, a1, wall_c, room0, room1, at) = if along_s {
        ((b[2] + b[3]) / 2.0, b[0], b[1], c[0], into[0], into[1], 1)
    } else {
        ((b[0] + b[1]) / 2.0, b[2], b[3], c[1], into[2], into[3], 0)
    };
    let past = if (room0 + room1) / 2.0 > wall_c { room1 - a1 } else { a0 - room0 };
    past < PAST_LEAF_M && others.iter().any(|o| (o[at] - lat) * (c[at] - lat) < 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_leaf_across_a_narrow_hall_parts_it_and_one_beside_or_in_a_wide_hall_does_not() {
        // a 1.0 m hall along w; the doorway at w = -5 in its wall at s = 0, another at w = -2
        let (hole, c, hall) = ([-0.12, 0.0, -5.43, -4.57], [-0.06, -5.0], [0.0, 1.0, -8.0, 0.0]);
        let leaf = |hinge| leaf_box(hole, c, true, hall, Some(hinge));
        assert!(leaf_parts_a_hall(leaf(true), c, true, hall, &[[1.06, -2.0]]), "between the two doorways");
        assert!(!leaf_parts_a_hall(leaf(false), c, true, hall, &[[1.06, -2.0]]), "beyond both");
        assert!(leaf_parts_a_hall(leaf(false), c, true, hall, &[[1.06, -7.0]]), "between, from the other side");
        assert!(!leaf_parts_a_hall(leaf(true), c, true, [0.0, 1.6, -8.0, 0.0], &[[1.66, -2.0]]), "room to pass");
        assert!(!leaf_parts_a_hall(leaf(true), c, true, hall, &[]), "a hall with no other doorway");
        // the same turned: a hall along s
        let t = |r: [f64; 4]| [r[2], r[3], r[0], r[1]];
        let (hole, c, hall) = (t(hole), [c[1], c[0]], t(hall));
        assert!(leaf_parts_a_hall(leaf_box(hole, c, false, hall, Some(true)), c, false, hall, &[[-2.0, 1.06]]));
        assert!(!leaf_parts_a_hall(leaf_box(hole, c, false, hall, Some(false)), c, false, hall, &[[-2.0, 1.06]]));
    }

    #[test]
    fn knots_map_monotonically_and_refuse_a_fold_or_a_wild_stretch() {
        let k = Knots::new(vec![(0.0, -4.0), (6.6, 1.0), (7.7, 2.3), (8.0, 2.6)]).unwrap();
        assert!((k.at(0.0) + 4.0).abs() < 1e-9 && (k.at(8.0) - 2.6).abs() < 1e-9);
        assert!((k.at(7.15) - 1.65).abs() < 1e-9);
        assert!(Knots::new(vec![(0.0, 0.0), (5.0, -6.0), (16.0, -5.0)]).is_none(), "folds back");
        assert!(Knots::new(vec![(0.0, 0.0), (5.0, -15.0), (16.0, -17.0)]).is_none(), "3:1 stretch");
    }

    #[test]
    fn a_sunset_template_raster_has_partitions_and_no_wall_in_a_doorway() {
        let plans = eo_kit::house_plans::all();
        for id in ["sunset-classic", "sunset-doelger-master", "sunset-terrazzo-open"] {
            let hp = plans.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("missing {id}"));
            for (k, lv) in hp.levels.iter().enumerate() {
                let walls = partitions(hp, k, true);
                assert!(walls.len() >= 6, "{id} L{k}: {} walls", walls.len());
                for d in &lv.doors {
                    let c = door_cut(d);
                    let mid = [(c[0] + c[2]) / 2.0, (c[1] + c[3]) / 2.0];
                    assert!(!walls.iter().any(|w| rect_contains(*w, mid[0], mid[1])), "{id} L{k} door {} blocked", d.id);
                }
                for r in &lv.rooms {
                    for rc in r.all_rects() {
                        let mid = [(rc[0] + rc[2]) / 2.0, (rc[1] + rc[3]) / 2.0];
                        assert!(
                            !walls.iter().any(|w| rect_contains(*w, mid[0], mid[1]) && (w[2] - w[0]).min(w[3] - w[1]) > 0.2),
                            "{id} L{k} room {} walled",
                            r.id
                        );
                    }
                }
            }
        }
        // Verify multi-rect L-shaped living and tandem_garage have zero dividing wall along their internal seam.
        let dm = plans.iter().find(|p| p.id == "sunset-doelger-master").unwrap();
        let l0_walls = partitions(dm, 0, true);
        assert!(!l0_walls.iter().any(|w| rect_contains(*w, 2.0, 7.40)), "tandem_garage internal seam walled");
        let l1_walls = partitions(dm, 1, true);
        assert!(!l1_walls.iter().any(|w| rect_contains(*w, 5.88, 1.20)), "living tunnel-overhang internal seam walled");
    }

    /// A fixed plan's inner walls stand where its rooms end: none reaches into a room, and right
    /// behind a room's edge there is a wall or another room.
    #[test]
    fn a_fixed_plans_walls_stand_where_its_rooms_end() {
        let plans = eo_kit::house_plans::all();
        let fixed: Vec<_> = plans.iter().filter(|p| p.fixed).collect();
        assert!(fixed.len() >= 2, "the walk-in homes");
        for hp in fixed {
            for (k, lv) in hp.levels.iter().enumerate() {
                let walls = partitions(hp, k, false);
                let rooms: Vec<[f64; 4]> = lv.rooms.iter().flat_map(|r| r.all_rects()).collect();
                for w in &walls {
                    assert!((w[2] - w[0]).min(w[3] - w[1]) > 0.05, "{} L{k}: a sliver {w:?}", hp.id);
                    for r in &rooms {
                        let (dx, dy) = (w[2].min(r[2]) - w[0].max(r[0]), w[3].min(r[3]) - w[1].max(r[1]));
                        assert!(dx.min(dy) < 1e-6, "{} L{k}: wall {w:?} stands in room {r:?}", hp.id);
                    }
                }
                let (e, w, d) = (hp.exterior_wall_m, hp.front_width_m, hp.depth_m);
                let inside = |p: [f64; 2]| p[0] > e && p[0] < w - e && p[1] > e && p[1] < d - e;
                for r in &rooms {
                    let (mx, my) = ((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0);
                    for p in [[r[0] - 0.001, my], [r[2] + 0.001, my], [mx, r[1] - 0.001], [mx, r[3] + 0.001]] {
                        let held = walls.iter().chain(&rooms).any(|q| rect_contains(*q, p[0], p[1]));
                        assert!(held || !inside(p), "{} L{k}: nothing right behind room {r:?} at {p:?}", hp.id);
                    }
                }
            }
        }
    }

    #[test]
    fn entry_column_resolves_classic_tunnel_and_open_terrazzo_plans() {
        let plans = eo_kit::house_plans::all();
        let classic = plans.iter().find(|p| p.id == "sunset-classic").unwrap();
        assert_eq!(entry_column(classic, 1), Some((6.62, 7.72, 5.03)));
        assert_eq!(tunnel_void_front_y(classic, 1), None);

        let doelger = plans.iter().find(|p| p.id == "sunset-doelger-master").unwrap();
        assert_eq!(entry_column(doelger, 1), Some((6.00, 7.72, 5.75)));
        assert_eq!(tunnel_void_front_y(doelger, 1), Some(2.15));

        let open = plans.iter().find(|p| p.id == "sunset-terrazzo-open").unwrap();
        assert_eq!(entry_column(open, 1), Some((6.00, 7.72, 3.88)));
        assert_eq!(tunnel_void_front_y(open, 1), None);
    }

    #[test]
    fn ds91422_doelger_blueprint_fits_master_plan_with_daylight_craft_and_vestibule_door() {
        let _held = crate::lab::test_toggles(); // one test at a time sets the row houses' switches
        let prev_bp = eo_kit::house_plans::doelger_blueprint();
        let prev_ent = crate::kit::enterable_houses();
        let prev_detail = crate::enterable::house_interior_detail();
        let prev_bay = eo_kit::archetypes::stucco_row::open_bay_windows();
        eo_kit::house_plans::set_doelger_blueprint(true);
        crate::kit::set_enterable_houses(true);
        crate::enterable::set_house_interior_detail(true);
        assert!(eo_kit::house_plans::doelger_active(), "doelger_active must be true");

        // Synthetic sf-building-ds91422 envelope matching its real surveyed lot
        // (width = 7.62 m, wrear = -13.90 m, raw +1.10 m front bay jog in `ring`,
        // w_leaf = -5.75 m, flat 1.85 m tunnel vestibule, 15 sunlit risers starting at w = -1.85 m,
        // 5-part curved barrel bay & recessed vestibule door).
        let bs = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let ring = vec![[0.0, 1.10], [5.40, 1.10], [5.40, 0.0], [7.62, 0.0], [7.62, -13.90], [0.0, -13.90]];
        let floor = 10.0;
        let mut plan = eo_kit::elevation::Plan::empty();
        plan.base_y = floor;
        plan.storeys = vec![
            eo_kit::elevation::Storey { index: 0, height: 2.78, y0: 0.0, y1: 2.78, use_: "garage".into(), extra: eo_kit::js::J::Null },
            eo_kit::elevation::Storey { index: 1, height: 3.02, y0: 2.78, y1: 5.80, use_: "upper".into(), extra: eo_kit::js::J::Null },
        ];
        // Flat roof slab over straightened footprint
        let rect_ring = vec![[0.0, 0.0], [7.62, 0.0], [7.62, -13.90], [0.0, -13.90]];
        plan.add_prism(eo_kit::elevation::PartArgs {
            kind: "roof-slab".into(),
            slot: "roof".into(),
            points: rect_ring.iter().map(|p| eo_kit::frame::P2::new(p[0], p[1])).collect(),
            y0: floor + 5.50,
            y1: floor + 5.80,
            side_faces: Some(false),
            ..Default::default()
        });
        // 5-part curved barrel bay glass panes projecting +0.75 m past front wall
        let bay_pts: [[f64; 2]; 6] = [
            [0.65, 0.0],
            [1.15, 0.56],
            [2.05, 0.75],
            [3.65, 0.75],
            [4.55, 0.56],
            [5.05, 0.0],
        ];
        for pair in bay_pts.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            let u = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
            let pb = eo_kit::frame::Basis { origin: a, u, n: [-u[1], u[0]] };
            plan.add_box(
                &pb,
                eo_kit::elevation::PartArgs::new("glass", "glass", 0.05, len - 0.05, floor + 3.33, floor + 5.13, 0.0, 0.02)
                    .meta(serde_json::json!({ "part": "barrel-bay-glass" })),
            );
        }
        // Recessed tunnel vestibule-to-garage cheek door at w = -1.45..-0.61
        plan.add_box(
            &bs,
            eo_kit::elevation::PartArgs::new("vestibule-door", "door", 5.855, 5.895, floor + 0.035, floor + 2.05, -1.426, -0.646)
                .meta(serde_json::json!({ "part": "vestibule-garage-door" })),
        );
        // Wrought-iron tunnel gate marker so prefer_tunnel selects Option A
        plan.add_box(
            &bs,
            eo_kit::elevation::PartArgs::new("gate-picket", "iron", 5.95, 7.45, floor + 0.04, floor + 2.55, -0.14, -0.10)
                .meta(serde_json::json!({ "gate_aperture": "front-entry", "hinge": { "s": 7.45, "w": -0.12 } })),
        );
        // 15 sunlit risers starting behind the 1.85 m flat vestibule up to w_leaf = -5.75 m
        let mut steps = Vec::new();
        for i in 1..=15 {
            let w1 = -1.85 - (i - 1) as f64 * 0.250;
            let y1 = floor + i as f64 * (2.78 / 15.0);
            let idx = plan
                .add_box(&bs, eo_kit::elevation::PartArgs::new("stoop-step", "base", 5.93, 7.42, floor, y1, -5.75, w1))
                .unwrap();
            steps.push(plan.parts[idx].clone());
        }
        let door = FrontDoor {
            aperture: "front-entry".into(),
            edge: Some(0),
            basis: bs,
            s0: 6.18,
            s1: 7.12,
            y0: floor + 2.80,
            y1: floor + 4.85,
            w0: -5.77,
            w1: -5.73,
            hinge_s: 6.18,
            hinge_w: -5.75,
            recess_s0: 5.93,
            recess_s1: 7.42,
            steps,
        };
        let mut classified = eo_kit::classify::Classified::default();
        classified.archetype = eo_kit::classify::STUCCO_ROW;
        classified.record_id = "sf-building-ds91422".into();
        let frame = eo_kit::frame::footprint_frame(
            &ring.iter().map(|p| eo_kit::frame::P2::new(p[0], p[1])).collect::<Vec<_>>(),
            0,
            &eo_kit::frame::FrameOptions::default(),
        )
        .unwrap();
        let planned = eo_kit::pipeline::Planned {
            classified,
            frame,
            front: eo_kit::street::FrontChoice { index: 0, source: "street", distance: Some(4.0), occluded: Some(false) },
            street_returns: vec![],
            spec: eo_kit::js::J::Null,
            plan,
            stripped: vec![],
        };

        let master = eo_kit::house_plans::all().iter().find(|p| p.id == "sunset-doelger-master").expect("sunset-doelger-master");
        let direct = fit_template(master, &planned, &door, floor, &ring, 161917);
        assert!(direct.is_ok(), "direct fit_template(sunset-doelger-master) failed: {:?}", direct.err());

        let res = fit(&planned, &door, floor, &ring, 161917);
        let inner = res.expect("ds91422 with w_leaf=-5.75 and wrear=-13.90 must fit sunset-doelger-master");
        assert_eq!(inner.template, Some("sunset-doelger-master"));

        // Verify all key rooms exist and are non-degenerate (including walkable entry_porch_top)
        for req_id in [
            "living",
            "entry_porch_top",
            "dining",
            "center_patio",
            "nook",
            "kitchen",
            "bath_main",
            "bath_wc",
            "bed_left",
            "bed_right",
            "tandem_garage",
            "laundry_mech",
            "lower_bath",
            "garden_family",
        ] {
            let rm = inner.rooms.iter().find(|r| r.id == req_id).unwrap_or_else(|| panic!("missing room {req_id}"));
            assert!(rm.rect[1] - rm.rect[0] > 0.5 && rm.rect[3] - rm.rect[2] > 0.5, "degenerate room {req_id}: {:?}", rm.rect);
        }

        // Verify all Doelger daylight & architectural craft vectors are populated
        assert!(inner.sky_cutouts.len() >= 5, "expected >=5 sky_cutouts (patio + lightwell + 3 skylights), got {}", inner.sky_cutouts.len());
        assert!(inner.bay_glass_facets.len() >= 5, "expected 5 barrel bay facets, got {}", inner.bay_glass_facets.len());
        assert!(inner.arched_passages.len() >= 2, "expected scalloped dining + foyer arches, got {}", inner.arched_passages.len());
        assert!(inner.coved_rooms.len() >= 2, "expected coved living & dining ceilings, got {}", inner.coved_rooms.len());
        assert!(!inner.bath_vaults.is_empty(), "expected split-bath barrel vault in bath_main");

        // The back stair's door, open, leaves the 1.0 m hall free: its leaf stands on the stair's side
        let stair = inner.interactive_doors.iter().find(|d| d.id == "L1_d15").expect("the back stair's door");
        let (hall, bs) = (inner.rooms.iter().find(|r| r.storey == 1 && r.id == "center_hall").expect("centre hall"), door.basis);
        let hinge = glam::DVec3::from_array(stair.hinge);
        let open = hinge + glam::DQuat::from_rotation_y(stair.swing_rad) * (glam::DVec3::from_array(stair.closed_centre) - hinge);
        let s = (open.x - bs.origin[0]) * bs.u[0] + (open.z - bs.origin[1]) * bs.u[1];
        assert!(s < hall.rect[0] || s > hall.rect[1], "the open leaf stands in the hall at s = {s:.2}");

        // Verify tunnel vestibule-to-garage side door is emitted as a closed interactive door snapped
        // to the stucco cheek cutout (preventing any bright white void gap from the tunnel arch!)
        let vest_door = inner
            .interactive_doors
            .iter()
            .find(|d| (d.from == "tunnel_vestibule" && d.to == "tandem_garage") || (d.from == "tandem_garage" && d.to == "tunnel_vestibule"))
            .expect("missing interactive tunnel_vestibule <-> tandem_garage door");
        assert!((vest_door.closed_box.w0 - (-1.456)).abs() < 0.04 && (vest_door.closed_box.w1 - (-0.616)).abs() < 0.04, "vestibule door misaligned: {:?}", vest_door.closed_box);

        // Verify NO floor or ceiling vertex protrudes into the raw +1.10 m front-bay jog past the +0.75 m barrel bay!
        for (_, polys) in &inner.floors {
            for poly in polys {
                for p in poly {
                    assert!(p[1] <= 0.72, "floor slab pokes past barrel bay shell: y={}", p[1]);
                }
            }
        }
        for (_, _, polys) in &inner.ceilings {
            for poly in polys {
                for p in poly {
                    assert!(p[1] <= 0.72, "ceiling slab pokes past barrel bay shell: y={}", p[1]);
                }
            }
        }

        // Verify roof-slab openings cut cleanly around every sky_cutout
        let mut roof_plan = planned.plan.clone();
        let sky_rects: Vec<[f64; 4]> = inner.sky_cutouts.iter().map(|c| c.rect).collect();
        eo_kit::elevation::cut_roof_slab_openings(&mut roof_plan, &bs, &sky_rects);
        let slab_count = roof_plan.parts.iter().filter(|p| p.kind == "roof-slab").count();
        assert!(slab_count >= 5, "expected subdivided roof-slab pieces around cutouts, got {slab_count}");

        eo_kit::house_plans::set_doelger_blueprint(prev_bp);
        crate::kit::set_enterable_houses(prev_ent);
        crate::enterable::set_house_interior_detail(prev_detail);
        eo_kit::archetypes::stucco_row::set_open_bay_windows(prev_bay);
    }

    /// A one-storey house 10 m deep with its door at `door_s` and a window centred at `window_s`.
    fn house(ring: &[[f64; 2]], door_s: f64, sill: f64, window_s: Option<f64>) -> (eo_kit::pipeline::Planned, FrontDoor) {
        let floor = 10.0;
        let bs = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let mut plan = eo_kit::elevation::Plan::empty();
        plan.base_y = floor;
        plan.storeys = vec![eo_kit::elevation::Storey { index: 0, height: 2.8, y0: 0.0, y1: 2.8, use_: "upper".into(), extra: eo_kit::js::J::Null }];
        if let Some(s) = window_s {
            plan.add_box(&bs, eo_kit::elevation::PartArgs::new("glass", "glass", s - 0.6, s + 0.6, floor + 0.9, floor + 2.2, -0.02, 0.0));
        }
        let points: Vec<_> = ring.iter().map(|p| eo_kit::frame::P2::new(p[0], p[1])).collect();
        let frame = eo_kit::frame::footprint_frame(&points, 0, &eo_kit::frame::FrameOptions::default()).unwrap();
        let planned = eo_kit::pipeline::Planned {
            classified: eo_kit::classify::Classified::default(),
            frame,
            front: eo_kit::street::FrontChoice { index: 0, source: "street", distance: Some(4.0), occluded: Some(false) },
            street_returns: vec![],
            spec: eo_kit::js::J::Null,
            plan,
            stripped: vec![],
        };
        let door = FrontDoor {
            aperture: "front".into(),
            edge: Some(0),
            basis: bs,
            s0: door_s - 0.45,
            s1: door_s + 0.45,
            y0: floor + 0.02 + sill,
            y1: floor + 2.1 + sill,
            w0: -0.22,
            w1: -0.18,
            hinge_s: door_s - 0.45,
            hinge_w: -0.2,
            recess_s0: door_s - 0.5,
            recess_s1: door_s + 0.5,
            steps: vec![],
        };
        (planned, door)
    }

    fn fixed_plan(id: &str) -> &'static HousePlan {
        let json = r#"{"id":"ID","archetype":"x","storeys":1,"front_width_m":6,"depth_m":9,"exterior_wall_m":0.2,
            "opt_in":true,"fixed":true,
            "needs":{"sill_m":[0,0.1],"openings":[{"id":"pane","at":[4.2,0],"width_m":1.2,"sill_m":0.9,"head_m":2.2}]},
            "levels":[{"height_m":2.7,
              "rooms":[{"id":"front","kind":"living","rect":[0.2,0.2,5.8,4.5]},{"id":"back","kind":"bedroom","rect":[0.2,4.62,5.8,8.8]}],
              "doors":[{"id":"in","from":"outside","to":"front","at":[1.2,0.2],"width_m":0.9,"type":"entry"},
                       {"id":"mid","from":"front","to":"back","at":[3,4.56],"width_m":0.9}]}]}"#;
        Box::leak(Box::new(serde_json::from_str(&json.replace("ID", id)).expect("plan")))
    }

    const LOT: [[f64; 2]; 4] = [[0.0, 0.0], [6.4, 0.0], [6.4, -10.0], [0.0, -10.0]];

    fn rules(ring: &[[f64; 2]], sill: f64, window: Option<f64>) -> Vec<&'static str> {
        let (planned, door) = house(ring, 1.4, sill, window);
        let misses = fixed_fit(fixed_plan("t-rules"), &planned, &door, 10.0, ring).err().unwrap_or_default();
        misses.iter().map(|m| m.rule).collect()
    }

    #[test]
    fn a_fixed_plan_names_every_rule_it_fails() {
        assert!(rules(&LOT, 0.0, Some(4.4)).is_empty());
        let narrow = [[0.0, 0.0], [5.4, 0.0], [5.4, -10.0], [0.0, -10.0]];
        assert!(rules(&narrow, 0.0, Some(4.4)).contains(&"clear_width"));
        let shallow = [[0.0, 0.0], [6.4, 0.0], [6.4, -8.0], [0.0, -8.0]];
        assert!(rules(&shallow, 0.0, Some(4.4)).contains(&"clear_depth"));
        assert_eq!(rules(&LOT, 0.6, Some(4.4)), vec!["sill_height"]);
        assert_eq!(rules(&LOT, 0.0, None), vec!["window_missing"]);
        assert_eq!(rules(&LOT, 0.6, None), vec!["sill_height", "window_missing"]);
        let cut = [[0.0, 0.0], [6.4, 0.0], [6.4, -10.0], [3.0, -10.0], [3.0, -7.0], [0.0, -7.0]];
        assert_eq!(rules(&cut, 0.0, Some(4.4)), vec!["outline"]);
    }

    #[test]
    fn a_fixed_plan_keeps_its_size_plain_and_mirrored() {
        let hp = fixed_plan("t-rigid");
        for (door_s, window_s, mirror) in [(1.4, 4.4, false), (5.0, 2.0, true)] {
            let (planned, door) = house(&LOT, door_s, 0.0, Some(window_s));
            let inner = fit_template(hp, &planned, &door, 10.0, &LOT, 1).expect("fits");
            for r in hp.levels[0].rooms.iter() {
                let got = inner.rooms.iter().find(|q| q.id == r.id).expect("room").rect;
                let x = |v: f64| if mirror { 6.0 - v } else { v } + 0.2;
                let (a, b) = (x(r.rect[0]), x(r.rect[2]));
                for (g, w) in got.iter().zip([a.min(b), a.max(b), -r.rect[3], -r.rect[1]]) {
                    assert!((g - w).abs() < 1e-9, "{mirror} {}: {got:?}", r.id);
                }
            }
            assert!(inner.doors.iter().all(|d| (d.width - 0.9).abs() < 1e-9));
        }
    }

    /// Distance along a level ray to a box, both in (s, w).
    fn hit(o: [f64; 2], d: [f64; 2], b: [f64; 4]) -> Option<f64> {
        let (mut near, mut far) = (0.0_f64, f64::INFINITY);
        for i in 0..2 {
            let (lo, hi) = (b[2 * i], b[2 * i + 1]);
            if d[i].abs() < 1e-12 {
                if o[i] < lo || o[i] > hi {
                    return None;
                }
                continue;
            }
            let (a, c) = ((lo - o[i]) / d[i], (hi - o[i]) / d[i]);
            near = near.max(a.min(c));
            far = far.min(a.max(c));
        }
        (near <= far).then_some(near)
    }

    #[test]
    fn the_shells_wall_stands_clear_of_a_fixed_plans_rooms() {
        use eo_kit::elevation::PartArgs;
        let hp = fixed_plan("t-clear");
        // the far side wall runs askew: its back stands 0.15 m deep in the front room
        let lot = [[0.0, 0.0], [6.1, 0.0], [6.4, -10.0], [0.0, -10.0]];
        let len = 0.3_f64.hypot(10.0);
        let side = eo_kit::frame::Basis { origin: [6.1, 0.0], u: [0.3 / len, -10.0 / len], n: [10.0 / len, 0.3 / len] };
        let (mut planned, door) = house(&lot, 1.4, 0.0, Some(4.4));
        // both side walls, and a storey above that no room reaches
        let far = eo_kit::frame::Basis { origin: [0.0, -10.0], u: [0.0, 1.0], n: [-1.0, 0.0] };
        planned.plan.add_box(&side, PartArgs::new("wall", "wall", 0.0, len, 10.0, 15.6, -0.28, 0.0));
        planned.plan.add_box(&far, PartArgs::new("wall", "wall", 0.0, 10.0, 10.0, 15.6, -0.28, 0.0));
        let inner = fit_template(hp, &planned, &door, 10.0, &lot, 1).expect("fits");
        let bs = door.basis;
        let shell = |plan: &eo_kit::elevation::Plan, p: [f64; 3]| {
            plan.parts.iter().filter(|q| q.kind.starts_with("wall")).any(|q| {
                let (x, z) = bs.at(p[0], p[1]);
                let (dx, dz) = (x - q.basis.origin[0], z - q.basis.origin[1]);
                let (s, w) = (dx * q.basis.u[0] + dz * q.basis.u[1], dx * q.basis.n[0] + dz * q.basis.n[1]);
                s > q.s0 && s < q.s1 && w > q.w0 && w < q.w1 && p[2] > q.y0 && p[2] < q.y1
            })
        };
        // inside the front room's right wall face, half way back
        let room = inner.rooms.iter().find(|r| r.id == "front").expect("front");
        let at = |past: f64, y: f64| [room.rect[1] + past, -1.0, y];
        assert!(shell(&planned.plan, at(-0.01, 11.0)), "the test's wall must stand in the room to begin with");
        let before = planned.plan.parts.clone();
        assert!(clear_rooms(&mut planned.plan, &inner) >= 1);
        // clear of the room and of its lining, whole behind them and above the ceiling
        for r in &inner.rooms {
            for i in 0..=20 {
                let w = r.rect[2] + (r.rect[3] - r.rect[2]) * f64::from(i) / 20.0;
                for s in [r.rect[0] - 0.9 * LINER_M, r.rect[0], r.rect[1], r.rect[1] + 0.9 * LINER_M] {
                    assert!(!shell(&planned.plan, [s, w, 11.0]), "{} {s} {w}", r.id);
                }
            }
        }
        assert!(shell(&planned.plan, at(-0.01, 14.0)) && shell(&planned.plan, at(0.1, 11.0)));
        // the street side: the same faces, each still one piece
        let fronts = |parts: &[Part]| -> Vec<[f64; 5]> { parts.iter().filter(|p| p.kind == "wall" && p.w1 == 0.0).map(|p| [p.s0, p.s1, p.y0, p.y1, p.w1]).collect() };
        assert_eq!(fronts(&before), fronts(&planned.plan.parts));
        assert_eq!(before.iter().filter(|p| p.kind != "wall").count(), planned.plan.parts.iter().filter(|p| !p.kind.starts_with("wall")).count());
        assert!(planned.plan.parts.iter().all(|p| p.kind != "wall-back" || p.edge.is_none()));
        // a second pass finds nothing left, and a house without a fixed plan loses nothing
        assert_eq!(clear_rooms(&mut planned.plan, &inner), 0);
        let mut other = before.clone();
        std::mem::swap(&mut planned.plan.parts, &mut other);
        let open = Interior { plan_pose: None, ..inner.clone() };
        assert_eq!(clear_rooms(&mut planned.plan, &open), 0);
        assert_eq!(format!("{:?}", planned.plan.parts), format!("{before:?}"));
    }

    /// The survey has a bay where the kit draws a flat front: the plan's own wall stays behind the
    /// facade there as beside it, and out of the plane of its paint.
    #[test]
    fn a_fixed_plans_wall_stays_behind_a_front_drawn_flat_before_a_surveyed_bay() {
        let hp = fixed_plan("t-flat");
        let jogged = [[0.0, 0.0], [3.2, 0.0], [3.6, 0.7], [6.0, 0.7], [6.4, 0.0], [6.4, -10.0], [0.0, -10.0]];
        for thick in [0.2, 0.28] {
            let (mut planned, door) = house(&LOT, 1.4, 0.0, Some(4.4));
            planned.plan.envelope.wall_thickness = thick;
            for ring in [&LOT[..], &jogged[..]] {
                let inner = fit_template(hp, &planned, &door, 10.0, ring, 1).expect("fits");
                // but for the lining of a window's hole, which runs out to its pane
                let proud: Vec<_> = inner
                    .walls
                    .iter()
                    .filter(|b| b.w1 > -0.2 + LINER_M + 1e-6 && b.s1 - b.s0 > REVEAL_M + 1e-6 && b.y1 - b.y0 > REVEAL_M + 1e-6)
                    .map(|b| [b.s0, b.s1, b.y0, b.y1, b.w0, b.w1])
                    .collect();
                assert!(proud.is_empty(), "{} corners, facade {thick} m: {proud:?}", ring.len());
                // and the lining still closes the room beside the window
                assert!(inner.walls.iter().any(|b| b.w1 > -0.2 && b.s0 < 5.4 && b.s1 > 5.4 && b.y0 < 11.0 && b.y1 > 12.0));
            }
        }
    }

    #[test]
    fn a_bays_lining_and_street_paint_stay_out_of_a_fixed_plans_room() {
        use eo_kit::elevation::PartArgs;
        use eo_kit::frame::P2;
        let hp = fixed_plan("t-bay");
        let (mut planned, door) = house(&LOT, 1.4, 0.0, Some(4.4));
        let inner = fit_template(hp, &planned, &door, 10.0, &LOT, 1).expect("fits");
        let bs = door.basis;
        let face = inner.rooms.iter().find(|r| r.id == "front").expect("front").rect[3];
        // the bay's own lining 6 mm proud of the room's wall, its apron and its head
        planned.plan.add_box(&bs, PartArgs::new("bay-liner", "interiorPlaster", 3.8, 5.0, 10.0, 10.8, face - 0.006, 0.015));
        let ring = [[3.6, -0.06], [3.9, 0.6], [4.9, 0.6], [5.2, -0.06]].map(|[s, w]| {
            let (x, z) = bs.at(s, w);
            P2::new(x, z)
        });
        for (y0, y1) in [(9.8, 10.5), (12.3, 13.0)] {
            planned.plan.add_prism(PartArgs { kind: "bay".into(), slot: "wall".into(), points: ring.to_vec(), y0, y1, ..Default::default() });
        }
        let soffits = |plan: &eo_kit::elevation::Plan| -> Vec<Part> { plan.parts.iter().filter(|p| p.kind == "bay-soffit").cloned().collect() };
        clear_rooms(&mut planned.plan, &inner);
        let liner = planned.plan.parts.iter().find(|p| p.kind == "bay-liner").expect("liner");
        assert!(liner.w0 >= face + LINER_M - 1e-9 && liner.w1 == 0.015, "{} {}", liner.w0, liner.w1);
        assert!(soffits(&planned.plan).is_empty(), "the house has no plaster of its own");
        planned.plan.materials.insert(ROOM_PLASTER.into(), "scanned-painted-plaster".into());
        for _ in 0..2 {
            clear_rooms(&mut planned.plan, &inner);
            // one, under the head and not under the apron, its edge behind the bay's face
            let found = soffits(&planned.plan);
            let [soffit] = found.as_slice() else { panic!("{} soffits", found.len()) };
            assert!(soffit.y0 < 12.3 && soffit.y0 > 12.29 && soffit.y1 > 12.3 && soffit.slot == ROOM_PLASTER && soffit.edge.is_none());
            let eo_kit::elevation::Shape::Prism(points) = &soffit.shape else { panic!("a prism") };
            let outline = ring.map(|p| [p.x, p.z]);
            assert!(points.len() == 4 && points.iter().all(|p| eo_player_free_point_in_ring([p.x, p.z], &outline)));
        }
        let open = Interior { plan_pose: None, ..inner.clone() };
        planned.plan.parts.retain(|p| p.kind != "bay-soffit");
        clear_rooms(&mut planned.plan, &open);
        assert!(soffits(&planned.plan).is_empty(), "a house without a fixed plan");
    }

    /// The wall and the rain sill of the window a bay took the place of end under the bay's board,
    /// and the board lies at the sill of its panes. What is beside the board, below it or over it
    /// stays, and so does every part of a house without a fixed plan.
    #[test]
    fn a_bays_board_has_no_ledge_of_the_front_over_it() {
        use eo_kit::elevation::{PartArgs, Shape};
        let hp = fixed_plan("t-board");
        let (mut planned, door) = house(&LOT, 1.4, 0.0, Some(4.4));
        let inner = fit_template(hp, &planned, &door, 10.0, &LOT, 1).expect("fits");
        let bs = door.basis;
        let ahead = eo_kit::frame::Basis { origin: [bs.origin[0] + 0.7 * bs.n[0], bs.origin[1] + 0.7 * bs.n[1]], ..bs };
        let plan = &mut planned.plan;
        plan.parts.clear();
        // the board 5 cm into the room, its apron, a jamb; the pane of the bay 0.7 m before the wall
        plan.add_box(&bs, PartArgs::new("bay-sill", "frame", 3.6, 5.4, 10.468, 10.524, -0.25, 0.024));
        plan.add_box(&bs, PartArgs::new("trim", "frame", 3.65, 5.35, 10.388, 10.468, -0.23, -0.19));
        plan.add_box(&bs, PartArgs::new("trim", "frame", 3.6, 3.7, 10.468, 12.4, -0.23, -0.19));
        plan.add_box(&ahead, PartArgs::new("glass", "glass", 3.8, 5.2, 10.55, 12.3, -0.02, -0.01));
        // the wall under the old window, its rain sill, a course along the whole front, the wall beside
        plan.add_box(&bs, PartArgs::new("wall", "wall", 3.7, 5.3, 10.0, 10.589, -0.15, 0.0));
        let sill = |s0, s1, y: f64| PartArgs::profile("jamb", "trim", s0, s1, vec![[-0.15, y], [0.05, y - 0.018], [0.05, y - 0.055], [-0.15, y - 0.04]]);
        plan.add_profile(&bs, sill(3.65, 5.35, 10.589));
        plan.add_profile(&bs, sill(0.5, 5.9, 10.6));
        plan.add_box(&bs, PartArgs::new("wall", "wall", 5.3, 6.0, 10.0, 12.8, -0.15, 0.0));
        // the head: its lining, the wall over the old window 5 cm under it, that window's bead and stone
        plan.add_box(&bs, PartArgs::new("bay-liner", "interiorPlaster", 3.69, 5.31, 12.272, 12.306, -0.206, 0.015));
        plan.add_box(&bs, PartArgs::new("wall", "wall", 3.7, 5.3, 12.22, 12.8, -0.15, 0.0));
        plan.add_profile(&bs, PartArgs::profile("jamb", "wall", 3.7, 5.3, vec![[-0.045, 12.22], [0.006, 12.214], [0.0, 12.265]]));
        plan.add_box(&bs, PartArgs::new("trim", "trim", 3.6, 5.4, 12.22, 12.31, 0.0, 0.06));
        // its moulding just over the lining, and the room's own casing on the inner face
        plan.add_profile(&bs, PartArgs::profile("window-head", "trim", 3.57, 5.43, vec![[0.0, 12.3], [0.09, 12.38], [0.0, 12.43]]));
        plan.add_box(&bs, PartArgs::new("casing", "frame", 3.6, 5.4, 12.288, 12.405, -0.23, -0.19));
        let before = plan.parts.clone();
        let same = |a: &[Part], b: &[Part]| format!("{a:?}") == format!("{b:?}");

        let open = Interior { plan_pose: None, ..inner.clone() };
        assert_eq!(clear_rooms(plan, &open), 0);
        assert!(same(&before, &plan.parts), "a house without a fixed plan");

        assert_eq!(level_bay_boards(plan, &inner, &inner.plan_pose.as_ref().expect("pose").basis), 7);
        let of = |kind: &str| -> Vec<[f64; 4]> { plan.parts.iter().filter(|p| p.kind == kind).map(|p| [p.s0, p.s1, p.y0, p.y1]).collect() };
        let near = |got: Vec<[f64; 4]>, want: &[[f64; 4]]| {
            assert!(got.len() == want.len() && got.iter().flatten().zip(want.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-9), "{got:?} {want:?}");
        };
        // the board and, from its edge to the pane's room side, the one behind it
        near(of("bay-sill"), &[[3.6, 5.4, 10.496, 10.552], [0.0, 0.0, 10.496, 10.552]]);
        let seat = plan.parts.iter().find(|p| p.id.ends_with(":seat")).expect("seat");
        let Shape::Prism(points) = &seat.shape else { panic!("a prism") };
        let want = [[3.8, 0.024], [3.8, 0.678], [5.2, 0.678], [5.2, 0.024]].map(|[s, w]| bs.at(s, w));
        assert!(points.len() == 4 && points.iter().zip(want).all(|(p, q)| (p.x - q.0).hypot(p.z - q.1) < 1e-9), "{points:?} {want:?}");
        near(of("trim"), &[[3.65, 5.35, 10.388, 10.496], [3.6, 3.7, 10.468, 12.4], [3.6, 3.69, 12.22, 12.31], [5.31, 5.4, 12.22, 12.31]]);
        near(of("wall"), &[[3.7, 5.3, 10.0, 10.496], [5.3, 6.0, 10.0, 12.8], [3.7, 5.3, 12.289, 12.8]]);
        near(of("bay-liner"), &[[3.69, 5.31, 12.272, 12.306]]);
        near(of("window-head"), &[[3.57, 3.69, 12.3, 12.43], [5.31, 5.43, 12.3, 12.43]]);
        near(of("casing"), &[[3.6, 5.4, 12.288, 12.405]]);
        near(of("jamb"), &[[0.5, 3.6, 10.545, 10.6], [5.4, 5.9, 10.545, 10.6]]);
        assert!(plan.parts.iter().filter(|p| p.kind == "jamb").all(|p| matches!(p.shape, Shape::Profile(_))));
        let ids: std::collections::BTreeSet<_> = plan.parts.iter().map(|p| p.id.clone()).collect();
        assert_eq!(ids.len(), plan.parts.len());
        // a second pass finds nothing left
        let after = plan.parts.clone();
        assert_eq!(level_bay_boards(plan, &inner, &inner.plan_pose.as_ref().expect("pose").basis), 0);
        assert!(same(&after, &plan.parts));
    }

    /// The same on the city's own houses: in the walk-in home nothing of the front stands between
    /// the board and its panes, and of the bays round it without a fixed plan every triangle stays.
    #[test]
    fn the_citys_bays_lose_their_ledge_in_a_fixed_plan_and_nothing_else() {
        use eo_kit::archetypes::stucco_row::{open_bay_windows, set_open_bay_windows, set_storey_heights, storey_heights};
        use eo_kit::house_plans::{doelger_blueprint, set_doelger_blueprint};
        use eo_kit::mesh::{Clamp, Sink, emit_part};
        // the row houses as the play look plans them; the switches go back when the test ends
        struct Back(bool, bool, bool);
        impl Drop for Back {
            fn drop(&mut self) {
                set_open_bay_windows(self.0);
                set_storey_heights(self.1);
                set_doelger_blueprint(self.2);
            }
        }
        let _held = crate::lab::test_toggles();
        let _back = Back(open_bay_windows(), storey_heights(), doelger_blueprint());
        set_open_bay_windows(true);
        set_storey_heights(true);
        set_doelger_blueprint(true);
        let root = eo_kit::repo_root().expect("repo root");
        let (city, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        let frame = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
        let (cx, cz) = frame.to_plan(-122.495155, 37.741850);
        let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
        let away = |i: usize| kc.records[i].polygon.iter().map(|p| (p.x - cx).hypot(p.z - cz)).fold(f64::MAX, f64::min);
        let mut order: Vec<(f64, usize)> = (0..kc.records.len()).filter(|i| !kc.excluded.contains(i)).map(|i| (away(i), i)).filter(|a| a.0 < 250.0).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let hp = eo_kit::house_plans::all().iter().find(|p| p.id == "walk-in-stucco-home").expect("plan");
        let ring = |i: usize| -> Vec<[f64; 2]> { eo_street::grounding::open_ring(&kc.records[i].polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>()) };
        let bytes = |planned: &eo_kit::pipeline::Planned| {
            let (mut clamp, mut mesh) = (Clamp::new(&planned.plan, &planned.frame), Sink::default());
            for part in &planned.plan.parts {
                emit_part(&mut mesh, part, &mut clamp);
            }
            format!("{:?} {:?}", mesh.positions, mesh.normals)
        };
        // one flat board from the room to 6 cm before the panes, where their frames stand
        let probe = |plan: &eo_kit::elevation::Plan, board: &Part| -> (usize, f64, Vec<String>) {
            let panes: Vec<&Part> = plan.parts.iter().filter(|p| p.kind == "glass" && p.is_box() && p.y0 > board.y1 - 0.02 && p.y0 < board.y1 + 0.01).collect();
            let near_pane = |x: f64, z: f64| {
                panes.iter().any(|p| {
                    let (dx, dz) = (x - p.basis.origin[0], z - p.basis.origin[1]);
                    let (s, w) = (dx * p.basis.u[0] + dz * p.basis.u[1], dx * p.basis.n[0] + dz * p.basis.n[1]);
                    s > p.s0 - 0.2 && s < p.s1 + 0.2 && w > p.w0 - 0.06 && w < p.w1 + 0.5
                })
            };
            let (mut probes, mut reach, mut bad) = (0, f64::MIN, vec![]);
            for a in 0..(((board.s1 - board.s0 - 0.4) / 0.05) as usize) {
                let s = board.s0 + 0.2 + a as f64 * 0.05;
                for b in 0..60 {
                    let w = board.w0 + 0.003 + b as f64 * 0.02;
                    let (x, z) = board.basis.at(s, w);
                    if near_pane(x, z) || w > 1.0 {
                        break;
                    }
                    let top = plan
                        .parts
                        .iter()
                        .filter(|p| p.y1 < board.y1 + 0.2 && p.y1 > board.y1 - 1.0)
                        .filter(|p| match &p.shape {
                            Shape::Prism(ring) => eo_player_free_point_in_ring([x, z], &ring.iter().map(|q| [q.x, q.z]).collect::<Vec<_>>()),
                            Shape::Box => p.basis.origin == board.basis.origin && p.basis.u == board.basis.u && s > p.s0 && s < p.s1 && w > p.w0 && w < p.w1,
                            _ => false,
                        })
                        .map(|p| p.y1)
                        .fold(f64::MIN, f64::max);
                    probes += 1;
                    reach = reach.max(w);
                    if (top - board.y1).abs() > 1e-9 {
                        bad.push(format!("s {s:.2} w {w:.3}: {:+.4}", top - board.y1));
                    }
                }
            }
            (probes, reach, bad)
        };
        // the barrel bay's home too: its sill is a ring, behind which the room's floor lay open
        let tunnel = eo_kit::house_plans::all().iter().find(|p| p.id == "walk-in-stucco-home-tunnel").expect("plan");
        let barrel = order.iter().find_map(|&(_, i)| {
            let mut planned = eo_kit::pipeline::plan_building(&kc.records[i], &kc.world, i as u32, 0.0)?;
            let id = planned.plan.parts.iter().find(|p| p.kind == "bay-sill" && p.is_box())?.id.clone();
            let door = crate::shopfront_door::street_door(&planned)?;
            let inner = fit_template(tunnel, &planned, &door, 0.0, &ring(i), 1).ok()?;
            let was = planned.plan.parts.iter().find(|p| p.id == id)?.clone();
            let before = probe(&planned.plan, &was);
            clear_rooms(&mut planned.plan, &inner);
            let now = planned.plan.parts.iter().find(|p| p.id == id)?.clone();
            println!("{} barrel: before {} of {} off, board {:.3} -> {:.3}", kc.records[i].key, before.2.len(), before.0, was.y1, now.y1);
            Some((probe(&planned.plan, &now), before.2.len()))
        });
        let ((probes, reach, bad), open_before) = barrel.expect("a barrel bay near here takes the home");
        println!("barrel: {probes} probes to w {reach:.3}, {} off {:?}", bad.len(), &bad[..bad.len().min(6)]);
        assert!(bad.is_empty() && probes > 400 && reach > 0.4 && open_before > 100, "{open_before} {:?}", &bad[..bad.len().min(12)]);

        let mut home: Option<Interior> = None;
        let (mut others, mut refused) = (0, vec![format!("{} houses near", order.len())]);
        for (_, i) in order {
            let Some(mut planned) = eo_kit::pipeline::plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
            let Some(board) = planned.plan.parts.iter().find(|p| p.kind == "bay-sill" && p.is_box()).cloned() else { continue };
            let Some(door) = crate::shopfront_door::street_door(&planned) else { continue };
            if home.is_none() {
                let inner = match fit_template(hp, &planned, &door, 0.0, &ring(i), 1) {
                    Ok(inner) => inner,
                    Err(why) => {
                        refused.push(format!("{}: {why}", kc.records[i].key));
                        continue;
                    }
                };
                let ledges = |plan: &eo_kit::elevation::Plan, top: f64| -> Vec<String> {
                    plan.parts
                        .iter()
                        .filter(|p| p.basis.origin == board.basis.origin && p.basis.u == board.basis.u && p.y1 > top + 1e-6 && p.y1 < top + LEDGE_M)
                        .filter(|p| p.s0 > board.s0 && p.s1 < board.s1 && p.w0 > -0.4 && p.w1 < 0.2)
                        .map(|p| format!("{} {} s {:.3}..{:.3} y {:.3}..{:.3} w {:.3}..{:.3}", p.kind, p.slot, p.s0, p.s1, p.y0, p.y1, p.w0, p.w1))
                        .collect()
                };
                let hung = |plan: &eo_kit::elevation::Plan| -> Vec<String> {
                    let h = plan.parts.iter().find(|p| p.kind == "bay-liner" && p.is_box() && p.y0 > board.y1 + 0.5 && p.y1 - p.y0 < BOARD_UP_M).expect("the head's lining");
                    plan.parts
                        .iter()
                        .filter(|p| p.basis.origin == board.basis.origin && p.basis.u == board.basis.u && p.slot != "glass" && p.y0 > h.y0 - LEDGE_M)
                        .filter(|p| p.y0 < h.y0 - 1e-6 || (p.kind != "wall" && p.w1 > 0.0 && p.y0 < h.y1 + LEDGE_M))
                        .filter(|p| p.id != h.id)
                        .filter(|p| p.s0 < h.s1 - 0.01 && p.s1 > h.s0 + 0.01 && p.w0 > -0.4 && p.w1 < LEDGE_M)
                        .map(|p| format!("{} {} s {:.3}..{:.3} y {:.3}..{:.3} w {:.3}..{:.3}, lining {:.3}", p.kind, p.slot, p.s0, p.s1, p.y0, p.y1, p.w0, p.w1, h.y0))
                        .collect()
                };
                // the old window's casing and moulding as `--kit-detail` draws them (elevation.rs); that
                // switch is every building's, so a test beside others leaves it alone
                let over = planned.plan.parts.iter().find(|p| p.kind == "wall" && hung(&planned.plan).iter().any(|h| h.starts_with(&format!("wall wall s {:.3}..{:.3} y {:.3}", p.s0, p.s1, p.y0)))).expect("the wall over the hole").clone();
                let (s0, s1, y) = (over.s0, over.s1, over.y0);
                planned.plan.add_box(&board.basis, eo_kit::elevation::PartArgs::new("jamb", "trim", s0 - 0.095, s1 + 0.095, y, y + 0.095, -0.02, 0.048));
                planned.plan.add_profile(&board.basis, eo_kit::elevation::PartArgs::profile("window-head", "trim", s0 - 0.13, s1 + 0.13, vec![[0.0, y + 0.081], [0.095, y + 0.16], [0.0, y + 0.211]]));
                assert_eq!(hung(&planned.plan).len(), 3, "{:#?}", hung(&planned.plan));
                println!("under its head {:#?}", hung(&planned.plan));
                assert!(!hung(&planned.plan).is_empty(), "the head the test is about is gone from the kit");
                println!("{}: board {:.3}..{:.3}, over it {:#?}", kc.records[i].key, board.y0, board.y1, ledges(&planned.plan, board.y1));
                assert!(!ledges(&planned.plan, board.y1).is_empty(), "the ledge the test is about is gone from the kit");
                clear_rooms(&mut planned.plan, &inner);
                let now = planned.plan.parts.iter().find(|p| p.id == board.id).expect("board");
                assert!(now.y1 > board.y1 + 0.01 && now.y1 <= board.y1 + BOARD_UP_M + BOARD_LAP_M, "{} {}", board.y1, now.y1);
                assert!(ledges(&planned.plan, now.y1 - BOARD_LAP_M).is_empty(), "{:#?}", ledges(&planned.plan, now.y1 - BOARD_LAP_M));
                assert!(hung(&planned.plan).is_empty(), "{:#?}", hung(&planned.plan));
                let (probes, reach, bad) = probe(&planned.plan, now);
                println!("canted: board {:.3}, {probes} probes to w {reach:.3}, {} off {:?}", now.y1, bad.len(), &bad[..bad.len().min(6)]);
                assert!(bad.is_empty() && probes > 400 && reach > 0.4, "{:?}", &bad[..bad.len().min(12)]);
                home = Some(inner);
                continue;
            }
            // the rooms of the home, but no fixed plan: as every other house
            let open = Interior { plan_pose: None, ..home.clone().expect("home") };
            let was = bytes(&planned);
            assert_eq!(clear_rooms(&mut planned.plan, &open), 0);
            assert!(was == bytes(&planned), "{}", kc.records[i].key);
            others += 1;
            if others == 40 {
                break;
            }
        }
        assert!(home.is_some(), "no house here takes the home: {refused:#?}");
        assert!(others >= 10, "{others} other houses with such a bay");
    }

    #[test]
    fn a_fixed_plan_in_a_larger_house_is_closed_but_for_panes_and_door() {
        let hp = fixed_plan("t-closed");
        let lot = [[0.0, 0.0], [7.4, 0.0], [7.4, -11.0], [0.0, -11.0]];
        // plain and mirrored; the door flush with the plan's wall and 0.25 m deeper
        for (door_s, window_s, garage_s, mirror) in [(1.9, 4.9, [2.45, 4.28], false), (5.5, 2.5, [3.15, 5.0], true)] {
            for leaf_w in [-0.2, -0.45] {
                let (mut planned, mut door) = house(&lot, door_s, 0.0, Some(window_s));
                (door.w0, door.w1) = (leaf_w - 0.02, leaf_w + 0.02);
                // a side window 0.9 m beyond the plan's wall
                let side = if mirror { (7.38, 7.4) } else { (0.0, 0.02) };
                planned.plan.add_box(&door.basis, eo_kit::elevation::PartArgs::new("glass", "glass", side.0, side.1, 10.9, 12.2, -3.0, -2.0));
                let [g0, g1] = garage_s;
                planned.plan.add_box(&door.basis, eo_kit::elevation::PartArgs::new("roller-door", "roller", g0, g1, 10.0, 12.2, -0.12, -0.07));
                let inner = fit_template(hp, &planned, &door, 10.0, &lot, 1).expect("fits");
                let mid = (g0 + g1) / 2.0;
                assert!(inner.garage_opening.is_some());
                assert!(
                    !inner.walls.iter().any(|b| b.s0 < mid && b.s1 > mid && b.w0 < -0.15 && b.w1 > -0.15 && b.y0 < 11.0 && b.y1 > 11.0),
                    "a wall stands across the garage door"
                );
                assert_eq!(inner.plan_pose.as_ref().map(|p| p.mirror), Some(mirror));
                let panes = [[window_s - 0.6, window_s + 0.6, -0.02, 0.0], [side.0, side.1, -3.0, -2.0]];
                for room in &inner.rooms {
                    let o = [(room.rect[0] + room.rect[1]) / 2.0, (room.rect[2] + room.rect[3]) / 2.0];
                    for y in [10.4, 11.2, 11.6, 12.4] {
                        let glass: &[[f64; 4]] = if (10.9..=12.2).contains(&y) { &panes } else { &[] };
                        let leaf = (y <= door.y1).then_some([door.s0, door.s1, door.w0, door.w1]);
                        for step in 0..720 {
                            let a = f64::from(step) * std::f64::consts::TAU / 720.0;
                            let d = [a.cos(), a.sin()];
                            let walls = inner.walls.iter().filter(|b| b.y0 <= y && b.y1 >= y).map(|b| [b.s0, b.s1, b.w0, b.w1]);
                            let garage = (y <= 12.2).then_some([g0, g1, -0.12, -0.07]);
                            let met = walls.chain(glass.iter().copied()).chain(leaf).chain(garage).any(|b| hit(o, d, b).is_some());
                            assert!(met, "{mirror} leaf {leaf_w} {} y {y} angle {a:.3} escapes", room.id);
                        }
                    }
                }
            }
        }
    }

    /// The parts of a panel door fill its slab from edge to edge, touch and never overlap,
    /// whichever way the leaf stands; a hatch too small for panels stays a slab.
    #[test]
    fn a_panel_door_fills_its_slab() {
        let basis = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let shut = BasisBox { basis, s0: 1.0, s1: 1.9, y0: 0.01, y1: 1.98, w0: -0.16, w1: -0.115 };
        let open = BasisBox { basis, s0: 1.0, s1: 1.035, y0: 0.01, y1: 1.98, w0: -0.8, w1: 0.0 };
        for l in [shut, open] {
            let parts = panel_door(&l);
            assert_eq!(parts.len(), 3 + PANELS * 6);
            let along = |b: &BasisBox| if l.s1 - l.s0 > 0.1 { [b.s0, b.s1] } else { [b.w0, b.w1] };
            let [a0, a1] = along(&l);
            let area: f64 = parts.iter().map(|b| (along(b)[1] - along(b)[0]) * (b.y1 - b.y0)).sum();
            assert!((area - (a1 - a0) * (l.y1 - l.y0)).abs() < 1e-9, "{area}");
            for (i, a) in parts.iter().enumerate() {
                assert!(a.s0 >= l.s0 - 1e-9 && a.s1 <= l.s1 + 1e-9 && a.w0 >= l.w0 - 1e-9 && a.w1 <= l.w1 + 1e-9 && a.y0 >= l.y0 && a.y1 <= l.y1 + 1e-9);
                for b in &parts[i + 1..] {
                    let apart = along(a)[1] <= along(b)[0] + 1e-9 || along(b)[1] <= along(a)[0] + 1e-9 || a.y1 <= b.y0 + 1e-9 || b.y1 <= a.y0 + 1e-9;
                    assert!(apart, "{a:?} {b:?}");
                }
            }
        }
        assert_eq!(panel_door(&BasisBox { y1: 0.8, ..shut }).len(), 1);
    }

    #[test]
    fn an_exit_is_cut_and_stairs_meet_a_flat_lower_or_higher_yard() {
        let mut hp = fixed_plan("t-exit").clone();
        let needs = hp.needs.as_mut().expect("needs");
        needs.openings.clear();
        needs.exits = vec![serde_json::from_str(r#"{"id":"back","at":[3,9],"part":"leaf"}"#).expect("exit")];
        let leaf = r#"{"id":"leaf","motion":{"type":"hinge","pivot":[2.55,8.9,0],"open_deg":-90},"handle":[3.34,8.85,0.914],"prompt":"open","seconds":1}"#;
        hp.parts.push(serde_json::from_str(leaf).expect("part"));
        let hp: &'static HousePlan = Box::leak(Box::new(hp));
        let lot = [[0.0, 0.0], [6.4, 0.0], [6.4, -9.0], [0.0, -9.0]];
        for (door_s, mirror) in [(1.4, false), (5.0, true)] {
            for drop in [0.0, 1.2, 2.78, 5.0, -0.3] {
                let (mut planned, door) = house(&lot, door_s, 0.0, None);
                let rear = eo_kit::frame::Basis { origin: [6.4, -9.0], u: [-1.0, 0.0], n: [0.0, -1.0] };
                planned.plan.add_box(&rear, eo_kit::elevation::PartArgs::new("wall", "wall", 0.0, 6.4, 10.0, 12.8, -0.3, 0.0));
                let mut inner = fit_template(hp, &planned, &door, 10.0, &lot, 1).expect("fits");
                assert_eq!(inner.plan_pose.as_ref().map(|p| p.mirror), Some(mirror));
                let misses = add_plan_exits(hp, &mut inner, &planned.plan, &lot, &|_, _| 10.0 - drop);
                assert!(misses.is_empty(), "{misses:?}");
                let x = &inner.exits[0];
                let (cx, cz) = x.basis.at(0.0, -0.1);
                assert!((cz + 8.9).abs() < 1e-6 && (cx - 3.2).abs() < 0.3, "{cx} {cz}");
                // no wall of the plan stands across the doorway
                assert!(!inner.walls.iter().any(|b| {
                    let (dx, dz) = (cx - b.basis.origin[0], cz - b.basis.origin[1]);
                    let (s, w) = (dx * b.basis.u[0] + dz * b.basis.u[1], dx * b.basis.n[0] + dz * b.basis.n[1]);
                    b.s0 < s && b.s1 > s && b.w0 < w && b.w1 > w && b.y0 < x.y0 + 1.0 && b.y1 > x.y0 + 1.0
                }));
                if drop == 0.0 {
                    assert!(x.steps.is_empty() && x.guards.is_empty() && x.y0 == 10.0);
                } else if drop > 0.0 {
                    let treads: Vec<&BasisBox> = x.steps.iter().filter(|b| b.w1 - b.w0 > 0.1).collect();
                    assert!(treads[0].y1 == 10.0 && treads.windows(2).all(|t| t[0].y1 - t[1].y1 <= RISER_M + 1e-9));
                    assert!(treads.last().expect("steps").y1 - (10.0 - drop) <= RISER_M + 1e-9);
                    assert!(x.steps.iter().any(|b| b.y0 < 10.0 - drop) && !x.guards.is_empty());
                    // boards, not solid blocks, and a landing before a flight passes its limit
                    assert!(treads.iter().all(|t| (t.y1 - t.y0 - BOARD_M).abs() < 1e-9));
                    let landings = treads.iter().filter(|t| t.w1 - t.w0 > 0.5).count();
                    assert_eq!(landings, if drop > FLIGHT_RISE_M { 2 } else { 1 });
                } else {
                    assert!((x.y0 - 10.3).abs() < 1e-9 && x.steps.is_empty());
                    let mut at = 10.0;
                    for b in &inner.steps {
                        assert!(b.y1 - at <= RISER_M + 1e-9);
                        at = b.y1;
                    }
                    assert!((at - 10.3).abs() < 1e-9);
                }
                let walls = |plan: &eo_kit::elevation::Plan| plan.parts.iter().filter(|p| p.kind == "wall").count();
                let before = walls(&planned.plan);
                cut_exit_parts(&mut planned.plan, &inner.exits);
                assert!(walls(&planned.plan) > before);
                // the leaf is made of parts that all move with it, and its knob is on the side of the plan's handle
                let leaf: Vec<_> = planned.plan.parts.iter().filter(|p| p.kind == "exit-leaf").collect();
                assert!(leaf.len() > 20 && leaf.iter().all(|p| planned.plan.materials.contains_key(&p.slot)));
                for p in &leaf {
                    let corners: Vec<(f64, f64)> = match &p.shape {
                        Shape::Prism(points) => points.iter().map(|q| (q.x, q.z)).collect(),
                        _ => vec![p.basis.at(p.s0, p.w0), p.basis.at(p.s1, p.w1)],
                    };
                    for ((px, pz), y) in corners.into_iter().flat_map(|c| [(c, p.y0), (c, p.y1)]) {
                        assert!(x.holds_leaf([px, y, pz]), "{} {} {px} {pz} {y}", p.kind, p.slot);
                    }
                }
                // its mouldings slope: every one of their large faces looks half out of the leaf and half
                // toward the panel it frames, and out of the leaf on the side it lies on
                let mut only = eo_kit::elevation::Plan::empty();
                draw_leaf(&mut only, x);
                let (mut slopes, mut boxes) = ([0; 4], 0);
                let mid = (x.leaf.w0 + x.leaf.w1) / 2.0;
                let mut clamp = eo_kit::mesh::Clamp::new(&planned.plan, &planned.frame);
                for part in &only.parts {
                    if part.is_box() {
                        boxes += 1;
                        continue;
                    }
                    let mut g = eo_kit::mesh::Sink::default();
                    eo_kit::mesh::emit_part(&mut g, part, &mut clamp);
                    for t in g.indices.chunks_exact(3) {
                        let c: Vec<[f64; 3]> = t.iter().map(|&i| g.positions[i as usize].map(f64::from)).collect();
                        let n = g.normals[t[0] as usize].map(f64::from);
                        let out = n[0] * x.basis.n[0] + n[2] * x.basis.n[1];
                        let along = n[0] * x.basis.u[0] + n[2] * x.basis.u[1];
                        let w = c.iter().map(|p| (p[0] - x.basis.origin[0]) * x.basis.n[0] + (p[2] - x.basis.origin[1]) * x.basis.n[1]).sum::<f64>() / 3.0 - mid;
                        if out.abs() > 0.2 {
                            assert!(out * w > 0.0, "a face looks into the leaf: {n:?} at {w}");
                        }
                        if out.abs() > 0.2 && out.abs() < 0.95 {
                            let k = if along.abs() > n[1].abs() { usize::from(along > 0.0) } else { 2 + usize::from(n[1] > 0.0) };
                            slopes[k] += 1;
                        }
                    }
                }
                // five panels, two faces, two triangles: 20 each way
                assert!(slopes == [20; 4] && boxes == 3 + PANELS * 2, "{slopes:?} {boxes}");
                let hand = hp.parts.iter().find(|p| p.id == "leaf").expect("part");
                let q = inner.plan_pose.as_ref().expect("pose").to_world(hand.level, hand.handle);
                let side = (q[0] - x.basis.origin[0]) * x.basis.u[0] + (q[2] - x.basis.origin[1]) * x.basis.u[1];
                assert!(x.knob[0] * side >= 0.0 && x.knob[0].abs() < x.half_w - FRAME_M);
                // a wing of the same house behind the door leaves the stair no room
                let wing = [[0.0, 0.0], [6.4, 0.0], [6.4, -12.0], [3.5, -12.0], [3.5, -9.0], [0.0, -9.0]];
                let mut again = fit_template(hp, &planned, &door, 10.0, &lot, 1).expect("fits");
                let misses = add_plan_exits(hp, &mut again, &planned.plan, &wing, &|_, _| 8.8);
                assert_eq!(misses.first().map(|m| m.rule), Some("exit_room"));
            }
        }
    }

    #[test]
    fn without_exits_the_shell_and_its_cache_key_are_untouched() {
        // no shipped plan cuts an exit, so `kit.rs` adds nothing to its key and cuts nothing
        assert!(!exit_plans());
        let (mut planned, _) = house(&LOT, 1.4, 0.0, Some(4.4));
        let before = format!("{:?}", planned.plan.parts);
        cut_exit_parts(&mut planned.plan, &[]);
        assert_eq!(before, format!("{:?}", planned.plan.parts));
    }

    #[test]
    fn a_fixed_plans_ceiling_stands_at_its_own_height() {
        let mut low = fixed_plan("t-ceiling").clone();
        low.levels[0].height_m = 2.4;
        let low: &'static HousePlan = Box::leak(Box::new(low));
        // the house's storey is 2.8 m; a window head under the ceiling, then one over it
        for head in [2.2, 2.6] {
            let (mut planned, door) = house(&LOT, 1.4, 0.0, None);
            planned.plan.add_box(&door.basis, eo_kit::elevation::PartArgs::new("glass", "glass", 3.8, 5.0, 10.9, 10.0 + head, -0.02, 0.0));
            let mut hp = low.clone();
            hp.needs.as_mut().expect("needs").openings.clear();
            let inner = fit_template(Box::leak(Box::new(hp)), &planned, &door, 10.0, &LOT, 1).expect("fits");
            assert!((inner.ceilings[0].0 - 12.4).abs() < 1e-9);
            assert!(inner.rooms.iter().all(|r| (r.ceiling_y - 12.4).abs() < 1e-9));
            // just inside the window, is there ceiling?
            let covered = inner.ceilings[0].2.iter().any(|c| eo_player_free_point_in_ring([4.4, -0.3], c));
            let lid = inner.walls.iter().any(|w| w.s0 < 4.4 && w.s1 > 4.4 && w.w0 < -0.3 && w.w1 > -0.3 && (w.y0 - (10.02 + head)).abs() < 1e-9);
            assert_eq!((covered, lid), if head < 2.4 { (true, false) } else { (false, true) });
        }
    }

    /// A doorway the plan cases itself (or leaves plastered) loses the kit's own three boards and
    /// nothing else: the wall over it and every other board stay.
    #[test]
    fn a_plain_doorway_has_no_boards_of_the_kits_own() {
        let _held = crate::lab::test_toggles(); // another test turns the houses' detail off and on
        let boxes = |style: Option<&str>| {
            let mut hp = fixed_plan("t-plain").clone();
            hp.levels[0].doors[1].style = style.map(Into::into);
            let (planned, door) = house(&LOT, 1.4, 0.0, Some(4.4));
            let inner = fit_template(Box::leak(Box::new(hp)), &planned, &door, 10.0, &LOT, 1).expect("fits");
            let trim: Vec<String> = inner.trim_boxes.iter().map(|t| format!("{:?} {:x}", t.bx, t.rgb)).collect();
            (trim, format!("{:?}", inner.walls))
        };
        let (cased, walls) = boxes(None);
        let (plain, plain_walls) = boxes(Some("plain"));
        assert_eq!(walls, plain_walls);
        assert!(plain.iter().all(|t| cased.contains(t)), "nothing new");
        assert_eq!(cased.len() - plain.len(), 3, "two sides and a head");
    }

    #[test]
    fn a_stair_asked_to_turn_runs_along_the_wall_or_goes_straight_out() {
        let mut hp = fixed_plan("t-turn").clone();
        let needs = hp.needs.as_mut().expect("needs");
        needs.openings.clear();
        needs.exits = vec![serde_json::from_str(r#"{"id":"back","at":[1.2,9],"part":"leaf","along_wall":true}"#).expect("exit")];
        let hp: &'static HousePlan = Box::leak(Box::new(hp));
        let lot = [[0.0, 0.0], [6.4, 0.0], [6.4, -9.0], [0.0, -9.0]];
        let rear = eo_kit::frame::Basis { origin: [6.4, -9.0], u: [-1.0, 0.0], n: [0.0, -1.0] };
        for window in [false, true] {
            let (mut planned, door) = house(&lot, 1.4, 0.0, None);
            planned.plan.add_box(&rear, eo_kit::elevation::PartArgs::new("wall", "wall", 0.0, 6.4, 10.0, 12.8, -0.3, 0.0));
            if window {
                // beside the door, where the top of the flight would cross it
                planned.plan.add_box(&rear, eo_kit::elevation::PartArgs::new("glass", "glass", 3.8, 4.45, 9.3, 10.6, -0.1, -0.08));
            }
            let mut inner = fit_template(hp, &planned, &door, 10.0, &lot, 1).expect("fits");
            assert!(!inner.plan_pose.as_ref().expect("pose").mirror);
            let misses = add_plan_exits(hp, &mut inner, &planned.plan, &lot, &|_, _| 10.0 - 2.78);
            assert!(misses.is_empty(), "{misses:?}");
            let x = &inner.exits[0];
            if window {
                // the way along the wall is blocked: straight out from the door
                assert!(x.steps.iter().all(|b| b.basis == x.basis) && x.steps.iter().any(|b| b.w1 > 2.0), "{:?}", x.steps);
                continue;
            }
            for b in x.steps.iter().chain(&x.guards) {
                for (s, w) in [(b.s0, b.w0), (b.s1, b.w1)] {
                    let (px, pz) = b.basis.at(s, w);
                    // behind the back wall by no more than the stair's width and posts, within the house
                    assert!(pz < -9.0 + 0.01 && pz > -9.0 - 2.0 * STAIR_HALF_M - POST_M - 0.01, "{pz}");
                    assert!(px > -0.02 && px < 6.42, "{px}");
                }
            }
            // a body (0.70 m across) can come out of a door below the landing
            let posts = || x.guards.iter().filter(|b| b.s1 - b.s0 > BALUSTER_M + 0.01);
            let left = posts().filter(|b| b.w0 < 0.3).map(|b| b.w1).fold(f64::NEG_INFINITY, f64::max);
            let right = posts().filter(|b| b.w0 > 0.3).map(|b| b.w0).fold(f64::INFINITY, f64::min);
            assert!(right - left > 0.80, "{}", right - left);
            let treads: Vec<&BasisBox> = x.steps.iter().filter(|b| b.w1 - b.w0 > 0.1).collect();
            assert!(treads[0].y1 == 10.0 && treads.windows(2).all(|t| t[0].y1 - t[1].y1 <= RISER_M + 1e-9));
            assert!(treads.last().expect("steps").y1 - 7.22 <= RISER_M + 1e-9);
            // one cap over every post of the landing, and none through another
            let mut drawn = planned.plan.clone();
            let before = drawn.parts.len();
            draw_stair(&mut drawn, x);
            let caps: Vec<&Part> = drawn.parts[before..].iter().filter(|p| (p.s1 - p.s0 - CAP_M).abs() < 1e-9 && (p.y1 - p.y0 - BOARD_M).abs() < 1e-9).collect();
            assert_eq!(caps.len(), 2, "the open side and the closed end");
            let over = |c: &Part| {
                let at = |s: f64, w: f64| c.basis.at(s, w);
                let ends = [at(c.s0, c.w0), at(c.s1, c.w1)];
                let span = |f: fn((f64, f64)) -> f64| { let (a, b) = (f(ends[0]), f(ends[1])); (a.min(b), a.max(b)) };
                (span(|p| p.0), span(|p| p.1))
            };
            let [a, b] = [over(caps[0]), over(caps[1])];
            let shared = |p: (f64, f64), q: (f64, f64)| p.1.min(q.1) - p.0.max(q.0);
            assert!(shared(a.0, b.0) < 1e-9 || shared(a.1, b.1) < 1e-9, "{a:?} {b:?}");
            for p in posts().filter(|p| p.y1 > 10.5) {
                let (px, pz) = p.basis.at((p.s0 + p.s1) / 2.0, (p.w0 + p.w1) / 2.0);
                let half = POST_M / 2.0 - 1e-9;
                let under = [a, b].iter().any(|c| c.0.0 <= px - half && c.0.1 >= px + half && c.1.0 <= pz - half && c.1.1 >= pz + half);
                assert!(under, "a bare post at {px} {pz}: {a:?} {b:?}");
                assert!((p.y1 - caps[0].y0).abs() < 1e-9);
            }
            assert!((caps[0].y1 - 10.0 - GUARD_M).abs() < 1e-9);
        }
    }
}
