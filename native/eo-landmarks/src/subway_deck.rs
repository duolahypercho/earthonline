//! The walkable blockout of an underground station (stage 2 of the subway
//! plan): collision and a plain drawing built from the station's plan
//! (`subway.rs`) and its cited dimensions, before any look work.
//!
//! * **Levels.** Each level's floor sits its derived depth below the street
//!   datum (the drawn street at the station box's centre). Depths scale with
//!   the ground plan (`groundscale::scale`), as the stairs and escalators that
//!   join the levels keep their 30 degrees on the scaled plan.
//! * **Floors** are occupancy grids in the station box's own frame (the box
//!   runs diagonally under Market Street), `CELL_M` a cell: the concourse
//!   on level -1 (the box less its mapped shafts and the voids its mapped
//!   floor closes round, which open it to the level below), the island
//!   platforms on -2 and -3, the
//!   tracks a car's half width and `platformGap` out from the platform's
//!   edges (the ground plan is scaled, the cars are not, so the mapped track
//!   lines are moved in to meet them), track beds round the platforms, out to the track walls
//!   (`trackCentreToWall` past the outer tracks), their railway's platform height
//!   (`muniPlatformAboveRail`, `bartPlatformAboveRail`, to the top of rail)
//!   and the rail's own height (`railTopAboveBed`) below. Collision and drawing
//!   come from the same cells, so they cannot drift apart.
//! * **Stairs and escalators** are walkable 30-degree ramps from their mapped
//!   top end (OSM `incline`) to their bottom end, real width
//!   (`escalatorWidth`, `publicStairMinWidth`), guarded on both sides; the
//!   floor above is opened over each one (its well). Landings are added where
//!   a ramp's end would meet no floor. A floor's edge over a well or a void
//!   is guarded, but for the ramp mouths that cross it, and the ceiling below
//!   is left open under it. The concourse's mapped rooms (back-of-house) are
//!   walled off from it, floor to ceiling. Where the concourse's floor juts
//!   into a void over a platform (a lift lobby), a walled lift core stands
//!   under it on the platform and rises to the concourse ceiling.
//! * **Street entrances.** A ramp whose top is the street (level 0) is an
//!   entrance, built as its street well (subway_well.rs: an escalator and a
//!   stair side by side at the cited slope from a landing at the street, the
//!   well open over the mapped way's outdoor part and covered past it): its
//!   stadium footprint is returned as an `Opening`, which the terrain and the
//!   sidewalk are cut by (the player world's terrain cuts, the street mesh);
//!   the concourse has no floor or ceiling over the flight, and the wells'
//!   openings light the surfaces in them (the deck's sky bake).
//! * **Platform edges** carry the detectable warning strip
//!   (`platformEdgeWarningWidth`) and a collision guard: the blockout keeps
//!   the player off the track beds (a gameplay guard, not a drawn barrier;
//!   real platforms are open).
//! * **Walls and ceilings** close the box on each level; the concourse's
//!   ceiling is `roofDepth` under the street, a lower level's `levelSlab`
//!   under the floor above.

use crate::access::{B, Deck, GroundOpening, Stop, Tri, Underground};
use crate::access_sky::Room;
use crate::subway_well::Well;
use crate::geometry::{Rgb, V3};
use crate::subway::{Dimensions, Shape, Station};
use anyhow::{Result, anyhow, ensure};
use std::collections::BTreeMap;

/// The blockout's grid cell, game metres (a resolution, not a measured value).
pub const CELL_M: f64 = 0.5;
/// The top rail along open stairwells and ramp sides, m over the walking surface. Their collision goes on
/// over it for a body alone, and along a platform's edge, where nothing is drawn, it is all of it (`B::guard_over`).
const GUARD_M: f64 = crate::access::GUARD_M;
/// A ramp's end landing when no floor meets it within `REACH_M`, m along the ramp's run.
const LANDING_M: f64 = 1.5;
/// How far a ramp end steps straight on to meet a floor (a passage), m: the
/// mapped runs end at their comb plates, a few metres short of the floor
/// areas the plan maps round them.
const REACH_M: f64 = 12.0;
/// Two flights in series: a flight's bottom and the next one's top within this on one level, m.
const PAIR_M: f64 = 6.0;
/// The underground regions reach this far over the street, m (a body at the top of a stairwell is in it).
const UNDERGROUND_ABOVE_M: f64 = 2.0;
/// The least hole in the concourse's mapped floor kept open as a void to the level below, m². OSM maps
/// the concourse round its escalator wells and the double-height void over the Muni platform and leaves
/// those out; smaller holes are gaps between the mapped areas.
const VOID_MIN_M2: f64 = 20.0;
/// A lift lobby: concourse floor over a platform with the void on both sides along the box within this, m
/// (the lobby's length; the mapped one is about 4.5 m).
const LOBBY_REACH_M: f64 = 5.0;
/// The station's lift: its rated speed, m/s, and acceleration, m/s² (INFERRED: a low-rise transit lift, a
/// hydraulic or slow traction car, 150 ft/min and a gentle start).
const STATION_LIFT_SPEED: f64 = 0.75;
const STATION_LIFT_ACCEL: f64 = 0.6;
/// A lift core stops this far short of the platform's warning strips, m (INFERRED: a walkway past it on
/// each side; the station's photographs show the core standing well clear of the strips).
const LIFT_EDGE_CLEAR_M: f64 = 1.0;
/// Compact centered glass lift shaft dimensions snapped to `CELL_M` grid boundaries, m:
/// `2.50 m` wide along `door_face` (fits `CAR_WIDTH_M = 2.00`, outer sling `±1.087`, T-rails `±1.155`,
/// and landing portal pilasters `±1.182` cleanly inside `±1.188` corner pilasters) by `2.00 m` deep across
/// the island platform (fits `CAR_DEPTH_M = 1.60` + `0.378 m` rear hoistway clearance, giving `4.00 m`
/// edge-to-shaft / `3.39 m` clear walkway past tactile strips on both sides of the 10.0 m BART platform).
const LIFT_CORE_W_M: f64 = 2.5;
const LIFT_CORE_D_M: f64 = 2.0;
/// Standard escalator step pitch along the run, m (400 mm trade step, matching `subway_well.rs`).
const ESC_PITCH_M: f64 = 0.40;
/// Half-width clearance added around internal ramp wells to clear balustrades & skirt housings, m.
const RAMP_WELL_PAD_M: f64 = 0.45;
/// Half the Muni-level transfer landing inserted between series `-1->-2` and `-2->-3` escalators, m
/// (`4.20 m` comb-to-comb -> `>= 2.40 m` clear transfer walkway between opposing heavy-duty bullnose newels).
const SERIES_TRANSFER_HALF_M: f64 = 2.1;
/// Next-Gen faregate cabinet console width across the array and depth along the lane, m.
const FAREGATE_CONSOLE_W_M: f64 = 0.28;
const FAREGATE_CONSOLE_D_M: f64 = 1.35;
/// Standard faregate lane clear walk opening width, m (clears the 0.70 m player capsule diameter plus
/// Rapier character-controller skin offset with ~7 cm per-side margin; ADA lane reads `accessibleGateClearOpening`).
const FAREGATE_STD_LANE_W_M: f64 = 0.86;
/// Station Agent Booth footprint along `u` and `v`, m (true 1:1 compact BART booth scale).
const BOOTH_LEN_U_M: f64 = 2.25;
const BOOTH_LEN_V_M: f64 = 3.40;
/// Full-height tempered-glass & stainless perimeter barrier height, m (72-inch+ station hardening).
const FARE_BARRIER_H_M: f64 = 1.85;
/// Clipper Ticket Vending Machine cabinet width, depth and center-to-center pitch, m (true 1:1 scale).
const TVM_WIDTH_M: f64 = 0.86;
const TVM_DEPTH_M: f64 = 0.62;
const TVM_PITCH_M: f64 = 1.02;
/// Architectural clear ceiling caps on platform levels (m): matches real Embarcadero 1:1 architectural
/// heights (real ~4.68 m Muni structural soffit, ~4.45 m BART platform ceiling) while preserving all
/// derived `level_y` depths (`checkBartPlatformBelowStreet`), Muni catenary clearances, and `ceilingClearMin`.
const MUNI_CEILING_CLEAR_M: f64 = 4.65;
const BART_CEILING_CLEAR_M: f64 = 4.45;
/// Double-sided platform island bench dimensions and placement clearances, m (true 1:1 seating scale).
const BENCH_LEN_U_M: f64 = 2.46;
const BENCH_LEN_V_M: f64 = 1.12;
const BENCH_SEAT_H_M: f64 = 0.455;
const BENCH_COLLIDE_H_M: f64 = 0.95;
const BENCH_OBSTACLE_CLEAR_M: f64 = 3.50;
const BENCH_ESC_NEWEL_M: f64 = 0.70;
const BENCH_TACTILE_CLEAR_M: f64 = 2.20;
const BENCH_END_CLEAR_M: f64 = 5.0;
/// Usable-bay (`safe_span`) pitch for placing island benches cleanly in symmetric bays, m.
const BENCH_BAY_PITCH_M: f64 = 15.0;
/// Street-to-Concourse Market Street Glass Elevator Pavilion shaft dimensions (m, West Unpaid Lobby,
/// matching `street_elevator_pavilion_hero.glb` 2.60 m x 2.10 m clear hoistway & 3.24 m canopy).
const STREET_LIFT_U_M: f64 = -91.5;
const STREET_LIFT_V_FRONT_M: f64 = 10.00;
const STREET_LIFT_W_M: f64 = 2.60;
const STREET_LIFT_D_M: f64 = 2.10;
const STREET_LIFT_CANOPY_H_M: f64 = 3.24;

/// Every station's street openings (`opening_rings`), for `eo_street::set_ground_openings` at start-up (`--subway`).
pub fn all_opening_rings() -> Result<Vec<Vec<[f64; 2]>>> {
    let dims = crate::subway::dimensions()?;
    let mut out = vec![];
    for s in crate::subway::stations()? {
        out.extend(opening_rings(s, dims)?);
    }
    Ok(out)
}

/// The street openings' rings alone (game metres; they do not depend on the ground's heights):
/// what the street mesh and the terrain are cut by before the ground is known (stairwells + street elevator shaft).
pub fn opening_rings(station: &Station, dims: &Dimensions) -> Result<Vec<Vec<[f64; 2]>>> {
    let built = build(station, dims, &|_, _| 0.0)?;
    Ok(built
        .openings
        .into_iter()
        .map(|o| o.ring)
        .chain(built.street_lifts.into_iter().map(|s| s.ring))
        .collect())
}

/// The plain blockout colours (linear-ish sRGB triples as the landmark meshes take them).
const FLOOR: Rgb = [0.55, 0.54, 0.52];
const TRACKBED: Rgb = [0.18, 0.17, 0.16];
const WALL: Rgb = [0.72, 0.71, 0.68];
const CEILING: Rgb = [0.62, 0.62, 0.6];
const RAIL: Rgb = [0.5, 0.5, 0.52];
const WARNING: Rgb = [0.85, 0.68, 0.08];
const LIFT: Rgb = [0.08, 0.08, 0.09];
// The flights as built (the station references, 2026-12-02): stone treads with dark nosings and stainless handrails;
// escalators between stainless balustrades under black handrails.
const TREAD: Rgb = [0.62, 0.61, 0.58];
const NOSING: Rgb = [0.07, 0.07, 0.07];
const GRATE: Rgb = [0.46, 0.46, 0.47];
const STEEL: Rgb = [0.70, 0.70, 0.72];
const RUBBER: Rgb = [0.03, 0.03, 0.03];
/// A drawn stair's riser, m (INFERRED: a public stair's 6-7 in riser; the walk surface stays the smooth ramp).
const RISER_M: f64 = 0.17;

/// A stair or escalator as built: its levels, ends and width.
#[derive(Clone, Debug)]
pub struct Ramp {
    pub osm: u64,
    pub kind: String,
    pub upper: i32,
    pub lower: i32,
    /// From the top end to the bottom end, game metres.
    pub line: Vec<V3>,
    pub width: f64,
}

/// A Station Agent Booth positioned inline with a concourse fare array.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AgentBooth {
    pub center: [f64; 2],
    pub u_axis: [f64; 2],
    pub v_axis: [f64; 2],
    pub len_u: f64,
    pub len_v: f64,
    pub front_dir: [f64; 2],
}

/// One faregate walk lane in a concourse fare array (dynamic door colliders attach to this lane).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FareGate {
    pub id: String,
    pub center: [f64; 2],
    pub paid_dir: [f64; 2],
    pub across_dir: [f64; 2],
    pub lane_w: f64,
    pub ada: bool,
}

/// A full-height tempered-glass & stainless fare-array perimeter barrier segment.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FareBarrier {
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub height: f64,
}

/// A Clipper / BART Ticket Vending Machine on the unpaid concourse.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TicketMachine {
    pub id: String,
    pub center: [f64; 2],
    pub front_dir: [f64; 2],
    pub width: f64,
    pub depth: f64,
}

/// One fare-array line (`"west"` or `"east"`) enclosing the central paid concourse zone.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FareLine {
    pub id: String,
    pub u: f64,
    pub paid_dir: [f64; 2],
    pub booth: AgentBooth,
    pub gates: Vec<FareGate>,
    pub barriers: Vec<FareBarrier>,
    pub tvms: Vec<TicketMachine>,
}

/// A double-sided platform island bench shared identically by static collision, Blender GLB art,
/// contextual player sitting, and seated commuter NPCs.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PlatformBench {
    pub id: String,
    pub level: i32,
    pub center: [f64; 2],
    pub floor_y: f64,
    pub seat_y: f64,
    pub u_axis: [f64; 2],
    pub v_axis: [f64; 2],
    pub len_u: f64,
    pub len_v: f64,
}

/// Authoritative concourse paid/unpaid zone layout and platform bench specs shared with art
/// (`build_embarcadero.py`) and runtime interactive faregates / sitting / NPCs (`eo-app`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ConcourseInfra {
    pub level_y: f64,
    pub ceiling_y: f64,
    pub muni_y: f64,
    pub bart_y: f64,
    pub fare_lines: Vec<FareLine>,
    #[serde(default)]
    pub benches: Vec<PlatformBench>,
}

/// An interior escalator's moving belt parameters, matching its `Conveyor` in `Deck::conveyors`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct InteriorConveyor {
    pub osm: u64,
    pub upper: i32,
    pub lower: i32,
    pub p: [f64; 2],
    pub u: [f64; 2],
    pub x: f64,
    pub half: f64,
    pub s0: f64,
    pub s1: f64,
    pub s_top: f64,
    pub s_foot: f64,
    pub top_y: f64,
    pub floor_y: f64,
    pub tan: f64,
    pub pitch: f64,
    pub speed: f64,
}

impl InteriorConveyor {
    /// Convert into the runtime `Conveyor` used by `eo-player` physics and `eo-render` step animation.
    pub fn to_conveyor(&self) -> crate::access::Conveyor {
        crate::access::Conveyor {
            p: self.p,
            u: self.u,
            x: self.x,
            half: self.half,
            s0: self.s0,
            s1: self.s1,
            s_top: self.s_top,
            s_foot: self.s_foot,
            top_y: self.top_y,
            floor_y: self.floor_y,
            tan: self.tan,
            pitch: self.pitch,
            speed: self.speed,
        }
    }
}

/// Build Embarcadero Station's authoritative paid/unpaid concourse infrastructure on `street_y`.
pub fn embarcadero_infra(street_y: &dyn Fn(f64, f64) -> f64) -> Result<ConcourseInfra> {
    let station = crate::subway::station("Embarcadero")?;
    let dims = crate::subway::dimensions()?;
    Ok(build(station, dims, street_y)?.concourse_infra)
}

/// A street entrance's opening: the stair's footprint, where the terrain and the sidewalk are cut.
#[derive(Clone, Debug)]
pub struct Opening {
    pub entrance: String,
    pub ring: Vec<[f64; 2]>,
    /// The street's height at the top of the stair.
    pub top_y: f64,
    /// The concourse floor it reaches.
    pub floor_y: f64,
}

/// A street-to-concourse glass elevator shaft connecting the Market Street sidewalk (`level 0`)
/// directly into the unpaid Concourse (`level -1`), matching OSM surveyed elevator accessibility
/// (`levels: [-1, 0]`) while keeping riders strictly on the unpaid side of the faregate line.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StreetLiftShaft {
    pub id: String,
    pub ring: Vec<[f64; 2]>,
    pub door_face: usize,
    pub concourse_y: f64,
    pub street_y: f64,
    pub top_y: f64,
}

impl StationBuild {
    /// The openings in a level's floor (its wells and voids), each a box in the plan frame of `axis` and
    /// `across` (unit directions, x z): `[along lo, along hi, across lo, across hi]`. Under them the storey
    /// below has no ceiling.
    pub fn openings_in_floor(&self, level: i32, axis: [f64; 2], across: [f64; 2]) -> Vec<[f64; 4]> {
        let at = |x: f64, z: f64| [x * axis[0] + z * axis[1], x * across[0] + z * across[1]];
        let touch = |a: &[f64; 4], b: &[f64; 4]| a[0] <= b[1] + 0.05 && b[0] <= a[1] + 0.05 && a[2] <= b[3] + 0.05 && b[2] <= a[3] + 0.05;
        let mut boxes: Vec<[f64; 4]> = vec![];
        for e in self.well_edges.get(&level).into_iter().flatten() {
            let (p, q) = (at(e[0], e[1]), at(e[2], e[3]));
            let mut new = [p[0].min(q[0]), p[0].max(q[0]), p[1].min(q[1]), p[1].max(q[1])];
            while let Some(i) = boxes.iter().position(|b| touch(b, &new)) {
                let b = boxes.swap_remove(i);
                new = [new[0].min(b[0]), new[1].max(b[1]), new[2].min(b[2]), new[3].max(b[3])];
            }
            boxes.push(new);
        }
        boxes.retain(|b| b[1] - b[0] > 0.6 && b[3] - b[2] > 0.6);
        boxes.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[2].total_cmp(&b[2])));
        boxes
    }

    /// A platform level's deck across `across` (a unit plan direction, x z): the lowest and highest of its
    /// boarding edges. Past them lies only the track bed, out to the track walls.
    pub fn platform_across(&self, level: i32, across: [f64; 2]) -> Option<(f64, f64)> {
        let at = |x: f64, z: f64| x * across[0] + z * across[1];
        self.track_edges.get(&level)?.iter().flat_map(|e| [at(e[0], e[1]), at(e[2], e[3])]).fold(None, |r, v| {
            Some(r.map_or((v, v), |(lo, hi): (f64, f64)| (lo.min(v), hi.max(v))))
        })
    }
}

pub struct StationBuild {
    pub deck: Deck,
    pub openings: Vec<Opening>,
    /// The street wells, one an opening, in order.
    pub wells: Vec<Well>,
    pub ramps: Vec<Ramp>,
    /// Each level's walking height (platform tops on -2 and -3), game metres.
    pub level_y: BTreeMap<i32, f64>,
    /// Each platform level's track bed height.
    pub trackbed_y: BTreeMap<i32, f64>,
    /// The street datum: the drawn street at the box's centre.
    pub datum_y: f64,
    /// Each level's grid (its own frame: the box's, or its platform's).
    grids: BTreeMap<i32, Grid>,
    /// Each level's floor cells labelled by 4-connected component (0: no floor).
    labels: BTreeMap<i32, Vec<u32>>,
    floors: BTreeMap<i32, Vec<bool>>,
    beds: BTreeMap<i32, Vec<bool>>,
    /// Each level's ceiling cells (open under a well or a void in the level above).
    ceilings: BTreeMap<i32, Vec<bool>>,
    /// Each level's floor edges along a track bed (a boarding edge) and over a well or a void (guarded), plan x z pairs.
    track_edges: BTreeMap<i32, Vec<[f64; 4]>>,
    well_edges: BTreeMap<i32, Vec<[f64; 4]>>,
    /// Each level's floor edges against a walled-off room, plan x z pairs.
    room_edges: BTreeMap<i32, Vec<[f64; 4]>>,
    /// Each level's walls (the box's, or a platform level's track walls), plan x z pairs.
    wall_edges: BTreeMap<i32, Vec<[f64; 4]>>,
    /// Each level's ceiling height.
    pub ceiling_y: BTreeMap<i32, f64>,
    /// The rails drawn, per level: each running head's top line (two ends, at the top of rail), game metres.
    pub rails: Vec<(i32, [V3; 2])>,
    /// The box's outline on the scaled plan.
    pub outline: Vec<[f64; 2]>,
    /// The lamps' positions.
    pub lamps: Vec<V3>,
    /// The lift cores: each one's plan ring and its bottom and top heights.
    pub lift_cores: Vec<(Vec<[f64; 2]>, f64, f64)>,
    /// Each lift core's doors: the ring edge they are in (from corner k to k+1) and the floors they open on.
    pub lift_doors: Vec<(usize, Vec<f64>)>,
    /// Street-to-concourse glass elevator shafts (connecting Market Street `level 0` to unpaid Concourse `-1`).
    pub street_lifts: Vec<StreetLiftShaft>,
    /// Authoritative paid/unpaid concourse infrastructure (fare lines, booths, gates, barriers, TVMs).
    pub concourse_infra: ConcourseInfra,
    /// Moving interior escalator belts (matching `deck.conveyors` when `running_escalators()` is on).
    pub interior_conveyors: Vec<InteriorConveyor>,
}

impl StationBuild {
    /// The connected piece of a level's floor holding (x, z), if any (game metres, scaled plan).
    pub fn component(&self, level: i32, x: f64, z: f64) -> Option<u32> {
        let g = self.grids.get(&level)?;
        let (i, j) = g.cell_of([x, z])?;
        self.labels.get(&level).map(|l| l[j * g.nu + i]).filter(|c| *c > 0)
    }

    /// The station's layout as the art build reads it (scripts/blender-subway):
    /// the box's frame and outline, each level's walking, track bed and
    /// ceiling heights, its floor, track bed and ceiling cells as quads (row
    /// runs of the grid, plan x z four corners), its floor's edges (all, along
    /// a track, over a well or a void, against a room), the ramps, the
    /// street openings, the rails and the lamps; game metres on the scaled
    /// plan, so the art stands on the collision it is drawn over.
    /// [`Self::layout`] as the art build reads it: keys sorted at every level whatever
    /// serde_json's features in the build (`preserve_order` keeps insertion order), a
    /// newline after. The art's sidecar records this text's sha256 (`layout_sha256`).
    pub fn layout_json(&self) -> String {
        fn sorted(v: serde_json::Value) -> serde_json::Value {
            match v {
                serde_json::Value::Object(m) => {
                    let mut kv: Vec<(String, serde_json::Value)> = m.into_iter().collect();
                    kv.sort_by(|a, b| a.0.cmp(&b.0));
                    serde_json::Value::Object(kv.into_iter().map(|(k, v)| (k, sorted(v))).collect())
                }
                serde_json::Value::Array(a) => serde_json::Value::Array(a.into_iter().map(sorted).collect()),
                v => v,
            }
        }
        sorted(self.layout()).to_string() + "\n"
    }

    pub fn layout(&self) -> serde_json::Value {
        let quads = |g: &Grid, m: &[bool]| -> Vec<[f64; 8]> {
            g.runs(m)
                .into_iter()
                .map(|(j, i0, i1)| {
                    let (a, b, c, d) = (g.corner(i0, j), g.corner(i1, j), g.corner(i1, j + 1), g.corner(i0, j + 1));
                    [a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]]
                })
                .collect()
        };
        let levels: Vec<serde_json::Value> = self
            .level_y
            .iter()
            .map(|(l, y)| {
                let g = &self.grids[l];
                let floor = self.floors.get(l).map(|m| quads(g, m)).unwrap_or_default();
                let bed = self.beds.get(l).map(|m| quads(g, m)).unwrap_or_default();
                let edges: Vec<[f64; 4]> = self.floors.get(l).map(|m| boundary(g, m).into_iter().map(|(a, c, _)| [a[0], a[1], c[0], c[1]]).collect()).unwrap_or_default();
                let ceiling = self.ceilings.get(l).map(|m| quads(g, m)).unwrap_or_default();
                serde_json::json!({
                    "level": l, "y": y, "trackbed_y": self.trackbed_y.get(l), "ceiling_y": self.ceiling_y.get(l),
                    "frame": { "origin": g.f.o, "u": g.f.u, "v": g.f.v },
                    "floor": floor, "trackbed": bed, "ceiling": ceiling, "edges": edges,
                    "track_edges": self.track_edges.get(l).cloned().unwrap_or_default(),
                    "well_edges": self.well_edges.get(l).cloned().unwrap_or_default(),
                    "room_edges": self.room_edges.get(l).cloned().unwrap_or_default(),
                    "wall_edges": self.wall_edges.get(l).cloned().unwrap_or_default(),
                })
            })
            .collect();
        serde_json::json!({
            "version": "subway-layout-v2",
            "plan_scale": eo_data::groundscale::scale(),
            "frame": { "origin": self.grids[&-1].f.o, "u": self.grids[&-1].f.u, "v": self.grids[&-1].f.v, "cell": CELL_M },
            "datum_y": self.datum_y,
            "outline": self.outline,
            "levels": levels,
            "ramps": self.ramps.iter().map(|r| serde_json::json!({ "osm": r.osm, "kind": r.kind, "upper": r.upper, "lower": r.lower, "line": r.line, "width": r.width })).collect::<Vec<_>>(),
            "openings": self.openings.iter().map(|o| serde_json::json!({ "entrance": o.entrance, "ring": o.ring, "top_y": o.top_y, "floor_y": o.floor_y })).collect::<Vec<_>>(),
            "rails": self.rails.iter().map(|(l, r)| serde_json::json!({ "level": l, "a": r[0], "b": r[1] })).collect::<Vec<_>>(),
            "lamps": self.lamps,
            "lift_cores": self.lift_cores.iter().zip(&self.lift_doors).map(|((ring, y0, y1), (face, ys))| serde_json::json!({ "ring": ring, "y0": y0, "y1": y1, "door_face": face, "door_ys": ys, "door_w": crate::access::CAR_DOOR_M, "door_h": crate::access::CAR_DOOR_H_M })).collect::<Vec<_>>(),
            "street_lifts": self.street_lifts,
            "interior_conveyors": self.interior_conveyors,
            "concourse_infra": self.concourse_infra,
        })
    }

    /// Every level's floor pieces, by size in cells.
    pub fn components(&self, level: i32) -> Vec<(u32, usize)> {
        let mut n: BTreeMap<u32, usize> = BTreeMap::new();
        for &c in self.labels.get(&level).into_iter().flatten() {
            if c > 0 {
                *n.entry(c).or_default() += 1;
            }
        }
        n.into_iter().collect()
    }
}

/// 4-connected labels of a mask (0: empty).
fn label(g: &Grid, m: &[bool]) -> Vec<u32> {
    let mut l = vec![0u32; m.len()];
    let mut next = 0;
    for s in 0..m.len() {
        if !m[s] || l[s] > 0 {
            continue;
        }
        next += 1;
        let mut stack = vec![s];
        l[s] = next;
        while let Some(c) = stack.pop() {
            let (i, j) = (c % g.nu, c / g.nu);
            let mut push = |ii: usize, jj: usize| {
                let n = jj * g.nu + ii;
                if m[n] && l[n] == 0 {
                    l[n] = next;
                    stack.push(n);
                }
            };
            if i > 0 { push(i - 1, j); }
            if i + 1 < g.nu { push(i + 1, j); }
            if j > 0 { push(i, j - 1); }
            if j + 1 < g.nv { push(i, j + 1); }
        }
    }
    l
}

/// The box's frame: an origin and its long axis (u) and cross axis (v), plan.
#[derive(Clone, Copy)]
struct Frame {
    o: [f64; 2],
    u: [f64; 2],
    v: [f64; 2],
}

impl Frame {
    fn to_uv(&self, p: [f64; 2]) -> [f64; 2] {
        let d = [p[0] - self.o[0], p[1] - self.o[1]];
        [d[0] * self.u[0] + d[1] * self.u[1], d[0] * self.v[0] + d[1] * self.v[1]]
    }
    fn to_xz(&self, q: [f64; 2]) -> [f64; 2] {
        [self.o[0] + q[0] * self.u[0] + q[1] * self.v[0], self.o[1] + q[0] * self.u[1] + q[1] * self.v[1]]
    }
}

/// A grid of cells over the box in its own frame.
#[derive(Clone)]
struct Grid {
    f: Frame,
    u0: f64,
    v0: f64,
    nu: usize,
    nv: usize,
}

impl Grid {
    fn centre(&self, i: usize, j: usize) -> [f64; 2] {
        self.f.to_xz([self.u0 + (i as f64 + 0.5) * CELL_M, self.v0 + (j as f64 + 0.5) * CELL_M])
    }
    fn corner(&self, i: usize, j: usize) -> [f64; 2] {
        self.f.to_xz([self.u0 + i as f64 * CELL_M, self.v0 + j as f64 * CELL_M])
    }
    fn cell_of(&self, p: [f64; 2]) -> Option<(usize, usize)> {
        let q = self.f.to_uv(p);
        let (i, j) = (((q[0] - self.u0) / CELL_M).floor(), ((q[1] - self.v0) / CELL_M).floor());
        (i >= 0.0 && j >= 0.0 && (i as usize) < self.nu && (j as usize) < self.nv).then_some((i as usize, j as usize))
    }
    fn mask(&self, f: impl Fn([f64; 2]) -> bool) -> Vec<bool> {
        let mut m = vec![false; self.nu * self.nv];
        for j in 0..self.nv {
            for i in 0..self.nu {
                m[j * self.nu + i] = f(self.centre(i, j));
            }
        }
        m
    }
    /// The occupied cells as row runs: (j, i0, i1) half-open.
    fn runs(&self, m: &[bool]) -> Vec<(usize, usize, usize)> {
        let mut out = vec![];
        for j in 0..self.nv {
            let mut i = 0;
            while i < self.nu {
                if m[j * self.nu + i] {
                    let i0 = i;
                    while i < self.nu && m[j * self.nu + i] {
                        i += 1;
                    }
                    out.push((j, i0, i));
                } else {
                    i += 1;
                }
            }
        }
        out
    }
}

fn inside(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut c = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> (f64, f64) {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = (dx * dx + dz * dz).max(1e-12);
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0);
    ((a[0] + t * dx - p[0]).hypot(a[1] + t * dz - p[1]), t)
}

/// The box's long axis: the direction across which its plan is narrowest
/// (the minimum-width direction, exact for a rectangle; the widest extent would
/// pick a long rectangle's diagonal, a few degrees off its sides).
fn principal_frame(ring: &[[f64; 2]]) -> Frame {
    let c = ring.iter().fold([0.0, 0.0], |s, p| [s[0] + p[0], s[1] + p[1]]);
    let o = [c[0] / ring.len() as f64, c[1] / ring.len() as f64];
    let width = |t: f64| {
        let n = [-t.sin(), t.cos()];
        let p: Vec<f64> = ring.iter().map(|q| q[0] * n[0] + q[1] * n[1]).collect();
        p.iter().cloned().fold(f64::MIN, f64::max) - p.iter().cloned().fold(f64::MAX, f64::min)
    };
    let best = (0..720).map(|k| (k as f64 * 0.25).to_radians()).min_by(|a, b| width(*a).total_cmp(&width(*b))).unwrap();
    let u = [best.cos(), best.sin()];
    Frame { o, u, v: [-u[1], u[0]] }
}

/// Draw a grid's occupied runs as a horizontal surface at `y` (facing up, or down for a ceiling).
fn surface(b: &mut B, key: &'static str, g: &Grid, m: &[bool], y: f64, colour: Rgb, up: bool) {
    let mesh = b.m(key);
    for (j, i0, i1) in g.runs(m) {
        let (a, c) = (g.corner(i0, j), g.corner(i1, j + 1));
        let (bb, d) = (g.corner(i1, j), g.corner(i0, j + 1));
        let p = |q: [f64; 2]| [q[0], y, q[1]];
        if up {
            mesh.quad_n(p(a), p(d), p(c), p(bb), colour, [0.0, 1.0, 0.0]);
        } else {
            mesh.quad_n(p(a), p(bb), p(c), p(d), colour, [0.0, -1.0, 0.0]);
        }
    }
}

/// Walkable triangles of a grid's occupied runs at `y`.
fn walk(b: &mut B, g: &Grid, m: &[bool], y: f64) {
    for (j, i0, i1) in g.runs(m) {
        let (a, c) = (g.corner(i0, j), g.corner(i1, j + 1));
        let (bb, d) = (g.corner(i1, j), g.corner(i0, j + 1));
        b.walk_quad([a[0], y, a[1]], [bb[0], y, bb[1]], [c[0], y, c[1]], [d[0], y, d[1]]);
    }
}

/// The boundary edges of a mask where an occupied cell meets an empty one (or the grid's edge), as plan
/// segments with the empty cell past each (none past the grid's edge).
fn boundary(g: &Grid, m: &[bool]) -> Vec<([f64; 2], [f64; 2], Option<usize>)> {
    let at = |i: isize, j: isize| i >= 0 && j >= 0 && (i as usize) < g.nu && (j as usize) < g.nv && m[j as usize * g.nu + i as usize];
    let mut out = vec![];
    for j in 0..g.nv as isize {
        for i in 0..g.nu as isize {
            if !at(i, j) {
                continue;
            }
            let (iu, ju) = (i as usize, j as usize);
            let cell = |ii: isize, jj: isize| (ii >= 0 && jj >= 0 && (ii as usize) < g.nu && (jj as usize) < g.nv).then(|| jj as usize * g.nu + ii as usize);
            if !at(i, j - 1) {
                out.push((g.corner(iu, ju), g.corner(iu + 1, ju), cell(i, j - 1)));
            }
            if !at(i, j + 1) {
                out.push((g.corner(iu + 1, ju + 1), g.corner(iu, ju + 1), cell(i, j + 1)));
            }
            if !at(i - 1, j) {
                out.push((g.corner(iu, ju + 1), g.corner(iu, ju), cell(i - 1, j)));
            }
            if !at(i + 1, j) {
                out.push((g.corner(iu + 1, ju), g.corner(iu + 1, ju + 1), cell(i + 1, j)));
            }
        }
    }
    out
}

/// Clear the cells under a ramp's footprint beyond `keep` m from its top end (the well through the floor above).
fn open_well(g: &Grid, m: &mut [bool], line: &[[f64; 2]], half: f64, keep: f64) {
    let total: f64 = line.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
    let n_segs = line.len().saturating_sub(1);
    let pad = half + CELL_M * 0.5;
    for j in 0..g.nv {
        for i in 0..g.nu {
            let p = g.centre(i, j);
            let mut along = 0.0;
            for (si, w) in line.windows(2).enumerate() {
                let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
                let l = dx.hypot(dz).max(1e-9);
                let (ux, uz) = (dx / l, dz / l);
                let s = (p[0] - w[0][0]) * ux + (p[1] - w[0][1]) * uz;
                let perp = ((p[0] - w[0][0]) * uz - (p[1] - w[0][1]) * ux).abs();
                let s_along = along + s;
                let in_rect = perp <= pad && s_along > keep && s_along <= total + CELL_M && s >= (if si == 0 { keep } else { -CELL_M * 0.5 }) && s <= (if si + 1 == n_segs { l + CELL_M } else { l + CELL_M * 0.5 });
                let (d, t) = seg_dist(p, w[0], w[1]);
                let in_seg = (si > 0 || s > keep) && d <= pad && along + t * l > keep.max(0.0) && along + t * l <= total + CELL_M;
                if in_rect || in_seg {
                    m[j * g.nu + i] = false;
                }
                along += l;
            }
        }
    }
}

/// Emit a solid vertical collision wall on edge `a..c` spanning `y0 - 0.2 .. y1` with clean
/// `CAR_DOOR_M x CAR_DOOR_H_M` doorway openings centered at each landing floor height in `door_ys`,
/// keeping solid piers left/right of the doorway and solid spandrels below, between, and above doorways.
fn wall_with_doorways(b: &mut B, a: [f64; 2], c: [f64; 2], y0: f64, y1: f64, door_ys: &[f64]) {
    let len = (c[0] - a[0]).hypot(c[1] - a[1]);
    if len < 1e-6 {
        return;
    }
    let dw = crate::access::CAR_DOOR_M;
    let dh = crate::access::CAR_DOOR_H_M;
    let d0 = ((len - dw) * 0.5).max(0.0);
    let d1 = ((len + dw) * 0.5).min(len);
    let at = |t: f64| [a[0] + (c[0] - a[0]) * t / len, a[1] + (c[1] - a[1]) * t / len];
    if d0 > 1e-4 {
        b.wall(a, at(d0), y0 - 0.2, y1);
    }
    if len - d1 > 1e-4 {
        b.wall(at(d1), c, y0 - 0.2, y1);
    }
    let mut ys: Vec<f64> = door_ys.to_vec();
    ys.sort_by(f64::total_cmp);
    let (pa, pb) = (at(d0), at(d1));
    let mut y_cur = y0 - 0.2;
    for dy in ys {
        if dy > y_cur + 1e-4 {
            b.wall(pa, pb, y_cur, dy);
        }
        y_cur = y_cur.max(dy + dh);
    }
    if y1 > y_cur + 1e-4 {
        b.wall(pa, pb, y_cur, y1);
    }
}

/// Both faces of a quad (the drawn fittings are seen from either side).
fn quad2(m: &mut crate::geometry::MeshArrays, a: V3, b: V3, c: V3, d: V3, colour: Rgb) {
    m.quad(a, b, c, d, colour);
    m.quad(d, c, b, a, colour);
}

/// A flight as drawn over its walkable ramp, from p (top) to q: stone treads and risers with a dark nosing on
/// each tread (a stair), or grated steps between stainless balustrades under black handrails (an escalator).
fn flight(b: &mut B, p: V3, q: V3, half: f64, escalator: bool, handrail: f64) {
    let d = [q[0] - p[0], q[2] - p[2]];
    let len = d[0].hypot(d[1]).max(1e-9);
    let n = [-d[1] / len, d[0] / len];
    let at = |t: f64, s: f64, y: f64| [p[0] + d[0] * t + n[0] * s, y, p[2] + d[1] * t + n[1] * s];
    let steps = (((p[1] - q[1]).abs() / RISER_M).round() as usize).max(1);
    let (key, colour) = if escalator { ("grating", GRATE) } else { ("floor", TREAD) };
    for i in 0..steps {
        let (t0, t1) = (i as f64 / steps as f64, (i + 1) as f64 / steps as f64);
        let (y0, y1) = (p[1] + (q[1] - p[1]) * t0, p[1] + (q[1] - p[1]) * t1);
        let m = b.m(key);
        m.quad(at(t0, half, y0), at(t1, half, y0), at(t1, -half, y0), at(t0, -half, y0), colour);
        quad2(m, at(t1, half, y0), at(t1, half, y1), at(t1, -half, y1), at(t1, -half, y0), colour);
        if !escalator {
            let tn = t1 - 0.05 / len;
            b.m("slab").quad(at(tn, half, y0 + 0.003), at(t1, half, y0 + 0.003), at(t1, -half, y0 + 0.003), at(tn, -half, y0 + 0.003), NOSING);
        }
    }
    for s in [half + 0.04, -(half + 0.04)] {
        if escalator {
            quad2(b.m("doors"), at(0.0, s, p[1] - 0.15), at(1.0, s, q[1] - 0.15), at(1.0, s, q[1] + 0.95), at(0.0, s, p[1] + 0.95), STEEL);
            b.m("slab").beam(at(0.0, s, p[1] + 0.98), at(1.0, s, q[1] + 0.98), 0.08, 0.06, RUBBER);
        } else {
            b.m("doors").beam(at(0.0, s, p[1] + handrail), at(1.0, s, q[1] + handrail), 0.045, 0.045, STEEL);
            let posts = ((len / 1.5).ceil() as usize).max(1);
            for k in 0..=posts {
                let t = k as f64 / posts as f64;
                let y = p[1] + (q[1] - p[1]) * t;
                b.m("doors").beam(at(t, s, y), at(t, s, y + handrail), 0.04, 0.04, STEEL);
            }
        }
    }
}

/// The holes a level's mapped floor closes round: 4-connected cells of the box the floor leaves out, none
/// of them next to a cell outside the box, `min_cells` or more of them.
fn enclosed_holes(g: &Grid, in_box: &[bool], mapped: &[bool], min_cells: usize) -> Vec<bool> {
    let empty: Vec<bool> = in_box.iter().zip(mapped).map(|(b, m)| *b && !*m).collect();
    let l = label(g, &empty);
    let n = l.iter().copied().max().unwrap_or(0) as usize;
    let (mut size, mut open) = (vec![0usize; n + 1], vec![false; n + 1]);
    let out = |i: isize, j: isize| i < 0 || j < 0 || i as usize >= g.nu || j as usize >= g.nv || !in_box[j as usize * g.nu + i as usize];
    for (c, &k) in l.iter().enumerate() {
        if k == 0 {
            continue;
        }
        size[k as usize] += 1;
        let (i, j) = ((c % g.nu) as isize, (c / g.nu) as isize);
        if out(i - 1, j) || out(i + 1, j) || out(i, j - 1) || out(i, j + 1) {
            open[k as usize] = true;
        }
    }
    l.iter().map(|&k| k > 0 && !open[k as usize] && size[k as usize] >= min_cells).collect()
}

/// Drawn sidewalk datum above bare-earth LiDAR elevation (`LandmarksJs::default_road_lift_m` +
/// SF standard 6-inch curb height + downtown commercial sidewalk cross-slope rise, read from the
/// California street-standards table so street stairwells sit flush with Market Street's drawn
/// red-brick footways rather than sunken underneath them).
pub fn street_footway_lift_m() -> Result<f64> {
    // the walk's rise over the road (the standards' parts, read once): the curb and the walk's fall
    static RISE: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    let (curb, fall) = match RISE.get() {
        Some(&v) => v,
        None => {
            let ca = eo_data::CaStandards::bundled()?;
            let curb = ca.metric("curb-height-sf-standard")?;
            let walk_w = ca.metric_key("sidewalk-width-sf-commercial-throughway", "recommended")?;
            let cross_slope = ca.metric_key("sidewalk-cross-slope-sf", "constructedMax")?;
            *RISE.get_or_init(|| (curb, walk_w * cross_slope))
        }
    };
    // (`--one-ground`, eo-data `one_ground`) over the street's datum where it now stands. Summed
    // road first: the station's art is checked against this layout's hash bit for bit (eo-app `station`)
    Ok(eo_data::one_ground::on_street(crate::LandmarksJs::get().default_road_lift_m) + curb + fall)
}

/// Build the station's walkable blockout over a bare-earth terrain height sampler (`elevation.sample`),
/// lifting the street datum by [`street_footway_lift_m`] onto the drawn Market Street sidewalk surface.
pub fn build_on_terrain(station: &Station, dims: &Dimensions, terrain_y: &dyn Fn(f64, f64) -> f64) -> Result<StationBuild> {
    let lift = street_footway_lift_m()?;
    build(station, dims, &|x, z| terrain_y(x, z) + lift)
}

/// Build the station's walkable blockout over the drawn street (`street_y(x, z)`, game metres, on the scaled plan).
pub fn build(station: &Station, dims: &Dimensions, street_y: &dyn Fn(f64, f64) -> f64) -> Result<StationBuild> {
    let k = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * k, p[1] * k];
    let outline: Vec<[f64; 2]> = station.outline_points().into_iter().map(sc).collect();
    let f = principal_frame(&outline);
    let datum_y = street_y(f.o[0], f.o[1]);
    let depths = station.level_depths(dims.get("escalatorSlopeDeg")?)?;
    let mut level_y = BTreeMap::new();
    for (l, d) in &depths {
        level_y.insert(*l, datum_y - d * k);
    }
    let concourse = *level_y.get(&-1).ok_or_else(|| anyhow!("{}: no level -1", station.name))?;
    let deepest = *depths.keys().min().unwrap();
    let mut trackbed_y = BTreeMap::new();
    for (&l, &y) in level_y.iter().filter(|(l, _)| **l < -1) {
        let above = if station.railway_of(l) == "subway" { dims.get("bartPlatformAboveRail")? } else { dims.get("muniPlatformAboveRail")? };
        trackbed_y.insert(l, y - above - dims.get("railTopAboveBed")?);
    }

    // A grid over the box (plus a cell's margin) in a frame: each level's own
    // (the concourse the box's, a platform level its platform's long axis, so
    // the platform's edges run along the cells, not across them).
    let grid_over = |f: Frame| -> Grid {
        let uv: Vec<[f64; 2]> = outline.iter().map(|p| f.to_uv(*p)).collect();
        let (u0, u1) = (uv.iter().map(|q| q[0]).fold(f64::MAX, f64::min) - CELL_M, uv.iter().map(|q| q[0]).fold(f64::MIN, f64::max) + CELL_M);
        let (v0, v1) = (uv.iter().map(|q| q[1]).fold(f64::MAX, f64::min) - CELL_M, uv.iter().map(|q| q[1]).fold(f64::MIN, f64::max) + CELL_M);
        Grid { f, u0, v0, nu: ((u1 - u0) / CELL_M).ceil() as usize, nv: ((v1 - v0) / CELL_M).ceil() as usize }
    };

    // Each level's floor. The concourse spans the box (OSM maps its floor
    // areas but leaves the passages from the street stairs unmapped) less the
    // mapped shafts and the voids its mapped floor closes round, which open it
    // to the level below; the platforms below.
    let polys = |shapes: &mut dyn Iterator<Item = &Shape>| -> Vec<Vec<[f64; 2]>> { shapes.filter(|s| s.closed).map(|s| s.points().into_iter().map(sc).collect()).collect() };
    let mut floors: BTreeMap<i32, Vec<bool>> = BTreeMap::new();
    let concourse_polys = polys(&mut station.level(-1).map(|l| l.floors.iter()).into_iter().flatten());
    ensure!(!concourse_polys.is_empty(), "{}: the concourse has no mapped floor", station.name);
    let shafts = polys(&mut station.connectors.iter().filter(|c| c.kind == "shaft" && c.levels.len() == 2 && c.levels[1] == -1.0));
    let mut grids: BTreeMap<i32, Grid> = BTreeMap::new();
    grids.insert(-1, grid_over(f));
    let box_cells = grids[&-1].mask(|p| inside(p, &outline));
    let mapped = grids[&-1].mask(|p| concourse_polys.iter().any(|r| inside(p, r)));
    let voids = enclosed_holes(&grids[&-1], &box_cells, &mapped, (VOID_MIN_M2 / (CELL_M * CELL_M)).ceil() as usize);
    let shaft_free = grids[&-1].mask(|p| inside(p, &outline) && !shafts.iter().any(|r| inside(p, r)));
    // the mapped rooms: back-of-house behind walls, neither floor nor open to the level below
    let room_polys = polys(&mut station.level(-1).map(|l| l.floors.iter().filter(|s| s.kind == "room")).into_iter().flatten());
    let mut rooms: BTreeMap<i32, Vec<bool>> = BTreeMap::new();
    rooms.insert(-1, grids[&-1].mask(|p| room_polys.iter().any(|r| inside(p, r))));
    floors.insert(-1, (0..voids.len()).map(|c| shaft_free[c] && !voids[c] && !rooms[&-1][c]).collect());
    // each island's boarding edges across its own frame (the cells' outer faces): the tracks are set from them
    let mut islands: BTreeMap<i32, (f64, f64)> = BTreeMap::new();
    for &l in level_y.keys().filter(|l| **l < -1) {
        let ps = polys(&mut station.platforms_on(l));
        ensure!(!ps.is_empty(), "{}: level {l} has no platform", station.name);
        let mut pf = principal_frame(&ps.concat());
        if pf.u[0] * f.u[0] + pf.u[1] * f.u[1] < 0.0 {
            pf.u = [-pf.u[0], -pf.u[1]];
            pf.v = [-pf.v[0], -pf.v[1]];
        }
        pf.o = f.o;
        let g = grid_over(pf);
        // The island as its mapped extent's rectangle on its own axis: OSM maps
        // it as two halves whose edges do not quite meet in line, and an island
        // platform is a straight-sided strip (its wells are opened below).
        let uvs: Vec<[f64; 2]> = ps.iter().flatten().map(|p| pf.to_uv(*p)).collect();
        let (pu0, pu1) = (uvs.iter().map(|q| q[0]).fold(f64::MAX, f64::min), uvs.iter().map(|q| q[0]).fold(f64::MIN, f64::max));
        let (pv0, pv1) = (uvs.iter().map(|q| q[1]).fold(f64::MAX, f64::min), uvs.iter().map(|q| q[1]).fold(f64::MIN, f64::max));
        let island = g.mask(|p| {
            let q = pf.to_uv(p);
            (pu0..=pu1).contains(&q[0]) && (pv0..=pv1).contains(&q[1])
        });
        let js: Vec<usize> = (0..island.len()).filter(|c| island[*c]).map(|c| c / g.nu).collect();
        let (j0, j1) = (*js.iter().min().unwrap(), *js.iter().max().unwrap());
        islands.insert(l, (g.v0 + j0 as f64 * CELL_M, g.v0 + (j1 + 1) as f64 * CELL_M));
        floors.insert(l, island);
        grids.insert(l, g);
    }

    // The ramps: two-level stairs and escalators from their top end.
    let esc_w = dims.get("escalatorWidth")?;
    let stair_w = dims.get("publicStairMinWidth")?;
    let mut ramps = vec![];
    let mut ramp_incline_up: Vec<bool> = vec![];
    for c in station.connectors.iter().filter(|c| !c.closed && c.levels.len() == 2 && (c.kind == "escalator" || c.kind == "steps")) {
        let (lower, upper) = (c.levels[0] as i32, c.levels[1] as i32);
        let mut pts: Vec<[f64; 2]> = c.points().into_iter().map(sc).collect();
        let osm_up = match c.incline.as_str() {
            "up" => {
                pts.reverse(); // the way runs uphill: its last node is the top
                true
            }
            "down" => false,
            other => return Err(anyhow!("{}: way {} has incline {other:?}; the blockout needs up or down", station.name, c.osm)),
        };
        let top_y = if upper == 0 { street_y(pts[0][0], pts[0][1]) } else { level_y[&upper] };
        let bottom_y = level_y[&lower];
        let total: f64 = pts.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
        let mut along = 0.0;
        let mut line = vec![[pts[0][0], top_y, pts[0][1]]];
        for w in pts.windows(2) {
            along += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            line.push([w[1][0], top_y + (bottom_y - top_y) * along / total, w[1][1]]);
        }
        ramps.push(Ramp { osm: c.osm, kind: c.kind.clone(), upper, lower, line, width: if c.kind == "escalator" { esc_w } else { stair_w } });
        ramp_incline_up.push(osm_up);
    }
    ensure!(ramps.iter().any(|r| r.upper == 0), "{}: no stair or escalator reaches the street", station.name);
    // Give every interior escalator its cited 3 flat steps at top & bottom (`escalatorFlatSteps * 0.40 m`)
    // around its 30-degree incline, and open a clean `2.0 m` Muni transfer landing where two flights meet
    // in series so their comb plates, newels, and moving step belts never overlap.
    let flat_m = dims.get("escalatorFlatSteps")? * ESC_PITCH_M;
    let orig_ends: Vec<(i32, i32, [f64; 2], [f64; 2])> = ramps
        .iter()
        .map(|r| {
            let p0 = r.line[0];
            let q0 = r.line[r.line.len() - 1];
            (r.upper, r.lower, [p0[0], p0[2]], [q0[0], q0[2]])
        })
        .collect();
    let mut esc_belt_geom: Vec<(usize, [f64; 2], [f64; 2], f64, f64, f64, f64, f64)> = vec![];
    for (ri, r) in ramps.iter_mut().enumerate() {
        if r.upper >= 0 || r.kind != "escalator" {
            continue;
        }
        let p0 = r.line[0];
        let q0 = r.line[r.line.len() - 1];
        let (dx, dz) = (q0[0] - p0[0], q0[2] - p0[2]);
        let incline_len = dx.hypot(dz).max(1e-6);
        let u_dir = [dx / incline_len, dz / incline_len];
        let tan = ((p0[1] - q0[1]) / incline_len).abs();
        let has_series_below = orig_ends.iter().enumerate().any(|(oj, &(ou, _, op, _))| {
            oj != ri && ou == r.lower && (op[0] - q0[0]).hypot(op[1] - q0[2]) <= PAIR_M
        });
        let has_series_above = orig_ends.iter().enumerate().any(|(oj, &(_, ol, _, oq))| {
            oj != ri && ol == r.upper && (oq[0] - p0[0]).hypot(oq[1] - p0[2]) <= PAIR_M
        });
        let p_start = if has_series_below && !has_series_above {
            let s1_pt = [q0[0] - u_dir[0] * SERIES_TRANSFER_HALF_M, q0[2] - u_dir[1] * SERIES_TRANSFER_HALF_M];
            let full = incline_len + 2.0 * flat_m;
            [s1_pt[0] - u_dir[0] * full, s1_pt[1] - u_dir[1] * full]
        } else if has_series_above && !has_series_below {
            [p0[0] + u_dir[0] * SERIES_TRANSFER_HALF_M, p0[2] + u_dir[1] * SERIES_TRANSFER_HALF_M]
        } else {
            [p0[0] - u_dir[0] * flat_m, p0[2] - u_dir[1] * flat_m]
        };
        let s_top = flat_m;
        let s_foot = flat_m + incline_len;
        let s1 = 2.0 * flat_m + incline_len;
        let at = |s: f64, y: f64| [p_start[0] + u_dir[0] * s, y, p_start[1] + u_dir[1] * s];
        r.line = vec![at(0.0, p0[1]), at(s_top, p0[1]), at(s_foot, q0[1]), at(s1, q0[1])];
        esc_belt_geom.push((ri, p_start, u_dir, s_top, s_foot, s1, p0[1], q0[1]));
        let _ = tan;
    }
    // Each street ramp as its well: the mapped way's outdoor part the open well, the flight at the cited slope from
    // a landing at the street to a landing on the concourse, an escalator and a stair wide (subway_well.rs).
    let roof = datum_y - dims.get("roofDepth")? * k;
    let mut wells: Vec<Well> = vec![];
    for r in ramps.iter_mut().filter(|r| r.upper == 0) {
        let (p, q) = (r.line[0], r.line[r.line.len() - 1]);
        let w = Well::new([p[0], p[2]], [q[0], q[2]], p[1], concourse, roof, dims)?;
        r.line = w.line();
        r.width = w.width();
        wells.push(w);
    }

    // Wells through the floor above each internal ramp; each level's open cells (its wells, and the
    // concourse's shafts and voids), where a floor's edge is guarded and the ceiling below stays open.
    // Lower-level recessed flat-step troughs (`lower_pits`) are also carved out of `floors[&r.lower]`
    // so platform marble slabs never bury an escalator's bottom 3 flat steps, while staying strictly
    // outside `opened` and `bed` (zero guardrails, zero yellow warning strips, solid ceiling below).
    let mut opened: BTreeMap<i32, Vec<bool>> = grids.iter().map(|(l, g)| (*l, vec![false; g.nu * g.nv])).collect();
    let mut lower_pits: BTreeMap<i32, Vec<bool>> = grids.iter().map(|(l, g)| (*l, vec![false; g.nu * g.nv])).collect();
    opened.insert(-1, (0..box_cells.len()).map(|c| box_cells[c] && !floors[&-1][c] && !rooms[&-1][c]).collect());
    let carve_internal_wells = |floors: &mut BTreeMap<i32, Vec<bool>>, opened: &mut BTreeMap<i32, Vec<bool>>, lower_pits: &mut BTreeMap<i32, Vec<bool>>| {
        for r in ramps.iter().filter(|r| r.upper < 0) {
            let plan: Vec<[f64; 2]> = r.line.iter().map(|p| [p[0], p[2]]).collect();
            let g = &grids[&r.upper];
            let mut kept = vec![true; g.nu * g.nv];
            // Escalators start moving flat steps right at s = 0, so clear slightly behind s = 0 (-0.10 m,
            // covered by the top comb/access plate); stairs step down from s = 0 so keep up to s = 0.0.
            let keep = if r.kind == "escalator" { -0.10 } else { 0.0 };
            open_well(g, &mut kept, &plan, r.width * 0.5 + RAMP_WELL_PAD_M, keep);
            let (m, o) = (floors.get_mut(&r.upper).unwrap(), opened.get_mut(&r.upper).unwrap());
            for (c, k) in kept.iter().enumerate() {
                if !k {
                    m[c] = false;
                    o[c] = true;
                }
            }
        }
        // Carve every interior escalator's bottom 3 flat steps (`s_foot - 0.10 .. s1`) out of `floors[&r.lower]`
        // so treads recessed 16 mm below `floor_y` are never buried under platform marble slabs. Cell-center
        // bounds include `CELL_M * 0.5` so zero marble tile intrudes into `±half` while carved edges stay
        // `<= s1 + 0.50 m` (covered by the bottom stainless access deck and clear of `s1 + 0.60 m` landings).
        for &(ri, p_start, u_dir, _, s_foot, s1, _, _) in &esc_belt_geom {
            let r = &ramps[ri];
            let g = &grids[&r.lower];
            let half_pad = r.width * 0.5 + CELL_M * 0.5;
            let s_lo = s_foot - 0.10 - CELL_M * 0.5;
            let s_hi = s1 + CELL_M * 0.5;
            let fl = floors.get_mut(&r.lower).unwrap();
            let pit = lower_pits.get_mut(&r.lower).unwrap();
            for j in 0..g.nv {
                for i in 0..g.nu {
                    let p = g.centre(i, j);
                    let dx = p[0] - p_start[0];
                    let dz = p[1] - p_start[1];
                    let s = dx * u_dir[0] + dz * u_dir[1];
                    let perp = (dx * u_dir[1] - dz * u_dir[0]).abs();
                    if s >= s_lo && s <= s_hi && perp <= half_pad {
                        let c = j * g.nu + i;
                        fl[c] = false;
                        pit[c] = true;
                    }
                }
            }
        }
    };
    carve_internal_wells(&mut floors, &mut opened, &mut lower_pits);
    // No concourse floor under a street flight's body (`floor_cut` clears the full moving escalator flat
    // run while staying strictly inside the thickened retaining walls so zero side void opens). Keep
    // `under_wells_ceil` (`over_flight`) separately so the concourse ceiling still meets the bulkhead cleanly.
    let under_wells_floor = grids[&-1].mask(|p| wells.iter().any(|w| w.floor_cut(p)));
    let under_wells_ceil = grids[&-1].mask(|p| wells.iter().any(|w| w.over_flight(p)));
    for (fl, u) in floors.get_mut(&-1).unwrap().iter_mut().zip(&under_wells_floor) {
        *fl = *fl && !*u;
    }
    // Enclose every dead-end back-of-house alley/pocket behind and alongside the 6 street stairwells
    // (`A1..A3, B1..B3`) into solid `rooms[&-1]` cells with full-height `b.wall` collision so there are
    // zero hollow corridors behind any street stairs while keeping all 6 landings wide open to the concourse.
    {
        let cg = &grids[&-1];
        let r_conc = rooms.get_mut(&-1).unwrap();
        let (mut u_west_notch, mut u_east_notch) = (f64::MIN, f64::MAX);
        for j in 0..cg.nv {
            let (mut row_w, mut row_e, mut in_mid_v) = (f64::MAX, f64::MIN, false);
            for i in 0..cg.nu {
                if !box_cells[j * cg.nu + i] {
                    continue;
                }
                let q = cg.f.to_uv(cg.centre(i, j));
                if (-3.0..=3.0).contains(&q[1]) {
                    in_mid_v = true;
                    row_w = row_w.min(q[0] - CELL_M * 0.5);
                    row_e = row_e.max(q[0] + CELL_M * 0.5);
                }
            }
            if in_mid_v {
                if row_w.is_finite() { u_west_notch = u_west_notch.max(row_w); }
                if row_e.is_finite() { u_east_notch = u_east_notch.min(row_e); }
            }
        }
        let (mut v_room_s, mut v_room_n) = (f64::MIN, f64::MAX);
        for (c, &is_r) in r_conc.iter().enumerate() {
            if !is_r {
                continue;
            }
            let q = cg.f.to_uv(cg.centre(c % cg.nu, c / cg.nu));
            if q[1] < 0.0 && (-5.0..=20.0).contains(&q[0]) {
                v_room_s = v_room_s.max(q[1] + CELL_M * 0.5);
            }
            if q[1] > 0.0 && (0.0..=25.0).contains(&q[0]) {
                v_room_n = v_room_n.min(q[1] - CELL_M * 0.5);
            }
        }
        for j in 0..cg.nv {
            for i in 0..cg.nu {
                let c = j * cg.nu + i;
                if !box_cells[c] || under_wells_floor[c] || r_conc[c] {
                    continue;
                }
                let p = cg.centre(i, j);
                let q = cg.f.to_uv(p);
                let in_end_wing = (u_west_notch.is_finite() && q[0] < u_west_notch)
                    || (u_east_notch.is_finite() && q[0] > u_east_notch);
                let behind_any_well = wells.iter().any(|w| {
                    let (s, _) = w.local(p);
                    if s < -1.0 || s > w.s_end - 0.15 {
                        return false;
                    }
                    let p_top = cg.f.to_uv(w.p);
                    let p_bot = cg.f.to_uv(w.xz(w.s_end, 0.0));
                    let w_v = 0.5 * (p_top[1] + p_bot[1]);
                    let v_side = w_v.signum();
                    let outer_sliver = v_side * q[1] >= v_side * w_v + w.half - 0.05;
                    let mid_station = u_west_notch.is_finite()
                        && u_east_notch.is_finite()
                        && p_top[0] > u_west_notch + 5.0
                        && p_top[0] < u_east_notch - 5.0;
                    let mid_alley = mid_station
                        && ((v_side > 0.0 && v_room_n.is_finite() && q[1] >= v_room_n)
                            || (v_side < 0.0 && v_room_s.is_finite() && q[1] <= v_room_s));
                    outer_sliver || mid_alley
                });
                if in_end_wing || behind_any_well {
                    r_conc[c] = true;
                    floors.get_mut(&-1).unwrap()[c] = false;
                    opened.get_mut(&-1).unwrap()[c] = false;
                }
            }
        }
    }
    // Each ramp end below the street, with the way a body steps off it (out past a top, on past a bottom).
    struct End {
        ramp: usize,
        top: bool,
        p: [f64; 2],
        d: [f64; 2],
        half: f64,
    }
    let dir = |a: [f64; 2], b: [f64; 2]| {
        let l = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-9);
        [(b[0] - a[0]) / l, (b[1] - a[1]) / l]
    };
    let mut ends: BTreeMap<i32, Vec<End>> = BTreeMap::new();
    for (ri, r) in ramps.iter().enumerate() {
        let plan: Vec<[f64; 2]> = r.line.iter().map(|p| [p[0], p[2]]).collect();
        let n = plan.len();
        let half = r.width * 0.5 + 0.5;
        if r.upper < 0 {
            ends.entry(r.upper).or_default().push(End { ramp: ri, top: true, p: plan[0], d: dir(plan[1], plan[0]), half });
        }
        ends.entry(r.lower).or_default().push(End { ramp: ri, top: false, p: plan[n - 1], d: dir(plan[n - 2], plan[n - 1]), half });
    }
    // a strip from a to b, `half` each side, square-ended (a round end would reach over the ramp it serves)
    let fill = |g: &Grid, m: &mut [bool], a: [f64; 2], b: [f64; 2], half: f64| {
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        for j in 0..g.nv {
            for i in 0..g.nu {
                let p = g.centre(i, j);
                let on = if len < CELL_M {
                    // two ends at one point: a square landing round it
                    (p[0] - a[0]).abs().max((p[1] - a[1]).abs()) <= half
                } else {
                    let d = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
                    let (s, t) = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1], ((p[0] - a[0]) * d[1] - (p[1] - a[1]) * d[0]).abs());
                    t <= half && (-CELL_M * 0.5..=len + CELL_M * 0.5).contains(&s)
                };
                if on {
                    m[j * g.nu + i] = true;
                }
            }
        }
    };
    for (lvl, list) in &ends {
        let g = &grids[lvl];
        let m = floors.get_mut(lvl).unwrap();
        // Flights in series: a flight's bottom and the next flight's top on one level are joined by a landing.
        for a in list.iter().filter(|e| !e.top) {
            for t in list.iter().filter(|e| e.top && e.ramp != a.ramp) {
                if (a.p[0] - t.p[0]).hypot(a.p[1] - t.p[1]) <= PAIR_M {
                    fill(g, m, a.p, t.p, a.half.max(t.half));
                }
            }
        }
        // An end meeting no floor steps straight on until it does (a passage), or onto a landing.
        for e in list {
            let floor_at = |m: &[bool], s: f64| g.cell_of([e.p[0] + e.d[0] * s, e.p[1] + e.d[1] * s]).is_some_and(|(i, j)| m[j * g.nu + i]);
            if floor_at(m, CELL_M) {
                continue;
            }
            let reach = (1..=(REACH_M / CELL_M) as usize).map(|s| s as f64 * CELL_M).find(|s| floor_at(m, *s)).unwrap_or(LANDING_M);
            fill(g, m, e.p, [e.p[0] + e.d[0] * reach, e.p[1] + e.d[1] * reach], e.half);
        }
    }

    // a landing stops at a room's wall
    for (l, r) in &rooms {
        for (f, inside_room) in floors.get_mut(l).unwrap().iter_mut().zip(r) {
            *f = *f && !*inside_room;
        }
    }
    // Re-carve EVERY internal ramp's upper-level well AND lower escalator flat-step trough AFTER
    // landing/passage `fill()` so adjacent ramp landings can NEVER overwrite an escalator well or
    // bottom step pit back to solid floor, and re-apply `under_wells_floor` so street pits stay clean.
    carve_internal_wells(&mut floors, &mut opened, &mut lower_pits);
    for (fl, u) in floors.get_mut(&-1).unwrap().iter_mut().zip(&under_wells_floor) {
        *fl = *fl && !*u;
    }
    for (l, o) in opened.iter_mut() {
        let (g, m) = (&grids[l], &floors[l]);
        let pit = &lower_pits[l];
        let in_box = g.mask(|p| inside(p, &outline));
        for c in 0..o.len() {
            o[c] = o[c] && in_box[c] && !m[c] && !pit[c];
        }
    }
    // Each ramp's mouths: where it leaves a level's floor (a top) or meets it (a bottom); the floor's edge
    // there is crossed, not guarded. (end, the way into the ramp, its half width, escalator?)
    let mut mouths: BTreeMap<i32, Vec<([f64; 2], [f64; 2], f64, bool)>> = BTreeMap::new();
    for r in &ramps {
        let plan: Vec<[f64; 2]> = r.line.iter().map(|p| [p[0], p[2]]).collect();
        let n = plan.len();
        let is_esc = r.kind == "escalator";
        if r.upper < 0 {
            mouths.entry(r.upper).or_default().push((plan[0], dir(plan[0], plan[1]), r.width * 0.5, is_esc));
        }
        mouths.entry(r.lower).or_default().push((plan[n - 1], dir(plan[n - 1], plan[n - 2]), r.width * 0.5, is_esc));
    }
    // an edge across a ramp (not along its side) at its end, within its opening width including balustrades
    let at_mouth = |l: i32, a: [f64; 2], c: [f64; 2]| {
        let q = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5];
        let e = dir(a, c);
        mouths.get(&l).into_iter().flatten().any(|(p, d, half, is_esc)| {
            let (s, t) = ((q[0] - p[0]) * d[0] + (q[1] - p[1]) * d[1], ((q[0] - p[0]) * d[1] - (q[1] - p[1]) * d[0]).abs());
            // Use `half + 0.35` on escalators so the 1.0 m well gap between parallel escalator banks is
            // guarded symmetrically (eliminating the 10 mm single-cell stub that clipped newels) while
            // keeping both escalator mouths 100% open.
            let t_lim = if *is_esc { half + 0.35 } else { half + RAMP_WELL_PAD_M + 0.05 };
            (e[0] * d[0] + e[1] * d[1]).abs() < 0.75 && t <= t_lim && (-CELL_M * 2.0..=half + 2.0 * CELL_M).contains(&s)
        })
    };

    // Lift cores: the concourse floor over the level below's platform with the void on both sides along
    // the box is a lift lobby; the compact centered `LIFT_CORE_W_M x LIFT_CORE_D_M` (`2.50 x 2.00 m`)
    // core stands centered on the island platforms, snapped to the `CELL_M` grid lattice (zero floor gap
    // or marble poke-in on all 3 levels), and rises to the concourse ceiling.
    let mut core: Option<(Vec<[f64; 2]>, usize)> = None;
    let order: Vec<i32> = level_y.keys().rev().copied().collect(); // -1, -2, -3
    if order.len() > 1 {
        let (cg, cf, co) = (&grids[&-1], &floors[&-1], &opened[&-1]);
        let below = order[1];
        let (pg, pm) = (&grids[&below], &floors[&below]);
        let open_at = |p: [f64; 2]| cg.cell_of(p).is_some_and(|(i, j)| co[j * cg.nu + i]);
        let on_platform = |p: [f64; 2]| pg.cell_of(p).is_some_and(|(i, j)| pm[j * pg.nu + i]);
        let mut rect: Option<[f64; 4]> = None;
        for c in 0..cf.len() {
            let p = cg.centre(c % cg.nu, c / cg.nu);
            if !cf[c] || !on_platform(p) {
                continue;
            }
            let q = cg.f.to_uv(p);
            let side = |s: f64| (1..=(LOBBY_REACH_M / CELL_M) as usize).any(|k| open_at(cg.f.to_xz([q[0] + s * k as f64 * CELL_M, q[1]])));
            if side(1.0) && side(-1.0) {
                let h = CELL_M * 0.5;
                rect = Some(match rect {
                    None => [q[0] - h, q[0] + h, q[1] - h, q[1] + h],
                    Some(r) => [r[0].min(q[0] - h), r[1].max(q[0] + h), r[2].min(q[1] - h), r[3].max(q[1] + h)],
                });
            }
        }
        if let Some(lobby) = rect {
            // Intersect ALL platform levels' v-extents (Muni -2 and BART -3) so the compact shaft centers
            // cleanly on the narrowest island platform with >= 3.3 m clear walkway past tactile strips on both sides.
            let (mut plat_v0, mut plat_v1) = (f64::MIN, f64::MAX);
            for &pl in &order[1..] {
                let (plg, plm) = (&grids[&pl], &floors[&pl]);
                let (mut lv0, mut lv1) = (f64::MAX, f64::MIN);
                for c in 0..plm.len() {
                    if plm[c] {
                        let v = cg.f.to_uv(plg.centre(c % plg.nu, c / plg.nu))[1];
                        lv0 = lv0.min(v - CELL_M * 0.5);
                        lv1 = lv1.max(v + CELL_M * 0.5);
                    }
                }
                plat_v0 = plat_v0.max(lv0);
                plat_v1 = plat_v1.min(lv1);
            }
            let clear = dims.get("platformEdgeWarningWidth")? + LIFT_EDGE_CLEAR_M;
            let snap_grid = |val: f64, origin: f64| origin + ((val - origin) / CELL_M).round() * CELL_M;
            let u_mid = 0.5 * (lobby[0] + lobby[1]);
            let v_mid = 0.5 * (plat_v0 + plat_v1);
            let cu0 = snap_grid(u_mid - LIFT_CORE_W_M * 0.5, cg.u0);
            let cu1 = cu0 + LIFT_CORE_W_M;
            let cv0 = snap_grid(v_mid - LIFT_CORE_D_M * 0.5, cg.v0).max(plat_v0 + clear);
            let cv1 = (cv0 + LIFT_CORE_D_M).min(plat_v1 - clear);
            if cv1 - cv0 > 1.0 && cu1 - cu0 > 1.0 {
                let ring: Vec<[f64; 2]> = [[cu0, cv0], [cu1, cv0], [cu1, cv1], [cu0, cv1]].iter().map(|q| cg.f.to_xz(*q)).collect();
                // its doors on the face the lobby's floor is in front of (the station's reference: the doors face
                // along the lobby), else its longest
                let centre = ring.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0] * 0.25, a[1] + q[1] * 0.25]);
                let out_of = |k: usize| {
                    let (a, c) = (ring[k], ring[(k + 1) % 4]);
                    let m = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5];
                    let d = [m[0] - centre[0], m[1] - centre[1]];
                    let l = d[0].hypot(d[1]).max(1e-9);
                    [m[0] + d[0] / l * 1.2, m[1] + d[1] / l * 1.2]
                };
                let on_concourse = |p: [f64; 2]| cg.cell_of(p).is_some_and(|(i, j)| cf[j * cg.nu + i]);
                let longest = (0..4).max_by(|x, y| {
                    let len = |k: usize| (ring[(k + 1) % 4][0] - ring[k][0]).hypot(ring[(k + 1) % 4][1] - ring[k][1]);
                    len(*x).total_cmp(&len(*y))
                });
                let face = (0..4).find(|k| on_concourse(out_of(*k))).or(longest).unwrap_or(0);
                // Keep the concourse lobby floor solid in front of `door_face` (`v >= cv1` for face 2,
                // `v <= cv0` for face 0) and trim any stray 0.5 m concourse floor nubs alongside the
                // shaft into atrium void so concourse glass guardrails terminate cleanly at the shaft corners.
                if face == 2 || face == 0 {
                    let cf_mut = floors.get_mut(&-1).unwrap();
                    let co_mut = opened.get_mut(&-1).unwrap();
                    for j in 0..cg.nv {
                        for i in 0..cg.nu {
                            let c = j * cg.nu + i;
                            let q = cg.f.to_uv(cg.centre(i, j));
                            if q[0] < lobby[0] || q[0] > lobby[1] {
                                continue;
                            }
                            let in_lobby_front = if face == 2 {
                                q[1] >= cv1 && q[1] <= lobby[3]
                            } else {
                                q[1] <= cv0 && q[1] >= lobby[2]
                            };
                            let beside_shaft = if face == 2 {
                                q[1] >= lobby[2].min(cv0) && q[1] < cv1 && (q[0] < cu0 || q[0] > cu1)
                            } else {
                                q[1] > cv0 && q[1] <= lobby[3].max(cv1) && (q[0] < cu0 || q[0] > cu1)
                            };
                            if in_lobby_front && box_cells[c] && !rooms[&-1][c] {
                                cf_mut[c] = true;
                                co_mut[c] = false;
                            } else if beside_shaft && box_cells[c] && !rooms[&-1][c] {
                                cf_mut[c] = false;
                                co_mut[c] = true;
                            }
                        }
                    }
                }
                core = Some((ring, face));
            }
        }
    }
    // The core is a shaft: no floor, ceiling, well-opening, or trackbed inside it on any level (the car runs through).
    let mut in_core_masks: BTreeMap<i32, Vec<bool>> = BTreeMap::new();
    if let Some((ring, _)) = &core {
        for (l, f) in floors.iter_mut() {
            let in_core = grids[l].mask(|p| inside(p, ring));
            let o = opened.get_mut(l).unwrap();
            for (c, x) in f.iter_mut().enumerate() {
                if in_core[c] {
                    *x = false;
                    o[c] = false;
                }
            }
            in_core_masks.insert(*l, in_core);
        }
    }

    // Surveyed street-to-concourse glass elevator shaft (OSM elevator node `levels: [-1, 0]`):
    // placed in the West Unpaid Concourse Lobby beside stairwell A1 (`2.60 x 2.10 m`, facing `-v`
    // toward Market Street promenade at level 0 and straight toward the West Clipper TVMs &
    // Next-Gen Faregates on Concourse -1 so riders always pass through fare control legitimately).
    let mut street_lifts: Vec<StreetLiftShaft> = vec![];
    if station.entrances.iter().any(|e| e.elevator && e.levels.contains(&0.0) && e.levels.contains(&-1.0)) {
        let cg = &grids[&-1];
        let u0 = STREET_LIFT_U_M - STREET_LIFT_W_M * 0.5;
        let u1 = STREET_LIFT_U_M + STREET_LIFT_W_M * 0.5;
        let v0 = STREET_LIFT_V_FRONT_M;
        let v1 = STREET_LIFT_V_FRONT_M + STREET_LIFT_D_M;
        let ring = vec![
            cg.f.to_xz([u0, v0]),
            cg.f.to_xz([u1, v0]),
            cg.f.to_xz([u1, v1]),
            cg.f.to_xz([u0, v1]),
        ];
        let mid = [(ring[0][0] + ring[1][0]) * 0.5, (ring[0][1] + ring[1][1]) * 0.5];
        let sy_door = street_y(mid[0], mid[1]);
        // Clear Concourse -1 walkable floor inside the street elevator hoistway so the car descends flush.
        if let Some(fl) = floors.get_mut(&-1) {
            let in_shaft = cg.mask(|p| inside(p, &ring));
            for (c, x) in fl.iter_mut().enumerate() {
                *x = *x && !in_shaft[c];
            }
        }
        street_lifts.push(StreetLiftShaft {
            id: "subway-embarcadero-street-lift".into(),
            ring,
            door_face: 0,
            concourse_y: concourse,
            street_y: sy_door,
            top_y: sy_door + STREET_LIFT_CANOPY_H_M,
        });
    }

    let mut b = B::new("subway-embarcadero");
    // (`--subway-art`, eo-app station.rs) the station's drawing from its baked art: the deck keeps the
    // street entrances' curbs, railings and well walls (the art stops at the stair tops) and draws nothing else
    let art = crate::features::subway_art();
    let mut street = B::new("subway-embarcadero");
    // Floors and track beds (walkable and drawn), ceilings and walls (drawn and colliding).
    let slab = dims.get("levelSlab")? * k;
    let levels: Vec<i32> = level_y.keys().rev().copied().collect(); // -1, -2, -3
    let (mut ceiling_y, mut beds, mut rails, mut lamps) = (BTreeMap::new(), BTreeMap::new(), vec![], vec![]);
    let (mut ceilings, mut track_edges, mut well_edges, mut room_edges, mut wall_edges) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    // A platform level runs out to its track walls only: trackCentreToWall past its outer tracks (across its
    // own frame), not to the station's outline, which the wider concourse fills.
    // Each mapped track is moved across to its side's boarding edge plus half a car and the gap: the plan is
    // scaled and the cars are not, so the mapped lines would leave the platform short of the doors.
    let mut track_v: BTreeMap<i32, (Option<f64>, Option<f64>)> = BTreeMap::new();
    for &l in trackbed_y.keys() {
        let g = &grids[&l];
        let rail = station.railway_of(l);
        let (e0, e1) = islands[&l];
        let half = if rail == "subway" { dims.get("bartCarWidth")? } else { dims.get("muniCarWidth")? } * 0.5;
        let clear = half + dims.get("platformGap")?;
        let vs: Vec<f64> = station.tracks.iter().filter(|t| t.railway == rail && t.tunnel).flat_map(|t| t.points()).map(sc).filter(|p| inside(*p, &outline)).map(|p| g.f.to_uv(p)[1]).collect();
        ensure!(!vs.is_empty(), "{}: level {l} has no track in the box", station.name);
        let mid = (e0 + e1) * 0.5;
        track_v.insert(l, (vs.iter().any(|v| *v < mid).then_some(e0 - clear), vs.iter().any(|v| *v >= mid).then_some(e1 + clear)));
    }
    let snap = |l: i32, p: [f64; 2]| -> [f64; 2] {
        let g = &grids[&l];
        let q = g.f.to_uv(p);
        let (e0, e1) = islands[&l];
        let (lo, hi) = track_v[&l];
        let v = if q[1] < (e0 + e1) * 0.5 { lo } else { hi };
        g.f.to_xz([q[0], v.unwrap_or(q[1])])
    };
    // A platform level runs out to its track walls only: trackCentreToWall past its outer tracks (across its
    // own frame), not to the station's outline, which the wider concourse fills.
    let mut track_walls: BTreeMap<i32, (f64, f64)> = BTreeMap::new();
    for (&l, &(lo, hi)) in &track_v {
        let (e0, e1) = islands[&l];
        let wall = dims.get("trackCentreToWall")?;
        track_walls.insert(l, (lo.map_or(e0, |v| v - wall), hi.map_or(e1, |v| v + wall)));
    }
    let ceiling_for = |idx: usize| -> f64 {
        let lvl = levels[idx];
        let ly = level_y[&lvl];
        let structural = if idx == 0 { roof } else { level_y[&levels[idx - 1]] - slab };
        match lvl {
            -2 => structural.min(ly + MUNI_CEILING_CLEAR_M),
            -3 => structural.min(ly + BART_CEILING_CLEAR_M),
            _ => structural,
        }
    };
    for (idx, &l) in levels.iter().enumerate() {
        let g = &grids[&l];
        // the level's extent: the box, out to the track walls on a platform level
        let in_box = match track_walls.get(&l) {
            Some(&(v0, v1)) => g.mask(|p| inside(p, &outline) && (v0..=v1).contains(&g.f.to_uv(p)[1])),
            None => g.mask(|p| inside(p, &outline)),
        };
        let y = level_y[&l];
        let m = &floors[&l];
        walk(&mut b, g, m, y);
        surface(&mut b, "slab", g, m, y, FLOOR, true);
        let lowest = trackbed_y.get(&l).copied().unwrap_or(y);
        let open = &opened[&l];
        let in_core_l = in_core_masks.get(&l);
        let pit_l = lower_pits.get(&l);
        let bed: Vec<bool> = match trackbed_y.get(&l) {
            Some(_) => (0..m.len())
                .map(|c| {
                    in_box[c]
                        && !m[c]
                        && !open[c]
                        && !in_core_l.is_some_and(|ic| ic[c])
                        && !pit_l.is_some_and(|pt| pt[c])
                })
                .collect(),
            None => vec![false; m.len()],
        };
        // the floor's edges: along a track bed, its face down to the bed and its guard; over a well or a
        // void, the slab's face down to the ceiling below and a guard, but where a ramp crosses it
        let under = if idx + 1 < levels.len() { ceiling_for(idx + 1) } else { y - slab };
        let (mut tracks, mut wells) = (vec![], vec![]);
        for (a, c, past) in boundary(g, m) {
            let Some(o) = past else { continue };
            if bed[o] {
                let ty = trackbed_y[&l];
                b.m("interior").quad([a[0], ty, a[1]], [c[0], ty, c[1]], [c[0], y, c[1]], [a[0], y, a[1]], WALL);
                b.guard_over([a[0], y, a[1]], [c[0], y, c[1]], 0.2, 0.0);
                tracks.push([a[0], a[1], c[0], c[1]]);
            } else if open[o] && !at_mouth(l, a, c) {
                if idx + 1 < levels.len() {
                    b.m("interior").quad([a[0], under, a[1]], [c[0], under, c[1]], [c[0], y, c[1]], [a[0], y, a[1]], WALL);
                    b.wall(a, c, under, y);
                }
                b.guard_over([a[0], y, a[1]], [c[0], y, c[1]], 0.2, GUARD_M);
                wells.push([a[0], a[1], c[0], c[1]]);
            }
        }
        track_edges.insert(l, tracks);
        well_edges.insert(l, wells);
        if let Some(&ty) = trackbed_y.get(&l) {
            walk(&mut b, g, &bed, ty);
            surface(&mut b, "slab", g, &bed, ty, TRACKBED, true);
            beds.insert(l, bed.clone());
            let warn = dims.get("platformEdgeWarningWidth")?;
            let strip: Vec<bool> = (0..m.len())
                .map(|c| {
                    let (i, j) = (c % g.nu, c / g.nu);
                    let reach = (warn / CELL_M).ceil() as isize;
                    m[c] && (-reach..=reach).any(|dj| {
                        let jj = j as isize + dj;
                        jj >= 0 && jj < g.nv as isize && bed[jj as usize * g.nu + i]
                    })
                })
                .collect();
            surface(&mut b, "fixtures", g, &strip, y + 0.005, WARNING, true);
            // the rails of this level's railway within the box
            let rail = station.railway_of(l);
            let gauge = if rail == "subway" { dims.get("bartGauge")? } else { dims.get("muniGauge")? };
            let top = ty + dims.get("railTopAboveBed")?;
            for t in station.tracks.iter().filter(|t| t.railway == rail && t.tunnel) {
                let pts: Vec<[f64; 2]> = t.points().into_iter().map(sc).map(|p| snap(l, p)).collect();
                for w in pts.windows(2) {
                    if !(inside(w[0], &outline) || inside(w[1], &outline)) {
                        continue;
                    }
                    let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
                    let len = d[0].hypot(d[1]).max(1e-9);
                    let n = [-d[1] / len, d[0] / len];
                    for s in [-0.5, 0.5] {
                        let off = s * (gauge + 0.07);
                        // the running head's top line; the blockout draws the rail as a beam under it
                        let a = [w[0][0] + n[0] * off, top, w[0][1] + n[1] * off];
                        let c = [w[1][0] + n[0] * off, top, w[1][1] + n[1] * off];
                        b.m("doors").beam([a[0], top - 0.085, a[2]], [c[0], top - 0.085, c[2]], 0.07, 0.17, RAIL);
                        rails.push((l, [a, c]));
                    }
                }
            }
        }
        // the ceiling: the roof over the concourse, or the architectural ceiling under the level above
        // (capped to 4.65 m clear on Muni -2 and 4.45 m clear on BART -3 matching real Embarcadero 1:1 scale).
        let ceiling = ceiling_for(idx);
        ensure!(ceiling >= y + dims.get("ceilingClearMin")? * 0.999, "{}: level {l} keeps {:.2} m clear, under ceilingClearMin", station.name, ceiling - y);
        // open under the level above's wells and voids
        let over: Vec<bool> = match idx {
            // the roof: open over the street wells and their flights (the wells' own soffit covers the flights)
            0 => (0..in_box.len()).map(|c| in_box[c] && !under_wells_ceil[c]).collect(),
            _ => {
                let (ug, uo) = (&grids[&levels[idx - 1]], &opened[&levels[idx - 1]]);
                (0..in_box.len()).map(|c| in_box[c] && !ug.cell_of(g.centre(c % g.nu, c / g.nu)).is_some_and(|(i, j)| uo[j * ug.nu + i])).collect()
            }
        };
        // (none in the lift's shaft or street-elevator hoistway)
        let over: Vec<bool> = match &core {
            Some((ring, _)) => {
                let in_core = g.mask(|p| inside(p, ring));
                (0..over.len()).map(|c| over[c] && !in_core[c]).collect()
            }
            None => over,
        };
        let over: Vec<bool> = if idx == 0 && !street_lifts.is_empty() {
            let in_street_lift = g.mask(|p| street_lifts.iter().any(|s| inside(p, &s.ring)));
            (0..over.len()).map(|c| over[c] && !in_street_lift[c]).collect()
        } else {
            over
        };
        surface(&mut b, "interior", g, &over, ceiling, CEILING, false);
        ceiling_y.insert(l, ceiling);
        let mut walls_here = vec![];
        for (a, c, _) in boundary(g, &in_box) {
            b.m("interior").quad([a[0], lowest, a[1]], [c[0], lowest, c[1]], [c[0], ceiling, c[1]], [a[0], ceiling, a[1]], WALL);
            b.wall(a, c, lowest - 0.2, ceiling);
            walls_here.push([a[0], a[1], c[0], c[1]]);
        }
        wall_edges.insert(l, walls_here);
        // the rooms' walls, floor to ceiling
        let mut walls = vec![];
        if let Some(r) = rooms.get(&l) {
            for (a, c, past) in boundary(g, m) {
                if past.is_some_and(|o| r[o]) {
                    b.m("interior").quad([a[0], y, a[1]], [c[0], y, c[1]], [c[0], ceiling, c[1]], [a[0], ceiling, a[1]], WALL);
                    b.wall(a, c, y - 0.2, ceiling);
                    walls.push([a[0], a[1], c[0], c[1]]);
                }
            }
        }
        room_edges.insert(l, walls);
        // lamps down the box's axis
        let bx = &grids[&-1];
        let n = ((bx.nu as f64 * CELL_M) / 12.0).floor() as usize;
        for s in 1..n {
            let q = f.to_xz([bx.u0 + s as f64 * 12.0, 0.0]);
            if !g.cell_of(q).is_some_and(|(i, j)| over[j * g.nu + i]) {
                continue; // under the void: lit from the ceiling above
            }
            b.lamp([q[0], ceiling - 0.3, q[1]], 600.0, 18.0);
            lamps.push([q[0], ceiling - 0.3, q[1]]);
        }
        ceilings.insert(l, over);
    }

    // The lift core's walls, from the lowest platform up to the roof, with clean `CAR_DOOR_M x CAR_DOOR_H_M`
    // doorway openings cut into BOTH the visual shaft and static collision on `door_face` at every landing
    // (solid piers left/right, solid spandrels between/above doorways, solid pit floor at `y0`, and flush
    // walkable threshold aprons outside each doorway so free-walk `eo-player` physics enters/exits seamlessly).
    let (mut lift_cores, mut lift_doors) = (vec![], vec![]);
    if let Some((ring, door_face)) = &core {
        let (y0, y1) = (level_y[&deepest], roof);
        let door_ys: Vec<f64> = levels.iter().rev().map(|l| level_y[l]).collect();
        for k in 0..4 {
            let (a, c) = (ring[k], ring[(k + 1) % 4]);
            if k != *door_face {
                b.wall(a, c, y0 - 0.2, y1);
                b.m("interior").quad([a[0], y0, a[1]], [c[0], y0, c[1]], [c[0], y1, c[1]], [a[0], y1, a[1]], LIFT);
                continue;
            }
            wall_with_doorways(&mut b, a, c, y0, y1, &door_ys);
            // the lobby face: piers either side of the doorways, the wall between one doorway's head and the next
            let len = (c[0] - a[0]).hypot(c[1] - a[1]);
            let at = |t: f64| [a[0] + (c[0] - a[0]) * t / len, a[1] + (c[1] - a[1]) * t / len];
            let (d0, d1) = (len * 0.5 - crate::access::CAR_DOOR_M * 0.5, len * 0.5 + crate::access::CAR_DOOR_M * 0.5);
            let face = |m: &mut crate::geometry::MeshArrays, t0: f64, t1: f64, ya: f64, yb: f64| {
                let (p, q) = (at(t0), at(t1));
                m.quad([p[0], ya, p[1]], [q[0], ya, q[1]], [q[0], yb, q[1]], [p[0], yb, p[1]], LIFT);
            };
            let m = b.m("interior");
            face(m, 0.0, d0, y0, y1);
            face(m, d1, len, y0, y1);
            let mut y = y0;
            for &dy in &door_ys {
                face(m, d0, d1, y, dy);
                y = dy + crate::access::CAR_DOOR_H_M;
            }
            face(m, d0, d1, y, y1);
        }
        // Solid shaft pit floor at lowest landing (`y0`) + flush walkable threshold aprons outside each doorway
        b.walk_quad(
            [ring[0][0], y0, ring[0][1]],
            [ring[1][0], y0, ring[1][1]],
            [ring[2][0], y0, ring[2][1]],
            [ring[3][0], y0, ring[3][1]],
        );
        let (da, dc) = (ring[*door_face], ring[(*door_face + 1) % 4]);
        let dmid = [(da[0] + dc[0]) * 0.5, (da[1] + dc[1]) * 0.5];
        let dctr = ring.iter().fold([0.0, 0.0], |s, q| [s[0] + q[0] * 0.25, s[1] + q[1] * 0.25]);
        let dn = [dmid[0] - dctr[0], dmid[1] - dctr[1]];
        let dnl = dn[0].hypot(dn[1]).max(1e-9);
        let n_out = [dn[0] / dnl, dn[1] / dnl];
        let elen = (dc[0] - da[0]).hypot(dc[1] - da[1]).max(1e-9);
        let tang = [(dc[0] - da[0]) / elen, (dc[1] - da[1]) / elen];
        let half_apron = elen * 0.5 + 0.15;
        for &fy in &door_ys {
            let pt = |t_s: f64, n_s: f64| [dmid[0] + tang[0] * t_s + n_out[0] * n_s, fy, dmid[1] + tang[1] * t_s + n_out[1] * n_s];
            b.walk_quad(pt(-half_apron, -0.04), pt(half_apron, -0.04), pt(half_apron, 1.55), pt(-half_apron, 1.55));
        }
        lift_cores.push((ring.clone(), y0, y1));
        lift_doors.push((*door_face, door_ys));
    }
    // Its lift (OSM node 7234376968, levels -3;-2;-1): one car serving every level, as three lifts sharing the
    // car's stops in front of the doorways (eo-player lift.rs `retarget` chooses among them at a stop).
    let mut lifts = vec![];
    if let Some((ring, face)) = &core {
        let (a, c) = (ring[*face], ring[(*face + 1) % 4]);
        let mid = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5];
        let centre = ring.iter().fold([0.0, 0.0], |s, q| [s[0] + q[0] * 0.25, s[1] + q[1] * 0.25]);
        let d = [mid[0] - centre[0], mid[1] - centre[1]];
        let l = d[0].hypot(d[1]).max(1e-9);
        let n = [d[0] / l, d[1] / l];
        let stop = |lv: i32| Stop { feet: [mid[0] + n[0] * crate::access::CAR_SILL_M, level_y[&lv], mid[1] + n[1] * crate::access::CAR_SILL_M], heading_deg: crate::access::heading_of(n[0], n[1]) };
        // the levels by what they serve (no agency's name or mark in the build)
        let name = |lv: i32| if lv == -1 { "concourse".to_string() } else if station.railway_of(lv) == "subway" { "regional rail platform".to_string() } else { "light rail platform".to_string() };
        for (lo, hi) in [(order[1], order[0]), (order[order.len() - 1], order[1]), (order[order.len() - 1], order[0])] {
            if lo == hi || lifts.iter().any(|x: &crate::access::Lift| x.id.ends_with(&format!("{lo}{hi}"))) {
                continue;
            }
            lifts.push(crate::access::Lift {
                id: format!("subway-embarcadero-lift{lo}{hi}"),
                name: name(hi),
                bottom_name: name(lo),
                bottom: stop(lo),
                top: stop(hi),
                speed: STATION_LIFT_SPEED,
                accel: STATION_LIFT_ACCEL,
                landing_doors: true,
            });
        }
    }
    // Street-to-Concourse Glass Elevator (`Market Street 0 <-> Concourse -1`, West Unpaid Lobby):
    // 4 solid shaft collision walls from Concourse slab up to the canopy top, flush walkable
    // threshold aprons at both doorways, and a working `Lift` sharing `LiftVisuals` panoramic cars.
    for shaft in &street_lifts {
        let (a, c) = (shaft.ring[shaft.door_face], shaft.ring[(shaft.door_face + 1) % 4]);
        let mid = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5];
        let centre = shaft.ring.iter().fold([0.0, 0.0], |s, q| [s[0] + q[0] * 0.25, s[1] + q[1] * 0.25]);
        let d = [mid[0] - centre[0], mid[1] - centre[1]];
        let l = d[0].hypot(d[1]).max(1e-9);
        let n = [d[0] / l, d[1] / l];
        let edge_len = (c[0] - a[0]).hypot(c[1] - a[1]).max(1e-9);
        let tang = [(c[0] - a[0]) / edge_len, (c[1] - a[1]) / edge_len];
        let street_door_ys = [shaft.concourse_y, shaft.street_y];
        for k in 0..4 {
            let (p0, p1) = (shaft.ring[k], shaft.ring[(k + 1) % 4]);
            if k != shaft.door_face {
                b.wall(p0, p1, shaft.concourse_y - 0.2, shaft.top_y);
                if !art {
                    b.m("interior").quad(
                        [p0[0], shaft.concourse_y, p0[1]],
                        [p1[0], shaft.concourse_y, p1[1]],
                        [p1[0], shaft.top_y, p1[1]],
                        [p0[0], shaft.top_y, p0[1]],
                        LIFT,
                    );
                }
            } else {
                wall_with_doorways(&mut b, p0, p1, shaft.concourse_y, shaft.top_y, &street_door_ys);
                if !art {
                    let slen = (p1[0] - p0[0]).hypot(p1[1] - p0[1]).max(1e-9);
                    let sat = |t: f64| [p0[0] + (p1[0] - p0[0]) * t / slen, p0[1] + (p1[1] - p0[1]) * t / slen];
                    let (d0, d1) = (slen * 0.5 - crate::access::CAR_DOOR_M * 0.5, slen * 0.5 + crate::access::CAR_DOOR_M * 0.5);
                    let sface = |m: &mut crate::geometry::MeshArrays, t0: f64, t1: f64, ya: f64, yb: f64| {
                        let (qa, qb) = (sat(t0), sat(t1));
                        m.quad([qa[0], ya, qa[1]], [qb[0], ya, qb[1]], [qb[0], yb, qb[1]], [qa[0], yb, qa[1]], LIFT);
                    };
                    let m = b.m("interior");
                    sface(m, 0.0, d0, shaft.concourse_y, shaft.top_y);
                    sface(m, d1, slen, shaft.concourse_y, shaft.top_y);
                    let mut y = shaft.concourse_y;
                    for &dy in &street_door_ys {
                        if dy > y + 1e-4 {
                            sface(m, d0, d1, y, dy);
                        }
                        y = dy + crate::access::CAR_DOOR_H_M;
                    }
                    if shaft.top_y > y + 1e-4 {
                        sface(m, d0, d1, y, shaft.top_y);
                    }
                }
            }
        }
        // Solid shaft pit floor at Concourse (`-1`) so walking inside at the bottom stop is always supported
        b.walk_quad(
            [shaft.ring[0][0], shaft.concourse_y, shaft.ring[0][1]],
            [shaft.ring[1][0], shaft.concourse_y, shaft.ring[1][1]],
            [shaft.ring[2][0], shaft.concourse_y, shaft.ring[2][1]],
            [shaft.ring[3][0], shaft.concourse_y, shaft.ring[3][1]],
        );
        // Seamless walkable threshold aprons outside both Market Street (0) and Concourse (-1) sills
        let half_apron = edge_len * 0.5 + 0.15;
        for &fy in &[shaft.concourse_y, shaft.street_y] {
            let pt = |t_s: f64, n_s: f64| [mid[0] + tang[0] * t_s + n[0] * n_s, fy, mid[1] + tang[1] * t_s + n[1] * n_s];
            b.walk_quad(pt(-half_apron, -0.04), pt(half_apron, -0.04), pt(half_apron, 1.55), pt(-half_apron, 1.55));
        }
        let heading_deg = crate::access::heading_of(n[0], n[1]);
        let stop_at = |fy: f64| Stop {
            feet: [mid[0] + n[0] * crate::access::CAR_SILL_M, fy, mid[1] + n[1] * crate::access::CAR_SILL_M],
            heading_deg,
        };
        lifts.push(crate::access::Lift {
            id: shaft.id.clone(),
            name: "Market Street".into(),
            bottom_name: "concourse".into(),
            bottom: stop_at(shaft.concourse_y),
            top: stop_at(shaft.street_y),
            speed: STATION_LIFT_SPEED,
            accel: STATION_LIFT_ACCEL,
            landing_doors: true,
        });
    }

    // Authoritative paid/unpaid concourse zone layout (`ConcourseInfra`), platform island benches,
    // and their static collision walls: two transverse fare-array lines ("west" and "east") plus
    // longitudinal glass corridor partitions sealing ALL 6 street entrances on the unpaid side and
    // ALL interior ramps & elevator on the paid side, plus solid benches down Muni (-2) & BART (-3).
    let mut concourse_infra = build_concourse_infra(
        &grids[&-1],
        &floors[&-1],
        &rooms[&-1],
        concourse,
        ceiling_y[&-1],
        level_y.get(&-2).copied().unwrap_or(concourse - 5.28),
        level_y.get(&-3).copied().unwrap_or(concourse - 10.54),
        dims,
    )?;
    concourse_infra.benches = build_platform_benches(&grids, &floors, &level_y, &islands, &ramps, &lift_cores, dims)?;
    add_concourse_infra_collision(&mut b, &concourse_infra);

    // Ramps: walkable strips, side guards, drawn as plain runs.
    let mut openings = vec![];
    for r in &ramps {
        let half = r.width * 0.5;
        if r.upper < 0 && r.line.len() >= 2 {
            // Walkable comb/threshold aprons behind the top mouth and past the bottom mouth so stepping
            // onto or off any interior escalator/stair has zero floor-grid gap even when the well clears s > -0.10.
            let (p0, p1) = (r.line[0], r.line[1]);
            let d0 = dir([p0[0], p0[2]], [p1[0], p1[2]]);
            let n0 = [-d0[1] * half, d0[0] * half];
            let back = [p0[0] - d0[0] * 0.60, p0[1], p0[2] - d0[1] * 0.60];
            b.walk_quad(
                [back[0] + n0[0], back[1], back[2] + n0[1]],
                [back[0] - n0[0], back[1], back[2] - n0[1]],
                [p0[0] - n0[0], p0[1], p0[2] - n0[1]],
                [p0[0] + n0[0], p0[1], p0[2] + n0[1]],
            );
            let n = r.line.len();
            let (q0, q1) = (r.line[n - 2], r.line[n - 1]);
            let d1 = dir([q0[0], q0[2]], [q1[0], q1[2]]);
            let n1 = [-d1[1] * half, d1[0] * half];
            let fwd = [q1[0] + d1[0] * 0.60, q1[1], q1[2] + d1[1] * 0.60];
            b.walk_quad(
                [q1[0] + n1[0], q1[1], q1[2] + n1[1]],
                [q1[0] - n1[0], q1[1], q1[2] - n1[1]],
                [fwd[0] - n1[0], fwd[1], fwd[2] - n1[1]],
                [fwd[0] + n1[0], fwd[1], fwd[2] + n1[1]],
            );
        }
        for w in r.line.windows(2) {
            let (p, q) = (w[0], w[1]);
            let d = [q[0] - p[0], q[2] - p[2]];
            let len = d[0].hypot(d[1]).max(1e-9);
            let n = [-d[1] / len * half, d[0] / len * half];
            let (pl, pr) = ([p[0] + n[0], p[1], p[2] + n[1]], [p[0] - n[0], p[1], p[2] - n[1]]);
            let (ql, qr) = ([q[0] + n[0], q[1], q[2] + n[1]], [q[0] - n[0], q[1], q[2] - n[1]]);
            b.walk_quad(pl, pr, qr, ql);
            b.guard_over(pl, ql, 0.2, GUARD_M);
            b.guard_over(pr, qr, 0.2, GUARD_M);
            if r.upper < 0 {
                flight(&mut b, p, q, half, r.kind == "escalator", dims.get("stairHandrailHeight")?);
            }
        }
    }
    // Flush side walkable collars (and blockout floor collars) alongside every carved lower escalator
    // flat-step trough (`|x| in [half + 0.04 .. half + 0.55]`, `s in [s_foot - 0.60 .. s1 + 0.55]`) so
    // walking right outside any escalator balustrade has zero grid dip and zero overlap with moving steps.
    for &(ri, p_start, u_dir, _, s_foot, s1, _, floor_y) in &esc_belt_geom {
        let half = ramps[ri].width * 0.5;
        let r_dir = [-u_dir[1], u_dir[0]];
        let pt = |s: f64, x: f64| [p_start[0] + u_dir[0] * s + r_dir[0] * x, floor_y, p_start[1] + u_dir[1] * s + r_dir[1] * x];
        let (sa, sb) = (s_foot - 0.60, s1 + 0.55);
        for (x0, x1) in [(-(half + 0.55), -(half + 0.04)), (half + 0.04, half + 0.55)] {
            b.walk_quad(pt(sa, x0), pt(sa, x1), pt(sb, x1), pt(sb, x0));
            b.m("slab").quad_n(pt(sa, x0), pt(sa, x1), pt(sb, x1), pt(sb, x0), FLOOR, [0.0, 1.0, 0.0]);
        }
    }
    // The street wells (subway_well.rs): drawn (with `--subway-art`, as the street's part the art leaves out),
    // guarded, opened in the street, and lit by the sky through their openings.
    let sy = |p: [f64; 2]| street_y(p[0], p[1]);
    for (w, r) in wells.iter().zip(ramps.iter().filter(|r| r.upper == 0)) {
        w.draw(if art { &mut street } else { &mut b }, &sy);
        w.walk_threshold(&mut b);
        w.guard(&mut b, &sy, GUARD_M);
        // Solid floor-to-ceiling collision on each street stairwell's concrete retaining walls (outer faces,
        // inner faces, front wing-wall end-caps, and back sub-landing bulkhead strictly below street grade)
        // so players on the concourse can never walk through a concrete stairwell wall into the space under stairs.
        let conc_top = ceiling_y[&-1];
        let x_out = w.half + crate::subway_well::WALL_M;
        for side in [-1.0, 1.0] {
            b.wall(w.xz(0.0, side * x_out), w.xz(w.s_end, side * x_out), w.floor_y - 0.2, conc_top);
            b.wall(w.xz(0.0, side * w.half), w.xz(w.s_end, side * w.half), w.floor_y - 0.2, w.top_y);
            b.wall(w.xz(w.s_end, side * w.half), w.xz(w.s_end, side * x_out), w.floor_y - 0.2, conc_top);
        }
        b.wall(w.xz(0.0, -x_out), w.xz(0.0, x_out), w.floor_y - 0.2, w.top_y - 0.2);
        let a = w.p;
        let entrance = station.entrances.iter().filter(|e| e.levels == vec![0.0]).min_by(|e1, e2| (e1.x * k - a[0]).hypot(e1.z * k - a[1]).total_cmp(&(e2.x * k - a[0]).hypot(e2.z * k - a[1]))).map(|e| e.reference.clone()).unwrap_or_default();
        debug_assert_eq!(r.line[0], w.line()[0]);
        openings.push(Opening { entrance, ring: w.ring(), top_y: w.top_y, floor_y: concourse });
    }
    // Street escalators run UP (`-esc_speed`); interior escalators pair adjacent parallel flights between the
    // same `(upper, lower)` levels as alternating UP (`-esc_speed`) and DOWN (`+esc_speed`), with any solo
    // interior escalator running UP (`-esc_speed`).
    let esc_speed = dims.get("escalatorSpeed")?;
    let interior_conveyors = build_interior_conveyors(&ramps, &ramp_incline_up, &esc_belt_geom, esc_speed);
    let conveyors: Vec<crate::access::Conveyor> = if crate::features::running_escalators() {
        wells.iter().map(|w| w.conveyor(-esc_speed)).chain(interior_conveyors.iter().map(InteriorConveyor::to_conveyor)).collect()
    } else {
        vec![]
    };
    if crate::features::well_daylight() && !wells.is_empty() {
        let fill = wells.iter().map(|w| w.fill()).sum::<f64>() / wells.len() as f64;
        b.set_room(Room { portals: wells.iter().flat_map(|w| w.portals()).collect(), transmit: vec![], occluders: wells.iter().flat_map(|w| w.occluders()).collect(), fill, open: wells.iter().map(|w| (w.ring(), w.top_y)).collect() });
    }

    // The view: the BART platform's middle, looking down the box.
    let mid = f.to_xz([0.0, 0.0]);
    let py = level_y[&deepest];
    let heading = crate::access::heading_of(f.u[0], f.u[1]);
    let view = Stop { feet: [mid[0], py, mid[1]], heading_deg: heading };
    let eye = [mid[0], py + 1.7, mid[1]];
    let look = [mid[0] + f.u[0] * 20.0, py + 1.5, mid[1] + f.u[1] * 20.0];
    if art {
        // (`--subway-art`) the art draws the station; the deck draws the street entrances it leaves out
        b.draw_only(street);
    }
    let mut deck = b.finish(&format!("{} station", station.name), "subway", lifts, vec![], view, -5.0, (eye, look), concourse, [0.0, 0.0]);
    // the stairwells open the ground over them; the box and the stairwells are under the ground
    let low = trackbed_y.values().cloned().fold(concourse, f64::min) - 1.0;
    deck.openings = openings
        .iter()
        .map(|o| GroundOpening { ring: o.ring.clone(), floor_y: o.floor_y })
        .chain(street_lifts.iter().map(|s| GroundOpening { ring: s.ring.clone(), floor_y: s.concourse_y }))
        .collect();
    deck.conveyors = conveyors;
    // (a well's covered run is under the street: up to its soffit only, so the sidewalk over it stays the street)
    deck.underground = std::iter::once(Underground { ring: outline.clone(), y0: low, y1: datum_y + UNDERGROUND_ABOVE_M })
        .chain(openings.iter().map(|o| Underground { ring: o.ring.clone(), y0: o.floor_y - 1.0, y1: o.top_y + UNDERGROUND_ABOVE_M }))
        .chain(street_lifts.iter().map(|s| Underground { ring: s.ring.clone(), y0: s.concourse_y - 1.0, y1: s.street_y + UNDERGROUND_ABOVE_M }))
        .chain(wells.iter().map(|w| Underground { ring: w.covered_ring(), y0: w.floor_y - 1.0, y1: w.head_y }))
        .collect();
    let labels = floors.iter().map(|(l, m)| (*l, label(&grids[l], m))).collect();
    Ok(StationBuild { deck, openings, wells, ramps, level_y, trackbed_y, datum_y, grids, labels, floors, beds, ceilings, track_edges, well_edges, room_edges, wall_edges, ceiling_y, rails, outline, lamps, lift_cores, lift_doors, street_lifts, concourse_infra, interior_conveyors })
}

/// Pair adjacent parallel interior escalators between the same `(upper, lower)` levels as alternating
/// UP (`-esc_speed`) and DOWN (`+esc_speed`); solo escalators run UP (`-esc_speed`).
fn build_interior_conveyors(
    ramps: &[Ramp],
    osm_up: &[bool],
    geom: &[(usize, [f64; 2], [f64; 2], f64, f64, f64, f64, f64)],
    esc_speed: f64,
) -> Vec<InteriorConveyor> {
    let mut speeds: Vec<Option<f64>> = vec![None; geom.len()];
    for i in 0..geom.len() {
        if speeds[i].is_some() {
            continue;
        }
        let (ri, pi, ui, _, _, s1i, _, _) = geom[i];
        let mid_i = [pi[0] + ui[0] * s1i * 0.5, pi[1] + ui[1] * s1i * 0.5];
        let mut partner: Option<(usize, f64)> = None;
        for j in (i + 1)..geom.len() {
            if speeds[j].is_some() {
                continue;
            }
            let (rj, pj, uj, _, _, s1j, _, _) = geom[j];
            if ramps[ri].upper != ramps[rj].upper || ramps[ri].lower != ramps[rj].lower {
                continue;
            }
            if ui[0] * uj[0] + ui[1] * uj[1] < 0.9 {
                continue;
            }
            let mid_j = [pj[0] + uj[0] * s1j * 0.5, pj[1] + uj[1] * s1j * 0.5];
            let (dx, dz) = (mid_j[0] - mid_i[0], mid_j[1] - mid_i[1]);
            let along = (dx * ui[0] + dz * ui[1]).abs();
            let perp = (dx * ui[1] - dz * ui[0]).abs();
            if along < 2.5 && perp > 0.5 && perp < 6.0 && partner.is_none_or(|(_, best)| perp < best) {
                partner = Some((j, perp));
            }
        }
        if let Some((j, _)) = partner {
            let rj = geom[j].0;
            // Respect OSM directional pairing when the pair already alternates up/down (keeps series
            // `-1->-2->-3` chains flowing consistently); otherwise force alternating UP/DOWN.
            if osm_up[ri] != osm_up[rj] {
                speeds[i] = Some(if osm_up[ri] { -esc_speed } else { esc_speed });
                speeds[j] = Some(if osm_up[rj] { -esc_speed } else { esc_speed });
            } else {
                speeds[i] = Some(-esc_speed);
                speeds[j] = Some(esc_speed);
            }
        } else {
            speeds[i] = Some(-esc_speed);
        }
    }
    geom.iter()
        .enumerate()
        .map(|(k, &(ri, p, u, s_top, s_foot, s1, top_y, floor_y))| {
            let r = &ramps[ri];
            let incline_len = (s_foot - s_top).max(1e-6);
            InteriorConveyor {
                osm: r.osm,
                upper: r.upper,
                lower: r.lower,
                p,
                u,
                x: 0.0,
                half: r.width * 0.5,
                s0: 0.0,
                s1,
                s_top,
                s_foot,
                top_y,
                floor_y,
                tan: ((top_y - floor_y) / incline_len).abs(),
                pitch: ESC_PITCH_M,
                speed: speeds[k].unwrap_or(-esc_speed),
            }
        })
        .collect()
}

/// Build the authoritative concourse paid/unpaid layout (`ConcourseInfra`) in the concourse box frame:
/// two transverse fare-array lines (`"west"` and `"east"`) plus longitudinal tempered-glass corridor
/// barriers anchored into the mid-station back-of-house rooms so every street entrance (`A1..B3`) sits
/// on the unpaid side and every interior stair, escalator, and elevator stop sits on the paid side.
#[allow(clippy::too_many_arguments)]
fn build_concourse_infra(
    g: &Grid,
    floor: &[bool],
    room: &[bool],
    level_y: f64,
    ceiling_y: f64,
    muni_y: f64,
    bart_y: f64,
    dims: &Dimensions,
) -> Result<ConcourseInfra> {
    let f = g.f;
    let ada_w = dims.get("accessibleGateClearOpening")?;
    let neg = |v: [f64; 2]| [-v[0], -v[1]];

    // Query exact concourse floor & room wall boundaries on the concourse grid so barrier endpoints
    // seal flush into the architectural walls with zero grid-quantization cracks.
    // For the West/East TVM alcove back walls, take the *innermost* wall edge across the TVM v-band
    // (`-3.0..2.0`) so every TVM sits 100% on solid concourse floor flush against the wall.
    let mut u_west_wall = f64::MIN;
    let mut u_east_wall = f64::MAX;
    let mut v_south_wall = f64::MAX;
    let mut v_north_wall = f64::MIN;
    for j in 0..g.nv {
        let mut row_w = f64::MAX;
        let mut row_e = f64::MIN;
        let mut row_v = None;
        for i in 0..g.nu {
            if !floor[j * g.nu + i] {
                continue;
            }
            let q = f.to_uv(g.centre(i, j));
            if (-3.0..=2.0).contains(&q[1]) {
                row_v = Some(q[1]);
                if q[0] < -80.0 {
                    row_w = row_w.min(q[0] - CELL_M * 0.5);
                }
                if q[0] > 90.0 {
                    row_e = row_e.max(q[0] + CELL_M * 0.5);
                }
            }
            if (q[0] - (-87.7)).abs() <= 2.0 || (q[0] - 101.0).abs() <= 2.0 {
                v_south_wall = v_south_wall.min(q[1] - CELL_M * 0.5);
                v_north_wall = v_north_wall.max(q[1] + CELL_M * 0.5);
            }
        }
        if row_v.is_some() {
            if row_w.is_finite() {
                u_west_wall = u_west_wall.max(row_w);
            }
            if row_e.is_finite() {
                u_east_wall = u_east_wall.min(row_e);
            }
        }
    }
    // Mid-station back-of-house room corners where the unpaid corridors from B2 (south) and A2 (north) terminate.
    let (mut u_room_sw, mut v_room_sw) = (f64::MAX, f64::MIN);
    let (mut u_room_ne, mut v_room_ne) = (f64::MIN, f64::MAX);
    for j in 0..g.nv {
        for i in 0..g.nu {
            if !room[j * g.nu + i] {
                continue;
            }
            let q = f.to_uv(g.centre(i, j));
            if q[1] < 0.0 && (-15.0..=20.0).contains(&q[0]) {
                u_room_sw = u_room_sw.min(q[0] - CELL_M * 0.5);
                v_room_sw = v_room_sw.max(q[1] + CELL_M * 0.5);
            }
            if q[1] > 0.0 && (0.0..=34.0).contains(&q[0]) {
                u_room_ne = u_room_ne.max(q[0] + CELL_M * 0.5);
                v_room_ne = v_room_ne.min(q[1] - CELL_M * 0.5);
            }
        }
    }
    if !u_west_wall.is_finite() { u_west_wall = -100.43; }
    if !u_east_wall.is_finite() { u_east_wall = 114.07; }
    if !v_south_wall.is_finite() { v_south_wall = -13.98; }
    if !v_north_wall.is_finite() { v_north_wall = 13.02; }
    if !u_room_sw.is_finite() || !v_room_sw.is_finite() {
        u_room_sw = 2.57;
        v_room_sw = -8.48;
    }
    if !u_room_ne.is_finite() || !v_room_ne.is_finite() {
        u_room_ne = 16.57;
        v_room_ne = 7.52;
    }

    let u_west = -87.7;
    let u_east = 101.0;

    // Helper: lay out 6 faregate lanes (5 standard 0.86 m + 1 ADA wide 1.0668 m) starting from outer
    // console edge `v0` along +v (total bank width 7.3268 m; every lane clears the 0.70 m player capsule).
    let build_bank = |prefix: &str, u_line: f64, paid_dir: [f64; 2], v0: f64, ada_first: bool| -> (Vec<FareGate>, f64) {
        const LANES: usize = 6;
        let mut gates = Vec::with_capacity(LANES);
        let mut cur = v0 + FAREGATE_CONSOLE_W_M;
        for idx in 0..LANES {
            let ada = if ada_first { idx == 0 } else { idx + 1 == LANES };
            let lane_w = if ada { ada_w } else { FAREGATE_STD_LANE_W_M };
            let vc = cur + lane_w * 0.5;
            gates.push(FareGate {
                id: format!("{prefix}-{idx}"),
                center: f.to_xz([u_line, vc]),
                paid_dir,
                across_dir: f.v,
                lane_w,
                ada,
            });
            cur += lane_w + FAREGATE_CONSOLE_W_M;
        }
        (gates, cur)
    };

    // Helper: 4 Clipper TVMs backed neatly against the unpaid concourse end wall.
    let build_tvms = |prefix: &str, u_tvm: f64, front_dir: [f64; 2]| -> Vec<TicketMachine> {
        [-1.5, -0.5, 0.5, 1.5]
            .iter()
            .enumerate()
            .map(|(k, &slot)| TicketMachine {
                id: format!("{prefix}-tvm-{k}"),
                center: f.to_xz([u_tvm, slot * TVM_PITCH_M - 0.6]),
                front_dir,
                width: TVM_WIDTH_M,
                depth: TVM_DEPTH_M,
            })
            .collect()
    };

    // --- WEST FARE LINE (u = -87.7, paid_dir = +u) ---
    let west_bank_v0 = -4.35;
    let (west_gates, west_bank_v1) = build_bank("west", u_west, f.u, west_bank_v0, false);
    // Booth sits inline directly north of the ADA gate (`west-5`), flush against Console 6 (`west_bank_v1`).
    let west_booth_v0 = west_bank_v1;
    let west_booth_v1 = west_booth_v0 + BOOTH_LEN_V_M;
    let west_booth = AgentBooth {
        center: f.to_xz([u_west, 0.5 * (west_booth_v0 + west_booth_v1)]),
        u_axis: f.u,
        v_axis: f.v,
        len_u: BOOTH_LEN_U_M,
        len_v: BOOTH_LEN_V_M,
        front_dir: neg(f.u),
    };
    let west_barriers = vec![
        // North transverse barrier: Booth north wall -> North outer concourse wall (tucked 0.30 m past wall edge)
        FareBarrier { a: f.to_xz([u_west, west_booth_v1]), b: f.to_xz([u_west, v_north_wall + 0.30]), height: FARE_BARRIER_H_M },
        // South transverse barrier: South unpaid-corridor corner -> Faregate Console 0 south face
        FareBarrier { a: f.to_xz([u_west, v_room_sw]), b: f.to_xz([u_west, west_bank_v0]), height: FARE_BARRIER_H_M },
        // South longitudinal glass partition: separates B2 unpaid corridor (v < v_room_sw) from paid concourse,
        // anchored 0.50 m into Room 775435327's solid wall so zero cell bypasses the corner.
        FareBarrier { a: f.to_xz([u_west, v_room_sw]), b: f.to_xz([u_room_sw + 0.50, v_room_sw]), height: FARE_BARRIER_H_M },
    ];
    let west_tvms = build_tvms("west", u_west_wall + TVM_DEPTH_M * 0.5 + 0.12, f.u);

    // --- EAST FARE LINE (u = +101.0, paid_dir = -u) ---
    let east_bank_v0 = -2.9768;
    let (east_gates, east_bank_v1) = build_bank("east", u_east, neg(f.u), east_bank_v0, true);
    // Booth sits inline directly south of the ADA gate (`east-0`), flush against Console 0 (`east_bank_v0`).
    let east_booth_v1 = east_bank_v0;
    let east_booth_v0 = east_booth_v1 - BOOTH_LEN_V_M;
    let east_booth = AgentBooth {
        center: f.to_xz([u_east, 0.5 * (east_booth_v0 + east_booth_v1)]),
        u_axis: neg(f.u),
        v_axis: f.v,
        len_u: BOOTH_LEN_U_M,
        len_v: BOOTH_LEN_V_M,
        front_dir: f.u,
    };
    let east_barriers = vec![
        // South transverse barrier: South outer concourse wall -> Booth south wall
        FareBarrier { a: f.to_xz([u_east, v_south_wall - 0.30]), b: f.to_xz([u_east, east_booth_v0]), height: FARE_BARRIER_H_M },
        // North transverse barrier: Faregate Console 7 north face -> North unpaid-corridor corner
        FareBarrier { a: f.to_xz([u_east, east_bank_v1]), b: f.to_xz([u_east, v_room_ne]), height: FARE_BARRIER_H_M },
        // North longitudinal glass partition: separates A2 unpaid corridor (v > v_room_ne) from paid concourse,
        // anchored 0.50 m into Room 775435328's solid wall so zero cell bypasses the corner.
        FareBarrier { a: f.to_xz([u_room_ne - 0.50, v_room_ne]), b: f.to_xz([u_east, v_room_ne]), height: FARE_BARRIER_H_M },
    ];
    let east_tvms = build_tvms("east", u_east_wall - TVM_DEPTH_M * 0.5 - 0.12, neg(f.u));

    Ok(ConcourseInfra {
        level_y,
        ceiling_y,
        muni_y,
        bart_y,
        fare_lines: vec![
            FareLine { id: "west".into(), u: u_west, paid_dir: f.u, booth: west_booth, gates: west_gates, barriers: west_barriers, tvms: west_tvms },
            FareLine { id: "east".into(), u: u_east, paid_dir: neg(f.u), booth: east_booth, gates: east_gates, barriers: east_barriers, tvms: east_tvms },
        ],
        benches: vec![],
    })
}

/// Place well-spaced double-sided platform island benches down the Muni (`-2`) and BART (`-3`)
/// centerlines (`v = pv`), strictly clearing every ramp mouth/balustrade, elevator core, platform
/// end transition, and tactile edge strip.
fn build_platform_benches(
    grids: &BTreeMap<i32, Grid>,
    floors: &BTreeMap<i32, Vec<bool>>,
    level_y: &BTreeMap<i32, f64>,
    islands: &BTreeMap<i32, (f64, f64)>,
    ramps: &[Ramp],
    lift_cores: &[(Vec<[f64; 2]>, f64, f64)],
    dims: &Dimensions,
) -> Result<Vec<PlatformBench>> {
    let warn_w = dims.get("platformEdgeWarningWidth")?;
    let end_margin = BENCH_END_CLEAR_M.max(dims.get("platformEndTransition")? + 2.0);
    let half_u = BENCH_LEN_U_M * 0.5;
    let half_v = BENCH_LEN_V_M * 0.5;
    let mut out = vec![];

    for (level, prefix) in [(-2, "muni"), (-3, "bart")] {
        let (Some(g), Some(m), Some(&y), Some(&(v_edge0, v_edge1))) =
            (grids.get(&level), floors.get(&level), level_y.get(&level), islands.get(&level))
        else {
            continue;
        };
        let pf = g.f;
        let pv = 0.5 * (v_edge0 + v_edge1);
        let tactile_clear = 0.5 * (v_edge1 - v_edge0) - half_v - warn_w;
        if tactile_clear < BENCH_TACTILE_CLEAR_M {
            continue;
        }

        // Occupied platform floor u-extent in its own frame
        let (mut pu0, mut pu1) = (f64::MAX, f64::MIN);
        for j in 0..g.nv {
            for i in 0..g.nu {
                if m[j * g.nu + i] {
                    let qu = pf.to_uv(g.centre(i, j))[0];
                    pu0 = pu0.min(qu - CELL_M * 0.5);
                    pu1 = pu1.max(qu + CELL_M * 0.5);
                }
            }
        }
        if !pu0.is_finite() || !pu1.is_finite() || pu1 - pu0 < 2.0 * end_margin + BENCH_LEN_U_M {
            continue;
        }

        // Collect every obstacle touching this platform level as (raw_lo, raw_hi, pad_lo, pad_hi)
        let mut obstacles: Vec<(f64, f64, f64, f64)> = vec![];
        for r in ramps.iter().filter(|r| r.upper == level || r.lower == level) {
            let (mut ru0, mut ru1) = (f64::MAX, f64::MIN);
            for p in &r.line {
                let qu = pf.to_uv([p[0], p[2]])[0];
                ru0 = ru0.min(qu);
                ru1 = ru1.max(qu);
            }
            let pad = BENCH_OBSTACLE_CLEAR_M + if r.kind == "escalator" { BENCH_ESC_NEWEL_M } else { 0.0 };
            obstacles.push((ru0, ru1, ru0 - pad, ru1 + pad));
        }
        for (ring, _, _) in lift_cores {
            let (mut cu0, mut cu1) = (f64::MAX, f64::MIN);
            for p in ring {
                let qu = pf.to_uv(*p)[0];
                cu0 = cu0.min(qu);
                cu1 = cu1.max(qu);
            }
            let pad = BENCH_OBSTACLE_CLEAR_M + 0.50;
            obstacles.push((cu0, cu1, cu0 - pad, cu1 + pad));
        }
        obstacles.sort_by(|a, b| a.2.total_cmp(&b.2));

        // Merge overlapping padded obstacle intervals into contiguous blocked spans
        let mut merged: Vec<(f64, f64, f64, f64)> = vec![];
        for obs in obstacles {
            if let Some(last) = merged.last_mut() {
                if obs.2 <= last.3 {
                    last.0 = last.0.min(obs.0);
                    last.1 = last.1.max(obs.1);
                    last.2 = last.2.min(obs.2);
                    last.3 = last.3.max(obs.3);
                    continue;
                }
            }
            merged.push(obs);
        }

        // Extract clear island bays between merged obstacles (and platform ends)
        let mut bays: Vec<(f64, f64, f64, f64)> = vec![];
        let mut raw_lo = pu0;
        let mut safe_lo = pu0 + end_margin;
        for &(obs_r0, obs_r1, obs_p0, obs_p1) in &merged {
            bays.push((raw_lo, obs_r0, safe_lo, obs_p0));
            raw_lo = raw_lo.max(obs_r1);
            safe_lo = safe_lo.max(obs_p1);
        }
        bays.push((raw_lo, pu1, safe_lo, pu1 - end_margin));

        let on_floor = |qu: f64, qv: f64| -> bool {
            let p = pf.to_xz([qu, qv]);
            g.cell_of(p).is_some_and(|(i, j)| m[j * g.nu + i])
        };

        let mut bench_idx = 0usize;
        for (_r_lo, _r_hi, s_lo, s_hi) in bays {
            let safe_span = s_hi - s_lo;
            if safe_span < BENCH_LEN_U_M + 1.5 {
                continue;
            }
            let max_n = ((safe_span + 3.0) / (BENCH_LEN_U_M + 3.0)).floor() as usize;
            if max_n == 0 {
                continue;
            }
            let n = (1 + ((safe_span + 3.0) / BENCH_BAY_PITCH_M).floor() as usize).clamp(1, max_n);
            for k in 0..n {
                let uc = s_lo + safe_span * (k as f64 + 0.5) / n as f64;
                // Verify the entire bench footprint plus 0.50 m perimeter sits on walkable platform floor
                let mut clear = true;
                'chk: for du in [-half_u - 0.5, -half_u, 0.0, half_u, half_u + 0.5] {
                    for dv in [-half_v - 0.5, -half_v, 0.0, half_v, half_v + 0.5] {
                        if !on_floor(uc + du, pv + dv) {
                            clear = false;
                            break 'chk;
                        }
                    }
                }
                if !clear {
                    continue;
                }
                out.push(PlatformBench {
                    id: format!("{prefix}-bench-{bench_idx}"),
                    level,
                    center: pf.to_xz([uc, pv]),
                    floor_y: y,
                    seat_y: y + BENCH_SEAT_H_M,
                    u_axis: pf.u,
                    v_axis: pf.v,
                    len_u: BENCH_LEN_U_M,
                    len_v: BENCH_LEN_V_M,
                });
                bench_idx += 1;
            }
        }
    }
    Ok(out)
}

/// Emit solid static collision walls for every `ConcourseInfra` barrier fence, Station Agent Booth,
/// faregate cabinet console, Clipper TVM, and platform island bench, leaving only the faregate lane
/// openings free for dynamic ticket-gated door colliders (`eo-app/src/subway_life.rs`).
fn add_concourse_infra_collision(b: &mut B, infra: &ConcourseInfra) {
    let y0 = infra.level_y - 0.2;
    let y1 = infra.level_y + 2.2;
    let booth_y1 = infra.level_y + 2.6;
    let ring_of = |c: [f64; 2], ax_u: [f64; 2], ax_v: [f64; 2], hu: f64, hv: f64| {
        let pt = |su: f64, sv: f64| [c[0] + ax_u[0] * su + ax_v[0] * sv, c[1] + ax_u[1] * su + ax_v[1] * sv];
        [pt(-hu, -hv), pt(hu, -hv), pt(hu, hv), pt(-hu, hv)]
    };
    let wall_box = |b: &mut B, c: [f64; 2], ax_u: [f64; 2], ax_v: [f64; 2], hu: f64, hv: f64, bot: f64, top: f64| {
        let ring = ring_of(c, ax_u, ax_v, hu, hv);
        for k in 0..4 {
            b.wall(ring[k], ring[(k + 1) % 4], bot, top);
        }
    };
    // a gate's cabinet, and over it what keeps a jump from clearing it
    let cabinet = |b: &mut B, c: [f64; 2], g: &FareGate, hu: f64, hv: f64| {
        let ring = ring_of(c, g.paid_dir, g.across_dir, hu, hv).map(|p| [p[0], infra.level_y, p[1]]);
        for k in 0..4 {
            b.wall_over(ring[k], ring[(k + 1) % 4], infra.level_y - y0, GUARD_M);
            b.unseen_over(ring[k], ring[(k + 1) % 4], GUARD_M, y1 - infra.level_y);
        }
    };
    for fl in &infra.fare_lines {
        // 1. Full-height glass & stainless perimeter barrier fences
        for bar in &fl.barriers {
            b.wall(bar.a, bar.b, y0, y1);
        }
        // 2. Station Agent Booth (solid 4-wall enclosure)
        wall_box(b, fl.booth.center, fl.booth.u_axis, fl.booth.v_axis, fl.booth.len_u * 0.5, fl.booth.len_v * 0.5, y0, booth_y1);
        // 3. Faregate cabinet consoles (N + 1 consoles bracketing N open walk lanes)
        let hc_d = FAREGATE_CONSOLE_D_M * 0.5;
        let hc_w = FAREGATE_CONSOLE_W_M * 0.5;
        for (idx, g) in fl.gates.iter().enumerate() {
            let off_lo = -(g.lane_w * 0.5 + hc_w);
            let c_lo = [g.center[0] + g.across_dir[0] * off_lo, g.center[1] + g.across_dir[1] * off_lo];
            cabinet(b, c_lo, g, hc_d, hc_w);
            if idx + 1 == fl.gates.len() {
                let off_hi = g.lane_w * 0.5 + hc_w;
                let c_hi = [g.center[0] + g.across_dir[0] * off_hi, g.center[1] + g.across_dir[1] * off_hi];
                cabinet(b, c_hi, g, hc_d, hc_w);
            }
        }
        // 4. Clipper Ticket Vending Machines (solid 4-wall cabinets on the unpaid side)
        for tvm in &fl.tvms {
            let side = [-tvm.front_dir[1], tvm.front_dir[0]];
            wall_box(b, tvm.center, tvm.front_dir, side, tvm.depth * 0.5, tvm.width * 0.5, y0, y1);
        }
    }
    // 5. Platform island benches (solid static boxes on Muni -2 & BART -3 preventing walk-over/clipping)
    for bench in &infra.benches {
        wall_box(
            b,
            bench.center,
            bench.u_axis,
            bench.v_axis,
            bench.len_u * 0.5,
            bench.len_v * 0.5,
            bench.floor_y - 0.1,
            bench.floor_y + BENCH_COLLIDE_H_M,
        );
    }
}

/// The walk triangles a test or a probe can query: the highest walkable height at (x, z) at or under `below`.
pub fn walk_height(walk: &[Tri], x: f64, z: f64, below: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for t in walk {
        let (a, b, c) = (t[0], t[1], t[2]);
        let det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
        if det.abs() < 1e-12 {
            continue;
        }
        let l1 = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / det;
        let l2 = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / det;
        let l3 = 1.0 - l1 - l2;
        if l1 < -1e-6 || l2 < -1e-6 || l3 < -1e-6 {
            continue;
        }
        let y = l1 * a[1] + l2 * b[1] + l3 * c[1];
        if y <= below + 1e-6 && best.is_none_or(|bst| y > bst) {
            best = Some(y);
        }
    }
    best
}
