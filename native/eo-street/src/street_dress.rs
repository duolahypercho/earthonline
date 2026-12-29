//! (`--street-dress`, off by default) The kerbside a real street carries that the
//! street data does not map: a kerb cut and a driveway apron at every garage door
//! that faces a street.
//!
//! The street pass cuts a kerb where an OSM drive meets a road (`driveway.rs`
//! `plan_curb_cuts`); the city's garages are not in the street data, they are in
//! the building kit (eo-kit: a storey-0 `roller` opening on a planned frame's
//! edge). eo-street cannot see the kit, so the kit's garage doors are read by
//! eo-render (`kerb_cuts.rs`, cached on disk) and installed here, before any street
//! plan is built (`install`). `plan_garage_cuts` (called by `plan::build_plan`
//! right after `plan_curb_cuts`) then finds the kerb each door faces and adds a
//! cut to that run's `driveway_cuts`, which the street mesh already draws (the kerb
//! lowered to the gutter flow line plus the standard lip, an apron across the
//! walk, flares either side: `mesh.rs`, `driveway::insert_curb_stations`).
//!
//! The rule, for any city: a storey-0 roller door whose outward normal reaches a
//! run's kerb within the walk plus `mesh::FRONT_YARD_REACH_M` (and a drawing
//! margin), before any other footprint, gets a cut on that kerb, centred on the
//! door's projection, sized by the SF standards (`driveway-width-sf-bsp`,
//! `driveway-apron-sf`):
//!
//! * a garage door: the door's width lowered, at most `residentialCutMax`, with
//!   the standard flares (`flareEachSide`) either side (`residentialTotalMax` in
//!   all); a door wider than `residentialTotalMax` (a two-car garage) keeps its
//!   width lowered, at most `twoWayMax` (INFERRED: the standard does not say
//!   whether `twoWayMax` includes the wings; photo R2's double garage has an
//!   apron as wide as its door);
//! * a loading door on a commercial or industrial archetype: at most
//!   `truckLoadingCutMax` lowered, with the flares (`truckLoadingTotalMax` in all);
//! * two cuts whose flares come within `fullCurbBeforeSawcutMin` of each other
//!   are one cut; farther apart, a full-height kerb stays between them.
//!
//! Skipped as the OSM drives' cuts are: a receiving run that is a service way,
//! separated, or an SF state route; a side with no walk; a window outside the
//! run's drawn span, over a span it yields, or over a crossing's kerb ramp.
//!
//! Off (the default) nothing is installed or planned, `cache_tag` is empty, and the
//! street, the kit tiles and their keys are as before.

use crate::plan::{Entry, RampWin, nearest_station};
use crate::{StreetCity, StreetOptions};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

static STREET_DRESS: AtomicBool = AtomicBool::new(false);

/// `--street-dress` / `--no-street-dress` (off by default).
pub fn set_street_dress(on: bool) {
    STREET_DRESS.store(on, Ordering::Relaxed);
}

/// Whether `--street-dress` is on (`--garage-aprons` asks for its cuts).
pub fn street_dress() -> bool {
    STREET_DRESS.load(Ordering::Relaxed) || garage_aprons()
}

/// (`--garage-aprons`, off unless asked; the last form wins) Street dress's
/// cuts and aprons, the aprons poured a darker concrete ([`GARAGE_APRON_RGB`])
/// that the renderer marks with tyre streaks and oil. The numbers are SF
/// Public Works Standard Plan 87,171's, as the standards table holds them
/// (`driveway-apron-sf`, `driveway-width-sf-bsp`): a 1 in lip over the gutter
/// flow line, 18 in flares, the apron 36 in across the walk.
pub fn garage_aprons() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::args().fold(false, |v, a| match a.as_str() {
            "--garage-aprons" => true,
            "--no-garage-aprons" => false,
            _ => v,
        })
    })
}

/// A garage apron's concrete, sRGB: older and darker than the walk beside it.
/// The street shader knows the apron by this exact colour (draw.wgsl
/// `GARAGE_APRON_TINT`).
pub const GARAGE_APRON_RGB: [u8; 3] = [196, 193, 188];

/// What `--street-dress` adds to the kit tile key (eo-app's street tag; the far
/// bakes derive theirs from it): empty when off, so every key is as before.
/// Bump the version whenever the cuts draw differently.
pub fn cache_tag() -> String {
    if street_dress() { "|street-dress-v1".into() } else { String::new() }
}

/// What a door serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DoorUse {
    /// a house's or a flat's garage
    Garage,
    /// a loading door on a commercial or industrial archetype
    Loading,
}

/// A storey-0 roller door on a kit building's planned frame, in world (plan) metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GarageDoor {
    /// the door's two jambs on the wall line
    pub jambs: [[f64; 2]; 2],
    /// the wall's outward normal (unit)
    pub normal: [f64; 2],
    /// the opening's width along the wall (m)
    pub width: f64,
    pub use_: DoorUse,
    /// the kit record (eo-data building) index
    pub building: u32,
    /// how far out along `normal` from the door's centre the ground stays clear
    /// of every other building's footprint (m; capped by the table's search)
    pub clear: f64,
}

impl GarageDoor {
    pub fn centre(&self) -> [f64; 2] {
        [(self.jambs[0][0] + self.jambs[1][0]) / 2.0, (self.jambs[0][1] + self.jambs[1][1]) / 2.0]
    }
}

static TABLE: RwLock<Option<Arc<Vec<GarageDoor>>>> = RwLock::new(None);

/// Install the garage-door table every street plan built after this reads
/// (eo-app: on the street plan's thread, before `build_plan`). Replaces any table
/// installed before (tests).
pub fn install(doors: Arc<Vec<GarageDoor>>) {
    *TABLE.write().unwrap_or_else(|e| e.into_inner()) = Some(doors);
}

/// The installed table, if any.
pub fn table() -> Option<Arc<Vec<GarageDoor>>> {
    TABLE.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// A garage cut's `RampWin::node`: tells it from an OSM drive's cut (`usize::MAX`)
/// in `driveway_cuts`. Nothing looks a driveway cut's node up.
pub const GARAGE_NODE: usize = usize::MAX - 1;

/// The kerb a door may face lies at most this much past the walk plus
/// `mesh::FRONT_YARD_REACH_M` (m): the frontage's own reach, with room for a
/// facade a hand's breadth past it. A drawing tolerance, not a street dimension.
const REACH_MARGIN_M: f64 = 1.0;
/// A door faces a run when its outward normal is within this cosine of the
/// direction to the run's centreline (about 45°). A drawing tolerance: a
/// garage on a curve or a skewed lot still meets its kerb.
const FACING_COS: f64 = 0.7;
/// Runs farther than this from a door are not looked at (m).
const SEARCH_M: f64 = 60.0;
/// The entry grid's cell (m).
const CELL_M: f64 = 32.0;

/// The SF driveway sizes the cuts take (`driveway-width-sf-bsp`, `driveway-apron-sf`).
#[derive(Clone, Copy, Debug)]
pub struct CutSizes {
    pub residential_cut_max: f64,
    pub residential_total_max: f64,
    pub two_way_max: f64,
    pub truck_loading_cut_max: f64,
    pub truck_loading_total_max: f64,
    pub full_curb_min: f64,
    /// the flare either side of the lowered kerb (the street pass's `driveway.flare`)
    pub flare: f64,
}

impl CutSizes {
    pub fn load(ca: &eo_data::CaStandards) -> anyhow::Result<Self> {
        let w = |k: &str| ca.metric_key("driveway-width-sf-bsp", k);
        Ok(Self {
            residential_cut_max: w("residentialCutMax")?,
            residential_total_max: w("residentialTotalMax")?,
            two_way_max: w("twoWayMax")?,
            truck_loading_cut_max: w("truckLoadingCutMax")?,
            truck_loading_total_max: w("truckLoadingTotalMax")?,
            full_curb_min: ca.metric_key("driveway-apron-sf", "fullCurbBeforeSawcutMin")?,
            flare: ca.metric_key("driveway-apron-sf", "flareEachSide")?,
        })
    }

    /// The bundled standards' sizes (read once).
    pub fn get() -> Option<Self> {
        static S: OnceLock<Option<CutSizes>> = OnceLock::new();
        *S.get_or_init(|| eo_data::CaStandards::bundled().ok().and_then(|ca| CutSizes::load(&ca).ok()))
    }

    /// The lowered width at the kerb for a door `width` wide, of use `use_`.
    pub fn lowered(&self, width: f64, use_: DoorUse) -> f64 {
        match use_ {
            DoorUse::Loading => width.min(self.truck_loading_cut_max),
            // a two-car door keeps its width (INFERRED, see the module notes)
            DoorUse::Garage if width > self.residential_total_max => width.min(self.two_way_max),
            DoorUse::Garage => width.min(self.residential_cut_max),
        }
    }
}

/// Where each door's cut went, or why it has none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    /// cut on run `entry`, side `side` (0: the `+half` side), centred at station `centre`
    Cut { entry: usize, side: usize, centre: f64, lo: f64, hi: f64 },
    Miss(&'static str),
}

/// The last plan's outcome per door (diagnostics, the census and tests).
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub outcomes: Vec<Outcome>,
    /// windows added per (run, side), after merging
    pub windows: usize,
}

impl Report {
    pub fn cut(&self) -> usize {
        self.outcomes.iter().filter(|o| matches!(o, Outcome::Cut { .. })).count()
    }
    pub fn misses(&self) -> BTreeMap<&'static str, usize> {
        let mut m = BTreeMap::new();
        for o in &self.outcomes {
            if let Outcome::Miss(r) = o {
                *m.entry(*r).or_insert(0) += 1;
            }
        }
        m
    }
}

static LAST_REPORT: Mutex<Option<Report>> = Mutex::new(None);

/// The report of the last plan built with the switch on and a table installed.
pub fn last_report() -> Option<Report> {
    LAST_REPORT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The garage cuts of run `e`'s side `side` (0: the `+half` side, eo-props side
/// `+1`), in the run's station frame: (flare_lo, lo, hi, flare_hi). Empty when
/// the switch is off.
pub fn garage_cuts(e: &Entry, side: usize) -> Vec<[f64; 4]> {
    e.driveway_cuts[side].iter().filter(|w| w.node == GARAGE_NODE).map(|w| [w.flare_lo, w.lo, w.hi, w.flare_hi]).collect()
}

/// Every driveway cut of run `e`'s side `side`, OSM drives' and garages' alike
/// (diagnostics): (flare_lo, lo, hi, flare_hi, is a garage's).
pub fn driveway_cuts(e: &Entry, side: usize) -> Vec<([f64; 4], bool)> {
    e.driveway_cuts[side].iter().map(|w| ([w.flare_lo, w.lo, w.hi, w.flare_hi], w.node == GARAGE_NODE)).collect()
}

struct Grid {
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl Grid {
    fn new(entries: &[Entry]) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, e) in entries.iter().enumerate() {
            if e.points.len() < 2 || e.structure_leg.is_some() {
                continue;
            }
            let pad = e.half + e.walks[0].max(e.walks[1]);
            let (mut x0, mut x1, mut z0, mut z1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for p in &e.points {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                z0 = z0.min(p[1]);
                z1 = z1.max(p[1]);
            }
            for gx in ((x0 - pad) / CELL_M).floor() as i32..=((x1 + pad) / CELL_M).floor() as i32 {
                for gz in ((z0 - pad) / CELL_M).floor() as i32..=((z1 + pad) / CELL_M).floor() as i32 {
                    cells.entry((gx, gz)).or_default().push(i as u32);
                }
            }
        }
        Self { cells }
    }

    fn near(&self, p: [f64; 2], r: f64) -> Vec<u32> {
        let mut out = vec![];
        for gx in ((p[0] - r) / CELL_M).floor() as i32..=((p[0] + r) / CELL_M).floor() as i32 {
            for gz in ((p[1] - r) / CELL_M).floor() as i32..=((p[1] + r) / CELL_M).floor() as i32 {
                if let Some(v) = self.cells.get(&(gx, gz)) {
                    out.extend_from_slice(v);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// The run (and side, and the distance along the door's normal to its kerb) a
/// door at `c` with outward normal `n` faces first, if any.
fn facing(entries: &[Entry], grid: &Grid, c: [f64; 2], n: [f64; 2]) -> Option<(usize, usize, f64, f64)> {
    let mut best: Option<(usize, usize, f64, f64)> = None;
    for ei in grid.near(c, SEARCH_M) {
        let e = &entries[ei as usize];
        let (s, d) = nearest_station(e, c);
        if !(d < SEARCH_M) {
            continue;
        }
        let f = e.frame(s, false);
        let lateral = (c[0] - f.x) * f.nx + (c[1] - f.z) * f.nz;
        let sign = if lateral >= 0.0 { 1.0 } else { -1.0 };
        // the way to the centreline
        let cos = -(n[0] * f.nx + n[1] * f.nz) * sign;
        if cos < FACING_COS {
            continue;
        }
        let kerb = lateral.abs() - e.half;
        if kerb < -0.1 {
            continue; // the door stands in the carriageway: not this run's front
        }
        let t = kerb.max(0.0) / cos;
        // the ray reaches this run's kerb there, not past one of its ends
        let p = [c[0] + n[0] * t, c[1] + n[1] * t];
        let (sp, dp) = nearest_station(e, p);
        if !(sp > 0.0 && sp < e.length) || (dp - e.half).abs() > 1.0 {
            continue;
        }
        let side = if sign > 0.0 { 0 } else { 1 };
        if best.is_none_or(|b| t < b.2) {
            best = Some((ei as usize, side, t, kerb));
        }
    }
    best
}

/// `--street-dress`: a kerb cut at every installed garage door facing a kerb
/// (see the module notes). Nothing when off or with no table installed.
pub fn plan_garage_cuts(entries: &mut [Entry], city: &StreetCity, o: &StreetOptions) {
    if !street_dress() {
        return;
    }
    let Some(doors) = table() else { return };
    let Some(sizes) = CutSizes::get() else {
        eprintln!("street-dress: the driveway standards are missing; no garage cuts");
        return;
    };
    let report = plan_cuts(entries, city, o, &doors, &sizes);
    *LAST_REPORT.lock().unwrap_or_else(|e| e.into_inner()) = Some(report);
}

/// `plan_garage_cuts` over `doors` with `sizes`, its report.
pub fn plan_cuts(entries: &mut [Entry], city: &StreetCity, o: &StreetOptions, doors: &[GarageDoor], sizes: &CutSizes) -> Report {
    let grid = Grid::new(entries);
    let flare = sizes.flare;
    let mut outcomes = vec![Outcome::Miss("unplanned"); doors.len()];
    // the lowered windows per (run, side): (lo, hi, door)
    let mut wanted: BTreeMap<(usize, usize), Vec<(f64, f64, usize)>> = BTreeMap::new();
    for (di, door) in doors.iter().enumerate() {
        let c = door.centre();
        let Some((ei, side, t, kerb)) = facing(entries, &grid, c, door.normal) else {
            outcomes[di] = Outcome::Miss("no-kerb-faced");
            continue;
        };
        let e = &entries[ei];
        let seg = &city.segments[e.road];
        let miss = if e.highway == "service" || e.class_rank <= 1 {
            Some("service")
        } else if seg.separated {
            Some("separated")
        } else if eo_data::standards::is_sf_state_route(&e.highway, &seg.street_name) {
            Some("state-route")
        } else if !(e.walks[side] >= o.min_sidewalk_width) {
            Some("no-walk")
        } else if kerb > e.walks[side] + crate::mesh::FRONT_YARD_REACH_M + REACH_MARGIN_M {
            Some("out-of-reach")
        } else if t > door.clear {
            Some("other-building-between")
        } else {
            None
        };
        if let Some(r) = miss {
            outcomes[di] = Outcome::Miss(r);
            continue;
        }
        let (sa, _) = nearest_station(e, door.jambs[0]);
        let (sb, _) = nearest_station(e, door.jambs[1]);
        let centre = (sa + sb) / 2.0;
        let half = sizes.lowered(door.width, door.use_) / 2.0;
        wanted.entry((ei, side)).or_default().push((centre - half, centre + half, di));
    }
    let mut windows = 0;
    for ((ei, side), mut list) in wanted {
        let e = &entries[ei];
        let (begin, end) = (e.s0(), e.s1());
        let ramps = crate::plan::segment_kerb_ramps(e, o);
        list.sort_by(|a, b| a.0.total_cmp(&b.0));
        // merge cuts whose flares come within the standard's full kerb
        let mut merged: Vec<(f64, f64, Vec<usize>)> = vec![];
        for (lo, hi, di) in list {
            if let Some(last) = merged.last_mut() {
                if (lo - flare) - (last.1 + flare) < sizes.full_curb_min {
                    last.1 = last.1.max(hi);
                    last.2.push(di);
                    continue;
                }
            }
            merged.push((lo, hi, vec![di]));
        }
        let mut wins = vec![];
        for (lo, hi, ds) in merged {
            let (flare_lo, flare_hi) = ((lo - flare).max(begin), (hi + flare).min(end));
            let mid = (lo + hi) / 2.0;
            let miss = if lo < begin || hi > end {
                Some("outside-drawn-span")
            } else if e.in_yield_span(mid) || e.walk_yield_spans[side].iter().any(|g| mid >= g[0] && mid <= g[1]) {
                Some("yielded-span")
            } else if ramps[side].iter().any(|r| flare_lo < r.flare_hi.max(r.hi) && flare_hi > r.flare_lo.min(r.lo)) {
                Some("kerb-ramp")
            } else {
                None
            };
            for &di in &ds {
                outcomes[di] = match miss {
                    Some(r) => Outcome::Miss(r),
                    None => {
                        let d = &doors[di];
                        let (sa, _) = nearest_station(e, d.jambs[0]);
                        let (sb, _) = nearest_station(e, d.jambs[1]);
                        Outcome::Cut { entry: ei, side, centre: (sa + sb) / 2.0, lo, hi }
                    }
                };
            }
            if miss.is_none() {
                wins.push(RampWin { lo, hi, flare_lo, flare_hi, node: GARAGE_NODE, at_start: false });
            }
        }
        if wins.is_empty() {
            continue;
        }
        windows += wins.len();
        // with the run's OSM drive cuts: sorted, overlapping windows (or flares
        // closer than the full kerb) one cut, a garage's if either was
        let e = &mut entries[ei];
        let mut all: Vec<RampWin> = e.driveway_cuts[side].drain(..).chain(wins).collect();
        all.sort_by(|a, b| a.lo.total_cmp(&b.lo));
        let mut out: Vec<RampWin> = vec![];
        for w in all {
            if let Some(last) = out.last_mut() {
                let garage = last.node == GARAGE_NODE || w.node == GARAGE_NODE;
                if w.lo <= last.hi + 1e-6 || (garage && w.flare_lo - last.flare_hi < sizes.full_curb_min) {
                    last.hi = last.hi.max(w.hi);
                    last.flare_hi = last.flare_hi.max(w.flare_hi);
                    if garage {
                        last.node = GARAGE_NODE;
                    }
                    continue;
                }
            }
            out.push(w);
        }
        e.driveway_cuts[side] = out;
    }
    Report { outcomes, windows }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes() -> CutSizes {
        CutSizes::get().expect("the bundled driveway standards")
    }

    #[test]
    fn sizes_come_from_the_standards() {
        let s = sizes();
        assert!((s.residential_cut_max - 2.134).abs() < 1e-3);
        assert!((s.residential_total_max - 3.048).abs() < 1e-3);
        assert!((s.lowered(2.7, DoorUse::Garage) - 2.134).abs() < 1e-3, "a one-car door: 7 ft lowered");
        assert!((s.lowered(2.0, DoorUse::Garage) - 2.0).abs() < 1e-9, "a narrow door: its own width");
        assert!((s.lowered(4.8, DoorUse::Garage) - 4.8).abs() < 1e-9, "a two-car door keeps its width");
        assert!((s.lowered(9.0, DoorUse::Garage) - s.two_way_max).abs() < 1e-9);
        assert!((s.lowered(5.0, DoorUse::Loading) - s.truck_loading_cut_max).abs() < 1e-9);
    }

    #[test]
    fn off_by_default_with_an_empty_tag() {
        assert!(!street_dress());
        assert_eq!(cache_tag(), "");
    }

    /// A straight residential street along +x, 10 m wide, with `walk` m walks
    /// either side (the +n side is +z).
    fn street(walk: f64) -> StreetCity {
        let seg = crate::city::Segment {
            key: None,
            id: "t0".into(),
            street_name: "Test Ave".into(),
            street_id: Some("sf-street-9001".into()),
            highway: "residential".into(),
            width: 10.0,
            lanes: Some(2.0),
            oneway: "both".into(),
            sidewalk_w: Some(walk),
            sidewalk_left: Some(walk),
            sidewalk_right: Some(walk),
            points: vec![[0.0, 0.0], [200.0, 0.0]],
            separated: false,
            lane_layout: None,
            parking: [0.0; 2],
            cycle: [0.0; 2],
            cycle_kerbside: [false; 2],
            cycle_buffer: [0.0; 2],
            shoulder: [0.0; 2],
            median: 0.0,
            street_type: None,
            maxspeed_kmh: None,
            maxspeed: String::new(),
            right_of_way: None,
            pedestrian_eligible: true,
        };
        StreetCity { segments: vec![seg], intersections: vec![], crossings: vec![], crossing_nodes: vec![], continental: vec![] }
    }

    /// A door `width` wide centred at x on a wall `back` m behind the +z kerb, facing the street (-z).
    fn door(x: f64, back: f64, width: f64) -> GarageDoor {
        let z = 5.0 + back;
        GarageDoor { jambs: [[x + width / 2.0, z], [x - width / 2.0, z]], normal: [0.0, -1.0], width, use_: DoorUse::Garage, building: 0, clear: 100.0 }
    }

    fn plan_with(city: &StreetCity, doors: &[GarageDoor]) -> (crate::Plan, Report) {
        let o = StreetOptions::load().unwrap();
        let mut plan = crate::plan::build_plan(city, &o);
        let r = plan_cuts(&mut plan.entries, city, &o, doors, &sizes());
        (plan, r)
    }

    #[test]
    fn a_door_facing_a_straight_street_gets_one_standard_cut_centred_on_it() {
        let city = street(3.0);
        let s = sizes();
        let (plan, r) = plan_with(&city, &[door(100.0, 4.0, 2.7)]);
        assert_eq!(r.cut(), 1, "{:?}", r.outcomes);
        let e = &plan.entries[0];
        let cuts = garage_cuts(e, 0);
        assert_eq!(cuts.len(), 1, "on the +z (+n) side");
        assert!(garage_cuts(e, 1).is_empty());
        let [flo, lo, hi, fhi] = cuts[0];
        let (c, _) = nearest_station(e, [100.0, 9.0]);
        assert!((((lo + hi) / 2.0) - c).abs() < 0.15, "centred on the door: {lo}..{hi} vs {c}");
        assert!((hi - lo - s.residential_cut_max).abs() < 1e-6, "7 ft lowered");
        assert!((lo - flo - s.flare).abs() < 1e-6 && (fhi - hi - s.flare).abs() < 1e-6, "the standard flares");
        assert!(fhi - flo <= s.residential_total_max + 1e-3, "10 ft in all");
    }

    #[test]
    fn nothing_out_of_reach_on_a_walkless_side_or_with_no_doors() {
        let o = StreetOptions::load().unwrap();
        let far = door(100.0, 3.0 + crate::mesh::FRONT_YARD_REACH_M + REACH_MARGIN_M + 2.0, 2.7);
        let (plan, r) = plan_with(&street(3.0), &[far]);
        assert_eq!(r.outcomes, vec![Outcome::Miss("out-of-reach")]);
        assert!(garage_cuts(&plan.entries[0], 0).is_empty());
        let (plan, r) = plan_with(&street(0.0), &[door(100.0, 1.0, 2.7)]);
        assert_eq!(r.outcomes, vec![Outcome::Miss("no-walk")]);
        assert!(plan.entries[0].driveway_cuts.iter().all(|w| w.is_empty()));
        // the switch off: the plan as before (no table read)
        assert!(!street_dress());
        let city = street(3.0);
        let plain = crate::plan::build_plan(&city, &o);
        assert!(plain.entries[0].driveway_cuts.iter().all(|w| w.is_empty()));
        // a door facing away from the street
        let mut away = door(100.0, 4.0, 2.7);
        away.normal = [0.0, 1.0];
        let (_, r) = plan_with(&city, &[away]);
        assert_eq!(r.outcomes, vec![Outcome::Miss("no-kerb-faced")]);
        // another building between the door and the kerb
        let mut hidden = door(100.0, 4.0, 2.7);
        hidden.clear = 2.0;
        let (_, r) = plan_with(&city, &[hidden]);
        assert_eq!(r.outcomes, vec![Outcome::Miss("other-building-between")]);
    }

    #[test]
    fn adjacent_doors_merge_and_spaced_doors_keep_a_full_kerb_between() {
        let s = sizes();
        let city = street(3.0);
        // two doors 2.8 m apart on centre: their flares overlap, one cut
        let (plan, r) = plan_with(&city, &[door(100.0, 4.0, 2.7), door(102.8, 4.0, 2.7)]);
        assert_eq!(r.cut(), 2);
        let cuts = garage_cuts(&plan.entries[0], 0);
        assert_eq!(cuts.len(), 1, "{cuts:?}");
        // two doors 6 m apart: two cuts, full kerb between their flares
        let (plan, r) = plan_with(&city, &[door(100.0, 4.0, 2.7), door(106.0, 4.0, 2.7)]);
        assert_eq!(r.cut(), 2);
        let cuts = garage_cuts(&plan.entries[0], 0);
        assert_eq!(cuts.len(), 2, "{cuts:?}");
        assert!(cuts[1][0] - cuts[0][3] >= s.full_curb_min);
    }
}
