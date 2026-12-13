//! The planner on synthetic fronts (design 11, unit tests): every typology on
//! walks of 0 to 31 % grade, setbacks of 0 to 4.6 m, measured yard offsets of
//! -2 to +3 m and unmeasured, dwelling and other occupancy, measured and held
//! floor rise; each plan checked against gates G1-G8, G13 and G17 before any
//! mesh, plus every HELD path, the tile seam (G15), the cache and the literal
//! scan (G9).
//!
//! The buildings, streets and survey records here are test inputs. Every row
//! value comes through the `Rulebook`: the bundled SF layer, with the fixture
//! layer `fixtures/frontage-rows.json` above it, a verbatim copy of the rows
//! W2-1 adds in B1. Two values are not rows yet (`fixtures/frontage-pending.json`:
//! the dwelling guard's 36 in, a pending deviation, and a CBC stair width); the
//! tests run both with B1 alone, the state at merge, and with those two added,
//! the state once each open item closes.

use eo_data::standards::{Rulebook, RulebookLayer};
use eo_frontage::areas::{AreaList, AreaTrait, SourceArea};
use eo_frontage::held::{Element, Reason};
use eo_frontage::input::{Exclusion, FrontEdge, FrontageGround, FrontageInput, LotIn, OpeningIn, OpeningKind, Rows, StoreysIn, SyntheticStreet, TypologyIn, row};
use eo_frontage::levels::OpeningLevel;
use eo_frontage::stair::{FootKind, Occupancy, Placement};
use eo_frontage::store::{self, KeyParts, Stage, TileKey};
use eo_frontage::survey::{FrontSurvey, Method, NoSurvey, OffsetGrid, Side, StairSample, SurveySource, SurveyTable};
use eo_frontage::typology::{Rule, Typology, choose};
use eo_frontage::{FrontagePlan, plan_building, switches};
use std::collections::HashMap;
use std::sync::Mutex;

/// The switches are process-wide: every test that plans holds this lock.
static LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const FIXTURE: &[u8] = include_bytes!("fixtures/frontage-rows.json");
const PENDING: &[u8] = include_bytes!("fixtures/frontage-pending.json");
const SF: &[u8] = include_bytes!("../../../scripts/world-data/sources/california-street-standards.json");

fn rulebook_with_fixture() -> Rulebook {
    let fixture = RulebookLayer::from_bytes("frontage-fixture", FIXTURE).expect("fixture layer");
    let sf = RulebookLayer::from_bytes("us-ca-sf", SF).expect("SF layer");
    Rulebook::from_chain_with_baseline(vec![fixture, sf], Some(Rulebook::sf_meta())).expect("chain")
}

/// The rows at merge: the bundled SF layer and B1's rows.
fn rows_b1() -> Rows {
    Rows::from_rulebook(&rulebook_with_fixture())
}

/// The bundled SF rulebook without B1's rows (the fixture's ids, bundled since B1 landed),
/// the state before B1: every frontage row missing.
fn rows_bundled() -> Rows {
    let fixture: serde_json::Value = serde_json::from_slice(FIXTURE).expect("fixture layer");
    let b1: Vec<&str> = fixture["entries"].as_array().expect("fixture entries").iter().filter_map(|e| e["id"].as_str()).collect();
    let mut sf: serde_json::Value = serde_json::from_slice(SF).expect("SF layer");
    sf["entries"].as_array_mut().expect("SF entries").retain(|e| !e["id"].as_str().is_some_and(|id| b1.contains(&id)));
    let sf = RulebookLayer::from_bytes("us-ca-sf", &serde_json::to_vec(&sf).expect("SF layer")).expect("SF layer");
    Rows::from_rulebook(&Rulebook::from_chain_with_baseline(vec![sf], Some(Rulebook::sf_meta())).expect("chain"))
}

/// The rows once the two open items close: B1's, the dwelling guard's 36 in
/// (deviation `dwelling-guard-height-36in` approved) and a CBC stair width row.
fn rows() -> Rows {
    let p: serde_json::Value = serde_json::from_slice(PENDING).expect("pending fixture");
    let v = |k: &str| p[k]["value"].as_f64().expect("pending value");
    rows_b1().with(row::GUARD_HEIGHT_DWELLING, v("dwellingGuardHeight")).with(row::WIDTH_MIN_OTHER, v("cbcStairWidthMin"))
}

/// T_lvl: the rulebook's `level-change-vertical-max` (1/4 in), the gates' height tolerance.
fn t_lvl(rows: &Rows) -> f64 {
    rows.get(row::LEVEL_CHANGE_MAX).expect("level-change-vertical-max")
}

fn no_areas() -> AreaList {
    AreaList { areas: vec![], digest: String::new() }
}

// ---------------------------------------------------------------------------
// synthetic buildings (test inputs)
// ---------------------------------------------------------------------------

/// The lot's frontage along the walk: 25 ft, the common SF lot (test input).
const FRONT_W: f64 = 7.62;
/// The building's depth behind the wall line (test input).
const DEPTH: f64 = 18.0;
/// The front starts here along the street (test input).
const X0: f64 = 40.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    T1,
    T2,
    T3,
    T4,
    Tg,
    TgHouse,
}

const KINDS: [Kind; 6] = [Kind::T1, Kind::T2, Kind::T3, Kind::T4, Kind::Tg, Kind::TgHouse];

fn street(grade: f64) -> SyntheticStreet {
    // a walk 3 m wide falling 2 % to the kerb (test input; the PL is the high edge)
    SyntheticStreet { y0: 10.0, grade, cross: -0.02, back_of_walk_z: 0.0, walk_width: 3.0, throughway: None }
}

fn opening(id: &str, kind: OpeningKind, s0: f64, s1: f64, y0: f64, y1: f64, recess: f64, kit_rise: Option<f64>) -> OpeningIn {
    OpeningIn { id: id.into(), kind, edge: 0, storey: 0, s0, s1, y0, y1, recess, kit_rise }
}

/// One building of a kind, its wall line `setback` behind the back of walk.
/// `units` sets the occupancy (1-2 dwelling; 3+ or None other).
fn building(kind: Kind, setback: f64, units: Option<u32>) -> FrontageInput {
    let z = -setback;
    let a = [X0, z];
    let b = [X0 + FRONT_W, z];
    let fronts = vec![FrontEdge { index: 0, a, b, n: [0.0, 1.0] }];
    let footprint = vec![a, b, [b[0], z - DEPTH], [a[0], z - DEPTH]];
    let mut t = TypologyIn { residential_units: units, ..Default::default() };
    // the kit's storey stack at base 0 (test input): a raised floor for row houses
    let (floor, storey) = match kind {
        Kind::T1 | Kind::T3 => (1.2, 3.0),
        Kind::T2 => (0.15, 2.7),
        Kind::T4 | Kind::Tg | Kind::TgHouse => (0.0, 3.6),
    };
    let bottoms = vec![floor, floor + storey, floor + 2.0 * storey];
    let tops = bottoms.iter().map(|b| b + storey).collect();
    let storeys = StoreysIn { bottoms, tops, floor_level: floor, base_slot: 0.3, roof_top: floor + 3.0 * storey + 2.0 };
    let window = |id: &str, s0: f64| opening(id, OpeningKind::Window, s0, s0 + 1.0, floor + 0.8, floor + 2.4, 0.0, None);
    let openings = match kind {
        Kind::T1 => {
            t.assessor_class = Some("D".into());
            t.archetype = Some("victorian-row".into());
            vec![opening("e0", OpeningKind::Entrance, 1.0, 2.1, floor, floor + 2.4, 0.9, Some(floor)), window("w0", 3.4), window("w1", 5.4)]
        }
        Kind::T2 => {
            t.assessor_class = Some("D".into());
            t.archetype = Some("stucco-row".into());
            vec![
                opening("e0", OpeningKind::Entrance, 0.6, 1.6, floor + storey, floor + storey + 2.2, 0.0, Some(storey)),
                opening("g0", OpeningKind::Roller, 3.6, 6.4, floor, floor + 2.2, 0.0, None),
                window("w0", 1.8),
            ]
        }
        Kind::T3 => {
            t.assessor_class = Some("A5".into());
            t.archetype = Some("apartment-block".into());
            vec![opening("e0", OpeningKind::Entrance, 3.3, 4.4, floor, floor + 2.4, 0.6, Some(floor)), window("w0", 1.0), window("w1", 5.8)]
        }
        Kind::T4 => {
            t.ground_floor = vec!["retail".into()];
            vec![opening("sf0", OpeningKind::Storefront, 0.4, 3.0, 0.5, 3.0, 0.12, None), opening("e0", OpeningKind::Entrance, 3.4, 4.6, 0.0, 2.4, 1.2, None), opening("sf1", OpeningKind::Storefront, 5.0, 7.2, 0.5, 3.0, 0.12, None)]
        }
        Kind::Tg => {
            t.archetype = Some("commercial-block".into());
            vec![opening("e0", OpeningKind::Entrance, 3.3, 4.4, 0.0, 2.4, 0.3, None), window("w0", 1.0)]
        }
        Kind::TgHouse => {
            t.osm_only = true;
            t.osm_building = Some("house".into());
            vec![opening("e0", OpeningKind::Entrance, 3.3, 4.4, 0.0, 2.4, 0.3, None), window("w0", 1.0)]
        }
    };
    let bays = (0..3).map(|i| (0, i as f64 * FRONT_W / 3.0, (i + 1) as f64 * FRONT_W / 3.0)).collect();
    FrontageInput {
        building: 7,
        record_id: format!("sf-building-test-{kind:?}"),
        footprint,
        storey0_ring: None,
        fronts,
        openings,
        storeys,
        typology: t,
        lot: None,
        areas: vec![],
        bays,
    }
}

/// A survey record for the building's front: a yard `delta` above the walk
/// across the whole setback (with a wall at the PL where it is measured), and
/// a measured floor rise.
fn survey(input: &FrontageInput, setback: f64, delta: Option<f64>, floor_rise: Option<f64>) -> SurveyTable {
    let f = &input.fronts[0];
    let yard_offset = delta.map(|dy| OffsetGrid { s: vec![0.0, FRONT_W], d: vec![0.0, setback.max(0.0)], dy: vec![dy; 4], method: Method::Lidar });
    let rec = FrontSurvey { record_id: input.record_id.clone(), a: f.a, b: f.b, yard_offset, floor_rise, ..Default::default() };
    SurveyTable { by_record: HashMap::from([(input.record_id.clone(), vec![rec])]), digest: "test".into() }
}

// ---------------------------------------------------------------------------
// the gates on one plan (design 11), before any mesh
// ---------------------------------------------------------------------------

struct Ctx<'a> {
    input: &'a FrontageInput,
    street: &'a SyntheticStreet,
    rows: &'a Rows,
    setback: f64,
    survey: &'a dyn SurveySource,
}

fn front_sd(input: &FrontageInput, p: [f64; 2]) -> (f64, f64) {
    let e = &input.fronts[0];
    let u = e.u();
    let v = [p[0] - e.a[0], p[1] - e.a[1]];
    (v[0] * u[0] + v[1] * u[1], v[0] * e.n[0] + v[1] * e.n[1])
}

fn check_gates(c: &Ctx, plan: &FrontagePlan) {
    let rows = c.rows;
    let tl = t_lvl(rows);
    let eps = eo_frontage::tolerances::EPS_M;
    let id = &plan.record_id;
    let g_w = |s: f64| c.street.walk_y(X0 + s, 0.0);
    // G17: every drawn element carries its sources
    for s in &plan.stairs {
        assert!(!s.sources.is_empty(), "{id}: stair without sources");
    }
    for d in &plan.drives {
        assert!(!d.sources.is_empty(), "{id}: drive without sources");
    }
    for e in &plan.entries {
        assert!(!e.sources.is_empty(), "{id}: entry without sources");
    }
    for b in &plan.base {
        assert!(!b.sources.is_empty(), "{id}: base band without sources");
    }
    for w in &plan.walls {
        assert!(!w.sources.is_empty(), "{id}: wall without sources");
    }
    for g in &plan.guards {
        assert!(!g.sources.is_empty(), "{id}: guard without sources");
    }
    for y in &plan.yards {
        assert!(!y.sources.is_empty(), "{id}: yard without sources");
        for r in &y.surfaces {
            assert!(!r.sources.is_empty(), "{id}: yard record without sources");
        }
    }
    let Some(levels) = &plan.levels else {
        assert!(plan.stairs.is_empty() && plan.entries.is_empty() && plan.drives.is_empty());
        return;
    };
    // G13: the fit carries y_d as the kit's base and R as the floor (never R on top of the kit's floor)
    let fit = plan.fit.as_ref().expect("datum on: a fit");
    assert!((fit.y_d - levels.y_d).abs() <= eps, "{id}: fit y_d");
    assert_eq!(fit.floor_rise, levels.floor_rise, "{id}: fit floor rise");
    if let Some(r) = levels.floor_rise {
        assert!(r >= -eps, "{id}: floor below the door's ground");
    }
    // G6: the first private row is g_w at the PL; unmeasured yards are level across the depth
    for y in &plan.yards {
        let measured = y.measured;
        for (p, f) in y.pl.iter().zip(&y.foot) {
            let (s, _) = front_sd(c.input, [p[0], p[2]]);
            if !measured {
                assert!((p[1] - g_w(s)).abs() <= tl, "{id}: PL row at s {s:.2}: {} vs g_w {}", p[1], g_w(s));
                assert!((f[1] - g_w(s)).abs() <= tl, "{id}: unmeasured yard not level across");
            }
        }
    }
    let occ = eo_frontage::planner::occupancy(c.input, plan.typology);
    let (riser_max_row, tread_row, landing_row) = match occ {
        Occupancy::Dwelling => (row::RISER_MAX_DWELLING, row::TREAD_MIN_DWELLING, row::LANDING_DEPTH_DWELLING),
        Occupancy::Other => (row::RISER_MAX_OTHER, row::TREAD_MIN_OTHER, row::LANDING_DEPTH_OTHER),
    };
    let guard = eo_frontage::walls::guard_rule(rows, occ).ok();
    if let Some(g) = &guard {
        let want = match occ {
            Occupancy::Dwelling => rows.get(row::GUARD_HEIGHT_DWELLING),
            Occupancy::Other => rows.get(row::GUARD_HEIGHT_OTHER),
        };
        assert_eq!(Some(g.height), want, "{id}: decision 3 guard height");
    }
    for g in &plan.guards {
        assert_eq!(g.occupancy, occ);
        assert!(g.line.len() >= 2, "{id}: a guard is a line");
    }
    // G7 with the guard's height held: no stair stands where it would need a
    // guard, and every wall over the trigger lists its guard as held
    if guard.is_none() {
        assert!(plan.guards.is_empty(), "{id}: a guard drawn without its height");
        match rows.get(row::GUARD_DROP) {
            Some(t) => {
                for s in &plan.stairs {
                    let rise = s.landings[0].y - s.flights.last().unwrap().foot[1];
                    assert!(rise <= t + tl, "{id}: a stair rising {rise:.2} m with its guard held");
                }
                let embed = rows.get(row::SLAB_EMBED).unwrap_or(0.0);
                if plan.walls.iter().any(|w| w.kind == eo_frontage::walls::WallKind::PropertyLine && w.top.iter().zip(&w.foot).any(|(a, b)| a - b - embed > t + tl)) {
                    assert!(plan.held.iter().any(|h| h.element == Element::Guard), "{id}: a wall over the trigger without its guard listed");
                }
            }
            None => assert!(plan.stairs.is_empty(), "{id}: a stair with no guard trigger row"),
        }
    }
    for s in &plan.stairs {
        let riser_min = rows.get(row::RISER_MIN).unwrap();
        let riser_max = rows.get(riser_max_row).unwrap();
        let tread_min = rows.get(tread_row).unwrap();
        let landing = rows.get(landing_row).unwrap();
        // G1: every riser within the rows, treads at least the row, uniform
        let r0 = s.flights[0].riser;
        let mut total = 0;
        for f in &s.flights {
            assert!(f.riser <= riser_max + eps && f.riser + eps >= riser_min, "{id}: riser {} outside [{riser_min}, {riser_max}]", f.riser);
            assert!(f.tread + eps >= tread_min, "{id}: tread {}", f.tread);
            assert!((f.riser - r0).abs() <= eps, "{id}: risers not uniform");
            total += f.risers;
        }
        // flights stack from the foot to the landing at the door
        let lowest = s.flights.last().unwrap();
        let top = s.landings[0].y;
        assert!((lowest.foot[1] + total as f64 * r0 - top).abs() <= tl, "{id}: flights do not reach the landing");
        // the first riser stands on the record at its foot
        let (fs, fd) = front_sd(c.input, [lowest.foot[0], lowest.foot[2]]);
        let half = 0.5 * lowest.width;
        let (ga, gb) = match s.placement {
            Placement::Parallel => (ground(c, fs, fd - half), ground(c, fs, fd + half)),
            _ => (ground(c, fs - half, fd), ground(c, fs + half, fd)),
        };
        let want = match s.foot {
            FootKind::Sloped { .. } => 0.5 * (ga + gb),
            FootKind::Pad { face, steps } => {
                assert!(face / steps as f64 <= riser_max + eps, "{id}: foot pad step over a riser");
                ga.max(gb)
            }
        };
        assert!((lowest.foot[1] - want).abs() <= tl, "{id}: first riser bottom {} vs the record {want}", lowest.foot[1]);
        // handrail where a flight has 4 or more risers (dwelling), always (other)
        match occ {
            Occupancy::Dwelling => {
                let k = rows.get(row::HANDRAIL_RISERS_MIN_DWELLING).unwrap();
                if s.flights.iter().any(|f| f.risers as f64 >= k) {
                    assert!(s.handrail.is_some(), "{id}: handrail missing");
                }
            }
            Occupancy::Other => assert!(s.handrail.is_some(), "{id}: handrail missing"),
        }
        // G2: the landing at the floor, at least the row deep; the door's sill is the floor
        let op = levels.opening(&s.opening).expect("stair door");
        let sill = op.sill_y.expect("a stair door has a sill");
        assert!((top - sill).abs() <= tl, "{id}: landing {top} vs sill {sill}");
        assert!((sill - levels.y_main().unwrap()).abs() <= tl, "{id}: sill off the main floor");
        for l in &s.landings {
            assert!(l.depth + eps >= landing, "{id}: landing depth");
        }
        // G8: nothing past the property line (decision 7: no encroachment)
        for l in &s.landings {
            for p in &l.ring {
                assert!(front_sd(c.input, *p).1 <= c.setback + eps, "{id}: landing past the PL");
            }
        }
        for f in &s.flights {
            assert!(front_sd(c.input, [f.foot[0], f.foot[2]]).1 <= c.setback + eps, "{id}: flight past the PL");
        }
        // G7: a landing side over the trigger has a guard along it
        if let Some(g) = &guard {
            for l in &s.landings {
                for (p, q) in [(l.ring[1], l.ring[2]), (l.ring[3], l.ring[0])] {
                    let m = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
                    let (ms, md) = front_sd(c.input, m);
                    if md < 0.0 || s.placement == Placement::Parallel {
                        continue;
                    }
                    let out = if (front_sd(c.input, p).0 - front_sd(c.input, l.ring[0]).0).abs() < eps { -1.0 } else { 1.0 };
                    let drop = l.y - ground(c, ms, md).min(ground(c, ms + out * g.zone, md));
                    if drop > g.trigger + tl {
                        let covered = plan.guards.iter().any(|gd| gd.line.iter().any(|v| ((v[0] - m[0]).powi(2) + (v[2] - m[1]).powi(2)).sqrt() <= 0.5 * l.depth + eps && (v[1] - l.y).abs() <= tl));
                        assert!(covered, "{id}: landing side dropping {drop:.2} m has no guard");
                    }
                }
            }
        }
    }
    // G2 for flush doors and storefront entries: the sill is the floor or the walk
    for e in &plan.entries {
        assert!((e.sill_y - levels.y_main().unwrap()).abs() <= tl, "{id}: shop sill off the floor");
    }
    // G3: garages
    for d in &plan.drives {
        assert!(d.cut, "{id}: a planned street-front garage gets its cut");
        match d.meet {
            eo_frontage::drive::DoorMeet::SillStep { step } => {
                let riser_max = rows.get(riser_max_row).unwrap();
                assert!(step <= riser_max + eps, "{id}: sill step over a riser");
            }
            eo_frontage::drive::DoorMeet::Warp => {
                let rail = d.rail.as_ref().expect("a warp has a rail");
                assert!(rail.height + eps >= rows.get(row::WARP_RAIL_MIN).unwrap());
            }
            eo_frontage::drive::DoorMeet::Driveway => assert!(!d.surfaces.is_empty()),
        }
    }
    // G4: the band from the record minus the embed; no main-level window below the ground undeclared
    let embed = rows.get(row::SLAB_EMBED);
    for b in &plan.base {
        let embed = embed.expect("a band needs the slab row");
        for st in &b.stations {
            assert!((st.ground - embed - st.bottom).abs() <= eps, "{id}: band bottom");
            assert!(st.top + eps >= st.ground, "{id}: band top below ground");
        }
    }
    for o in levels.openings.iter().filter(|o| o.level == OpeningLevel::Main) {
        if let Some(sill) = o.sill_y {
            let kind = c.input.openings.iter().find(|i| i.id == o.id).unwrap().kind;
            if kind == OpeningKind::Window && sill < o.foot_y + c.input.storeys.base_slot - eps {
                assert!(o.buried, "{id}: buried window not declared");
                assert!(plan.held.iter().any(|h| h.element == Element::Window && h.opening.as_deref() == Some(&o.id)));
            }
        }
    }
    let _ = c.survey;
}

/// The record under front point (s, d) as the plan reads it.
fn ground(c: &Ctx, s: f64, d: f64) -> f64 {
    let fs = c.survey.fronts(&c.input.record_id).first();
    let g_w = c.street.walk_y(X0 + s, 0.0);
    if d >= c.setback - 1e-4 {
        return g_w;
    }
    match fs.and_then(|f| f.yard_offset.as_ref()).filter(|_| c.setback >= eo_frontage::tolerances::min_measured_setback_m()) {
        Some(grid) => g_w + grid.at(s, (c.setback - d).max(0.0)).unwrap(),
        None => g_w,
    }
}

// ---------------------------------------------------------------------------
// the matrix
// ---------------------------------------------------------------------------

/// What one run of the matrix built and held.
#[derive(Debug, Default)]
struct MatrixStats {
    plans: usize,
    stairs: usize,
    guards: usize,
    walls: usize,
    drives: usize,
    entries: usize,
    bands: usize,
    built: HashMap<Kind, usize>,
    held: HashMap<Element, usize>,
}

/// Every typology on walks of 0 to 31 %, setbacks 0 to 4.6 m, measured yard
/// offsets of -2 to +3 m and unmeasured, units 2, 6 and unknown, measured and
/// held floor rise: each plan checked against the gates.
fn run_matrix(rows: &Rows) -> MatrixStats {
    let grades = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.31];
    let setbacks = [0.0, 0.46, 1.5, 3.0, 4.6];
    let deltas = [None, Some(-2.0), Some(0.0), Some(1.0), Some(3.0)];
    let mut m = MatrixStats::default();
    for grade in grades {
        let st = street(grade);
        for setback in setbacks {
            for delta in deltas {
                for kind in KINDS {
                    for units in [Some(2), Some(6), None] {
                        for measured_r in [false, true] {
                            let input = building(kind, setback, units);
                            let sv = survey(&input, setback, delta, measured_r.then_some(1.4));
                            let plan = plan_building(&input, &st, rows, &sv, &no_areas());
                            check_gates(&Ctx { input: &input, street: &st, rows, setback, survey: &sv }, &plan);
                            m.plans += 1;
                            m.stairs += plan.stairs.len();
                            m.guards += plan.guards.len();
                            m.walls += plan.walls.len();
                            m.drives += plan.drives.len();
                            m.entries += plan.entries.len();
                            m.bands += plan.base.len();
                            if !plan.stairs.is_empty() || !plan.entries.is_empty() || !plan.drives.is_empty() {
                                *m.built.entry(kind).or_default() += 1;
                            }
                            for h in &plan.held {
                                *m.held.entry(h.element).or_default() += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    m
}

#[test]
fn frontage_plans_pass_the_gates_across_the_matrix() {
    let _g = lock();
    // the open items closed: every element can be built somewhere
    let m = run_matrix(&rows());
    eprintln!("frontage matrix (B1 + pending): {m:?}");
    assert!(m.guards > 0 && m.walls > 0 && m.drives > 0 && m.entries > 0 && m.bands > 0 && m.stairs > 0);
    for k in KINDS {
        assert!(m.built.get(&k).copied().unwrap_or(0) > 0, "{k:?} never built an element");
    }
    // at merge (B1 alone): the gates still hold; dwelling guards and CBC stairs wait, and so does every stair that needs either
    let b1 = run_matrix(&rows_b1());
    eprintln!("frontage matrix (B1 alone): {b1:?}");
    assert!(b1.stairs < m.stairs, "held guards and widths hold stairs");
    assert!(b1.held.get(&Element::Guard).copied().unwrap_or(0) > 0, "measured walls list their held guards");
    assert!(b1.walls == m.walls && b1.drives == m.drives && b1.entries == m.entries && b1.bands == m.bands, "only stairs and guards wait");
}

#[test]
fn frontage_walks_flat_10_20_30_plan_every_typology() {
    let _g = lock();
    let rows = rows();
    let embed = rows.get(row::SLAB_EMBED).unwrap();
    for grade in [0.0, 0.10, 0.20, 0.30] {
        let st = street(grade);
        let g_w = |s: f64| st.walk_y(X0 + s, 0.0);
        let gates = |input: &FrontageInput, setback: f64, sv: &dyn SurveySource, p: &FrontagePlan| check_gates(&Ctx { input, street: &st, rows: &rows, setback, survey: sv }, p);
        // T1: a Victorian row with a measured floor 1.4 m up and a 3 m yard: a straight stoop of dwelling rows
        let t1 = building(Kind::T1, 3.0, Some(2));
        let sv = survey(&t1, 3.0, Some(0.0), Some(1.4));
        let p = plan_building(&t1, &st, &rows, &sv, &no_areas());
        assert_eq!(p.typology, Typology::T1Row { edwardian: false });
        assert_eq!(p.stairs.len(), 1, "grade {grade}: {:?}", p.held);
        let s = &p.stairs[0];
        assert_eq!(s.occupancy, Occupancy::Dwelling);
        let rise = s.landings[0].y - s.flights.last().unwrap().foot[1];
        let riser_max = rows.get(row::RISER_MAX_DWELLING).unwrap();
        let n: u32 = s.flights.iter().map(|f| f.risers).sum();
        assert_eq!(n, (rise / riser_max - 1e-4).ceil() as u32, "n = ceil(R / riserMax)");
        assert!(p.fit.as_ref().unwrap().suppress.stoop, "the frontage draws the stoop");
        assert!(!p.guards.is_empty(), "grade {grade}: a stoop 1.4 m up has its guards");
        gates(&t1, 3.0, &sv, &p);
        // T1 at merge (B1 alone): the dwelling guard waits on decision 3, so the stoop is the kit's
        let p = plan_building(&t1, &st, &rows_b1(), &sv, &no_areas());
        assert!(p.stairs.is_empty() && !p.fit.as_ref().unwrap().suppress.stoop, "grade {grade}");
        assert!(held_has(&p, Element::Stair, |r| *r == Reason::Decision { number: 3 }), "grade {grade}: {:?}", p.held);
        // T3: six units, the same measured floor: a stair of the CBC rows, handrail always
        let t3 = building(Kind::T3, 3.0, Some(6));
        let sv3 = survey(&t3, 3.0, Some(0.0), Some(1.4));
        let p = plan_building(&t3, &st, &rows, &sv3, &no_areas());
        assert_eq!(p.typology, Typology::T3Apartment);
        assert_eq!(p.stairs.len(), 1, "grade {grade}: {:?}", p.held);
        assert_eq!(p.stairs[0].occupancy, Occupancy::Other);
        assert!(p.stairs[0].handrail.is_some());
        assert!(p.stairs[0].flights.iter().all(|f| f.riser <= rows.get(row::RISER_MAX_OTHER).unwrap() + 1e-9));
        gates(&t3, 3.0, &sv3, &p);
        // T3 unmeasured: R is held, no stair, the kit keeps its floor
        let p = plan_building(&t3, &st, &rows, &NoSurvey, &no_areas());
        assert!(p.stairs.is_empty() && p.fit.as_ref().unwrap().floor_rise.is_none());
        assert!(held_has(&p, Element::FloorRise, |r| matches!(r, Reason::Unmeasured { .. })));
        // T2: a garage-under house at zero setback: the sill level at the uphill jamb, a step at the downhill one or held
        let t2 = building(Kind::T2, 0.0, Some(1));
        let p = plan_building(&t2, &st, &rows, &NoSurvey, &no_areas());
        assert_eq!(p.typology, Typology::T2GarageUnder);
        let dj = (g_w(3.6) - g_w(6.4)).abs();
        if dj <= riser_max {
            assert_eq!(p.drives.len(), 1, "grade {grade}: {:?}", p.held);
            assert!((p.drives[0].sill_y - g_w(3.6).max(g_w(6.4))).abs() <= 1e-9);
            assert!(p.drives[0].cut, "the global creator cuts the kerb at the door");
        } else {
            assert!(p.drives.is_empty());
            assert!(held_has(&p, Element::SillStep, |r| *r == Reason::RisersDoNotFit), "grade {grade}");
        }
        gates(&t2, 0.0, &NoSurvey, &p);
        // T2 with a 4.6 m setback: a driveway ruled from the PL to the sill at every grade
        let t2s = building(Kind::T2, 4.6, Some(1));
        let p = plan_building(&t2s, &st, &rows, &NoSurvey, &no_areas());
        assert_eq!(p.drives.len(), 1, "grade {grade}: {:?}", p.held);
        assert_eq!(p.drives[0].meet, eo_frontage::drive::DoorMeet::Driveway);
        gates(&t2s, 4.6, &NoSurvey, &p);
        // T4: a storefront, flush or recessed at the walk, held on hill fronts (D5)
        let t4 = building(Kind::T4, 0.0, None);
        let p = plan_building(&t4, &st, &rows, &NoSurvey, &no_areas());
        assert_eq!(p.typology, Typology::T4Storefront);
        let bay_fall = grade * FRONT_W / 3.0;
        if bay_fall > rows.get(row::RISER_MAX_OTHER).unwrap() {
            assert!(held_has(&p, Element::SplitStorey, |r| matches!(r, Reason::WaitsOn { .. })), "grade {grade}: hill front held");
            assert!(p.entries.is_empty());
            assert!(p.fit.as_ref().unwrap().floor_rise.is_none(), "a held shop front keeps the kit's floor");
        } else {
            assert_eq!(p.entries.len(), 1, "grade {grade}: {:?}", p.held);
        }
        gates(&t4, 0.0, &NoSurvey, &p);
        // TG and TG house: a threshold door at the walk (R = 0), the base band from the walk down
        for kind in [Kind::Tg, Kind::TgHouse] {
            let tg = building(kind, 0.0, None);
            let p = plan_building(&tg, &st, &rows, &NoSurvey, &no_areas());
            assert_eq!(p.typology, if kind == Kind::Tg { Typology::Tg } else { Typology::TgHouse });
            let lv = p.levels.as_ref().unwrap();
            assert_eq!(lv.floor_rise, Some(0.0), "grade {grade}: R = 0");
            assert_eq!(lv.opening("e0").unwrap().risers, Some(0), "a threshold door");
            assert!(p.stairs.is_empty());
            let band = &p.base[0];
            for b in &band.stations {
                assert!((b.bottom - (g_w(b.s) - embed)).abs() <= 1e-9, "grade {grade}: band bottom at the walk minus the slab");
            }
            gates(&tg, 0.0, &NoSurvey, &p);
        }
        // R0: a parking structure gets no frontage at any grade
        let mut ex = building(Kind::Tg, 0.0, None);
        ex.typology.excluded = Some(Exclusion::ParkingStructure);
        let p = plan_building(&ex, &st, &rows, &NoSurvey, &no_areas());
        assert_eq!(p.typology, Typology::None);
        assert!(p.fit.is_none() && held_has(&p, Element::Building, |r| matches!(r, Reason::Excluded { .. })));
    }
}

#[test]
fn frontage_setback_driveway_is_ruled_from_the_pl_to_the_sill() {
    let _g = lock();
    let rows = rows();
    let st = street(0.15);
    let t2 = building(Kind::T2, 4.6, Some(2));
    let p = plan_building(&t2, &st, &rows, &NoSurvey, &no_areas());
    let d = &p.drives[0];
    assert_eq!(d.meet, eo_frontage::drive::DoorMeet::Driveway);
    let rec = &d.surfaces[0];
    // the record's PL edge at g_w, its wall edge at the sill
    if let eo_frontage::records::HeightFn::Ruled { edge0, edge1 } = &rec.height {
        for p in edge0 {
            assert!((p[1] - st.walk_y(p[0], 0.0)).abs() <= 1e-9);
        }
        for p in edge1 {
            assert!((p[1] - d.sill_y).abs() <= 1e-9);
        }
    } else {
        panic!("driveway is a ruled surface");
    }
    // the yard records leave the driveway's span to it
    for y in &p.yards {
        for r in &y.surfaces {
            for q in &r.ring {
                let (s, _) = front_sd(&t2, *q);
                assert!(!(s > 3.6 + 1e-6 && s < 6.4 - 1e-6), "yard record over the driveway");
            }
        }
    }
}

#[test]
fn frontage_measured_walls_and_guards_follow_occupancy() {
    let _g = lock();
    let rows = rows();
    let st = street(0.05);
    for (units, want) in [(Some(2), row::GUARD_HEIGHT_DWELLING), (Some(3), row::GUARD_HEIGHT_OTHER), (None, row::GUARD_HEIGHT_OTHER)] {
        let t1 = building(Kind::T1, 4.6, units);
        // a yard 1 m above the walk, measured: a PL wall over the 30 in trigger with its guard
        let sv = survey(&t1, 4.6, Some(1.0), Some(1.4));
        let p = plan_building(&t1, &st, &rows, &sv, &no_areas());
        assert!(p.walls.iter().any(|w| w.kind == eo_frontage::walls::WallKind::PropertyLine), "{:?}", p.held);
        let h = rows.get(want).unwrap();
        assert!(p.guards.iter().any(|g| (g.height - h).abs() <= 1e-9), "units {units:?}: guard of {h} m");
        // the wall's foot at the walk minus the embed, its top the yard
        let embed = rows.get(row::SLAB_EMBED).unwrap();
        for w in &p.walls {
            for (k, q) in w.line.iter().enumerate() {
                let g = st.walk_y(q[0], 0.0);
                assert!((w.foot[k] - (g - embed)).abs() <= 1e-9);
                assert!((w.top[k] - (g + 1.0)).abs() <= 1e-9);
            }
        }
    }
    // no measurement: no wall, no terrace (design 6.3)
    let t1 = building(Kind::T1, 4.6, Some(2));
    let p = plan_building(&t1, &st, &rows, &NoSurvey, &no_areas());
    assert!(p.walls.is_empty());
}

// ---------------------------------------------------------------------------
// typology (design 5)
// ---------------------------------------------------------------------------

#[test]
fn frontage_typology_rules_r0_to_r6() {
    let _g = lock();
    let has = |k: Kind| building(k, 0.0, Some(2));
    let rule = |input: &FrontageInput| choose(&input.typology, &input.openings, !input.fronts.is_empty());
    assert_eq!(rule(&has(Kind::T4)), (Typology::T4Storefront, Rule::R1));
    assert_eq!(rule(&has(Kind::T3)), (Typology::T3Apartment, Rule::R2));
    assert_eq!(rule(&has(Kind::T1)), (Typology::T1Row { edwardian: false }, Rule::R3));
    let mut ed = has(Kind::T1);
    ed.typology.archetype = Some("edwardian-flats".into());
    assert_eq!(rule(&ed), (Typology::T1Row { edwardian: true }, Rule::R3));
    assert_eq!(rule(&has(Kind::T2)), (Typology::T2GarageUnder, Rule::R4));
    assert_eq!(rule(&has(Kind::TgHouse)), (Typology::TgHouse, Rule::R5));
    assert_eq!(rule(&has(Kind::Tg)), (Typology::Tg, Rule::R6));
    // 5 or more units is an apartment building whatever the archetype
    assert_eq!(rule(&building(Kind::T1, 0.0, Some(6))).0, Typology::T3Apartment);
    // R0: excluded, or no front
    let mut ex = has(Kind::T1);
    ex.typology.excluded = Some(Exclusion::ParkingStructure);
    assert_eq!(rule(&ex), (Typology::None, Rule::R0));
    let mut nf = has(Kind::T1);
    nf.fronts.clear();
    assert_eq!(rule(&nf), (Typology::None, Rule::R0));
    // a garage-under archetype with no roller door is not T2
    let mut no_roller = has(Kind::T2);
    no_roller.openings.retain(|o| o.kind != OpeningKind::Roller);
    assert_eq!(rule(&no_roller).0, Typology::Tg);
    // the metadata reader takes the assessor class from its reasons
    let rec = serde_json::json!({"reasons": ["assessor-class-F -> apartment (0.8)"], "residentialUnits": 2, "yearBuilt": 1948, "groundFloor": {"units": [{"category": "cafe"}]}});
    let t = eo_frontage::typology::fields_from_metadata(&rec);
    assert_eq!(t.assessor_class.as_deref(), Some("F"));
    assert_eq!(t.residential_units, Some(2));
    assert_eq!(t.ground_floor, vec!["cafe".to_string()]);
    assert_eq!(t.year_built, Some(1948));
}

// ---------------------------------------------------------------------------
// every HELD path (gate G17)
// ---------------------------------------------------------------------------

fn held_has(p: &FrontagePlan, el: Element, f: impl Fn(&Reason) -> bool) -> bool {
    p.held.iter().any(|h| h.element == el && f(&h.reason))
}

#[test]
fn frontage_every_held_path() {
    let _g = lock();
    let rows = rows();
    let st = street(0.05);
    let areas = no_areas();
    // RowMissing: the bundled rulebook alone has no dwelling stair rows (B1's 2025 CRC riser first)
    let t1 = building(Kind::T1, 3.0, Some(2));
    let sv = survey(&t1, 3.0, Some(0.0), Some(1.4));
    let p = plan_building(&t1, &st, &rows_bundled(), &sv, &areas);
    assert!(held_has(&p, Element::Stair, |r| matches!(r, Reason::RowMissing { id, key } if id == row::RISER_MAX_DWELLING.id && key.as_deref() == row::RISER_MAX_DWELLING.key)), "{:?}", p.held);
    assert!(p.stairs.is_empty());
    assert!(held_has(&p, Element::BaseBand, |r| matches!(r, Reason::RowMissing { id, .. } if id == "sidewalk-slab-thickness-color-sf")));
    // RowMissing: a measured PL wall needs the slab row for its foot
    let sv = survey(&t1, 3.0, Some(1.0), Some(1.4));
    let p = plan_building(&t1, &st, &rows_bundled(), &sv, &areas);
    assert!(held_has(&p, Element::Wall, |r| matches!(r, Reason::RowMissing { id, .. } if id == "sidewalk-slab-thickness-color-sf")));
    // a measured warp at a zero-setback garage: built with its rail from the fixture rows,
    // RowMissing with the bundled rulebook, NoSource off the survey grid
    let t2 = building(Kind::T2, 0.0, Some(1));
    let mut sv = survey(&t2, 0.0, None, None);
    let warp = eo_frontage::survey::WarpSample { s0: 3.6, s1: 6.4, samples: vec![[3.6, 0.0, 0.0], [6.4, 0.0, 0.0], [3.6, 1.0, -0.05], [6.4, 1.0, -0.05]] };
    sv.by_record.get_mut(&t2.record_id).unwrap()[0].warps.push(warp.clone());
    let p = plan_building(&t2, &st, &rows, &sv, &areas);
    assert_eq!(p.drives.len(), 1, "{:?}", p.held);
    assert_eq!(p.drives[0].meet, eo_frontage::drive::DoorMeet::Warp);
    assert!(p.drives[0].surfaces[0].public_side);
    let p = plan_building(&t2, &st, &rows_bundled(), &sv, &areas);
    assert!(held_has(&p, Element::Warp, |r| matches!(r, Reason::RowMissing { .. })));
    sv.by_record.get_mut(&t2.record_id).unwrap()[0].warps[0].samples.pop();
    let p = plan_building(&t2, &st, &rows, &sv, &areas);
    assert!(held_has(&p, Element::Warp, |r| matches!(r, Reason::NoSource { .. })));
    // Unmeasured: a T1 with no measured floor holds R; no class grid holds the yard classes
    let p = plan_building(&t1, &st, &rows, &NoSurvey, &areas);
    assert!(held_has(&p, Element::FloorRise, |r| matches!(r, Reason::Unmeasured { .. })));
    assert!(held_has(&p, Element::YardClasses, |r| matches!(r, Reason::Unmeasured { .. })));
    assert!(p.stairs.is_empty() && p.fit.as_ref().unwrap().floor_rise.is_none());
    assert!(!p.fit.as_ref().unwrap().suppress.stoop, "the kit keeps its stoop where R is held");
    // MeasuredBreaksRows: a validated measured stair of 10 in risers (decision 2: survey over rows off)
    let mut sv = survey(&t1, 3.0, Some(0.0), Some(1.524));
    let rec = sv.by_record.get_mut(&t1.record_id).unwrap();
    rec[0].stair = Some(StairSample { rise: 1.524, run: 1.5, risers: 6, side: Side::Centre, s: 1.55, validated: true });
    let p = plan_building(&t1, &st, &rows, &sv, &areas);
    assert!(held_has(&p, Element::Stair, |r| matches!(r, Reason::MeasuredBreaksRows { .. })), "{:?}", p.held);
    // NoPlacement: zero setback, a shallow recess and a floor a metre up
    let mut t1z = building(Kind::T1, 0.0, Some(2));
    t1z.openings[0].recess = 0.1;
    let sv = survey(&t1z, 0.0, None, Some(1.0));
    let p = plan_building(&t1z, &st, &rows, &sv, &areas);
    assert!(held_has(&p, Element::Stair, |r| *r == Reason::NoPlacement), "{:?}", p.held);
    // Decision 7: the same with the encroachment policy on reaches step d, which waits on the decision
    switches::set_encroach(true);
    let p = plan_building(&t1z, &st, &rows, &sv, &areas);
    switches::set_encroach(false);
    assert!(held_has(&p, Element::Stair, |r| *r == Reason::Decision { number: 7 }));
    // RisersDoNotFit: a measured floor below the ground at its door
    let sv = survey(&t1, 3.0, Some(0.0), Some(-0.5));
    let p = plan_building(&t1, &st, &rows, &sv, &areas);
    assert!(held_has(&p, Element::MainDoor, |r| *r == Reason::RisersDoNotFit), "{:?}", p.held);
    // RisersDoNotFit at a garage: zero setback on a 31 % walk, the jambs a riser apart
    let t2 = building(Kind::T2, 0.0, Some(1));
    let p = plan_building(&t2, &street(0.31), &rows, &NoSurvey, &areas);
    assert!(held_has(&p, Element::SillStep, |r| *r == Reason::RisersDoNotFit));
    // WaitsOn D5: a storefront on a 10 % walk
    let t4 = building(Kind::T4, 0.0, None);
    let p = plan_building(&t4, &street(0.10), &rows, &NoSurvey, &areas);
    assert!(held_has(&p, Element::SplitStorey, |r| matches!(r, Reason::WaitsOn { commit } if commit.starts_with("D5"))));
    // NoSource: a buried main-level window (the yard rising 3 m along the front, the kit's floor held)
    let mut sv = survey(&t1, 3.0, Some(0.0), None);
    sv.by_record.get_mut(&t1.record_id).unwrap()[0].yard_offset = Some(OffsetGrid { s: vec![0.0, FRONT_W], d: vec![0.0, 3.0], dy: vec![0.0, 0.0, 3.0, 3.0], method: Method::Lidar });
    let p = plan_building(&t1, &st, &rows, &sv, &areas);
    assert!(held_has(&p, Element::Window, |r| matches!(r, Reason::NoSource { .. })), "{:?}", p.held);
    // NoSource: a freestanding wall recorded on the line
    let mut sv = survey(&t1, 3.0, Some(0.0), Some(1.4));
    sv.by_record.get_mut(&t1.record_id).unwrap()[0].barriers.push(eo_frontage::survey::BarrierSample { a: [X0, 0.0], b: [X0 + FRONT_W, 0.0], kind: "wall".into(), method: Method::Osm });
    let p = plan_building(&t1, &st, &rows, &sv, &areas);
    assert!(held_has(&p, Element::SiteWall, |r| matches!(r, Reason::NoSource { .. })));
    // NoSource: a garage-under house whose kit plans steps beside the garage (no riser count source)
    let mut t2s = building(Kind::T2, 0.0, Some(1));
    t2s.openings[0].kit_rise = Some(0.6);
    let p = plan_building(&t2s, &st, &rows, &NoSurvey, &areas);
    assert!(held_has(&p, Element::GradeOpening, |r| matches!(r, Reason::NoSource { .. })));
    // Excluded and NoFront (R0)
    let mut ex = building(Kind::T1, 3.0, Some(2));
    ex.typology.excluded = Some(Exclusion::ParkingStructure);
    let p = plan_building(&ex, &st, &rows, &NoSurvey, &areas);
    assert!(held_has(&p, Element::Building, |r| matches!(r, Reason::Excluded { .. })));
    assert!(p.fit.is_none() && p.levels.is_none());
    let mut nf = building(Kind::T1, 3.0, Some(2));
    nf.fronts.clear();
    let p = plan_building(&nf, &st, &rows, &NoSurvey, &areas);
    assert!(held_has(&p, Element::Building, |r| *r == Reason::NoFront));
    // NoGround: a front facing away from every walk
    let mut ng = building(Kind::T1, 3.0, Some(2));
    ng.fronts[0].n = [0.0, -1.0];
    let p = plan_building(&ng, &st, &rows, &NoSurvey, &areas);
    assert!(held_has(&p, Element::Building, |r| *r == Reason::NoGround));
    // SiblingHeld: two doors, one with no room for its stair: the kit keeps both stoops
    let mut two = building(Kind::T1, 1.5, Some(2));
    two.openings.push(opening("e1", OpeningKind::Entrance, 5.0, 6.1, 1.2, 3.6, 0.0, Some(1.2)));
    two.openings.retain(|o| o.id != "w1");
    let sv = survey(&two, 1.5, None, Some(1.4));
    let p = plan_building(&two, &st, &rows, &sv, &areas);
    assert!(p.held.iter().any(|h| h.element == Element::Stair && h.opening.as_deref() == Some("e1")), "{:?}", p.held);
    assert!(p.stairs.is_empty(), "no door gets two stairs");
    assert!(held_has(&p, Element::Stair, |r| *r == Reason::SiblingHeld));
    assert!(!p.fit.as_ref().unwrap().suppress.stoop);
    // Handrail row missing: the closed-items rows without dwelling-stair-guard-crc's handrail count
    let sv = survey(&t1, 3.0, Some(0.0), Some(2.2));
    let thin = strip(rows.clone(), &[row::HANDRAIL_RISERS_MIN_DWELLING]);
    let p = plan_building(&t1, &st, &thin, &sv, &areas);
    assert!(held_has(&p, Element::Handrail, |r| matches!(r, Reason::RowMissing { .. })), "{:?}", p.held);
    // Guard height held (decision 3): B1 alone, a stoop 2.2 m up needs its guard, so the stair is held and the kit keeps its stoop
    let p = plan_building(&t1, &st, &rows_b1(), &sv, &areas);
    assert!(held_has(&p, Element::Stair, |r| *r == Reason::Decision { number: 3 }), "{:?}", p.held);
    assert!(p.stairs.is_empty() && p.guards.is_empty() && !p.fit.as_ref().unwrap().suppress.stoop);
    // Guard rows missing: no trigger row either, so any rise holds the stair
    let p = plan_building(&t1, &st, &strip(rows_b1(), &[row::GUARD_DROP]), &sv, &areas);
    assert!(held_has(&p, Element::Stair, |r| matches!(r, Reason::RowMissing { .. } | Reason::Decision { .. })), "{:?}", p.held);
    assert!(p.stairs.is_empty() && p.guards.is_empty());
    // Area priors wait on the areas file (A4); an approximate polygon is decision 12
    let area = SourceArea {
        id: "sunset-hcs".into(),
        document: "Sunset District Residential Builders 1925-1950 HCS".into(),
        polygon: vec![[0.0, -100.0], [100.0, -100.0], [100.0, 10.0], [0.0, 10.0]],
        period: Some((1925, 1950)),
        traits: vec![(AreaTrait::StairBesideBay, "quote".into(), "p. 1".into())],
        approximate: true,
    };
    let al = AreaList { areas: vec![area], digest: "t".into() };
    let p = plan_building(&t1, &st, &rows, &NoSurvey, &al);
    assert!(held_has(&p, Element::AreaPrior, |r| matches!(r, Reason::WaitsOn { .. })));
    assert!(held_has(&p, Element::AreaPrior, |r| *r == Reason::Decision { number: 12 }));
    // every Reason variant appeared above
}

/// Rows without the given rows (a missing-row fixture).
fn strip(rows: Rows, drop: &[eo_frontage::input::RowRef]) -> Rows {
    let mut out = Rows::default();
    out.tag = rows.tag.clone();
    for r in eo_frontage::input::row::ALL {
        if drop.contains(&r) {
            continue;
        }
        if let Some(v) = rows.get(r) {
            out = out.with(r, v);
        }
    }
    if let Some([lo, hi]) = rows.handrail_other() {
        out = out.with_handrail_other(lo, hi);
    }
    // the dwelling guard is the deviation, read on its own (not in `ALL`)
    if let Some(v) = rows.get(row::GUARD_HEIGHT_DWELLING).filter(|_| !drop.contains(&row::GUARD_HEIGHT_DWELLING)) {
        out = out.with(row::GUARD_HEIGHT_DWELLING, v);
    }
    out
}

#[test]
fn frontage_kill_switches_drop_their_elements() {
    let _g = lock();
    let rows = rows();
    let st = street(0.05);
    let t1 = building(Kind::T1, 4.6, Some(2));
    let sv = survey(&t1, 4.6, Some(1.0), Some(1.4));
    let on = plan_building(&t1, &st, &rows, &sv, &no_areas());
    assert!(!on.stairs.is_empty() && !on.walls.is_empty() && !on.base.is_empty());
    switches::set_stoops(false);
    let p = plan_building(&t1, &st, &rows, &sv, &no_areas());
    switches::set_stoops(true);
    assert!(p.stairs.is_empty() && !p.fit.as_ref().unwrap().suppress.stoop);
    switches::set_walls(false);
    let p = plan_building(&t1, &st, &rows, &sv, &no_areas());
    switches::set_walls(true);
    assert!(p.walls.is_empty());
    assert!(p.guards.iter().all(|g| on.stairs.iter().any(|s| s.edge == g.edge)), "only the stair's guards remain");
    switches::set_plinth(false);
    let p = plan_building(&t1, &st, &rows, &sv, &no_areas());
    switches::set_plinth(true);
    assert!(p.base.is_empty() && !p.fit.as_ref().unwrap().suppress.plinth);
    switches::set_datum(false);
    let p = plan_building(&t1, &st, &rows, &sv, &no_areas());
    switches::set_datum(true);
    assert!(p.fit.is_none() && p.stairs.is_empty() && p.drives.is_empty());
    switches::set_planting(false);
    let p = plan_building(&t1, &st, &rows, &sv, &no_areas());
    switches::set_planting(true);
    for y in &p.yards {
        assert!(y.surfaces.iter().all(|r| !matches!(r.class, eo_frontage::records::FrontageClass::Soft(_))));
    }
    // --no-frontage-grade: every opening at the kit's own level, no window blanked
    let mut sv_buried = survey(&t1, 3.0, Some(0.0), None);
    sv_buried.by_record.get_mut(&t1.record_id).unwrap()[0].yard_offset = Some(OffsetGrid { s: vec![0.0, FRONT_W], d: vec![0.0, 3.0], dy: vec![0.0, 0.0, 3.0, 3.0], method: Method::Lidar });
    let on = plan_building(&t1, &st, &rows, &sv_buried, &no_areas());
    assert!(on.fit.as_ref().unwrap().openings.iter().any(|o| o.blank), "a buried window is blanked");
    switches::set_grade(false);
    let p = plan_building(&t1, &st, &rows, &sv_buried, &no_areas());
    switches::set_grade(true);
    assert!(p.fit.as_ref().unwrap().openings.iter().all(|o| o.sill_y.is_none() && !o.blank));
    let t2 = building(Kind::T2, 0.0, Some(1));
    switches::set_drives(false);
    let p = plan_building(&t2, &st, &rows, &NoSurvey, &no_areas());
    switches::set_drives(true);
    assert!(p.drives.is_empty());
}

// ---------------------------------------------------------------------------
// determinism, tile seams (G15) and the cache
// ---------------------------------------------------------------------------

#[test]
fn frontage_tiles_plan_the_same_alone_or_together_and_cache() {
    let _g = lock();
    let rows = rows();
    let st = street(0.15);
    let a = building(Kind::T1, 3.0, Some(2));
    let mut b = building(Kind::T2, 1.5, Some(1));
    b.building = 8;
    let sv = SurveyTable { by_record: HashMap::new(), digest: String::new() };
    let tile = TileKey { tx: 0, tz: 0 };
    let both = store::plan_tile(tile, &[&a, &b], &st, &rows, &sv, &no_areas());
    let only_a = store::plan_tile(tile, &[&a], &st, &rows, &sv, &no_areas());
    let only_b = store::plan_tile(tile, &[&b], &st, &rows, &sv, &no_areas());
    let mut joined = only_a.plans.clone();
    joined.extend(only_b.plans.clone());
    joined.sort_by(|x, y| x.record_id.cmp(&y.record_id));
    assert_eq!(serde_json::to_string(&both.plans).unwrap(), serde_json::to_string(&joined).unwrap(), "G15: byte-equal");
    // the same inputs plan the same bytes every time
    let again = store::plan_tile(tile, &[&b, &a], &st, &rows, &sv, &no_areas());
    assert_eq!(serde_json::to_string(&both).unwrap(), serde_json::to_string(&again).unwrap());
    // keys: F1 extends F0; a changed input changes its stage's key only
    let mut parts = KeyParts { frontage_source_hash: eo_frontage::FRONTAGE_SOURCE_HASH.into(), rulebook_digest: rows.digest(), ..Default::default() };
    let (k0, k1) = (parts.key(Stage::F0), parts.key(Stage::F1));
    assert_ne!(k0, k1);
    parts.survey_digest = "other".into();
    assert_eq!(parts.key(Stage::F0), k0);
    assert_ne!(parts.key(Stage::F1), k1);
    // the cache round trip
    let root = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("frontage-cache-{}", std::process::id()));
    let path = store::tile_path(&root, Stage::F1, &k1, tile);
    store::save(&path, &both).unwrap();
    assert_eq!(store::load(&path).as_ref(), Some(&both));
    let warm = store::tile_plans(&root, &k1, tile, &[], &st, &rows, &sv, &no_areas());
    assert_eq!(warm, both, "a warm tile is one file read");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn frontage_lot_line_and_stair_share() {
    let _g = lock();
    let rows = rows();
    let st = street(0.0);
    let mut t1 = building(Kind::T1, 3.0, Some(2));
    // a narrow lot: the stair may take at most 2/3 of its width (front-setback-stairs-fences-sf)
    t1.lot = Some(LotIn { blklot: "0001001".into(), ring: vec![], front_line: vec![[X0 - 1.0, 0.0], [X0 + FRONT_W + 1.0, 0.0]], width: 1.2 });
    let sv = survey(&t1, 3.0, Some(0.0), Some(1.4));
    let p = plan_building(&t1, &st, &rows, &sv, &no_areas());
    assert!(held_has(&p, Element::Stair, |r| *r == Reason::NoPlacement), "{:?}", p.held);
    assert_eq!(p.blklot.as_deref(), Some("0001001"));
    // the PL comes from the lot's front line where parcels give one
    t1.lot.as_mut().unwrap().width = FRONT_W;
    t1.lot.as_mut().unwrap().front_line = vec![[X0 - 1.0, -1.0], [X0 + FRONT_W + 1.0, -1.0]];
    let p = plan_building(&t1, &st, &rows, &NoSurvey, &no_areas());
    for y in &p.yards {
        assert!((y.setback - 2.0).abs() <= 1e-9, "setback to the lot line, not the back of walk");
    }
}

#[test]
fn frontage_ground_double_answers_the_walk() {
    let st = street(0.2);
    assert_eq!(st.base_at(X0, 0.0), Some(10.0 + 0.2 * X0));
    assert!(st.base_at(X0, 3.5).is_none());
    let w = st.walk_section([X0, -2.0], [0.0, 1.0]).unwrap();
    assert!((w.back_of_walk - 2.0).abs() <= 1e-12 && (w.kerb - 5.0).abs() <= 1e-12);
    assert!(!st.cache_tag().is_empty());
}
