//! (`--one-ground`, eo-data `one_ground`, Docs/EARTH-ENGINE-PLAN.md TE1) The street datum on
//! the open ground and the 8 m carpet held just under the paving, on synthetic streets:
//!
//! 1. the street stands `roadLift - openGroundLiftM` lower over the survey with the one ground
//!    than without it, the kerb section over its datum unchanged;
//! 2. the carpet never rises through the paving, on a steady grade and in a sag;
//! 3. on a steady grade the carpet is held only the section's own depth under the paving (the
//!    gutter's invert and `ground::UNDER_PAVING_M`), not the grade times a cell's diagonal (the
//!    first sag rule dug it 1.1 m under a 10 % street);
//! 4. round a building beside the walk the street ground is held no lower than the walk it is
//!    seated on (no moat down to the carpet);
//! 5. on a cross slope the carpet stays under the walks and the frontage paved out to the
//!    property line (`roadbed`: a carpet triangle reaches a cell's diagonal past the band
//!    `terrain_cap` holds), and on the uphill side no deeper under them than the gutter's
//!    invert and `UNDER_PAVING_M` (the fit first lowered every vertex of such a triangle,
//!    the ones held under the walk too, and dug pits under it);
//! 6. (`--street-relief`) behind the uphill walk the ground is the measured ground (the survey
//!    and the measured relief where it falls under it), not the inferred cut slope dug under
//!    the survey; with the switch off, no measured relief installed, or no walk on that side
//!    (no retaining face to meet a step), the cut slope as before.
//!
//! One test: the switch is process-wide.

use eo_data::{ElevationGrid, ElevationMeta};
use eo_street::city::Segment;
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

/// Paving over the carpet a steady grade may leave: the crown (`crossSlope` x half), the
/// gutter's depth and `UNDER_PAVING_M`, and a centimetre of f32 slack (game m).
const STEADY_SLACK_M: f64 = 0.01;
/// How far a carpet vertex may stand over the paving before it is ground showing through (m):
/// f32 positions in the drawn mesh.
const POKE_TOL_M: f64 = 0.002;
/// The synthetic carriageway's half width, whole metres (its 10 m width).
const CARRIAGEWAY_REACH: i32 = 4;
/// The synthetic right of way (m): 10 m carriageway, 3 m walks and a 10 m strip to each
/// property line, paved as frontage past the band `terrain_cap` holds (the walk's back edge
/// and a cell, 8 m).
const RIGHT_OF_WAY_M: f64 = 36.0;
/// A steep San Francisco side hill across the street (rise over run).
const CROSS_SLOPE: f64 = 0.20;
/// (6) How far under the survey the cut slope must dig 1 m behind the side hill's walk for the
/// measured ground to be told from it (m): the survey rises 1.8 m over the 9 m from the
/// centreline, the walk's back edge stands about 0.2 m over the datum and the slope 0.47 m over
/// that edge (0.7 m of run at 1V:1.5H): it digs about 1.1 m.
const MEASURED_GAIN_M: f64 = 0.5;
/// (6) The synthetic measured relief west of x = 100 stands this far under the survey (m):
/// less than `MEASURED_GAIN_M`, so the measured ground stands over the cut slope's there.
const MEASURED_UNDER_M: f64 = 0.25;

fn grid(f: impl Fn(f64, f64) -> f64) -> Arc<ElevationGrid> {
    let (origin_x, origin_z, span, cell) = (-128.0, -128.0, 384.0, 8.0);
    let width = (span / cell) as usize;
    let mut lidar = vec![0.0f32; width * width];
    for r in 0..width {
        for c in 0..width {
            lidar[r * width + c] = f(origin_x + (c as f64 + 0.5) * cell, origin_z + (r as f64 + 0.5) * cell) as f32;
        }
    }
    Arc::new(ElevationGrid {
        meta: ElevationMeta { version: "synthetic".into(), origin_x, origin_z, cell_size: cell, width, height: width, nodata: -32768 },
        lidar,
        topobathy: vec![-32768i16; width * width],
        height_scale: 1.0,
    })
}

fn segment(points: Vec<[f64; 2]>, right_of_way: Option<f64>) -> Segment {
    Segment {
        key: Some("s".into()),
        id: "s".into(),
        street_name: "Synthetic".into(),
        street_id: Some("s".into()),
        highway: "residential".into(),
        width: 10.0,
        lanes: Some(2.0),
        oneway: "both".into(),
        sidewalk_w: Some(3.0),
        sidewalk_left: Some(3.0),
        sidewalk_right: Some(3.0),
        points,
        separated: false,
        lane_layout: None,
        parking: [0.0, 0.0],
        cycle: [0.0, 0.0],
        cycle_kerbside: [false, false],
        cycle_buffer: [0.0, 0.0],
        shoulder: [0.0, 0.0],
        median: 0.0,
        street_type: None,
        maxspeed_kmh: Some(40.0),
        maxspeed: "25 mph".into(),
        right_of_way,
        pedestrian_eligible: true,
    }
}

fn world(one_ground: bool, f: impl Fn(f64, f64) -> f64, buildings: Vec<Vec<[f64; 2]>>) -> StreetWorld {
    world_with(one_ground, f, buildings, None)
}

fn world_with(one_ground: bool, f: impl Fn(f64, f64) -> f64, buildings: Vec<Vec<[f64; 2]>>, right_of_way: Option<f64>) -> StreetWorld {
    eo_data::one_ground::set(one_ground);
    let o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    let lift = o.open_ground_lift;
    let city = StreetCity { segments: vec![segment(vec![[0.0, 64.0], [200.0, 64.0]], right_of_way)], intersections: vec![], crossings: vec![], crossing_nodes: vec![], continental: vec![] };
    StreetWorld::build(o, city, Terrain { grid: grid(f), carpet_lift: lift }, BuildingIndex::new(buildings))
}

/// A world of one given segment on the ground `f` (no buildings).
fn world_of(one_ground: bool, f: impl Fn(f64, f64) -> f64, seg: Segment) -> StreetWorld {
    eo_data::one_ground::set(one_ground);
    let o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    let lift = o.open_ground_lift;
    let city = StreetCity { segments: vec![seg], intersections: vec![], crossings: vec![], crossing_nodes: vec![], continental: vec![] };
    StreetWorld::build(o, city, Terrain { grid: grid(f), carpet_lift: lift }, BuildingIndex::new(vec![]))
}

/// Over the carriageway's middle stretch (clear of the run's ends) on a 1 m grid, `reach` m
/// either side of the centreline: the most the carpet stands over the lowest paving, and the
/// most the top paving stands over the carpet.
fn carpet_against_paving(w: &StreetWorld, reach: i32) -> (f64, f64) {
    carpet_against_paving_in(w, -reach, reach)
}

/// `carpet_against_paving` from `lo` to `hi` m off the centreline (north positive).
fn carpet_against_paving_in(w: &StreetWorld, lo: i32, hi: i32) -> (f64, f64) {
    let (over, under, _) = paving_over_carpet(w, lo, hi);
    (over, under)
}

/// `carpet_against_paving_in`, and the most the lowest paving (the walk or frontage, not a
/// bank drawn over it up to the hill) stands over the carpet.
fn paving_over_carpet(w: &StreetWorld, lo: i32, hi: i32) -> (f64, f64, f64) {
    let (mut over, mut under, mut lowest_over) = (f64::MIN, f64::MIN, f64::MIN);
    for xi in 30..170 {
        for dz in lo..=hi {
            let (x, z) = (xi as f64, 64.0 + dz as f64);
            let mut hs = w.paved_heights(x, z);
            if hs.is_empty() {
                continue;
            }
            hs.sort_by(f64::total_cmp);
            let c = w.carpet_y(x, z);
            over = over.max(c - hs[0]);
            under = under.max(hs[hs.len() - 1] - c);
            lowest_over = lowest_over.max(hs[0] - c);
        }
    }
    (over, under, lowest_over)
}

#[test]
fn the_one_ground_stands_the_street_on_the_survey_and_holds_the_carpet_just_under_it() {
    let before = eo_data::one_ground::on();
    eo_street::StreetOptions::publish_street_fill().unwrap();
    let flat = |_: f64, _: f64| 20.0;

    // 1. the datum: the fill goes, the section over it stays
    let (off, on) = (world(false, flat, vec![]), world(true, flat, vec![]));
    let fill = off.o.road_lift - on.o.road_lift;
    let want = off.o.road_lift - off.o.open_ground_lift;
    assert!((fill - want).abs() < 1e-9 && fill > 0.0, "the datum drops by the fill {want}: {fill}");
    assert!(((on.o.footway_lift - on.o.road_lift) - (off.o.footway_lift - off.o.road_lift)).abs() < 1e-9, "the kerb section over the datum is kept");
    let centre = |w: &StreetWorld| w.paved_heights(100.0, 64.0).into_iter().fold(f64::MIN, f64::max);
    assert!((centre(&off) - centre(&on) - fill).abs() < 0.01, "the crown drops by the fill: {} -> {}", centre(&off), centre(&on));

    // 2-3. a steady 10 % grade and a sag: never through the paving; on the grade only the section
    let grade = |x: f64, _: f64| 20.0 + 0.10 * x;
    let w = world(true, grade, vec![]);
    let (over, under) = carpet_against_paving(&w, CARRIAGEWAY_REACH);
    let section = w.o.cross_slope * 5.0 + w.o.gutter_depth + eo_street::ground::UNDER_PAVING_M;
    assert!(over <= POKE_TOL_M, "the carpet rises {over:.3} m through a steady grade's paving");
    assert!(under <= section + STEADY_SLACK_M, "a steady grade digs the carpet {under:.3} m under its paving (the section is {section:.3} m)");
    let sag = |x: f64, _: f64| 20.0 + 0.0012 * (x - 100.0).powi(2);
    let w = world(true, sag, vec![]);
    let (over, _) = carpet_against_paving(&w, CARRIAGEWAY_REACH);
    assert!(over <= POKE_TOL_M, "the carpet rises {over:.3} m through a sag's paving");

    // 4. a house 2 m behind the north walk on ground rising away from the street: the street
    // ground at its wall is held no lower than the walk (the walk's back edge is 8 m out)
    let rising = |_: f64, z: f64| 20.0 + 0.08 * (z - 64.0).max(0.0);
    let house = vec![[90.0, 74.0], [110.0, 74.0], [110.0, 90.0], [90.0, 90.0]];
    let w = world(true, rising, vec![house]);
    let walk = w.paved_heights(100.0, 70.5).into_iter().fold(f64::MIN, f64::max);
    assert!(walk > f64::MIN, "a walk at the house's front");
    let at_wall = w.open_ground_at(100.0, 73.8);
    assert!(at_wall >= walk - 0.02, "the ground at the house's wall {at_wall:.3} stands under the walk {walk:.3}: a moat");

    // 5. a side hill: the walks and the frontage to the property line, uphill and down
    let side_hill = |_: f64, z: f64| 20.0 + CROSS_SLOPE * (z - 64.0);
    let w = world_with(true, side_hill, vec![], Some(RIGHT_OF_WAY_M));
    let line = (RIGHT_OF_WAY_M / 2.0).ceil() as i32;
    let frontage = w.paved_heights(100.0, 64.0 + line as f64 - 0.5);
    assert!(!frontage.is_empty(), "frontage paved out to the uphill property line");
    let (over, _) = carpet_against_paving(&w, line + 1);
    assert!(over <= POKE_TOL_M, "the carpet rises {over:.3} m through a side hill's walk or frontage");
    // (the walk's and frontage's own: under the carriageway the downhill half's open ground
    // is in the carpet's triangles too)
    let (_, _, under) = paving_over_carpet(&w, CARRIAGEWAY_REACH + 2, line + 1);
    let o = &w.o;
    let frontage_top = o.sidewalk_surface_y(0.0, 5.0 + 3.0, 5.0) + o.frontage_lift;
    let deepest = frontage_top + o.gutter_depth + eo_street::ground::UNDER_PAVING_M;
    assert!(under <= deepest + STEADY_SLACK_M, "the uphill walk or frontage stands {under:.3} m over the carpet (at most {deepest:.3}): a pit");

    // 6. (`--street-relief`) the side hill's uphill walk ends 8 m north of the centreline:
    // 1 m past it the cut slope digs under the survey; the measured ground does not. The street
    // ground reads the switch when it is asked (it is set once before any world in eo-app), so
    // every cut-slope value is taken before the switch is turned on.
    let (x, z) = (100.0, 64.0 + 9.0);
    let cut = world(true, side_hill, vec![]);
    // off the survey as the street ground reads it (the grid's f32 heights, not the analytic hill)
    let at = |w: &StreetWorld, x: f64| w.street_ground(x, z) - (w.terrain.grid.ground(x, z) + w.terrain.carpet_lift);
    let walk = |w: &StreetWorld| w.paved_heights(x, 70.5).into_iter().fold(f64::MIN, f64::max);
    let past_band = |w: &StreetWorld| w.street_ground(x, 64.0 + 30.0);
    let dug = cut.street_ground(x, z);
    // the same street with no walk on the uphill side: its carriageway edge 5 m north
    let walkless = || {
        let mut s = segment(vec![[0.0, 64.0], [200.0, 64.0]], None);
        s.sidewalk_left = Some(0.0);
        s
    };
    let bare = |w: &StreetWorld| [w.street_ground(90.0, 64.0 + 6.0), w.street_ground(x, 64.0 + 6.0)];
    let bare_cut = bare(&world_of(true, side_hill, walkless()));
    let (cut_at_x, cut_at_90, cut_walk, cut_past) = (at(&cut, x), at(&cut, 90.0), walk(&cut), past_band(&cut));
    assert!(cut_at_x < -MEASURED_GAIN_M, "the cut slope digs {:.3} m under the survey 1 m behind the walk", -cut_at_x);
    // a measured relief: `MEASURED_UNDER_M` under the survey west of x = 100, none east of it
    let relief: eo_street::ground::MeasuredRelief = Arc::new(|x: f64, _: f64| if x < 100.0 { Some(-MEASURED_UNDER_M) } else { None });
    eo_street::ground::set_measured_relief(relief, "synthetic".into());
    eo_street::ground::set_street_relief(true);
    let measured = world(true, side_hill, vec![]);
    assert!(at(&measured, x).abs() < 1e-9, "no relief measured: the survey, {:.3} off it", at(&measured, x));
    assert!((at(&measured, 90.0) + MEASURED_UNDER_M).abs() < 1e-9, "the measured relief under the survey: {:.3} off it", at(&measured, 90.0));
    assert!(at(&measured, 90.0) > cut_at_90, "the measured ground ({:.3}) stands over the cut slope's ({cut_at_90:.3})", at(&measured, 90.0));
    // no walk on that side: no retaining face to meet a step, so the cut slope stays
    let bare_measured = bare(&world_of(true, side_hill, walkless()));
    assert!(bare_measured.iter().zip(bare_cut).all(|(a, b)| (a - b).abs() < 1e-9), "no walk: the cut slope {bare_cut:?}, not {bare_measured:?}");
    // the walk itself, and the ground past the band, are as before
    assert!((walk(&measured) - cut_walk).abs() < 1e-9, "the walk is where it was");
    assert!((past_band(&measured) - cut_past).abs() < 1e-9, "past the band: the survey, as before");
    // the kill switch: the cut slope as before
    eo_street::ground::set_street_relief(false);
    assert!((world(true, side_hill, vec![]).street_ground(x, z) - dug).abs() < 1e-9, "--no-street-relief: the cut slope");
    // the one ground off: no measured ground, whatever the switch says
    let off_cut = world(false, side_hill, vec![]).street_ground(x, z);
    eo_street::ground::set_street_relief(true);
    let off = world(false, side_hill, vec![]);
    assert!(eo_street::ground::measured_relief().is_none(), "the one ground off: no measured ground");
    assert!((off.street_ground(x, z) - off_cut).abs() < 1e-9, "the one ground off: as before");
    eo_street::ground::set_street_relief(false);

    eo_data::one_ground::set(before);
}
