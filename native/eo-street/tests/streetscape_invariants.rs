//! The global street creator's invariants (`--streetscape`), on a sample of
//! street tiles chosen by their key's hash (`street_scan::sample_keys`, about
//! one tile in `STEP`). No site and no coordinate: each rule holds for any
//! city's tiles, so any sample must keep it. (Release build: under a minute
//! each, most of it the citywide topology and the tiles' solves.)
//!
//! Two kinds of check:
//!
//! - Rules the creator keeps by construction:
//!   * no kerb face standing taller than `KERB_FACE_MAX_CURBS` kerbs (a taller
//!     level change is a retaining wall, drawn as one, never a bare kerb face
//!     between two road levels), but for the one level seam the sample still
//!     holds (`KERB_FACE_TALL_LIMIT`);
//!   * no ground poking through the paving, and no stacked paving.
//! - The scorecard's rates (examples/street_scan.rs, per km2 of the sample's
//!   paving), held where the creator now stands: walk and road cross fall
//!   past the standards, seam steps with no kerb face, paving floating more
//!   than 3 m over the drawn ground, stacked and coplanar paving. These are
//!   not zero yet: lower a limit when the creator gets better, never raise one
//!   to pass.

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

#[path = "../examples/street_scan.rs"]
#[allow(dead_code)]
mod street_scan;

/// About one street tile in this many, by key hash.
const STEP: usize = 1024;

/// A kerb face may stand at most this many kerb heights (`curbFaceHeight`)
/// tall: a deeper drop is a retaining wall's (`SurfaceKind::RetainingWall`).
const KERB_FACE_MAX_CURBS: f64 = 3.0;

/// Kerb face triangles taller than that the sample still holds, measured
/// 2026-12-09 with the creator's fixes on and off alike: one, a 2.19 m face
/// on an 88 m kerb edge at a level seam, where eo-streetscape's ground kerb
/// (mesh.rs, `seam_clipped`) blends its foot down to the host road's gutter
/// and keeps its top a kerb over its own (tile (-3, 59)). Lower it to zero
/// when the seam's kerb is fixed; never raise it.
const KERB_FACE_TALL_LIMIT: usize = 1;

/// Two corners of a kerb face triangle stand one over the other when they lie
/// this close in plan, metres (the face's vertical edge).
const FACE_PLAN_TOL_M: f64 = 0.02;

/// The drawn ground may stand over the paving by at most this before it
/// counts as poking through (the scorecard's threshold), metres.
const POKE_M: f64 = 0.05;

/// (measure, limit): m2 or m per km2 of the sample's paving. Measured
/// 2026-12-09 on this sample with the creator's fixes on (level sections,
/// closed kerbs, apron ownership with the drawn-paving stop, verge banks,
/// the pad's cap hull): tilted walk 65332.9, tilted road 59207.3, seam steps
/// 1762.4, floating 36098.1, stacked 0.0, coplanar 130.3; each limit is that
/// value and a tenth more (stacked held at zero). With the fixes switched
/// off the sample measured: tilted walk 200694.5, tilted road 98697.0, seam
/// steps 12969.5, floating 57817.8, stacked 452.9, coplanar 647.0.
const LIMITS: &[(&str, f64)] = &[
    ("tilted walk m2/km2", 71866.2),
    ("tilted road m2/km2", 65128.0),
    ("seam steps m/km2", 1938.6),
    ("floating over 3 m m2/km2", 39707.9),
    ("stacked paving m2/km2", 0.0),
    ("coplanar overlap m2/km2", 143.3),
];

/// The street world `--streetscape` draws (the global creator's near level),
/// its citywide topology built with the city's buildings as eo-app does.
fn creator_world() -> (StreetWorld, Vec<(i32, i32)>) {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let mut o = StreetOptions::load().unwrap();
    o.streetscape = true;
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    w.prebuild_streetscape_topology(Some(&city));
    let keys = street_scan::sample_keys(&w.tile_keys(), STEP);
    (w, keys)
}

#[test]
fn the_global_creator_draws_no_kerb_face_taller_than_a_kerb() {
    let (w, keys) = creator_world();
    let max_h = KERB_FACE_MAX_CURBS * w.o.curb_face_height;
    let (mut faces, mut tall) = (0usize, vec![]);
    for &k in &keys {
        let m = w.cached_mesh(k);
        for (t, layer) in m.layers.iter().enumerate() {
            if *layer != Layer::CurbFace {
                continue;
            }
            let ix = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]].map(|i| i as usize);
            let kind = m.semantics.get(ix[0]).map(|s| s.surface_kind);
            if kind != Some(eo_streetscape::SurfaceKind::CurbFace as u8) {
                continue;
            }
            faces += 1;
            // the face's height where it stands: between two corners one over the other (a
            // face running down a street's grade spans that grade along it, not up it)
            let v = ix.map(|i| m.positions[i].map(f64::from));
            let h = [(0, 1), (1, 2), (2, 0)]
                .into_iter()
                .filter(|&(a, b)| (v[a][0] - v[b][0]).hypot(v[a][2] - v[b][2]) < FACE_PLAN_TOL_M)
                .map(|(a, b)| (v[a][1] - v[b][1]).abs())
                .fold(0.0, f64::max);
            if h > max_h {
                let r = |q: [f64; 3]| q.map(|c| (c * 100.0).round() / 100.0);
                tall.push(format!("{h:.2} m tile {k:?} corners {:?} {:?} {:?}", r(v[0]), r(v[1]), r(v[2])));
            }
        }
    }
    println!("sample: {} tiles (1 in {STEP} by key hash), {faces} kerb face triangles, {} taller than {max_h:.3} m", keys.len(), tall.len());
    assert!(faces > 100, "the sample must hold kerb faces to check ({faces})");
    assert!(
        tall.len() <= KERB_FACE_TALL_LIMIT,
        "kerb faces taller than {KERB_FACE_MAX_CURBS} kerbs (a wall's drop drawn as a bare kerb face), {} over the limit {KERB_FACE_TALL_LIMIT}:\n{}",
        tall.len(),
        tall.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn the_global_creator_keeps_its_scorecard_on_sampled_tiles() {
    // the limits were measured with the pad's cap hull and the verge banks on, opt-in since
    // S16, and the switches are process-wide: on for this world only
    struct Fixes([bool; 2]);
    impl Drop for Fixes {
        fn drop(&mut self) {
            eo_street::options::set_pad_cap_hull(self.0[0]);
            eo_street::options::set_streetscape_verge_banks(self.0[1]);
        }
    }
    let _fixes = Fixes([eo_street::options::pad_cap_hull(), eo_street::options::streetscape_verge_banks()]);
    eo_street::options::set_pad_cap_hull(true);
    eo_street::options::set_streetscape_verge_banks(true);
    let (w, keys) = creator_world();
    let c = street_scan::measure(&w, &keys, true);
    let t = &c.t;
    let km2 = t.paving_m2 / 1e6;
    println!("sample: {} tiles (1 in {STEP} by key hash), {km2:.3} km2 of paving", c.tiles);
    assert!(km2 > 0.01, "the sample must hold paving to measure ({km2} km2)");
    println!("  {:28} {:10.1}   limit {:10.1}", "ground poking m2/km2", t.poking_m2 / km2, 0.0);
    let measured = [
        t.tilt_walk_m2 / km2,
        t.tilt_road_m2 / km2,
        t.seam_step_m / km2,
        t.floating3_m2 / km2,
        t.stack_m2 / km2,
        t.coplanar_m2 / km2,
    ];
    let mut over = vec![];
    if t.poking_m2 > 0.0 {
        over.push(format!("ground poking through the paving (more than {POKE_M} m over it): {:.1} m2", t.poking_m2));
    }
    for (&(name, limit), &v) in LIMITS.iter().zip(&measured) {
        println!("  {name:28} {v:10.1}   limit {limit:10.1}");
        if !(v <= limit) {
            over.push(format!("{name}: {v:.1} over its limit {limit:.1}"));
        }
    }
    assert!(over.is_empty(), "the global street creator broke an invariant (scorecard: EO_SCAN_STEP={STEP} cargo run --release -p eo-street --example street_scan -- --streetscape hits.csv):\n{}", over.join("\n"));
}
