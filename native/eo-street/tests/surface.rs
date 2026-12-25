//! The drawn street surface itself, on a sample of real tiles (every 20th
//! street tile of the city, about 350): no holes in the paved footprint, no
//! two surfaces fighting in one place, the carriageway on the JS cross
//! section, paint above what it is painted on, and no ground showing through.
//!
//! Probes, per kept span of every run anchored in a sampled tile, at the span's
//! middle: 7 across the carriageway (|u| <= 0.9 half) and the middle of each
//! footway, away from junction mouths and yield spans.
//!
//!   hole       nothing walkable drawn at a probe
//!   fight      two walkable surfaces at one probe between 0.5 mm and 8 mm
//!              apart (closer is one surface's shared edge, farther is a kerb
//!              or a bank, which depth-sorts cleanly at street range)
//!   off        carriageway drawn more than 2 cm off crossSectionY at the probe
//!   ground     the ground carpet above the street at a probe

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

#[test]
fn taraval_shared_mouth_has_one_continuous_carriageway() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| p.map(f64::from)).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));

    let node = w.plan.nodes.iter().find(|n| n.id == "inferred:-5716.560:4801.681").unwrap();
    assert_eq!(node.approaches.len(), 6, "the shared pavement still carries both routes");

    // Consecutive traffic positions on the west side of the junction.
    let heights = [
        [-4585.98959471102, 3839.315204413882],
        [-4586.105707247667, 3839.321504368864],
    ].map(|p| {
        let [x, z] = eo_data::groundscale::plan(p);
        let heights = w.paved_heights(x, z);
        assert_eq!(heights.len(), 1, "overlapping surfaces at {x}, {z}: {heights:?}");
        assert!(w.only_carriageway_at(x, z));
        heights[0]
    });
    assert!((heights[1] - heights[0]).abs() < 0.05, "{heights:?}");
}

#[test]
fn street_surface_is_closed_and_on_its_section() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    // Two Market Street carriageways exchange which one supplies the floor.
    // The independently rounded edges once left a 0.09 mm slit. Sample the
    // actual seam and adjacent representable mesh coordinates on both sides.
    let [x, z] = eo_data::groundscale::plan([-568.730954205614, 876.533983100553]);
    let unit = |v: f64| { let v = v.abs() as f32; f64::from(v.next_up() - v) };
    for i in -2..=2 {
        for j in -2..=2 {
            let (qx, qz) = (x + f64::from(i) * unit(x), z + f64::from(j) * unit(z));
            assert!(w.carriageway_near(qx, qz, w.ground(qx, qz)).is_some(),
                "missing Market Street asphalt at {qx}, {qz}");
        }
    }
    let keys: Vec<_> = w.tile_keys().into_iter().step_by(20).collect();
    let (mut probes, mut holes, mut fights, mut off, mut ground, mut walk_probes, mut walk_holes) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut worst_off = (0.0f64, [0.0, 0.0]);
    let mut hole_at = vec![];
    let mut walk_hole_at: Vec<(String, [f64; 2])> = vec![];
    for k in &keys {
        let refs = w.tiles[k].clone();
        for (ei, i) in refs.spans {
            let (ei, i) = (ei as usize, i as usize);
            let e = &w.plan.entries[ei];
            let g = &w.geoms[ei];
            let (a, b) = (g.stations[i], g.stations[i + 1]);
            let s = (a.s + b.s) / 2.0;
            // Away from the junction mouths (pads and corner returns own them).
            if s < e.s0() + 1.0 || s > e.s1() - 1.0 || e.in_yield_span(s) {
                continue;
            }
            let f = e.frame(s, false);
            let datum = g.datums[i] + (g.datums[i + 1] - g.datums[i]) * 0.5;
            for k in -3..=3 {
                let u = e.half * 0.9 * k as f64 / 3.0;
                let p = f.at(u);
                probes += 1;
                let hs = w.paved_heights(p[0], p[1]);
                if hs.is_empty() {
                    holes += 1;
                    if hole_at.len() < 5 {
                        hole_at.push(p);
                    }
                    continue;
                }
                let mut hs2 = hs.clone();
                hs2.sort_by(|x, y| x.partial_cmp(y).unwrap());
                if hs2.windows(2).any(|q| q[1] - q[0] > 0.0005 && q[1] - q[0] < 0.008) {
                    fights += 1;
                }
                let want = w.o.cross_section_y(datum, u, e.half);
                let best = hs.iter().map(|h| (h - want).abs()).fold(f64::MAX, f64::min);
                if best > 0.02 {
                    off += 1;
                    if best > worst_off.0 {
                        worst_off = (best, p);
                    }
                }
                if w.carpet_y(p[0], p[1]) > hs2[hs2.len() - 1] {
                    ground += 1;
                }
            }
            for (kk, side) in [(0usize, 1.0f64), (1, -1.0)] {
                let walk = e.walks[kk];
                if walk < w.o.min_sidewalk_width || e.walk_yield_spans[kk].iter().any(|sp| s >= sp[0] && s <= sp[1]) {
                    continue;
                }
                let p = f.at(side * (e.half + walk * 0.5));
                walk_probes += 1;
                if w.paved_heights(p[0], p[1]).is_empty() {
                    walk_holes += 1;
                    walk_hole_at.push((format!("{} {} s {s:.1} side {side} walks {:.2?}", e.highway, w.city.segments[e.road].id, e.walks), p));
                }
            }
        }
    }
    println!(
        "{} tiles: carriageway probes {probes}, holes {holes} {hole_at:?}, fights {fights}, off-section {off} (worst {:.3} m at {:?}), ground above street {ground}; footway probes {walk_probes}, holes {walk_holes}",
        keys.len(),
        worst_off.0,
        worst_off.1
    );
    // Bounds are regression guards set just above what this sample measures.
    // Slice 4 (2026-11-13): holes 0 + 0 of 125,286 + 26,714 probes, fights 328
    // (0.26 %: two ribbons of different streets overlapping where no node
    // joins them), ground above the street 512 (0.41 %: an 8 m terrain cell
    // straddling a corridor edge on a cross slope rose over the street).
    // surfaces (2026-11-13): fights 287 (0.23 %; still open: the overlapping
    // ribbons are a plan defect, fewer now that banks stop at another street's
    // paving), ground above the street 125 (0.10 %: the carpet is held half a
    // cell past the corridor, `TERRAIN_CAP_MARGIN_M`; the rest are cells whose
    // far vertex is still uphill of that margin).
    assert!(probes > 50_000);
    assert!(holes * 1000 <= probes, "carriageway holes {holes} of {probes}");
    assert!(walk_holes * 1000 <= walk_probes, "footway holes {walk_holes} of {walk_probes}: {walk_hole_at:?}");
    assert!(fights * 10_000 <= probes * 25, "fighting surfaces {fights} of {probes}");
    assert!(ground * 10_000 <= probes * 12, "ground above the street {ground} of {probes}");
}

/// a verge bank drawn above the street paving it borders (the tan
/// wedge). Every 20th street tile; samples at four points of every bank
/// triangle that has paving (carriageway, kerb top, ramp, footway, frontage)
/// under it. Before (2026-11-13): 21,252 of 91,189 samples over paving by more
/// than 1 cm, 1,924 of them within 2 m of a building. After the bank stops at
/// another street's paving (`bank`'s foot) and the carpet margin: 16,955 of
/// 54,159, 676 near a building; the rest are the steep faces where two streets meet at different
/// levels (a retaining wall in the JS, not ported) and junction pads the
/// corridor query does not see. fix3: where the bank's run meets another
/// street's paving more than one kerb face below the walk edge, a vertical
/// face in the kerb-face concrete closes the step (the JS `retaining` layer)
/// and no bank is drawn there; so is a bank whose run would reach a building
/// (a walk over the lower ground beside a building's base) and one under
/// open ground more than a kerb face above the walk (the retaining edge):
/// 1,239 of 17,712 samples, 3 near a building (the rest: lower paving within
/// one kerb face, which the JS grades to).
#[test]
fn verge_banks_stay_off_the_paving() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    let tri_h = |m: &eo_street::TileMesh, t: usize, x: f64, z: f64| -> Option<f64> {
        let [a, b, c] = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]].map(|i| m.positions[i as usize]);
        let (ax, az, bx, bz, cx, cz) = (a[0] as f64, a[2] as f64, b[0] as f64, b[2] as f64, c[0] as f64, c[2] as f64);
        let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
        if det.abs() < 1e-12 {
            return None;
        }
        let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
        let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
        let wc = 1.0 - wa - wb;
        if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 {
            return None;
        }
        Some(wa * a[1] as f64 + wb * b[1] as f64 + wc * c[1] as f64)
    };
    let (mut samples, mut pokes, mut near_building) = (0usize, 0usize, 0usize);
    for k in w.tile_keys().into_iter().step_by(20) {
        let center = w.cached_mesh(k);
        let around: Vec<_> = (-1..=1).flat_map(|j| (-1..=1).map(move |i| (k.0 + i, k.1 + j))).map(|kk| w.cached_mesh(kk)).collect();
        for (t, layer) in center.layers.iter().enumerate() {
            if *layer != eo_street::Layer::Verge {
                continue;
            }
            let [a, b, c] = [center.indices[3 * t], center.indices[3 * t + 1], center.indices[3 * t + 2]].map(|i| center.positions[i as usize]);
            for (wa, wb) in [(1.0 / 3.0, 1.0 / 3.0), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)] {
                let wc = 1.0 - wa - wb;
                let x = a[0] as f64 * wa + b[0] as f64 * wb + c[0] as f64 * wc;
                let z = a[2] as f64 * wa + b[2] as f64 * wb + c[2] as f64 * wc;
                let vy = a[1] as f64 * wa + b[1] as f64 * wb + c[1] as f64 * wc;
                let mut paved: Option<f64> = None;
                for m in &around {
                    for (u, l2) in m.layers.iter().enumerate() {
                        if matches!(l2, eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop | eo_street::Layer::Ramp | eo_street::Layer::Carriageway) {
                            if let Some(h) = tri_h(m, u, x, z) {
                                paved = Some(paved.map_or(h, |p: f64| p.max(h)));
                            }
                        }
                    }
                }
                let Some(p) = paved else { continue };
                samples += 1;
                if vy > p + 0.01 {
                    pokes += 1;
                    if (0..8).any(|q| {
                        let ang = q as f64 * std::f64::consts::FRAC_PI_4;
                        w.buildings.contains(x + 2.0 * ang.cos(), z + 2.0 * ang.sin())
                    }) {
                        near_building += 1;
                    }
                }
            }
        }
    }
    println!("verge samples over paving {samples}: above it by > 1 cm {pokes}, {near_building} within 2 m of a building");
    assert!(samples > 10_000);
    assert!(pokes <= 1_300, "verge banks over paving: {pokes}"); // was 17,500
    assert!(near_building <= 10, "verge banks over paving beside buildings: {near_building}"); // was 750
}

#[test]
fn streetscape_surface_is_closed_zero_fights_and_populates_semantics() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let mut o = StreetOptions::load().unwrap();
    o.streetscape = true;
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));

    let keys: Vec<_> = w.tile_keys().into_iter().step_by(20).collect();
    let (mut probes, mut holes, mut fights, mut ground, mut walk_probes, mut walk_holes) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut sem_verts = 0usize;
    for k in &keys {
        let m = w.cached_mesh(*k);
        assert_eq!(m.semantics.len(), m.positions.len(), "every vertex must carry VertexSemantics under --streetscape");
        sem_verts += m.semantics.len();
        let refs = w.tiles[k].clone();
        for (ei, i) in refs.spans {
            let (ei, i) = (ei as usize, i as usize);
            let e = &w.plan.entries[ei];
            let g = &w.geoms[ei];
            let (a, b) = (g.stations[i], g.stations[i + 1]);
            let s = (a.s + b.s) / 2.0;
            if s < e.s0() + 1.0 || s > e.s1() - 1.0 || e.in_yield_span(s) {
                continue;
            }
            let f = e.frame(s, false);
            for k in -3..=3 {
                let u = e.half * 0.9 * k as f64 / 3.0;
                let p = f.at(u);
                probes += 1;
                let hs = w.paved_heights(p[0], p[1]);
                if hs.is_empty() {
                    holes += 1;
                    continue;
                }
                let mut hs2 = hs.clone();
                hs2.sort_by(|x, y| x.partial_cmp(y).unwrap());
                if hs2.windows(2).any(|q| q[1] - q[0] > 0.0005 && q[1] - q[0] < 0.008) {
                    if fights < 5 {
                        eprintln!("fight #{fights} at {:?}: {:?}", p, w.paved_layers(p[0], p[1]));
                    }
                    fights += 1;
                }
                if w.carpet_y(p[0], p[1]) > hs2[hs2.len() - 1] {
                    ground += 1;
                }
            }
            for (kk, side) in [(0usize, 1.0f64), (1, -1.0)] {
                let walk = e.walks[kk];
                if walk < w.o.min_sidewalk_width || e.walk_yield_spans[kk].iter().any(|sp| s >= sp[0] && s <= sp[1]) {
                    continue;
                }
                let p = f.at(side * (e.half + walk * 0.5));
                walk_probes += 1;
                if w.paved_heights(p[0], p[1]).is_empty() {
                    walk_holes += 1;
                }
            }
        }
    }
    println!(
        "--streetscape {} tiles: probes {probes}, holes {holes}, fights {fights}, ground {ground}; walk probes {walk_probes}, walk holes {walk_holes}; semantic verts {sem_verts}",
        keys.len()
    );
    assert!(probes > 50_000);
    assert!(sem_verts > 100_000);
    assert_eq!(fights, 0, "--streetscape must have 0 fighting surfaces");
    assert!(holes * 1000 <= probes, "carriageway holes {holes} of {probes}");
    assert!(walk_holes * 1000 <= walk_probes, "footway holes {walk_holes} of {walk_probes}");
    assert!(ground * 10_000 <= probes * 12, "ground above the street {ground} of {probes}");
}

#[test]
fn streetscape_verge_banks_stay_off_the_paving_zero_pokes() {
    // the banks are opt-in and the switch is process-wide: on for this world only
    struct Banks(bool);
    impl Drop for Banks {
        fn drop(&mut self) {
            eo_street::options::set_streetscape_verge_banks(self.0);
        }
    }
    let _banks = Banks(eo_street::options::streetscape_verge_banks());
    eo_street::options::set_streetscape_verge_banks(true);
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let mut o = StreetOptions::load().unwrap();
    o.streetscape = true;
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    let tri_h = |m: &eo_street::TileMesh, t: usize, x: f64, z: f64| -> Option<f64> {
        let [a, b, c] = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]].map(|i| m.positions[i as usize]);
        let (ax, az, bx, bz, cx, cz) = (a[0] as f64, a[2] as f64, b[0] as f64, b[2] as f64, c[0] as f64, c[2] as f64);
        let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
        if det.abs() < 1e-12 {
            return None;
        }
        let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
        let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
        let wc = 1.0 - wa - wb;
        if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 {
            return None;
        }
        Some(wa * a[1] as f64 + wb * b[1] as f64 + wc * c[1] as f64)
    };
    let (mut samples, mut pokes, mut near_building) = (0usize, 0usize, 0usize);
    for k in w.tile_keys().into_iter().step_by(20) {
        let center = w.cached_mesh(k);
        let around: Vec<_> = (-1..=1).flat_map(|j| (-1..=1).map(move |i| (k.0 + i, k.1 + j))).map(|kk| w.cached_mesh(kk)).collect();
        for (t, layer) in center.layers.iter().enumerate() {
            if *layer != eo_street::Layer::Verge {
                continue;
            }
            let [a, b, c] = [center.indices[3 * t], center.indices[3 * t + 1], center.indices[3 * t + 2]].map(|i| center.positions[i as usize]);
            for (wa, wb) in [(1.0 / 3.0, 1.0 / 3.0), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)] {
                let wc = 1.0 - wa - wb;
                let x = a[0] as f64 * wa + b[0] as f64 * wb + c[0] as f64 * wc;
                let z = a[2] as f64 * wa + b[2] as f64 * wb + c[2] as f64 * wc;
                let vy = a[1] as f64 * wa + b[1] as f64 * wb + c[1] as f64 * wc;
                let mut paved: Option<f64> = None;
                for m in &around {
                    for (u, l2) in m.layers.iter().enumerate() {
                        if matches!(l2, eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop | eo_street::Layer::Ramp | eo_street::Layer::Carriageway) {
                            if let Some(h) = tri_h(m, u, x, z) {
                                paved = Some(paved.map_or(h, |p: f64| p.max(h)));
                            }
                        }
                    }
                }
                let Some(p) = paved else { continue };
                samples += 1;
                if vy > p + 0.01 {
                    pokes += 1;
                    if (0..8).any(|q| {
                        let ang = q as f64 * std::f64::consts::FRAC_PI_4;
                        w.buildings.contains(x + 2.0 * ang.cos(), z + 2.0 * ang.sin())
                    }) {
                        near_building += 1;
                    }
                }
            }
        }
    }
    // the drawn-paving stop (`--streetscape-apron-ownership`) keeps the banks off the paving in
    // plan, so few of their points have paving under them (1068 of this sample's; 25813 with it
    // off): the sample is held to the banks it checks, not to that overlap
    let banks: usize = w.tile_keys().into_iter().step_by(20).map(|k| w.cached_mesh(k).layers.iter().filter(|l| **l == eo_street::Layer::Verge).count()).sum();
    println!("--streetscape verge samples over paving {samples} of {banks} bank triangles: above it by > 1 cm {pokes}, {near_building} within 2 m of a building");
    assert!(banks > 10_000, "the sample must hold verge banks to check ({banks} triangles)");
    assert_eq!(pokes, 0, "--streetscape must have 0 verge banks poking over paving");
    assert_eq!(near_building, 0, "--streetscape must have 0 verge banks over paving beside buildings");
}

#[test]
fn streetscape_citywide_edge_cases_solve_cleanly_with_signals_and_zero_pokes() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let mut o = StreetOptions::load().unwrap();
    o.streetscape = true;
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));

    // 1. Long straight segments crossing a tile with both endpoints outside the 32 m halo
    //    must still produce a solved `StreetscapeWorld` (was 461 `None` tiles citywide). The
    //    tiles are found in the data (every ground run's segment that crosses a tile with both
    //    ends past its halo), not named: named tiles move off their streets when the ground
    //    plan's scale changes (the four first named here were in the bay at 1:1).
    let crossed = long_segment_tiles(&w);
    println!("tiles crossed by a segment with both ends past the {INGEST_HALO_M} m halo: {}", crossed.len());
    assert!(!crossed.is_empty(), "the city has no segment crossing a tile with both ends past its halo");
    for k in crossed.iter().step_by((crossed.len() / LONG_SEGMENT_TILES).max(1)).take(LONG_SEGMENT_TILES).copied() {
        let sw = w.streetscape_tile(k).unwrap_or_else(|| panic!("tile {k:?} must solve via segment-AABB ingest"));
        let rep = eo_streetscape::validate::validate_world(&sw);
        assert!(rep.is_zero_error(), "tile {k:?} failed validation: {rep:?}");
    }

    // 2. Signalized downtown tiles must populate synchronized signal plans with 0 contradictions.
    let market_entry = w
        .plan
        .entries
        .iter()
        .find(|e| w.city.segments[e.road].street_name == "Market Street" && e.length > 40.0)
        .expect("Market Street entry");
    let mid = market_entry.frame(market_entry.length * 0.5, false).at(0.0);
    let mk = eo_street::tile_key(mid[0], mid[1]);
    let mut sig_plans = 0usize;
    for dj in -1..=1 {
        for di in -1..=1 {
            if let Some(sw) = w.streetscape_tile((mk.0 + di, mk.1 + dj)) {
                let rep = eo_streetscape::validate::validate_world(&sw);
                assert!(rep.is_zero_error(), "downtown tile failed validation: {rep:?}");
                sig_plans += sw.contract.signal_plans.len();
            }
        }
    }
    assert!(sig_plans > 0, "expected real SF signal plans around Market Street tile {mk:?}");

    // 3. Steep hillside tile (-45, -29) where exterior & block sidewalks meet must have 0 unwelded seams.
    let hk = site((-45, -29));
    let hillside = w.streetscape_tile(hk).unwrap_or_else(|| panic!("hillside tile {hk:?} must solve"));
    let hrep = eo_streetscape::validate::validate_world(&hillside);
    assert_eq!(hrep.unwelded_seams, 0, "hillside tile {hk:?} had unwelded seams: {:?}", hrep.defects);
    assert!(hrep.is_zero_error(), "hillside tile {hk:?} had errors: {hrep:?}");

    // 4. Former citywide fighting-surface edge tiles (folded quads, multi-sheet stacks, verge fights)
    //    must hold 0 fights under exact 2D clip + verge anti-fight.
    for k in [(34, 56), (-79, 11), (-49, 62), (-46, 68), (-45, 45), (23, -9)].map(site) {
        let Some(refs) = w.tiles.get(&k).cloned() else { panic!("former fight tile {k:?} holds no street") };
        for (ei, i) in refs.spans {
            let (ei, i) = (ei as usize, i as usize);
            let e = &w.plan.entries[ei];
            let g = &w.geoms[ei];
            let s = (g.stations[i].s + g.stations[i + 1].s) / 2.0;
            if s < e.s0() + 1.0 || s > e.s1() - 1.0 || e.in_yield_span(s) {
                continue;
            }
            let f = e.frame(s, false);
            for kk in -3..=3 {
                let p = f.at(e.half * 0.9 * kk as f64 / 3.0);
                let mut hs = w.paved_heights(p[0], p[1]);
                hs.sort_by(|x, y| x.partial_cmp(y).unwrap());
                assert!(
                    !hs.windows(2).any(|q| q[1] - q[0] > 0.0005 && q[1] - q[0] < 0.008),
                    "tile {k:?} fight at {:?}: {:?}",
                    p,
                    w.paved_layers(p[0], p[1])
                );
            }
        }
    }

    // 5. Former single citywide verge-poke tile (27, 44) must hold 0 pokes > 1 cm over paving.
    let vk = site((27, 44));
    let center = w.cached_mesh(vk);
    let around: Vec<_> = (-1..=1)
        .flat_map(|j| (-1..=1).map(move |i| (vk.0 + i, vk.1 + j)))
        .map(|kk| w.cached_mesh(kk))
        .collect();
    let tri_h = |m: &eo_street::TileMesh, t: usize, x: f64, z: f64| -> Option<f64> {
        let [a, b, c] = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]].map(|i| m.positions[i as usize]);
        let (ax, az, bx, bz, cx, cz) = (a[0] as f64, a[2] as f64, b[0] as f64, b[2] as f64, c[0] as f64, c[2] as f64);
        let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
        if det.abs() < 1e-12 { return None; }
        let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
        let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
        let wc = 1.0 - wa - wb;
        if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 { return None; }
        Some(wa * a[1] as f64 + wb * b[1] as f64 + wc * c[1] as f64)
    };
    for (t, layer) in center.layers.iter().enumerate() {
        if *layer != eo_street::Layer::Verge { continue; }
        let [a, b, c] = [center.indices[3 * t], center.indices[3 * t + 1], center.indices[3 * t + 2]].map(|i| center.positions[i as usize]);
        for (wa, wb) in [(1.0 / 3.0, 1.0 / 3.0), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)] {
            let wc = 1.0 - wa - wb;
            let x = a[0] as f64 * wa + b[0] as f64 * wb + c[0] as f64 * wc;
            let z = a[2] as f64 * wa + b[2] as f64 * wb + c[2] as f64 * wc;
            let vy = a[1] as f64 * wa + b[1] as f64 * wb + c[1] as f64 * wc;
            let mut paved: Option<f64> = None;
            for m in &around {
                for (u, l2) in m.layers.iter().enumerate() {
                    if matches!(l2, eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop | eo_street::Layer::Ramp | eo_street::Layer::Carriageway) {
                        if let Some(h) = tri_h(m, u, x, z) {
                            paved = Some(paved.map_or(h, |p: f64| p.max(h)));
                        }
                    }
                }
            }
            if let Some(p) = paved {
                assert!(vy <= p + 0.01, "tile {vk:?} verge poke at ({x:.1}, {z:.1}): {vy:.3} > {p:.3}");
            }
        }
    }
}

/// The ground-plan scale the edge-case test's named sites were picked at (2026-11-29, under
/// the 1.25 ground-plan deviation withdrawn on 2026-12-03 for a true 1:1 city).
const SITES_PICKED_AT_SCALE: f64 = 1.25;
/// The halo past a tile the segment-AABB ingest case asks both segment ends to lie, metres
/// (the case's own figure).
const INGEST_HALO_M: f64 = 32.0;
/// How many of the tiles a long segment crosses the ingest case solves (spread over the list).
const LONG_SEGMENT_TILES: usize = 6;
/// Step along a segment when listing the tiles it crosses, metres (well under a tile).
const SEGMENT_WALK_M: f64 = 4.0;

/// A site named on the scale it was picked at: the tile holding that tile's centre on
/// today's ground plan, so the case keeps looking at the same place.
fn site(k: (i32, i32)) -> (i32, i32) {
    let f = eo_data::groundscale::scale() / SITES_PICKED_AT_SCALE;
    let at = |i: i32| (i as f64 + 0.5) * eo_street::STREET_TILE_M * f;
    eo_street::tile_key(at(k.0), at(k.1))
}

/// Every street tile a ground run's straight segment crosses with both of its ends past the
/// tile's `INGEST_HALO_M` halo (sorted): the tiles a point-in-halo ingest would miss.
fn long_segment_tiles(w: &StreetWorld) -> Vec<(i32, i32)> {
    let mut out = std::collections::BTreeSet::new();
    for e in &w.plan.entries {
        if e.structure_leg.is_some() {
            continue;
        }
        for ab in e.points.windows(2) {
            let (a, b) = (ab[0], ab[1]);
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            if len < eo_street::STREET_TILE_M {
                continue;
            }
            let n = (len / SEGMENT_WALK_M).ceil() as usize;
            for i in 0..=n {
                let t = i as f64 / n as f64;
                let k = eo_street::tile_key(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
                if !w.tiles.contains_key(&k) {
                    continue;
                }
                let (x0, z0) = (k.0 as f64 * eo_street::STREET_TILE_M - INGEST_HALO_M, k.1 as f64 * eo_street::STREET_TILE_M - INGEST_HALO_M);
                let span = eo_street::STREET_TILE_M + 2.0 * INGEST_HALO_M;
                let inside = |p: [f64; 2]| p[0] >= x0 && p[0] <= x0 + span && p[1] >= z0 && p[1] <= z0 + span;
                if !inside(a) && !inside(b) {
                    out.insert(k);
                }
            }
        }
    }
    out.into_iter().collect()
}
