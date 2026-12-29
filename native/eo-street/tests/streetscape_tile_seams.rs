//! Multi-tile `--streetscape` seam & whole-map Phase I/II wiring integration tests.
//!
//! Verifies across real San Francisco district tile pairs (Market/Van Ness `(-1,2)/(0,2)`,
//! Octavia Blvd, Rincon I-80, Castro, Presidio, Taraval, Bayshore):
//! 1. Phase I `CityStreetTopology` + Phase II `build_tile_from_topology` produce `0` halo
//!    corridor ID mismatches across every adjacent 128 m tile border.
//! 2. Weld-preserving native `TileMesh` conversion (with destructive `run_local_paved_antifight`
//!    removed on native overlap-free meshes) holds `|y_A - y_B| <= 5 mm` across borders.
//! 3. Phase I planar `corridor_enclosed_sides` prevents block-vs-exterior walk width jumps.
//! 4. 2x2 128 m tiles forming a 256 m `eo-sim` cell stitch 100% of cross-tile `TurnArc`s
//!    cleanly and preserve all traffic-law contract fields.
//! 5. Surface parking lots render cleanly under `--streetscape` instead of disappearing.
//! 6. Granular kill switches (`--streetscape` opt-in default false, `auto_merge_gaps`,
//!    `procedural_signs`, `streetscape_traffic_laws`) toggle cleanly.

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, STREET_TILE_M, StreetCity, StreetOptions, StreetWorld, Terrain, TileMesh};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

fn build_real_sf_streetscape_world() -> StreetWorld {
    build_real_sf_streetscape_world_opts(false)
}

fn build_real_sf_streetscape_world_opts(real_paving: bool) -> StreetWorld {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let mut o = StreetOptions::load().unwrap();
    assert!(!o.streetscape, "--streetscape MUST remain opt-in (false) by default");
    assert!(o.auto_merge_gaps, "auto_merge_gaps defaults true under --streetscape");
    assert!(o.procedural_signs, "procedural_signs defaults true under --streetscape");
    assert!(
        o.streetscape_traffic_laws,
        "streetscape_traffic_laws defaults true under --streetscape"
    );
    o.streetscape = true;
    o.real_paving = real_paving;
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let w = StreetWorld::build(
        o,
        StreetCity::load().unwrap(),
        Terrain { grid: Arc::new(elev), carpet_lift: lift },
        BuildingIndex::new(rings),
    );
    w.prebuild_streetscape_topology(Some(&city));
    w
}

fn tri_height_at(m: &TileMesh, t: usize, x: f64, z: f64) -> Option<f64> {
    let [a, b, c] = [
        m.indices[3 * t],
        m.indices[3 * t + 1],
        m.indices[3 * t + 2],
    ]
    .map(|i| m.positions[i as usize]);
    let (ax, az) = (a[0] as f64, a[2] as f64);
    let (bx, bz) = (b[0] as f64, b[2] as f64);
    let (cx, cz) = (c[0] as f64, c[2] as f64);
    let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if det.abs() < 1e-12 {
        return None;
    }
    let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
    let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
    let wc = 1.0 - wa - wb;
    if wa < -1e-5 || wb < -1e-5 || wc < -1e-5 {
        return None;
    }
    Some(wa * a[1] as f64 + wb * b[1] as f64 + wc * c[1] as f64)
}

/// Highest paved hard-surface `(layer, y)` in `m` at `(x, z)` (excluding sloped `Verge`,
/// `CurbFace`, `Marking`, and `Ground`).
fn hard_surface_at(m: &TileMesh, x: f64, z: f64) -> Option<(Layer, f64)> {
    let mut best: Option<(Layer, f64)> = None;
    for (t, &layer) in m.layers.iter().enumerate() {
        if !matches!(layer, Layer::Carriageway | Layer::Sidewalk | Layer::Ramp | Layer::CurbTop) {
            continue;
        }
        if let Some(h) = tri_height_at(m, t, x, z) {
            if best.is_none_or(|(_, cur)| h > cur) {
                best = Some((layer, h));
            }
        }
    }
    best
}

fn street_tile_pair(w: &StreetWorld, street_substr: &str) -> Option<((i32, i32), (i32, i32))> {
    // Pick an adjacent pair of tiles both traversed by a street matching `street_substr`.
    let mut tiles = HashSet::new();
    for e in &w.plan.entries {
        if e.structure_leg.is_some() || e.points.len() < 2 {
            continue;
        }
        let name = &w.city.segments[e.road].street_name;
        if name.contains(street_substr) {
            for p in &e.points {
                tiles.insert(eo_street::tile_key(p[0], p[1]));
            }
        }
    }
    let mut sorted: Vec<(i32, i32)> = tiles.into_iter().collect();
    sorted.sort();
    for &k in &sorted {
        if sorted.contains(&(k.0 + 1, k.1)) {
            return Some((k, (k.0 + 1, k.1)));
        }
        if sorted.contains(&(k.0, k.1 + 1)) {
            return Some((k, (k.0, k.1 + 1)));
        }
    }
    None
}

#[test]
fn streetscape_multi_tile_sf_seams_ids_and_turn_arcs_are_seamless() {
    let w = build_real_sf_streetscape_world();
    let (topo, _src) = w
        .streetscape_topology()
        .expect("real SF --streetscape world must build Phase I CityStreetTopology");
    assert!(
        topo.network.corridors.len() > 20_000,
        "expected citywide Phase I SF corridors, got {}",
        topo.network.corridors.len()
    );
    assert!(
        !topo.handoff.corridors.is_empty(),
        "expected Phase I StructuresHandoff corridors"
    );

    // Build district tile pairs covering Market/Van Ness (-1,2)/(0,2) plus Octavia, Rincon I-80,
    // Castro, Presidio, Taraval, and Bayshore.
    let mut pairs: Vec<(&str, (i32, i32), (i32, i32))> = vec![
        ("Market/Van Ness", (-1, 2), (0, 2)),
    ];
    for (label, needle) in [
        ("Octavia", "Octavia"),
        ("Rincon I-80", "Fremont"),
        ("Castro", "Castro"),
        ("Presidio", "Presidio"),
        ("Taraval", "Taraval"),
        ("Bayshore", "Bayshore"),
    ] {
        if let Some((ka, kb)) = street_tile_pair(&w, needle) {
            pairs.push((label, ka, kb));
        }
    }
    assert!(
        pairs.len() >= 7,
        "expected all 7 SF district tile pairs, found {}",
        pairs.len()
    );

    let mut total_matched_samples = 0usize;
    let mut border_steps_gt_5mm = 0usize;
    let mut max_step_mm = 0.0_f64;
    let mut halo_id_mismatches = 0usize;
    let mut block_vs_ext_jumps = 0usize;

    for (label, ka, kb) in &pairs {
        let swa = w
            .streetscape_tile(*ka)
            .unwrap_or_else(|| panic!("{label}: tile {ka:?} must solve"));
        let swb = w
            .streetscape_tile(*kb)
            .unwrap_or_else(|| panic!("{label}: tile {kb:?} must solve"));

        // 1. Halo corridor ID invariance: corridors with identical canonical (source_way_ids,
        //    quantized endpoints + midpoint) across adjacent tiles MUST carry identical `corridor.id`!
        let corr_sig = |c: &eo_streetscape::network::Corridor| {
            let mut ways = c.source_way_ids.clone();
            ways.sort();
            let p0 = c.points.first().copied().unwrap_or([0.0, 0.0]);
            let p1 = c.points.last().copied().unwrap_or([0.0, 0.0]);
            let pm = c.points[c.points.len() / 2];
            let q = |p: [f64; 2]| ((p[0] * 10.0).round() as i64, (p[1] * 10.0).round() as i64);
            let mut ends = [q(p0), q(p1)];
            ends.sort();
            (c.level_id, ways, ends, q(pm))
        };
        let mut a_ids: HashMap<_, u64> = HashMap::new();
        for c in &swa.network.corridors {
            a_ids.insert(corr_sig(c), c.id);
        }
        for c in &swb.network.corridors {
            if let Some(&aid) = a_ids.get(&corr_sig(c)) {
                if aid != c.id {
                    halo_id_mismatches += 1;
                }
            }
        }

        // 2. Border mesh vertex weld (`|y_A - y_B| <= 5 mm`) & block-vs-exterior walk continuity.
        let ma = w.tile_mesh(*ka);
        let mb = w.tile_mesh(*kb);

        let vertical_seam = kb.0 == ka.0 + 1 && kb.1 == ka.1;
        let horizontal_seam = kb.1 == ka.1 + 1 && kb.0 == ka.0;
        assert!(vertical_seam || horizontal_seam, "{label}: {ka:?}/{kb:?} must be adjacent");

        // Sample every 1.0 m along the shared 128 m border at ±0.08 m on each side.
        for step in 1..128 {
            let (pa, pb) = if vertical_seam {
                let bx = kb.0 as f64 * STREET_TILE_M;
                let bz = ka.1 as f64 * STREET_TILE_M + step as f64;
                ([bx - 0.08, bz], [bx + 0.08, bz])
            } else {
                let bx = ka.0 as f64 * STREET_TILE_M + step as f64;
                let bz = kb.1 as f64 * STREET_TILE_M;
                ([bx, bz - 0.08], [bx, bz + 0.08])
            };
            let ha = hard_surface_at(&ma, pa[0], pa[1]);
            let hb = hard_surface_at(&mb, pb[0], pb[1]);
            if let (Some((la, ya)), Some((lb, yb))) = (ha, hb) {
                if la == lb && matches!(la, Layer::Carriageway | Layer::Sidewalk | Layer::Ramp) {
                    total_matched_samples += 1;
                    // Probe directly ON the shared 128 m tile border `[bx, bz]` on BOTH tiles
                    // (`tri_height_at` includes exact boundary edges with `1e-5` barycentric slack)
                    // so narrow earcut triangles' cross-slope never creates false off-seam deltas!
                    let seam_p = if vertical_seam {
                        [kb.0 as f64 * STREET_TILE_M, ka.1 as f64 * STREET_TILE_M + step as f64]
                    } else {
                        [ka.0 as f64 * STREET_TILE_M + step as f64, kb.1 as f64 * STREET_TILE_M]
                    };
                    if let (Some((la0, ya0)), Some((lb0, yb0))) = (
                        hard_surface_at(&ma, seam_p[0], seam_p[1]),
                        hard_surface_at(&mb, seam_p[0], seam_p[1]),
                    ) {
                        if la0 == lb0 {
                            let dy = (ya0 - yb0).abs();
                            max_step_mm = max_step_mm.max(dy * 1000.0);
                            if dy > 0.005 {
                                border_steps_gt_5mm += 1;
                                // Print raw SurfaceKind + triangle vertices on seam step.
                                let diag = |m: &TileMesh, qx: f64, qz: f64| -> String {
                                    let mut hits = Vec::new();
                                    for (t, &l) in m.layers.iter().enumerate() {
                                        if !matches!(l, Layer::Carriageway | Layer::Sidewalk | Layer::Ramp | Layer::CurbTop) {
                                            continue;
                                        }
                                        if let Some(h) = tri_height_at(m, t, qx, qz) {
                                            let [i0, i1, i2] = [m.indices[3 * t] as usize, m.indices[3 * t + 1] as usize, m.indices[3 * t + 2] as usize];
                                            let [p0, p1, p2] = [m.positions[i0], m.positions[i1], m.positions[i2]];
                                            let sk = m.semantics.get(i0).map(|s| s.surface_kind).unwrap_or(255);
                                            let fl = m.semantics.get(i0).map(|s| s.flags).unwrap_or(0);
                                            hits.push(format!("{l:?}(sk={sk},fl={fl:#x},y={h:.4},v=[({:.2},{:.4},{:.2}),({:.2},{:.4},{:.2}),({:.2},{:.4},{:.2})])", p0[0],p0[1],p0[2], p1[0],p1[1],p1[2], p2[0],p2[1],p2[2]));
                                        }
                                    }
                                    hits.join(";")
                                };
                                if border_steps_gt_5mm <= 6 {
                                    eprintln!(
                                        "SEAM STEP {label} {ka:?}/{kb:?} layer={la0:?} at ({:.2},{:.2}): yA={ya0:.4} yB={yb0:.4} dy={:.1} mm\n  A={}\n  B={}",
                                        seam_p[0],
                                        seam_p[1],
                                        dy * 1000.0,
                                        diag(&ma, seam_p[0], seam_p[1]),
                                        diag(&mb, seam_p[0], seam_p[1]),
                                    );
                                }
                            }
                        }
                    }
                    let _ = (ya, yb);
                }
            } else if matches!(ha, Some((Layer::Sidewalk, _))) ^ matches!(hb, Some((Layer::Sidewalk, _))) {
                // One side is Sidewalk at ±0.08 m while the other side is empty: verify at
                // ±0.002 m on the exact seam line whether a sidewalk abruptly terminates at the
                // tile boundary (block-vs-exterior asymmetry!). Only flag if the sidewalk runs
                // perpendicular to the border (present 1.0 m deeper inside the covered tile).
                let (sa, sb, deep_a, deep_b) = if vertical_seam {
                    let bx = kb.0 as f64 * STREET_TILE_M;
                    let bz = ka.1 as f64 * STREET_TILE_M + step as f64;
                    ([bx - 0.002, bz], [bx + 0.002, bz], [bx - 1.0, bz], [bx + 1.0, bz])
                } else {
                    let bx = ka.0 as f64 * STREET_TILE_M + step as f64;
                    let bz = kb.1 as f64 * STREET_TILE_M;
                    ([bx, bz - 0.002], [bx, bz + 0.002], [bx, bz - 1.0], [bx, bz + 1.0])
                };
                let sa_sw = matches!(hard_surface_at(&ma, sa[0], sa[1]), Some((Layer::Sidewalk, _)));
                let sb_sw = matches!(hard_surface_at(&mb, sb[0], sb[1]), Some((Layer::Sidewalk, _)));
                if sa_sw != sb_sw {
                    // Check if the sidewalk continues perpendicular across the seam (true step)
                    // rather than a street edge running nearly parallel right along the seam line.
                    let perp = if sa_sw {
                        matches!(hard_surface_at(&ma, deep_a[0], deep_a[1]), Some((Layer::Sidewalk, _)))
                            && hard_surface_at(&mb, deep_b[0], deep_b[1]).is_none()
                    } else {
                        matches!(hard_surface_at(&mb, deep_b[0], deep_b[1]), Some((Layer::Sidewalk, _)))
                            && hard_surface_at(&ma, deep_a[0], deep_a[1]).is_none()
                    };
                    if perp {
                        block_vs_ext_jumps += 1;
                    }
                }
            }
        }
    }

    eprintln!(
        "Multi-tile seams across {} SF district pairs: {} matched border samples, {} steps > 5 mm (max {:.2} mm), {} halo ID mismatches, {} block-vs-ext walk jumps",
        pairs.len(),
        total_matched_samples,
        border_steps_gt_5mm,
        max_step_mm,
        halo_id_mismatches,
        block_vs_ext_jumps
    );

    assert!(
        total_matched_samples >= 40,
        "expected >= 40 matched border samples across SF district pairs, got {total_matched_samples}"
    );
    assert_eq!(
        halo_id_mismatches, 0,
        "Phase I CityStreetTopology must produce 0 halo corridor ID mismatches across tile borders"
    );
    assert_eq!(
        border_steps_gt_5mm, 0,
        "weld-preserving native streetscape meshes must have 0 border steps > 5 mm (max={max_step_mm:.2} mm)"
    );
    assert_eq!(
        block_vs_ext_jumps, 0,
        "Phase I corridor_enclosed_sides must produce 0 block-vs-exterior walk jumps across tile seams"
    );

    // 3. 256 m 2x2 cross-tile `TurnArc` resolution around Market/Van Ness `(-1, 2)/(0, 2)`:
    //    collect all 4 128 m tiles forming 256 m cell `(-1, 1)` = tiles `(-2,2), (-1,2), (-2,3), (-1,3)`
    //    and `(0, 1)` = tiles `(0,2), (1,2), (0,3), (1,3)`.
    let mut lane_ids = HashSet::<u64>::new();
    let mut arcs = Vec::new();
    let mut signs_count = 0usize;
    let mut signal_heads_count = 0usize;
    for tz in 2..=3 {
        for tx in -1..=0 {
            let Some(c) = w.streetscape_contract((tx, tz)) else { continue };
            for l in &c.traffic_graph.lanes {
                lane_ids.insert(l.id);
            }
            for a in &c.traffic_graph.turn_arcs {
                arcs.push((a.id, a.from_lane_id, a.to_lane_id));
            }
            signs_count += w.streetscape_signs((tx, tz)).len();
            signal_heads_count += w.streetscape_signal_heads((tx, tz)).len();
        }
    }
    assert!(!lane_ids.is_empty(), "expected drivable lanes around Market/Van Ness");
    assert!(!arcs.is_empty(), "expected TurnArcs around Market/Van Ness");
    assert!(signs_count > 0, "expected procedural SignSpecs around Market/Van Ness");
    assert!(signal_heads_count > 0, "expected regional SignalHeadSpecs around Market/Van Ness");
    let unresolved = arcs
        .iter()
        .filter(|&&(_, f, t)| !lane_ids.contains(&f) || !lane_ids.contains(&t))
        .count();
    assert_eq!(
        unresolved, 0,
        "all 256 m merged cross-tile TurnArcs must resolve both endpoints ({unresolved}/{} unresolved)",
        arcs.len()
    );
}

#[test]
fn streetscape_preserves_surface_parking_lots_and_kill_switches() {
    let w = build_real_sf_streetscape_world();
    let (_topo, src) = w.streetscape_topology().expect("Phase I topology");
    assert!(
        !src.lots.is_empty(),
        "Phase I SfSurveyBundle must populate surface parking lots"
    );

    // Find a tile containing a real SF surface parking lot and assert `tile_mesh` renders
    // `SurfaceKind::ParkingLot` triangles cleanly instead of dropping them behind early return.
    let mut found_lot_mesh = false;
    for lot in src.lots.iter().take(40) {
        let Some(&p) = lot.polygon.first() else { continue };
        let k = eo_street::tile_key(p[0], p[1]);
        let m = w.tile_mesh(k);
        if m.semantics
            .iter()
            .any(|s| s.surface_kind == eo_streetscape::SurfaceKind::ParkingLot as u8)
        {
            found_lot_mesh = true;
            break;
        }
    }
    assert!(
        found_lot_mesh,
        "expected `--streetscape` tile_mesh to render S5 `SurfaceKind::ParkingLot` triangles"
    );

    // Verify `--no-procedural-signs` suppresses `streetscape_signs(key)`.
    let mut o_off = StreetOptions::load().unwrap();
    o_off.streetscape = true;
    o_off.procedural_signs = false;
    let w_off = StreetWorld::build(
        o_off,
        StreetCity {
            segments: vec![],
            intersections: vec![],
            crossings: vec![],
            crossing_nodes: vec![],
            continental: vec![],
        },
        w.terrain.clone(),
        BuildingIndex::new(vec![]),
    );
    w_off.copy_streetscape_topology_from(&w);
    assert!(
        w_off.streetscape_signs((0, 2)).is_empty(),
        "--no-procedural-signs must suppress streetscape_signs"
    );
}

/// `bayshore_us101` (2026-12-08): with `--streetscape` and no `--structures`, the US-101
/// viaducts' `level_id != 0` decks were drawn into the ground street tiles and hung in the
/// air. They stay in the Phase I topology and the `StreetContract`, but the ground tile mesh
/// carries none of them; the solved-tile cache keeps each tile's own mesh only; and the
/// static far / coarse levels are the default builder's unless `--streetscape-far-lod`.
#[test]
fn streetscape_ground_tiles_draw_no_grade_separated_decks() {
    let w = build_real_sf_streetscape_world();
    let grade = eo_streetscape::sem_flags::ELEVATED | eo_streetscape::sem_flags::UNDERGROUND;
    let (mut native_grade, mut drawn_grade, mut drawn) = (0usize, 0usize, 0usize);
    let mut grade_lanes = 0usize;
    for tz in 22..=26 {
        for tx in 7..=11 {
            let k = (tx, tz);
            if let Some(sw) = w.streetscape_tile(k) {
                assert!(
                    sw.meshes.tiles.keys().all(|t| *t == k),
                    "tile {k:?}: the cached solve keeps its own tile's mesh only"
                );
                if let Some(stm) = sw.meshes.tiles.get(&k) {
                    native_grade += stm
                        .indices
                        .chunks_exact(3)
                        .filter(|t| t.iter().any(|&i| stm.semantics[i as usize].flags & grade != 0))
                        .count();
                }
                grade_lanes += sw.contract.traffic_graph.lanes.iter().filter(|l| l.level_id != 0).count();
            }
            let m = w.tile_mesh(k);
            assert_eq!(m.semantics.len(), m.positions.len(), "tile {k:?}: semantics per vertex");
            drawn += m.indices.len() / 3;
            drawn_grade += m
                .indices
                .chunks_exact(3)
                .filter(|t| t.iter().any(|&i| m.semantics[i as usize].flags & grade != 0))
                .count();
            for lod in [w.far_tile_mesh(k), w.coarse_tile_mesh(k)] {
                assert!(lod.semantics.is_empty(), "tile {k:?}: static levels are the default builder's");
            }
        }
    }
    eprintln!(
        "Bayshore / US-101 5x5 tiles: {native_grade} grade-separated solved triangles, {drawn_grade} of {drawn} drawn, {grade_lanes} grade-separated contract lanes"
    );
    assert!(native_grade > 0, "the Bayshore / US-101 tiles must solve grade-separated decks");
    assert!(grade_lanes > 0, "grade-separated lanes stay in the StreetContract");
    assert_eq!(drawn_grade, 0, "no grade-separated deck in the ground street tile mesh");
    assert!(drawn > 0);
}

/// Round-1 Lane 3 adapter invariants:
/// 1. Deterministic global Phase I grade-separated filtering across Rincon I-80 `(22,-9)/(22,-8)`
///    at `z = -1024.0` (0 one-sided carriageway drops and `|y_A - y_B| <= 5 mm`).
/// 2. Semantic paving tags: Market St `BrickHerringbone` + `GraniteCurb`, Embarcadero median
///    `GraniteSett` + `GraniteCurb`, and ZERO `BrickHerringbone` on Octavia/Fell `JunctionPad`/`Gutter`.
/// 3. Valencia St Class IV flexible delineator posts (from `CaStandards`) + flush cast-iron
///    manholes/catch-basin grates (street overlays with the rail's metal finish).
/// 4. Curb-ramp / tactile-dome exclusion (`streetscape_on_curb_ramp_or_crosswalk_apron_at` &
///    `streetscape_is_walk_surface_at`).
#[test]
fn streetscape_round1_adapter_rincon_paving_and_class4_hardware() {
    use eo_streetscape::paving_material::{CurbMaterial, PavingMaterial, unpack_material_id};
    use eo_streetscape::SurfaceKind;

    let w = build_real_sf_streetscape_world_opts(true);

    // 1. Deterministic RinconI80 (22, -9) / (22, -8) border symmetry at z = -1024.0.
    let ma = w.tile_mesh((22, -9));
    let mb = w.tile_mesh((22, -8));
    let z_border = -8.0 * STREET_TILE_M; // -1024.0
    let mut one_sided_carr = 0usize;
    let mut max_step_mm = 0.0f64;
    let mut matched_carr = 0usize;
    let mut x = 22.0 * STREET_TILE_M + 1.0;
    while x <= 23.0 * STREET_TILE_M - 1.0 {
        let ha = hard_surface_at(&ma, x, z_border - 0.002);
        let hb = hard_surface_at(&mb, x, z_border + 0.002);
        match (ha, hb) {
            (Some((Layer::Carriageway, ya)), Some((Layer::Carriageway, yb))) => {
                matched_carr += 1;
                max_step_mm = max_step_mm.max((ya - yb).abs() * 1000.0);
            }
            (Some((Layer::Carriageway, _)), None) | (None, Some((Layer::Carriageway, _))) => {
                let deep_a = hard_surface_at(&ma, x, z_border - 1.0);
                let deep_b = hard_surface_at(&mb, x, z_border + 1.0);
                if matches!(deep_a, Some((Layer::Carriageway, _))) ^ matches!(deep_b, Some((Layer::Carriageway, _))) {
                    one_sided_carr += 1;
                }
            }
            _ => {}
        }
        x += 1.0;
    }
    assert!(
        !ma.indices.is_empty() && !mb.indices.is_empty(),
        "RinconI80 tiles (22,-9) and (22,-8) must both emit seam-matched surface geometry across z=-1024"
    );
    assert!(matched_carr > 0, "expected matched lot/carriageway surface across RinconI80 z=-1024");
    assert_eq!(
        one_sided_carr, 0,
        "RinconI80 (22,-9)/(22,-8) must agree 100% across z=-1024 (matched={matched_carr})"
    );
    assert!(
        max_step_mm <= 5.0,
        "RinconI80 border carriageway step {max_step_mm:.2} mm exceeds 5.0 mm"
    );

    // 2. Semantic paving tags on Market St (-1, 2), Embarcadero (18, -14), and Octavia/Fell (-4, 1).
    let m_mkt = w.tile_mesh((-1, 2));
    let has_mkt_brick = m_mkt.semantics.iter().any(|s| {
        s.surface_kind == SurfaceKind::Sidewalk as u8
            && matches!(
                unpack_material_id(s.material_id),
                Some((PavingMaterial::BrickHerringbone, _))
            )
    });
    let has_mkt_granite_curb = m_mkt.semantics.iter().any(|s| {
        (s.surface_kind == SurfaceKind::CurbTop as u8 || s.surface_kind == SurfaceKind::CurbFace as u8)
            && matches!(
                unpack_material_id(s.material_id),
                Some((_, CurbMaterial::GraniteCurb))
            )
    });
    assert!(has_mkt_brick, "Market St (-1, 2) must tag sidewalks with BrickHerringbone");
    assert!(has_mkt_granite_curb, "Market St (-1, 2) must tag curbs with GraniteCurb");

    let m_emb = w.tile_mesh((18, -14));
    let has_emb_granite_curb = m_emb.semantics.iter().any(|s| {
        (s.surface_kind == SurfaceKind::CurbTop as u8 || s.surface_kind == SurfaceKind::CurbFace as u8)
            && matches!(
                unpack_material_id(s.material_id),
                Some((_, CurbMaterial::GraniteCurb))
            )
    });
    assert!(has_emb_granite_curb, "Embarcadero (18, -14) must tag curbs with GraniteCurb");
    let has_emb_median = m_emb.semantics.iter().any(|s| s.surface_kind == SurfaceKind::Median as u8);
    if has_emb_median {
        assert!(
            m_emb.semantics.iter().any(|s| {
                s.surface_kind == SurfaceKind::Median as u8
                    && matches!(
                        unpack_material_id(s.material_id),
                        Some((PavingMaterial::GraniteSett, CurbMaterial::GraniteCurb))
                    )
            }),
            "Embarcadero (18, -14) median must tag GraniteSett + GraniteCurb"
        );
    }

    let m_oct = w.tile_mesh((-4, 1));
    let brick_on_junction = m_oct.semantics.iter().any(|s| {
        (s.surface_kind == SurfaceKind::JunctionPad as u8 || s.surface_kind == SurfaceKind::Gutter as u8)
            && matches!(
                unpack_material_id(s.material_id),
                Some((PavingMaterial::BrickHerringbone | PavingMaterial::BrickRunningBond, _))
            )
    });
    assert!(
        !brick_on_junction,
        "Octavia & Fell (-4, 1) JunctionPad/Gutter must never carry plaza brick paving"
    );

    // 3. Valencia St (-2, 14) Class IV flexible delineator posts + flush manholes/grates.
    let val_posts = w.streetscape_class4_delineator_posts((-2, 14));
    assert!(
        !val_posts.is_empty(),
        "Valencia & 18th (-2, 14) must emit Class IV flexible delineator posts"
    );
    let m_val = w.tile_mesh((-2, 14));
    let mut iron_triangles = 0;
    for (tri, &layer) in m_val.indices.chunks_exact(3).zip(&m_val.layers) {
        let mut iron_vertices = 0;
        for &i in tri {
            let s = &m_val.semantics[i as usize];
            if s.surface_kind == SurfaceKind::Handrail as u8 {
                assert_eq!(layer, Layer::CurbFace);
            }
            if s.surface_kind == SurfaceKind::Marking as u8 && s.material_id == SurfaceKind::Handrail as u8 {
                assert_eq!(layer, Layer::Marking);
                iron_vertices += 1;
            }
        }
        if iron_vertices != 0 {
            assert_eq!(iron_vertices, 3);
            iron_triangles += 1;
        }
    }
    assert!(
        iron_triangles > 0,
        "Valencia & 18th (-2, 14) must emit flush cast-iron manholes / catch-basin grates"
    );

    // 4. Tactile curb ramp exclusion on Embarcadero & Mission (18, -14).
    let sw_emb = w.streetscape_tile((18, -14)).expect("Embarcadero tile solved");
    let ramps: Vec<[f64; 2]> = sw_emb
        .junctions
        .junctions
        .iter()
        .filter(|j| j.level_id == 0)
        .flat_map(|j| j.curb_ramps.iter().map(|r| r.kerb_point))
        .filter(|kp| eo_street::tile_key(kp[0], kp[1]) == (18, -14))
        .collect();
    assert!(!ramps.is_empty(), "Embarcadero & Mission must have solved curb ramps");
    for kp in ramps.iter().take(12) {
        assert!(
            w.streetscape_on_curb_ramp_or_crosswalk_apron_at(kp[0], kp[1], 0.30),
            "curb ramp kerb_point {kp:?} must be flagged by streetscape_on_curb_ramp_or_crosswalk_apron_at"
        );
        assert!(
            !w.streetscape_is_walk_surface_at(kp[0], kp[1]),
            "curb ramp kerb_point {kp:?} must be excluded from streetscape_is_walk_surface_at"
        );
    }
}

/// Cold-start far-surface view invariant:
/// `StreetWorld::far_surface_world()` serves walking-surface & grounding queries from the fast
/// default builder without triggering `eo-streetscape` Phase II solves, agrees closely with
/// ground elevation, and returns `Arc::ptr_eq` unchanged when `--streetscape` is off or
/// `--streetscape-far-lod` is enabled.
#[test]
fn streetscape_far_surface_world_avoids_streetscape_solves_and_honors_far_lod_switch() {
    let w = std::sync::Arc::new(build_real_sf_streetscape_world());
    eo_street::options::set_streetscape_far_lod(false);
    let far = w.far_surface_world();
    assert!(
        !std::sync::Arc::ptr_eq(&w, &far),
        "far_surface_world() should return a lightweight default-surface view under --streetscape"
    );
    // Query Octavia & Fell (-437.3, 232.2): must answer analytically with 0 streetscape / mesh / surface builds.
    let y_far = far.surface_at(-437.3, 232.2, None);
    let y_ground = w.ground(-437.3, 232.2);
    assert!(
        (y_far - y_ground).abs() < 3.0,
        "far_surface_world elevation {y_far:.2} drifted too far from terrain {y_ground:.2}"
    );
    let cache_line = w.tile_caches_line();
    assert!(
        cache_line.contains("streetscape 0 tiles")
            && cache_line.contains("mesh 0 tiles")
            && cache_line.contains("surface 0 tiles"),
        "far_surface_world() must answer analytically without triggering tile builds: {cache_line}"
    );
    // With --streetscape-far-lod on, far_surface_world() delegates back to the full streetscape world.
    eo_street::options::set_streetscape_far_lod(true);
    let far_full = w.far_surface_world();
    eo_street::options::set_streetscape_far_lod(false);
    assert!(
        std::sync::Arc::ptr_eq(&w, &far_full),
        "--streetscape-far-lod must return the full streetscape StreetWorld"
    );
}

/// Wave 6A seamless connections regression test:
/// 1. All 6 #62 128 m tile-border pairs (Castro, Market&2nd-13, Market&2nd-14, Octavia, Lombard,
///    Market&VanNess-03) hold `<= 5.0 mm` matched border height parity (`0` steps > 5 mm).
/// 2. Market & Van Ness `(-1, 2)` wedge buildings anchor foundation skirts solidly below lowest
///    adjacent sidewalk/carpet/edge_ground (`bottom_y < support_min`), and empty urban parcel /
///    apron cheeks emit concrete `CurbTop` edging + `RetainingWall` closure.
/// 3. Embarcadero & Mission `(18, -14)` holds `0` shared-edge carriageway height steps > 2 mm.
/// 4. Parks & steep SF hillsides (Alamo Square, Dolores Park, Golden Gate Park, Patricia's Green,
///    Twin Peaks) emit grounded concrete `CurbTop` edging + `RetainingWall` skirts with zero
///    bare-grey mud verge ramps in Golden Gate Park.
#[test]
fn wave6a_seamless_borders_building_corners_and_parks() {
    let w = build_real_sf_streetscape_world();
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let geo = eo_data::geo::GeoFrame::of_city(&city.meta);

    // 1. All 6 #62 128 m tile-border pairs stay <= 5.0 mm!
    let pairs = [
        ("Castro", (-14, 15), (-13, 15)),
        ("Market&2nd-13", (14, -13), (15, -13)),
        ("Market&2nd-14", (14, -14), (15, -14)),
        ("Octavia", (-3, 6), (-3, 7)),
        ("Lombard", (0, -26), (0, -25)),
        ("Market&VanNess-03", (0, 3), (1, 3)),
    ];
    for (label, ka, kb) in pairs {
        let ma = w.tile_mesh(ka);
        let mb = w.tile_mesh(kb);
        let vert = kb.0 == ka.0 + 1;
        let mut max_mm = 0.0f64;
        let mut gt5 = 0usize;
        for step in 1..128 {
            let seam_p = if vert {
                [kb.0 as f64 * STREET_TILE_M, ka.1 as f64 * STREET_TILE_M + step as f64]
            } else {
                [ka.0 as f64 * STREET_TILE_M + step as f64, kb.1 as f64 * STREET_TILE_M]
            };
            let (pa, pb) = if vert {
                ([seam_p[0] - 0.005, seam_p[1]], [seam_p[0] + 0.005, seam_p[1]])
            } else {
                ([seam_p[0], seam_p[1] - 0.005], [seam_p[0], seam_p[1] + 0.005])
            };
            if let (Some((la, ya)), Some((lb, yb))) = (
                hard_surface_at(&ma, pa[0], pa[1]),
                hard_surface_at(&mb, pb[0], pb[1]),
            ) {
                if la == lb && matches!(la, Layer::Carriageway | Layer::Sidewalk | Layer::Ramp) {
                    let dy_mm = (ya - yb).abs() * 1000.0;
                    max_mm = max_mm.max(dy_mm);
                    if dy_mm > 5.0 {
                        gt5 += 1;
                    }
                }
            }
        }
        eprintln!("  Wave6A border {label} ({ka:?}/{kb:?}): >5mm={gt5}, max={max_mm:.2}mm");
        assert_eq!(
            gt5, 0,
            "{label} ({ka:?}/{kb:?}) had {gt5} matched border steps > 5.0 mm (max {max_mm:.2} mm)"
        );
    }

    // 2. Market & Van Ness (-1, 2): wedge building foundation grounding + concrete back-of-walk closure.
    let [mx, mz] = geo.plan_xz(37.7750298, -122.4196559);
    let mkey = eo_street::tile_key(mx, mz);
    let m_mkt = w.tile_mesh(mkey);
    let ret_mkt = m_mkt
        .semantics
        .iter()
        .filter(|s| s.surface_kind == eo_streetscape::SurfaceKind::RetainingWall as u8)
        .count()
        / 3;
    let curbtop_mkt = m_mkt.layers.iter().filter(|&&l| l == Layer::CurbTop).count();
    let red_mow_strips = m_mkt
        .semantics
        .iter()
        .filter(|s| {
            s.surface_kind == eo_streetscape::SurfaceKind::CurbTop as u8
                && s.gutter_dist_m < 0.0
                && (s.flags & eo_streetscape::sem_flags::NO_PARK_ZONE) != 0
        })
        .count();
    assert_eq!(
        red_mow_strips, 0,
        "back-of-sidewalk concrete mow-strips must NEVER carry NO_PARK_ZONE red curb paint flag"
    );
    assert!(
        ret_mkt >= 20 && curbtop_mkt >= 100,
        "Market & Van Ness (-1,2) must emit grounded concrete CurbTop ({curbtop_mkt}) & RetainingWall ({ret_mkt}) closures"
    );
    let mut grounded_bldgs = 0usize;
    for b in &city.buildings {
        let r: Vec<[f64; 2]> = b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
        if r.len() < 3 {
            continue;
        }
        let cx = r.iter().map(|p| p[0]).sum::<f64>() / r.len() as f64;
        let cz = r.iter().map(|p| p[1]).sum::<f64>() / r.len() as f64;
        if (cx - mx).hypot(cz - mz) < 40.0 {
            let fl = w.street_front_floor(&r, None);
            let fnd = w.foundation(&r, fl.y, w.o.archetype_foundation_skirt_m);
            let min_eg = r
                .iter()
                .map(|p| w.edge_ground(p[0], p[1]).min(w.carpet_y(p[0], p[1])))
                .fold(f64::INFINITY, f64::min);
            assert!(
                fnd.support_min <= min_eg + 1e-4 && fnd.bottom_y <= fnd.support_min - w.o.foundation_embed_m + 1e-4,
                "Market & Van Ness building at ({cx:.1},{cz:.1}) foundation must anchor below lowest terrain/walk: bot={:.3} sup={:.3} min_eg={:.3}",
                fnd.bottom_y, fnd.support_min, min_eg
            );
            grounded_bldgs += 1;
        }
    }
    assert!(grounded_bldgs >= 2, "expected nearby Market & Van Ness buildings checked");

    // 3. Embarcadero & Mission (18, -14): 0 shared-edge carriageway height steps > 2.0 mm.
    let [ex, ez] = geo.plan_xz(37.79361, -122.39276);
    let ekey = eo_street::tile_key(ex, ez);
    let em = w.tile_mesh(ekey);
    let qpt = |p: [f64; 3]| ((p[0] * 100.0).round() as i64, (p[2] * 100.0).round() as i64);
    let mut edge_map: HashMap<((i64, i64), (i64, i64)), Vec<([f64; 3], [f64; 3])>> = HashMap::new();
    for (t, &l) in em.layers.iter().enumerate() {
        if l != Layer::Carriageway {
            continue;
        }
        let ids = [em.indices[3 * t] as usize, em.indices[3 * t + 1] as usize, em.indices[3 * t + 2] as usize];
        let pts = ids.map(|i| [em.positions[i][0] as f64, em.positions[i][1] as f64, em.positions[i][2] as f64]);
        let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
        let cz = (pts[0][2] + pts[1][2] + pts[2][2]) / 3.0;
        if (cx - ex).hypot(cz - ez) < 28.0 {
            for k in 0..3 {
                let (a, b) = (pts[k], pts[(k + 1) % 3]);
                let (qa, qb) = (qpt(a), qpt(b));
                let ek = if qa <= qb { (qa, qb) } else { (qb, qa) };
                edge_map.entry(ek).or_default().push((a, b));
            }
        }
    }
    let mut shared_steps_gt2mm = 0usize;
    for list in edge_map.values() {
        if list.len() == 2 {
            let ((a0, b0), (a1, b1)) = (list[0], list[1]);
            let dy = if (a0[0] - a1[0]).hypot(a0[2] - a1[2]) < 0.02 {
                (a0[1] - a1[1]).abs().max((b0[1] - b1[1]).abs())
            } else {
                (a0[1] - b1[1]).abs().max((b0[1] - a1[1]).abs())
            };
            if dy > 0.002 {
                shared_steps_gt2mm += 1;
            }
        }
    }
    assert_eq!(
        shared_steps_gt2mm, 0,
        "Embarcadero & Mission carriageway must have 0 shared-edge height steps > 2.0 mm"
    );

    // 4. Parks & hillsides: continuous CurbTop edging + RetainingWall skirts where grade steps exist,
    //    including Alamo Square Fulton & Steiner (`park_hillside_seam`) raised uphill park curb wall.
    for (name, lat, lon, min_ret, max_verge) in [
        ("Alamo Square", 37.7763, -122.4346, 0usize, usize::MAX),
        ("Alamo Fulton&Steiner", 37.777583, -122.433120, 20, usize::MAX),
        ("Dolores Park", 37.7596, -122.4269, 10, usize::MAX),
        ("Golden Gate Park", 37.7694, -122.4862, 50, 0),
        ("Patricia's Green", 37.7765, -122.4243, 200, 100),
        ("Twin Peaks", 37.7628, -122.4446, 150, 200),
    ] {
        let [px, pz] = geo.plan_xz(lat, lon);
        let pk = eo_street::tile_key(px, pz);
        let pm = w.tile_mesh(pk);
        let verge_tris = pm.layers.iter().filter(|&&l| l == Layer::Verge).count();
        let curbtop_tris = pm.layers.iter().filter(|&&l| l == Layer::CurbTop).count();
        let ret_tris = pm
            .semantics
            .iter()
            .filter(|s| s.surface_kind == eo_streetscape::SurfaceKind::RetainingWall as u8)
            .count()
            / 3;
        let red_mows = pm
            .semantics
            .iter()
            .filter(|s| {
                s.surface_kind == eo_streetscape::SurfaceKind::CurbTop as u8
                    && s.gutter_dist_m < 0.0
                    && (s.flags & eo_streetscape::sem_flags::NO_PARK_ZONE) != 0
            })
            .count();
        assert_eq!(red_mows, 0, "{name} {pk:?}: back-of-walk mow-strips must never paint red");
        assert!(
            curbtop_tris > 100 && ret_tris >= min_ret && verge_tris <= max_verge,
            "{name} {pk:?}: curbtop={curbtop_tris} retwall={ret_tris} (min {min_ret}) verge={verge_tris} (max {max_verge})"
        );
    }
}
