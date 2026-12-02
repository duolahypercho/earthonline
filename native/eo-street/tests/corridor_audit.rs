//! Spatial corridor, frontage scoring, building clearance, and traffic-lane
//! containment audit over real San Francisco street data (`StreetWorld`).
//!
//! Establishes reproducible before/after numbers for:
//! 1. Un-scored `Layer::Sidewalk` vertices (`kerb < 0.0`) on frontage/corners
//! 2. Dense urban spans where a building sits > `frontage_reach` (6 m) behind
//!    the sidewalk yet within 18 m with no intervening carriageway
//! 3. Building footprints encroaching > 15 cm into drawn carriageways/sidewalks
//! 4. `StreetWorld::traffic_plan()` lane containment inside drawn asphalt

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

struct AuditMetrics {
    tiles_sampled: usize,
    sidewalk_tris: usize,
    unscored_sidewalk_tris: usize,
    frontage_gap_probes: usize,
    frontage_gaps_6_to_18m: usize,
    traffic_sections: usize,
    traffic_lanes_total: usize,
    traffic_lanes_out_of_half: usize,
    traffic_lane_samples: usize,
    traffic_lane_samples_off_asphalt: usize,
    building_verts_checked: usize,
    buildings_in_carriageway: usize,
    buildings_in_sidewalk: usize,
}

fn run_audit(opts: StreetOptions, check_traffic: bool) -> AuditMetrics {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let lift = opts.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let w = StreetWorld::build(
        opts,
        StreetCity::load().unwrap(),
        Terrain {
            grid: Arc::new(elev),
            carpet_lift: lift,
        },
        BuildingIndex::new(rings.clone()),
    );

    // Sample downtown FiDi/SoMa core tiles + every 40th street tile citywide.
    let all_keys = w.tile_keys();
    let mut sample_keys: Vec<(i32, i32)> = all_keys.iter().copied().step_by(40).collect();
    // Downtown SF around Market / Montgomery / Kearny / 3rd / Van Ness in 1.25x game coords.
    let downtown_centers = [
        [200.0, -400.0],
        [450.0, -600.0],
        [700.0, -750.0],
        [-300.0, 200.0],
        [-900.0, 600.0],
    ];
    for [x, z] in downtown_centers {
        let k = eo_street::tile_key(x, z);
        if w.tiles.contains_key(&k) && !sample_keys.contains(&k) {
            sample_keys.push(k);
        }
    }
    sample_keys.sort_unstable();

    let mut m = AuditMetrics {
        tiles_sampled: sample_keys.len(),
        sidewalk_tris: 0,
        unscored_sidewalk_tris: 0,
        frontage_gap_probes: 0,
        frontage_gaps_6_to_18m: 0,
        traffic_sections: 0,
        traffic_lanes_total: 0,
        traffic_lanes_out_of_half: 0,
        traffic_lane_samples: 0,
        traffic_lane_samples_off_asphalt: 0,
        building_verts_checked: 0,
        buildings_in_carriageway: 0,
        buildings_in_sidewalk: 0,
    };

    // 1. Mesh audit: unscored sidewalk triangles + unpaved 6..18 m urban frontage gaps.
    for &key in &sample_keys {
        let mesh = w.tile_mesh(key);
        for (ti, &layer) in mesh.layers.iter().enumerate() {
            if layer == Layer::Sidewalk {
                m.sidewalk_tris += 1;
                let i0 = mesh.indices[3 * ti] as usize;
                let i1 = mesh.indices[3 * ti + 1] as usize;
                let i2 = mesh.indices[3 * ti + 2] as usize;
                if mesh.kerb[i0] < 0.0 || mesh.kerb[i1] < 0.0 || mesh.kerb[i2] < 0.0 {
                    m.unscored_sidewalk_tris += 1;
                }
            }
        }

        if let Some(refs) = w.tiles.get(&key) {
            for &(ei, i) in &refs.spans {
                let (ei, i) = (ei as usize, i as usize);
                let e = &w.plan.entries[ei];
                let g = &w.geoms[ei];
                if i + 1 >= g.stations.len() {
                    continue;
                }
                let s = 0.5 * (g.stations[i].s + g.stations[i + 1].s);
                if s < e.s0() + 1.0 || s > e.s1() - 1.0 || e.in_yield_span(s) {
                    continue;
                }
                let f = e.frame(s, false);
                for (kk, side) in [(0usize, 1.0f64), (1, -1.0)] {
                    let walk = e.walks[kk];
                    if walk < w.o.min_sidewalk_width {
                        continue;
                    }
                    m.frontage_gap_probes += 1;
                    let fd = w.frontage_depth(ei, &f, side, walk);
                    if fd <= w.o.frontage_step {
                        // Check if a building facade actually exists between 6m and 18m with no road in between.
                        let base = e.half + walk;
                        let mut t = w.o.frontage_reach + 0.5;
                        while t <= 18.0 {
                            let u = side * (base + t);
                            let x = f.x + f.nx * u * f.miter;
                            let z = f.z + f.nz * u * f.miter;
                            if w.buildings.contains(x, z) {
                                m.frontage_gaps_6_to_18m += 1;
                                break;
                            }
                            if w.carriageway_near(x, z, w.ground(x, z) + w.o.road_lift).is_some() {
                                break;
                            }
                            t += 1.0;
                        }
                    }
                }
            }
        }
    }

    // 2. Building encroachment check on sampled tiles' bounding boxes.
    let tile_set: std::collections::HashSet<(i32, i32)> = sample_keys.iter().copied().collect();
    for ring in &rings {
        if ring.len() < 3 {
            continue;
        }
        let k0 = eo_street::tile_key(ring[0][0], ring[0][1]);
        if !tile_set.contains(&k0) {
            continue;
        }
        let mut hit_road = false;
        let mut hit_walk = false;
        for &[x, z] in ring {
            m.building_verts_checked += 1;
            let y_ref = w.ground(x, z) + w.o.road_lift;
            if w.only_carriageway_at(x, z) {
                hit_road = true;
            } else if w.carriageway_near(x, z, y_ref).is_some() {
                hit_road = true;
            } else if !w.paved_heights(x, z).is_empty() {
                hit_walk = true;
            }
        }
        if hit_road {
            m.buildings_in_carriageway += 1;
        } else if hit_walk {
            m.buildings_in_sidewalk += 1;
        }
    }

    // 3. TrafficPlan lane containment check (sampled every 20th section for speed).
    if check_traffic {
        let tp = w.traffic_plan();
        m.traffic_sections = tp.sections.len();
        for sec in tp.sections.iter().step_by(20) {
            if sec.points.len() < 2 {
                continue;
            }
            for lane in &sec.lanes {
                m.traffic_lanes_total += 1;
                if lane.lateral.abs() > sec.half + 0.05 {
                    m.traffic_lanes_out_of_half += 1;
                }
                // Check midpoint of middle segment against drawn carriageway.
                let mid_seg = (sec.points.len() - 1) / 2;
                let a = sec.points[mid_seg];
                let b = sec.points[mid_seg + 1];
                let dx = b[0] - a[0];
                let dz = b[1] - a[1];
                let len = dx.hypot(dz);
                if len < 0.5 {
                    continue;
                }
                // eo-data TrafficLane.lateral uses left normal (dz/len, -dx/len).
                let lx = dz / len;
                let lz = -dx / len;
                let px = 0.5 * (a[0] + b[0]) + lx * lane.lateral;
                let pz = 0.5 * (a[1] + b[1]) + lz * lane.lateral;
                m.traffic_lane_samples += 1;
                let y_ref = w.ground(px, pz) + w.o.road_lift;
                if w.carriageway_near(px, pz, y_ref).is_none() {
                    m.traffic_lane_samples_off_asphalt += 1;
                }
            }
        }
    }

    m
}

#[test]
fn sf_corridor_and_frontage_baseline_audit() {
    let opts = StreetOptions::load().unwrap();
    let m = run_audit(opts, true);
    eprintln!(
        "SF baseline StreetWorld audit ({} tiles):\n  \
         sidewalk_tris={} unscored_sidewalk_tris={} ({:.1}%)\n  \
         frontage_probes={} unpaved_6_to_18m_gaps={} ({:.1}%)\n  \
         sampled_buildings_in_carriageway={} in_sidewalk={} (verts={})\n  \
         traffic_plan: sections={} sampled_lanes={} out_of_half={} off_asphalt={}/{}",
        m.tiles_sampled,
        m.sidewalk_tris,
        m.unscored_sidewalk_tris,
        if m.sidewalk_tris > 0 { 100.0 * m.unscored_sidewalk_tris as f64 / m.sidewalk_tris as f64 } else { 0.0 },
        m.frontage_gap_probes,
        m.frontage_gaps_6_to_18m,
        if m.frontage_gap_probes > 0 { 100.0 * m.frontage_gaps_6_to_18m as f64 / m.frontage_gap_probes as f64 } else { 0.0 },
        m.buildings_in_carriageway,
        m.buildings_in_sidewalk,
        m.building_verts_checked,
        m.traffic_sections,
        m.traffic_lanes_total,
        m.traffic_lanes_out_of_half,
        m.traffic_lane_samples_off_asphalt,
        m.traffic_lane_samples,
    );
    assert!(m.tiles_sampled >= 100);
    assert!(m.sidewalk_tris > 10_000);
    assert!(m.traffic_sections > 1_000);
    // TrafficPlan emitted by eo-street should never emit a lane whose lateral exceeds sec.half!
    assert_eq!(m.traffic_lanes_out_of_half, 0, "TrafficPlan emitted a lane outside sec.half");
}

#[test]
fn sf_frontage_fit_scores_all_sidewalks_and_closes_urban_gaps() {
    let mut opts = StreetOptions::load().unwrap();
    opts.frontage_fit = true;
    let m = run_audit(opts, false);
    eprintln!(
        "SF --frontage-fit StreetWorld audit ({} tiles):\n  \
         sidewalk_tris={} unscored_sidewalk_tris={} ({:.1}%)\n  \
         frontage_probes={} unpaved_6_to_18m_gaps={} ({:.1}%)\n  \
         sampled_buildings_in_carriageway={} in_sidewalk={} (verts={})",
        m.tiles_sampled,
        m.sidewalk_tris,
        m.unscored_sidewalk_tris,
        if m.sidewalk_tris > 0 { 100.0 * m.unscored_sidewalk_tris as f64 / m.sidewalk_tris as f64 } else { 0.0 },
        m.frontage_gap_probes,
        m.frontage_gaps_6_to_18m,
        if m.frontage_gap_probes > 0 { 100.0 * m.frontage_gaps_6_to_18m as f64 / m.frontage_gap_probes as f64 } else { 0.0 },
        m.buildings_in_carriageway,
        m.buildings_in_sidewalk,
        m.building_verts_checked,
    );
    assert!(m.sidewalk_tris > 10_000);
    assert_eq!(
        m.unscored_sidewalk_tris, 0,
        "every Layer::Sidewalk triangle must carry valid curb-distance scoring when --frontage-fit is enabled"
    );
    // Baseline had 2,912 unpaved 6..18 m gaps across the same 270 tiles; --frontage-fit cuts them >60%
    // (the remainder sit on steep hillsides exceeding front_grade_max_relief_m or across junction pads).
    assert!(
        m.frontage_gaps_6_to_18m < 1_300,
        "expected unpaved 6..18 m frontage gaps to drop >55% from 2,912, got {}",
        m.frontage_gaps_6_to_18m
    );
}

#[test]
fn sf_standalone_streetscape_supertile_mesh_audit() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let mut opts = StreetOptions::load().unwrap();
    opts.streetscape_standalone = true;
    let lift = opts.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let w = StreetWorld::build(
        opts,
        StreetCity::load().unwrap(),
        Terrain {
            grid: Arc::new(elev),
            carpet_lift: lift,
        },
        BuildingIndex::new(rings),
    );

    let downtown_centers = [
        [200.0, -400.0],
        [450.0, -600.0],
        [700.0, -750.0],
        [-300.0, 200.0],
    ];
    let mut total_tris = 0usize;
    let mut sidewalk_tris = 0usize;
    let mut unscored_sidewalk_tris = 0usize;
    for [x, z] in downtown_centers {
        let k = eo_street::tile_key(x, z);
        let mesh = w.tile_mesh(k);
        assert_eq!(mesh.semantics.len(), mesh.positions.len(), "standalone tile {:?} must carry 1:1 semantics", k);
        assert!(mesh.positions.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
        total_tris += mesh.triangles();
        for (ti, &layer) in mesh.layers.iter().enumerate() {
            if layer == Layer::Sidewalk {
                sidewalk_tris += 1;
                let i0 = mesh.indices[3 * ti] as usize;
                let i1 = mesh.indices[3 * ti + 1] as usize;
                let i2 = mesh.indices[3 * ti + 2] as usize;
                if mesh.kerb[i0] < 0.0 || mesh.kerb[i1] < 0.0 || mesh.kerb[i2] < 0.0 {
                    unscored_sidewalk_tris += 1;
                }
            }
        }
    }
    eprintln!(
        "SF --streetscape-standalone downtown audit (4 tiles): total_tris={total_tris}, sidewalk_tris={sidewalk_tris}, unscored_sidewalk_tris={unscored_sidewalk_tris}"
    );
    assert!(total_tris > 1_000, "expected substantial standalone streetscape mesh triangles, got {total_tris}");
    assert!(sidewalk_tris > 100, "expected sidewalk/frontage triangles in standalone tiles");
    assert_eq!(unscored_sidewalk_tris, 0, "every standalone sidewalk triangle must carry valid scoring kerb >= 0.0");
}
