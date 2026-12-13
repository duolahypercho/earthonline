//! The street rail stops' boarding islands (transit_stops.rs,
//! data/sf-rail-platforms.json) and the transit feeds' rail stops they serve.

use eo_landmarks::ferry_building as fb;
use eo_landmarks::geometry::{MeshArrays, signed_area};
use eo_landmarks::transit_stops as ts;
use eo_landmarks::tram;

/// The two Ferry Building streetcar islands on The Embarcadero (OSM ways), the
/// first with the operator's stop code 17283 mapped.
const FERRY_ISLANDS: [u64; 2] = [196670575, 196670577];
/// The feed's two stops there (stop_id; stop_code 17283 is stop 7283).
const FERRY_STOPS: [&str; 2] = ["7283", "4513"];

fn root() -> std::path::PathBuf {
    eo_data::DataPaths::discover().unwrap().repo_root
}

fn corridor() -> (ts::Frame, Vec<ts::Platform>, Vec<u64>) {
    let (frame, all) = ts::platforms().unwrap();
    let (kept, merged) = ts::corridor_platforms(&all, fb::spec().tower.centre_surveyed, tram::CORRIDOR_M);
    (frame, kept, merged)
}

#[test]
fn the_table_has_the_ferry_building_islands_above_ground() {
    let (_, all) = ts::platforms().unwrap();
    assert!(all.len() > 100, "the city's platforms: {}", all.len());
    for id in FERRY_ISLANDS {
        let p = all.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("island {id}"));
        assert!(p.modes.contains("tram"), "island {id} serves the streetcar: {}", p.modes);
        assert!(p.area() > 30.0, "island {id} is an island, {:.1} m2", p.area());
        assert_eq!(p.shelter, 1, "island {id} is mapped covered");
    }
    assert_eq!(all.iter().find(|p| p.id == FERRY_ISLANDS[0]).unwrap().stop_ref, "17283");
}

#[test]
fn the_corridor_keeps_each_island_once_and_none_on_a_rail() {
    let (_, kept, merged) = corridor();
    for id in FERRY_ISLANDS {
        assert!(kept.iter().any(|p| p.id == id), "island {id} is drawn");
    }
    // no two drawn islands overlap (their tops would fight).
    for (i, a) in kept.iter().enumerate() {
        for b in &kept[i + 1..] {
            assert!(!ts::rings_overlap(&a.ring, &b.ring), "islands {} and {} overlap", a.id, b.id);
        }
    }
    // every merged platform overlaps a kept island.
    let (_, all) = ts::platforms().unwrap();
    for id in &merged {
        let p = all.iter().find(|p| p.id == *id).unwrap();
        assert!(kept.iter().any(|k| ts::rings_overlap(&k.ring, &p.ring)), "platform {id} merged into nothing");
    }
    // no rail of the drawn street track runs through an island: every point of
    // each rail (0.25 m apart) is outside every island ring.
    let ways = tram::load_corridor_ways(&root(), fb::spec().tower.centre_surveyed).unwrap();
    let mut crossed = vec![];
    for w in &ways {
        for s in w.windows(2) {
            let (a, b) = (s[0], s[1]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dz);
            if l < 1e-6 {
                continue;
            }
            let n = [-dz / l, dx / l];
            for k in 0..=(l / 0.25) as usize {
                let t = (k as f64 * 0.25 / l).min(1.0);
                let c = [a[0] + dx * t, a[1] + dz * t];
                for side in [-1.0, 1.0] {
                    let r = [c[0] + n[0] * side * tram::GAUGE_M / 2.0, c[1] + n[1] * side * tram::GAUGE_M / 2.0];
                    for p in &kept {
                        if ts::distance_to_ring(&p.ring, r) == 0.0 && !crossed.contains(&p.id) {
                            crossed.push(p.id);
                        }
                    }
                }
            }
        }
    }
    assert!(crossed.is_empty(), "a rail runs through islands {crossed:?}");
}

#[test]
fn the_feed_stops_at_the_ferry_building_are_on_its_islands() {
    let feeds = ts::feed_zips(&ts::feeds_root(&root()));
    if feeds.is_empty() {
        eprintln!("SKIP: no transit feed under {}", ts::feeds_root(&root()).display());
        return;
    }
    let stops = ts::all_rail_stops(&root()).unwrap();
    let (frame, kept, _) = corridor();
    let m = ts::match_stops(&stops, &frame, &kept, fb::spec().tower.centre_surveyed, tram::CORRIDOR_M);
    // the stop whose code the map gives its island stands on that island.
    let coded: Vec<&ts::Platform> = kept.iter().filter(|p| !p.stop_ref.is_empty()).collect();
    let mut checked = 0;
    for p in coded {
        let Some((s, best)) = m.iter().find(|(s, _)| s.stop_code == p.stop_ref) else { continue };
        let (q, d) = best.unwrap();
        assert!(q.id == p.id && d <= ts::MATCH_M, "stop {} (code {}): nearest island {} at {d:.1} m, its mapped island is {}", s.stop_id, s.stop_code, q.id, p.id);
        checked += 1;
    }
    assert!(checked >= 1, "no island's mapped code is a corridor feed stop");
    for id in FERRY_STOPS {
        let (s, _) = m.iter().find(|(s, _)| s.stop_id == id).unwrap_or_else(|| panic!("feed stop {id} is a corridor rail stop"));
        assert!(s.routes.iter().any(|r| r == "F"), "stop {id} is served by the F: {:?}", s.routes);
    }
    let served = m.iter().filter(|(_, b)| b.is_some_and(|b| b.1 <= ts::MATCH_M)).count();
    eprintln!("feed rail stops in the corridor: {}, within {} m of an island: {served}", m.len(), ts::MATCH_M);
    for (s, b) in &m {
        eprintln!("  {} {:?} {:?}", s.stop_id, s.routes, b.map(|(p, d)| (p.id, (d * 10.0).round() / 10.0)));
    }
}

#[test]
fn an_island_is_a_kerb_high_slab_facing_out_and_up() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let kerb = ts::Kerb::standard(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    assert!((kerb.height - 0.152).abs() < 1e-6, "the standard 6 in curb: {}", kerb.height);
    let (_, kept, _) = corridor();
    let islands: Vec<ts::Platform> = kept.into_iter().filter(|p| FERRY_ISLANDS.contains(&p.id)).collect();
    let tints = ts::Tints { curb_face: 0xc9cbcc, curb_top: 0xdadcdd, top: 0xeceeef };
    let ground = |x: f64, z: f64| 2.0 + 0.01 * x - 0.005 * z;
    let b = ts::build(&islands, &ground, kerb, tints);
    assert_eq!(b.count, 2);
    // every top vertex stands a kerb over the street under it, facing up.
    let pos = &b.tops.positions;
    for (i, p) in pos.chunks_exact(3).enumerate() {
        let want = ground(p[0] as f64, p[2] as f64) + kerb.height;
        assert!((p[1] as f64 - want).abs() < 1e-3, "top vertex {i} at {} not {want}", p[1]);
        assert!(b.tops.normals[i * 3 + 1] > 0.99);
    }
    // the tops wind as the prism's top does (front face up).
    let mut prism = MeshArrays::new("ref");
    prism.prism(&islands[0].ring, 0.0, 1.0, [1.0; 3], true, false);
    let pf = prism.freeze();
    let wind = |f: &eo_landmarks::geometry::Frozen, t: &[u32]| {
        let v = |k: u32| [f.positions[k as usize * 3] as f64, f.positions[k as usize * 3 + 2] as f64];
        signed_area(&[v(t[0]), v(t[1]), v(t[2])]).signum()
    };
    let top_ref = pf.indices.chunks_exact(3).last().map(|t| wind(&pf, t)).unwrap();
    for t in b.tops.indices.chunks_exact(3) {
        assert_eq!(wind(&b.tops, t), top_ref, "a top triangle winds down");
    }
    // the kerb mesh is the faces (leaning out) and the kerb top band (up, a kerb over the street):
    // the renderer splits them into the street's kerb-face and kerb-top classes by that normal.
    let c: Vec<[f64; 2]> = islands.iter().map(|p| p.centroid()).collect();
    let (mut faces, mut bands) = (0, 0);
    for q in b.kerbs.positions.chunks_exact(3).zip(b.kerbs.normals.chunks_exact(3)) {
        let (p, n) = q;
        if n[1] > 0.99 {
            bands += 1;
            let want = ground(p[0] as f64, p[2] as f64) + kerb.height;
            assert!((p[1] as f64 - want).abs() < 1e-3, "band vertex at {} not {want}", p[1]);
            continue;
        }
        faces += 1;
        let near = c.iter().min_by(|a, b| (a[0] - p[0] as f64).hypot(a[1] - p[2] as f64).total_cmp(&(b[0] - p[0] as f64).hypot(b[1] - p[2] as f64))).unwrap();
        let out = [p[0] as f64 - near[0], p[2] as f64 - near[1]];
        assert!(out[0] * n[0] as f64 + out[1] * n[2] as f64 > 0.0, "a kerb face looks inward");
        assert!(n[1] > 0.0 && n[1] < 0.5, "the batter tilts the face up: {}", n[1]);
    }
    assert!(faces > 0 && bands > 0, "faces {faces}, band vertices {bands}");
}

#[test]
fn off_by_default() {
    assert!(!eo_landmarks::features::transit_stops());
}
