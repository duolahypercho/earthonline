use super::*;
use crate::{
    DataPaths, Frame,
    geo::{WGS84_A, WGS84_F},
};

#[test]
fn wgs84_axes_and_orbits() {
    assert_eq!(
        GeoPos::new(0., 0., 0.).unwrap().ecef(),
        Ecef([WGS84_A, 0., 0.])
    );
    for sign in [-1., 1.] {
        let pole = Ecef([0., 0., sign * (WGS84_A * (1. - WGS84_F) + 42.)])
            .geodetic()
            .unwrap();
        assert_eq!(pole.lat, sign * 90.);
        assert!((pole.h - 42.).abs() < 1e-8);
    }
    for lat in [-90., -89.9999999, -45., 0., 37.778, 89.999999, 90.] {
        for h in [-11000., 0., 400000., 35786000.] {
            let p = GeoPos::new(lat, 180., h).unwrap();
            assert_eq!(p, GeoPos::new(lat, -180., h).unwrap());
            let back = p.ecef().geodetic().unwrap();
            assert!(p.ecef().distance(back.ecef()) < 1e-7);
        }
    }
    assert!(GeoPos::new(91., 0., 0.).is_none());
    assert!(GeoPos::new(0., f64::NAN, 0.).is_none());
    assert!(Ecef([0.; 3]).geodetic().is_none());
}

#[test]
fn original_city_coordinates_survive_rebasing_and_migration() {
    for scale in [1.0, 1.25] {
        let game = GeoFrame::new(Frame::sf(), scale, scale);
        let xyz = [1234., 72., -4321.];
        let p = GeoPos::from_game(&game, xyz, None, -30.).unwrap();
        let back = p.ecef().geodetic().unwrap().to_game(&game, None, -30.);
        for (a, b) in xyz.into_iter().zip(back.p) {
            assert!((a - b).abs() < 1e-7);
        }
        let mut frame = LocalFrame::at(p);
        let body = frame.world([0.001, 0.002, -0.003]);
        assert!(frame.follow(body.geodetic().unwrap()).is_none());
        let other = GeoPos::new(37.7, -122.4, 400000.).unwrap();
        let old = frame.follow(other).unwrap();
        assert!(frame.world(frame.local(body)).distance(body) < 1e-8);
        let velocity = [3., 5., -2.];
        let rotated = old.rotate_into(frame, velocity);
        for (a, b) in velocity.into_iter().zip(frame.rotate_into(old, rotated)) {
            assert!((a - b).abs() < 1e-12);
        }
        // Always subtract before narrowing, including when orbiting.
        let near = frame.world([19.0001, 0.001, 60.0001]);
        let local = frame.local(near).map(|a| a as f32);
        assert!(frame.world(local.map(f64::from)).distance(near) < 0.00001);
    }
}

#[test]
fn address_space_and_complete_edges() {
    for raw in [0, 2, 6 << 61, 1 << 62] {
        assert!(CellId::from_raw(raw).is_none());
    }
    for face in 0..6 {
        for level in [0, 1, 2, 3, 16, 30] {
            let last = (1u32 << level) - 1;
            for i in [0, last / 3, last / 2, last] {
                for (x, y) in [(i, 0), (i, last), (0, i), (last, i)] {
                    let id = CellId::from_xy(face, level, x, y).unwrap();
                    assert_eq!(id.xy(), (face, x, y));
                    assert_eq!(id.level(), level);
                    assert_eq!(CellId::from_raw(id.raw()), Some(id));
                    assert_eq!(CellId::at(id.point([0.5; 2]), level), Some(id));
                    if let Some(parent) = id.parent() {
                        assert_eq!(parent.xy(), (face, x / 2, y / 2));
                        assert_eq!(
                            parent.children().unwrap()[((x & 1) + 2 * (y & 1)) as usize],
                            id
                        );
                    } else {
                        assert_eq!(id, CellId::roots()[face as usize]);
                    }
                    for edge in Edge::ALL {
                        let (other, back, rev) = id.across(edge);
                        assert_ne!(other, id);
                        assert_eq!(other.across(back), (id, edge, rev));
                        for t in [0., 0.25, 0.5, 0.75, 1.] {
                            assert_eq!(
                                id.point(edge.uv(t)),
                                other.point(back.uv(if rev { 1. - t } else { t }))
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(CellId::from_xy(0, 1, 0, 0).unwrap().raw(), 1 << 58);
    assert!(CellId::from_xy(1, 31, 0, 0).is_none());
}

#[test]
fn planet_relief_wrap_and_polar_limits() {
    let raster = Relief::load(&DataPaths::discover().unwrap()).unwrap();
    let height = |lat, lon| raster.height_msl(GeoPos::new(lat, lon, 0.).unwrap());
    assert!(height(30., 85.) > 3000.);
    assert!(height(0., -160.) < -2000.);
    for lat in [-89.99, -20., 0., 79.] {
        assert!((height(lat, 179.99999999) - height(lat, -179.99999999)).abs() < 0.001);
    }
    for sign in [-1., 1.] {
        assert!((height(sign * 89.999999, -44.) - height(sign * 90., 0.)).abs() < 0.001);
    }
}

fn source() -> Terrain {
    Terrain::new(Relief::load(&DataPaths::discover().unwrap()).unwrap(), 0.).unwrap()
}

fn check_cover(stream: &Stream) {
    let patches = stream.patches();
    let mut area = 0.;
    for (&id, patch) in patches {
        area += 0.25f64.powi(id.level() as i32);
        let mut ancestor = id;
        while let Some(parent) = ancestor.parent() {
            assert!(!patches.contains_key(&parent));
            ancestor = parent;
        }
        for (k, edge) in Edge::ALL.into_iter().enumerate() {
            let (peer, back, reverse) = id.across(edge);
            let parent = peer.parent().and_then(|p| patches.get(&p));
            assert_eq!(patch.coarse_edges[k], parent.is_some());
            let Some(other) = parent.or_else(|| patches.get(&peer)) else {
                // The adjacent patch was refined. Its touching children
                // must be leaves and check the edge from their side.
                let children = peer.children().unwrap();
                for t in [0., 1.] {
                    let [x, y] = back.uv(t);
                    assert!(patches.contains_key(&children[(x + 2. * y) as usize]));
                }
                continue;
            };
            let (_, x, y) = peer.xy();
            let n = INTERVALS;
            for i in 0..=n {
                let t = i as f64 / n as f64;
                let [a, b] = edge.uv(t).map(|u| (u * n as f64) as usize);
                let uv = back.uv(if reverse { 1. - t } else { t });
                let [s, r] = [0, 1].map(|j| {
                    let u = if parent.is_some() {
                        (uv[j] + ([x, y][j] % 2) as f64) * 0.5
                    } else {
                        uv[j]
                    };
                    u * n as f64
                });
                let p = other.point(s.floor() as usize, r.floor() as usize);
                let q = other.point(s.ceil() as usize, r.ceil() as usize);
                let expected = Ecef([0, 1, 2].map(|i| (p.0[i] + q.0[i]) * 0.5));
                assert!(
                    patch.point(a, b).distance(expected) < 1e-7,
                    "{id:?} {edge:?} {i}"
                );
            }
        }
    }
    assert_eq!(area, 6.);
}

#[test]
fn complete_frontier_while_loading_and_after_teleport() {
    let mut stream = Stream::new(TileStore::new(source(), None), 640).unwrap();
    let mut visible = std::collections::BTreeMap::new();
    for (lat, lon, range) in [
        (0., 45., 400000.),
        (37.778, -122.4194, 2.),
        (90., 0., 1.),
        (-89., -180., 100.),
        (-20., 120., 35786000.),
    ] {
        let eye = GeoPos::new(lat, lon, range).unwrap();
        let focus = CellId::at(eye, level_for_range(range).unwrap()).unwrap();
        let mut settled = false;
        for step in 0..100 {
            let budget = if step == 0 { 1 } else { 19 };
            let change = stream.pump(eye, focus, budget).unwrap();
            assert!(change.loads <= budget);
            assert!(stream.resident_count() <= 640);
            for id in change.removed {
                assert!(visible.remove(&id).is_some());
            }
            for patch in change.upserted {
                visible.insert(patch.tile.id, patch.coarse_edges);
            }
            assert_eq!(visible.len(), stream.patches().len());
            for (id, patch) in stream.patches() {
                assert_eq!(visible[id], patch.coarse_edges);
            }
            check_cover(&stream);
            if change.settled {
                settled = true;
                break;
            }
        }
        assert!(settled && visible.contains_key(&focus));
        let stable = stream.pump(eye, focus, 0).unwrap();
        assert!(stable.upserted.is_empty() && stable.removed.is_empty() && stable.loads == 0);
    }
}

#[test]
fn detail_covers_corner_sites_across_parent_and_face_boundaries() {
    let mut stream = Stream::globe(TileStore::new(source(), None)).unwrap();
    for (lat, lon) in [(-35.278, 149.1186), (0., 45.), (90., 0.), (-45., -180.)] {
        let eye = GeoPos::new(lat, lon, 700.).unwrap();
        let focus = CellId::at(eye, DETAIL_LEVEL).unwrap();
        assert!(stream.pump(eye, focus, 1280).unwrap().settled);
        assert!(stream.resident_count() <= 1280);
        check_cover(&stream);
        for e in Edge::ALL {
            let adjacent = focus.across(e).0;
            for next in Edge::ALL {
                let corner = adjacent.across(next).0;
                assert!(
                    stream.patches().contains_key(&corner),
                    "{focus:?} missing {corner:?}"
                );
            }
        }
    }
}

#[test]
fn bounded_under_pressure_and_cuts_cancel_obsolete_work() {
    let mut stream = Stream::new(TileStore::new(source(), None), 19).unwrap();
    let mut retained = None;
    for lon in [0., 90., 180., -90., 0.] {
        let p = GeoPos::new(0., lon, 3.).unwrap();
        let focus = CellId::at(p, 16).unwrap();
        let delta = stream.pump(p, focus, 5).unwrap();
        assert!(!delta.settled, "lon {lon}, loads {}", delta.loads);
        check_cover(&stream);
        retained.get_or_insert_with(|| {
            stream
                .patches()
                .values()
                .find(|p| p.tile.id.level() > 0)
                .unwrap()
                .clone()
        });
        assert!(stream.resident_count() <= 19);
    }
    let old = retained.unwrap();
    assert!(old.point(0, 0).geodetic().is_some());
    let high = GeoPos::new(89., 0., 1e7).unwrap();
    let delta = stream.pump(high, CellId::at(high, 0).unwrap(), 0).unwrap();
    assert!(delta.rebased && delta.settled && delta.loads == 0);
    assert_eq!(stream.patches().len(), 6);
    assert!(old.point(0, 0).geodetic().is_some());
}

#[test]
fn disk_cache_checks_content_and_recovers_from_damage() {
    let root = std::env::temp_dir().join(format!(
        "eo-planet-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let id = CellId::at(GeoPos::new(37.78, -122.4, 0.).unwrap(), 16).unwrap();
    let mut cold = TileStore::new(source(), Some(&root));
    let first = cold.load(id).unwrap();
    use std::io::{Read, Seek, SeekFrom, Write};
    let mut file = std::fs::File::options()
        .read(true)
        .write(true)
        .open(root.join("planet-v1/terrain.bin"))
        .unwrap();
    let len = file.metadata().unwrap().len();
    assert!(len <= TileStore::DISK_LIMIT);
    let slot = len - super::tile::BYTES as u64;
    let mut original = vec![0; super::tile::BYTES];
    file.seek(SeekFrom::Start(slot)).unwrap();
    file.read_exact(&mut original).unwrap();
    let mut warm = TileStore::new(source(), Some(&root));
    assert_eq!(warm.load(id).unwrap().point(4, 6), first.point(4, 6));
    assert_eq!(warm.hits, 1);
    let mut damaged = original.clone();
    damaged[52] ^= 1;
    for bytes in [&damaged[..], &damaged[..36]] {
        file.set_len(slot).unwrap();
        file.seek(SeekFrom::Start(slot)).unwrap();
        file.write_all(bytes).unwrap();
        assert_eq!(warm.load(id).unwrap().point(4, 6), first.point(4, 6));
        let mut repaired = Vec::new();
        file.seek(SeekFrom::Start(slot)).unwrap();
        file.read_to_end(&mut repaired).unwrap();
        assert_eq!(repaired, original);
    }
    assert_eq!(warm.cooks, 2);
    let mut terrain = source();
    let remote = CellId::at(GeoPos::new(0., -10., 0.).unwrap(), 16).unwrap();
    let before = terrain.revision(remote);
    terrain
        .mount(SfSurvey::load(&DataPaths::discover().unwrap(), 500.).unwrap())
        .unwrap();
    assert_eq!(before, terrain.revision(remote));
    let mut updated = TileStore::new(terrain, Some(&root));
    let changed = updated.load(id).unwrap();
    assert_ne!(changed.revision, first.revision);
    assert_ne!(changed.point(4, 6), first.point(4, 6));
    assert_eq!(updated.hits, 0);
    drop((cold, warm, updated, file));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn surveyed_identity_and_motion_bounds_survive_residency_changes() {
    use crate::{SEA_LEVEL_Y, tree_sizes::TreeSizes};
    let paths = DataPaths::discover().unwrap();
    let survey = SfSurvey::load(&paths, 500.).unwrap();
    let trees = TreeSizes::load(&paths).unwrap();
    let frame = GeoFrame::new(Frame::sf(), 1., 1.);
    let mut terrain = source();
    // Only the placement IDs and positions are surveyed. A synthetic
    // producer supplies this asymmetric motion envelope and transform.
    let mut objects = Vec::new();
    for key in [190157, 190158] {
        let tree = trees.trees.iter().find(|t| t.treeid == key).unwrap();
        let ground = survey.grid().sample_surveyed(tree.x, tree.z).unwrap();
        let p =
            GeoPos::from_game(&frame, [tree.x, ground, tree.z], Some(survey.grid()), 0.).unwrap();
        assert!((p.height() - (ground - SEA_LEVEL_Y)).abs() < 1e-6);
        let obj = Placement {
            object: ObjectId {
                source: "DataSF/TreeID".into(),
                key: key as u64,
            },
            resource: Resource {
                family: "Ficus microcarpa".into(),
                revision: [1; 32],
            },
            survey: Some(p),
            anchor: p,
            basis: [[0., 0., 2.], [0., 1., 0.], [-2., 0., 0.]],
            local_bounds: Bounds {
                min: [-1., 0., -3.],
                max: [1., 8., 2.],
            },
        };
        let instance = obj.in_frame(LocalFrame::at(p));
        for (v, w) in instance.bounds.min.into_iter().zip([-4., 0., -2.]) {
            assert!((v - w).abs() < 1e-8);
        }
        for (v, w) in instance.bounds.max.into_iter().zip([6., 8., 2.]) {
            assert!((v - w).abs() < 1e-8);
        }
        objects.push(obj);
    }
    terrain.mount(survey).unwrap();
    let mut stream = Stream::new(TileStore::new(terrain, None), 640).unwrap();
    let eye = objects[0].anchor;
    let mut previous = None;
    for pos in [eye, GeoPos::new(-37., 58., 2.).unwrap(), eye] {
        let delta = stream.pump(pos, CellId::at(pos, 16).unwrap(), 640).unwrap();
        assert!(delta.settled);
        let mut ids = std::collections::BTreeSet::new();
        for patch in delta.upserted {
            for obj in objects.iter().filter(|obj| obj.owner() == patch.tile.id) {
                let instance = obj.in_frame(patch.tile.frame);
                assert!(
                    patch
                        .tile
                        .frame
                        .world(instance.translation)
                        .distance(obj.anchor.ecef())
                        < 1e-7
                );
                assert!(ids.insert(obj.object.clone()));
            }
        }
        if pos == eye {
            assert_eq!(ids.len(), 2);
            if let Some(first) = previous.replace(ids.clone()) {
                assert_eq!(first, ids);
            }
        } else {
            assert_eq!(
                delta
                    .removed
                    .iter()
                    .filter(|&&id| id == objects[0].owner())
                    .count(),
                1
            );
        }
    }
}

#[test]
fn continuous_ground_while_crossing_survey_border() {
    let mut terrain = source();
    let survey = SfSurvey::load(&DataPaths::discover().unwrap(), 480.).unwrap();
    let edge = survey.grid().max_z();
    let at = |z| {
        let (lat, lon) = Frame::sf().unproject(0., z);
        GeoPos::new(lat, lon, 150.).unwrap()
    };
    let p = at(edge - 600.);
    let expected = survey.grid().sample_surveyed(0., edge - 600.).unwrap() - crate::SEA_LEVEL_Y;
    terrain.mount(survey).unwrap();
    assert!((terrain.sample_msl(p) - expected).abs() < 1e-7);
    for z in [edge, edge + 480.] {
        let a = terrain.sample_msl(at(z - 0.0001));
        let b = terrain.sample_msl(at(z + 0.0001));
        assert!((a - b).abs() < 0.001);
    }
    let mut stream = Stream::new(TileStore::new(terrain, None), 640).unwrap();
    let focus = |pos| CellId::at(pos, DETAIL_LEVEL).unwrap();
    let start = at(edge - 1024.);
    stream.pump(start, focus(start), 640).unwrap();
    for step in -1024..=1024 {
        let pos = at(edge + step as f64);
        let change = stream.pump(pos, focus(pos), 8).unwrap();
        let surface = stream
            .detail_surface(pos)
            .expect("ground already available before unrelated splits");
        let roundtrip = change
            .current
            .world(change.current.local(surface).map(|x| x as f32 as f64));
        assert!(roundtrip.distance(surface) < 0.001);
        let (id, uv) = CellId::locate(pos, 16).unwrap();
        assert!(
            id.point(uv)
                .ecef()
                .distance(GeoPos::new(pos.lat(), pos.lon(), 0.).unwrap().ecef())
                < 1e-7
        );
    }
}

#[test]
fn globe_residency_covers_all_faces_and_keeps_depth_separate() {
    let mut stream = Stream::globe(TileStore::new(source().with_sea_surface(), None)).unwrap();
    for (lat, lon, level) in [
        (37., -122., 3),
        (90., 0., 16),
        (-90., 0., 16),
        (0., 179.9999, 16),
        (0., -179.9999, 16),
    ] {
        let eye = GeoPos::new(lat, lon, 60.).unwrap();
        let id = CellId::at(eye, level).unwrap();
        let delta = stream.pump(eye, id, 1280).unwrap();
        assert!(delta.settled && stream.patches().contains_key(&id));
        assert!(stream.patches().keys().all(|k| k.level() >= 3));
        check_cover(&stream);
        assert!(stream.resident_count() <= 1280);
        assert_eq!(stream.pump(eye, id, 1280).unwrap().loads, 0);
        if lat == 0. {
            let h = stream
                .detail_surface(eye)
                .unwrap()
                .geodetic()
                .unwrap()
                .height();
            assert!(h.abs() < 0.001);
            assert!(stream.patches()[&id].tile.height_msl(8, 8) < -100.);
        }
    }
}

#[test]
fn graded_roof_ranges_bound_actual_detail_anchors() {
    let p = GeoPos::new(52.52076, 13.40519, 0.).unwrap();
    let frame = LocalFrame::at(GeoPos::new(52.52, 13.4055, 0.).unwrap());
    let mut stream = Stream::globe(TileStore::new(source(), None)).unwrap();
    let focus = CellId::at(p, DETAIL_LEVEL).unwrap();
    assert!(stream.pump(p, focus, 1280).unwrap().settled);
    let mut count = 0;
    let mut stitched = false;
    for (&id, patch) in stream.patches().iter().filter(|(id, _)| id.level() == DETAIL_LEVEL) {
        stitched |= patch.coarse_edges.iter().any(|&v| v);
        for uv in [[0.01, 0.06], [0.94, 0.99], [0.5, 0.5], [0.06, 0.01], [0.99, 0.94]] {
            let survey = id.point(uv);
            let [lo, hi] = anchor_range_mm(patch.tile.clone(), survey, frame).unwrap();
            let grade = stream.detail_surface(survey).unwrap().geodetic().unwrap();
            let anchor = GeoPos::new(survey.lat(), survey.lon(), grade.height()).unwrap();
            let mm = frame.local(anchor.ecef())[1] * 1000.;
            assert!(f64::from(lo) <= mm && mm <= f64::from(hi));
            count += 1;
        }
    }
    assert!(stitched && count > 0);
}
