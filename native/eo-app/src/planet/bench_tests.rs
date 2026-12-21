//! CPU checks for the opt-in region recipe. The end-to-end case uses
//! the attributed Berlin extract documented in native/README.md.
use super::*;
use eo_player::world::layer;

#[test]
fn planet_furniture_berlin_collision_and_retirement() -> Result<()> {
    let Some(path) = std::env::var_os("EO_PLANET_BERLIN_FURNITURE") else {
        eprintln!("SKIP optional Berlin furniture cook");
        return Ok(());
    };
    let mut opts = tests::region_options(&PathBuf::from(path), false, "52.5199759,13.4059575,100")?;
    opts.lumen = true;
    let p = opts.start.unwrap();
    let palette = regional_gpu::registry(&tests::grid(), &eo_assets::kit::KitLibrary::load()?)?;
    let mut off = Cook::new(&opts, None)?;
    off.palette = Some(palette.clone());
    let baseline = off.cook(p, None, true)?;
    assert!(
        baseline
            .scene
            .objects
            .iter()
            .all(|(p, _)| p.object.source.as_ref() == "osm/way")
    );

    opts.furniture = true;
    let mut cook = Cook::new(&opts, None)?;
    let missing = cook.build(p, None)?;
    assert_eq!(missing.scene.objects.len(), baseline.scene.objects.len());
    cook.palette = Some(palette);
    let cut = cook.cook(p, None, true)?;
    for current in [&baseline, &cut] {
        assert_eq!(
            current.scene.regional_trace_exteriors(),
            Some(current.scene.objects.len())
        );
    }
    let benches: Vec<_> = cook
        .models
        .iter()
        .filter(|e| e.placement.object.source.as_ref() == "osm/node")
        .collect();
    assert_eq!(benches.len(), 19);
    #[cfg(unix)]
    {
        assert!(baseline.seat_status(p).is_none());
        let anchor = benches.iter().find(|b| b.placement.object.key == 10196222643)
            .context("missing reference bench")?.placement.anchor;
        let seats = cut.seat_status(anchor).context("missing seat status")?;
        let near = &seats["nearest"];
        assert_eq!(seats["resident"], 19);
        assert!(seats["nodes"].as_array().unwrap().contains(&near["id"]));
        assert_eq!(near["id"], 10196222643_u64);
        assert_eq!(near["primitives"], 2);
        assert!(near["triangles"].as_u64().unwrap() > 0);
        assert!((near["world_hit_height_m"].as_f64().unwrap() - 0.453).abs() < 0.002);
    }
    assert_eq!(cut.scene.objects.len(), baseline.scene.objects.len() + 19);
    assert_eq!(
        cut.scene
            .buildings
            .primitives
            .iter()
            .filter(|p| p.key.source.as_ref() == "osm/node")
            .count(),
        38
    );
    for bench in &benches {
        assert!(Arc::ptr_eq(&bench.model, &benches[0].model));
        assert_eq!(bench.geometry_revision(), bench.placement.resource.revision);
        assert_eq!(
            bench.collision.as_ref().unwrap().indices.as_ref(),
            bench.model.indices.as_slice()
        );
    }

    let bench = benches
        .iter()
        .find(|e| e.placement.object.key == 10196222643)
        .context("missing reference bench")?;
    let pose = bench.placement.in_frame(cut.scene.frame);
    let origin = DVec3::from_array(pose.translation);
    assert!(origin.x.hypot(origin.z) < 0.001);
    let front = DVec3::from_array(pose.basis[2]);
    let start = origin + DVec3::Y * 0.6 + front * 0.03;
    let hit = |cut: &Cut| {
        cut.island
            .as_ref()
            .unwrap()
            .world
            .raycast(start, -DVec3::Y, 0.25, layer::WORLD, None)
    };
    assert!(hit(&baseline).is_none());
    let contact = hit(&cut).context("seat absent from player world")?;
    assert!((contact.point.y - origin.y - 0.453).abs() < 0.002);
    let site = bench.placement.object.clone();
    let weak = Arc::downgrade(&bench.model);
    let next = cook.build(parse_pos("52.51994,13.405,100")?, Some(cut.scene.frame))?;
    assert_ne!(next.focus, cut.focus);
    assert!(
        cook.models
            .iter()
            .any(|e| e.placement.object == site && weak.ptr_eq(&Arc::downgrade(&e.model)))
    );
    let far = cook.build(orbit(), Some(next.scene.frame))?;
    assert!(far.scene.objects.is_empty() && weak.upgrade().is_none());
    Ok(())
}

fn seat_package(
    dir: &std::path::Path,
    center: GeoPos,
    point: impl Fn(f64, f64) -> GeoPos,
    site: impl Fn(usize) -> GeoPos,
    bearing: f64,
) -> Result<PathBuf> {
    use serde_json::json;
    let geometry = [[-6., 20.], [6., 20.], [6., 30.], [-6., 30.], [-6., 20.]]
        .map(|[x, z]| {
            let p = point(x, z);
            json!({"lat":p.lat(),"lon":p.lon()})
        });
    let mut elements = vec![json!({
        "type":"way","id":101, "geometry":geometry,
        "tags":{"building":"apartments","building:levels":"3"}
    })];
    for id in 1..=33 {
        let p = site(id);
        elements.push(json!({
            "type":"node","id":id,"lat":p.lat(),"lon":p.lon(),"tags":{
                "amenity":"bench","level":"0","addr:floor":"0","seats":"4","access":"yes",
                "material":"wood","direction":bearing.to_string(),"source":"survey","armrest":"no","backrest":"yes"}
        }));
    }
    let input = dir.join("seats.json");
    std::fs::write(&input, serde_json::to_vec(&json!({"elements":elements}))?)?;
    package::cook_recipe(
        &input, center.lat(), center.lon(), eo_assets::region::OsmProfile::Berlin,
        false, false, false, true,
    )
}

/// Synthetic OSM-format package. At the 32-seat cap only one of the two
/// end seats fits. A real landing, replacement and cancellation share a cut.
#[test]
fn planet_furniture_walk_defers_occupied_replacement_and_cancels_return() -> Result<()> {
    use std::fs;

    let dir = std::env::temp_dir().join(format!("eo-seat-swap-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let cell = focus(parse_pos("52.5199759,13.4059575,0")?);
        let center = cell.point([0.5; 2]);
        let frame = LocalFrame::at(center);
        let point = |x, z| frame.world([x, 0., z]).geodetic().unwrap();
        let path = seat_package(&dir, center, point, |id| match id {
            1 => point(-15., 0.),
            2 => point(15., 0.),
            _ => point(((id - 3) % 6) as f64 * 3. - 7.5, ((id - 3) / 6) as f64 * 3. - 7.5),
        }, 0.)?;
        let start = point(-15., 2.);
        let opts = Options {
            on: true, no_cache: true, furniture: true, lumen: true, package: Some(path),
            start: GeoPos::new(start.lat(), start.lon(), 100.),
            ..Default::default()
        };
        let grid = tests::grid();
        let mut cook = Cook::new(&opts, None)?;
        cook.palette = Some(regional_gpu::registry(&grid, &eo_assets::kit::KitLibrary::load()?)?);
        let mut fly = FlyMode::default();
        let mut f = Flight::start_cooked(
            cook, &opts, GeoFrame::new(Frame::sf(), 1., 1.), &mut fly, &grid,
        )?;
        assert!(f.key("KeyT"));
        tests::settle(&mut f, &mut fly, &grid);
        let check = |cut: &Cut, expected: Option<u64>| {
            assert_eq!(cut.focus, cell);
            let count = 32 + usize::from(expected.is_some());
            assert_eq!(cut.scene.objects.len(), count);
            assert_eq!(cut.scene.regional_trace_exteriors(), Some(count));
            let island = cut.island.as_ref().unwrap();
            assert!(Arc::ptr_eq(&island.ground, &cut.ground));
            for (id, east) in [(1, -15.), (2, 15.)] {
                let visible = cut.scene.objects.iter().any(|(p, _)| {
                    p.object.source.as_ref() == "osm/node" && p.object.key == id
                });
                let [x, _, z] = cut.ground.frame.local(point(east, -0.03).ecef());
                let y = cut.ground.support(x, z).unwrap();
                let seat = island.world.raycast(
                    DVec3::new(x, y + 0.6, z), -DVec3::Y, 0.25, layer::WORLD, None,
                );
                assert_eq!(visible, Some(id) == expected);
                assert_eq!(seat.is_some(), visible);
            }
        };
        check(f.active(), Some(1));
        let old = f.active().scene.clone();
        // Place the capsule at the far end of the incoming seat. Its centre
        // clears the slats by 19 cm while its radius crosses the end.
        let step = |f: &mut Flight, fly: &mut FlyMode, east, south| -> Result<()> {
            let before = fly.eye;
            let g = &f.active().ground;
            let [x, _, z] = g.frame.local(point(east, south).ecef());
            let feet = DVec3::new(x, g.support(x, z).unwrap(), z);
            let w = f.walker.as_mut().unwrap();
            w.body.teleport_feet(feet);
            fly.eye = w.eye();
            f.advance(before, fly, &grid)
        };
        for south in [0., 0.05, -0.05] {
            step(&mut f, &mut fly, 16.15, south)?;
            assert!(f.pending.is_none() && Arc::ptr_eq(&old, &f.active().scene));
            assert!(fly.eye.distance(f.walker.as_ref().unwrap().eye()) < 0.001);
        }
        // Force the worker path used by a mandatory terrain replacement.
        // The obstructed arrival must be absent from all three consumers.
        let p = f.walker.as_ref().unwrap().position();
        f.request(p, Work::Replace(p, Some(old.frame), true), None)?;
        tests::settle(&mut f, &mut fly, &grid);
        check(f.active(), None);
        let old = f.active().scene.clone();
        step(&mut f, &mut fly, 16.15, 2.)?;
        assert!(f.pending.is_some() && Arc::ptr_eq(&old, &f.active().scene));
        tests::settle(&mut f, &mut fly, &grid);
        check(f.active(), Some(2));
        let current = f.active().scene.clone();
        assert!(!Arc::ptr_eq(&old, &current));

        step(&mut f, &mut fly, -15., 2.)?;
        assert!(f.pending.is_some());
        assert!(f.key("KeyT"));
        tests::settle(&mut f, &mut fly, &grid);
        assert!(f.pending.is_none() && f.walker.is_none());
        assert!(Arc::ptr_eq(&current, &f.active().scene));
        check(f.active(), Some(2));
        #[cfg(unix)]
        {
            let state = f.live_status(&fly);
            assert_eq!(state["view"], "flight");
            assert_eq!(state["collision"], false);
            assert_eq!(state["collision_retained"], true);
            assert!(state["contact"].is_null());
        }
        // Flying away from the cancelled swap retires the previous island,
        // whether the new position reuses or replaces the bench set.
        let before = fly.eye;
        fly.eye.y += 1.;
        f.advance(before, &mut fly, &grid)?;
        tests::settle(&mut f, &mut fly, &grid);
        assert!(f.active().island.is_none() && f.walker.is_none());
        #[cfg(unix)]
        assert_eq!(f.live_status(&fly)["collision_retained"], false);
        Ok(())
    })();
    fs::remove_dir_all(dir)?;
    result
}

#[test]
fn planet_furniture_rotated_row_releases_a_clear_walker() -> Result<()> {
    use std::fs;

    let dir = std::env::temp_dir().join(format!("eo-seat-rotated-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let cell = focus(parse_pos("52.5199759,13.4059575,0")?);
        let center = cell.point([0.5; 2]);
        let frame = LocalFrame::at(center);
        let axis = DVec3::new(1., 0., -1.).normalize();
        let front = DVec3::new(1., 0., 1.).normalize();
        let point = |x: f64, z: f64| {
            frame.world((axis * x + front * z).to_array()).geodetic().unwrap()
        };
        let path = seat_package(&dir, center, point, |id| match id {
            1 => point(-1.05, 0.),
            2 => point(1.05, 0.),
            _ => point(12. + ((id - 3) % 6) as f64 * 3., 3. + ((id - 3) / 6) as f64 * 3.),
        }, 135.)?;
        let start = point(-1.05, 0.20);
        let opts = Options {
            on: true, no_cache: true, furniture: true, lumen: true, package: Some(path),
            start: GeoPos::new(start.lat(), start.lon(), 100.),
            ..Default::default()
        };
        let grid = tests::grid();
        let mut cook = Cook::new(&opts, None)?;
        cook.palette = Some(regional_gpu::registry(&grid, &eo_assets::kit::KitLibrary::load()?)?);
        cook.furniture = false;
        let empty = cook.cook(start, None, true)?;
        let empty_scene = empty.scene.clone();
        cook.furniture = true;
        let mut fly = FlyMode::default();
        let mut f = Flight::start_cooked(
            cook, &opts, GeoFrame::new(Frame::sf(), 1., 1.), &mut fly, &grid,
        )?;
        assert!(f.key("KeyT"));
        tests::settle(&mut f, &mut fly, &grid);
        let old = f.active().scene.clone();
        let row: Vec<_> = old.objects.iter().filter(|(p, _)| {
            p.object.source.as_ref() == "osm/node" && matches!(p.object.key, 1 | 2)
        }).map(|(p, _)| p.in_frame(old.frame).bounds).collect();
        assert_eq!(row.len(), 2);
        // Start on the front slat and let the ordinary controller check
        // support. A ray-only landing can start inside the backrest.
        let landed = f.walker.as_ref().unwrap().body.feet();
        f.navigate(&mut fly, &std::collections::HashSet::new(), 1);
        assert!(f.walker.as_ref().unwrap().body.feet().distance(landed) < 0.03);

        // A real landing on the seat prevents the mandatory replacement.
        let w = f.walker.as_ref().unwrap();
        let feet = w.body.feet();
        let ground = f.active().ground.clone();
        assert!(w.body.grounded);
        assert!((feet.y - ground.support(feet.x, feet.z).unwrap()) > 0.35);
        let p = w.position();
        f.install(empty, p, &mut fly, &grid)?;
        assert!(Arc::ptr_eq(&old, &f.active().scene));
        assert!(f.held_seats.is_some());

        // Walk parallel to this diagonal row, including the midpoint of
        // the 2.10 m spacing. The old world boxes overlap the capsule for
        // the whole route, but the nearest wooden edge is 0.414 m away.
        let before = fly.eye;
        for i in -21..=21 {
            let [x, _, z] = ground.frame.local(point(i as f64 * 0.05, 0.65).ecef());
            let walker = f.walker.as_mut().unwrap();
            walker.body.teleport_feet(DVec3::new(x, ground.support(x, z).unwrap(), z));
            let body = walker.contact_bounds_in(ground.frame);
            let broad = row.iter().filter(|&&b| osm::bench::overlaps(b, body)).count();
            assert!(broad >= 1, "world box should overlap at sample {i}");
            if i == 0 { assert_eq!(broad, 2); }
            assert!(osm::bench::lost_contact(&old, &empty_scene, body).is_none(), "sample {i}");
        }
        fly.eye = f.walker.as_ref().unwrap().eye();
        f.advance(before, &mut fly, &grid)?;
        assert!(f.held_seats.is_none());
        tests::settle(&mut f, &mut fly, &grid);
        Ok(())
    })();
    fs::remove_dir_all(dir)?;
    result
}

#[test]
fn planet_furniture_walk_keeps_support_across_a_full_leaf() -> Result<()> {
    walk_across_leaf(false)
}

#[test]
fn planet_furniture_walk_holds_connected_seats_until_clear() -> Result<()> {
    walk_across_leaf(true)
}

fn walk_across_leaf(chain: bool) -> Result<()> {
    use std::{collections::HashSet, fs};

    let dir = std::env::temp_dir().join(format!("eo-seat-seam-{chain}-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let from = focus(parse_pos("52.5199759,13.4059575,0")?);
        let to = from.across(Edge::MaxU).0;
        let edge = from.point([1., 0.5]);
        let frame = LocalFrame::at(edge);
        // Aim the slats across the seam, with 25 cm between the survey
        // node and the leaf edge. Land on the front slat clear of the back.
        let local = |uv| DVec3::from_array(frame.local(from.point(uv).ecef()));
        let tangent = local([1., 0.51]) - local([1., 0.49]);
        let mut dir_x = tangent.cross(DVec3::Y).normalize();
        if dir_x.dot(local([0.5; 2])) > 0. { dir_x = -dir_x; }
        let front = DVec3::new(dir_x.z, 0., -dir_x.x);
        let point = |x: f64, z: f64| frame.world((dir_x * x + front * z).to_array()).geodetic().unwrap();
        let bearing = dir_x.z.atan2(dir_x.x).to_degrees().rem_euclid(360.);
        let path = seat_package(&dir, edge, point, |id| {
            if id == 1 { return point(-0.25, 0.); }
            let p = if chain && id <= 4 {
                point(-0.25 + (id - 1) as f64 * 2.1, 0.)
            } else {
                let offset = if chain { 12. } else { 5. };
                point(offset + ((id - 2) % 4) as f64 * 3., ((id - 2) / 4) as f64 * 3. - 10.5)
            };
            assert_eq!(focus(p), to);
            p
        }, bearing)?;
        let start = point(-0.25, 0.2);
        assert_eq!(focus(start), from);
        let opts = Options {
            on: true, no_cache: true, furniture: true, lumen: true, package: Some(path),
            start: GeoPos::new(start.lat(), start.lon(), 100.),
            ..Default::default()
        };
        let grid = tests::grid();
        let mut cook = Cook::new(&opts, None)?;
        cook.palette = Some(regional_gpu::registry(&grid, &eo_assets::kit::KitLibrary::load()?)?);
        // Save a real building-only cut for a return that cannot admit any
        // optional furniture. Its collision and trace lists agree.
        cook.furniture = false;
        let arrival = if chain { point(0.1, 0.2) } else { start };
        let empty = cook.cook(arrival, None, true)?;
        assert_eq!(empty.scene.regional_trace_exteriors(), Some(1));
        cook.furniture = true;
        let mut fly = FlyMode::default();
        let mut f = Flight::start_cooked(
            cook, &opts, GeoFrame::new(Frame::sf(), 1., 1.), &mut fly, &grid,
        )?;
        assert!(f.key("KeyT"));
        tests::settle(&mut f, &mut fly, &grid);
        let check = |f: &Flight, owner| {
            let cut = f.active();
            let w = f.walker.as_ref().unwrap();
            assert_eq!(cut.focus, owner);
            assert_eq!(cut.scene.regional_trace_exteriors(), Some(33));
            let seat = &cut.scene.objects[1].0; // first optional even if the prefix shrinks to one
            assert_eq!((seat.object.source.as_ref(), seat.object.key), ("osm/node", 1));
            assert_eq!(seat.owner(), from);
            let feet = w.body.feet();
            let h = seat.in_frame(cut.ground.frame).translation[1] + 0.453;
            let hit = cut.island.as_ref().unwrap().world.raycast(
                feet + 0.1 * DVec3::Y, -DVec3::Y, 0.2, layer::WORLD, None,
            ).unwrap();
            assert!((hit.point.y - h).abs() < 0.002 && (feet.y - h).abs() < 0.03);
            assert!(w.body.grounded);
        };
        check(&f, from);
        fly.yaw = dir_x.x.atan2(-dir_x.z);
        let forward = HashSet::from(["KeyW".to_owned()]);
        if chain {
            // A zero allowance at the outward seam. Walk along all four
            // live slats without queuing another cook at each small gap.
            let mut empty = Some(empty);
            let mut crossed = 0;
            for _ in 0..360 {
                let before = fly.eye;
                f.navigate(&mut fly, &forward, 1);
                let w = f.walker.as_ref().unwrap();
                let p = w.position();
                let x = DVec3::from_array(frame.local(p.ecef())).dot(dir_x);
                if focus(p) == to && empty.is_some() {
                    f.install(empty.take().unwrap(), p, &mut fly, &grid)?;
                } else {
                    f.advance(before, &mut fly, &grid)?;
                }
                if f.pending.is_some() {
                    assert!(x > 7., "retried before leaving the last seat at {x}");
                    break;
                }
                assert_eq!(f.active().focus, from);
                if x > 1.85 + crossed as f64 * 2.1 && crossed < 3 {
                    let island = f.active().island.as_ref().unwrap();
                    let feet = f.walker.as_ref().unwrap().body.feet();
                    let hit = island.world.raycast(
                        feet + DVec3::Y * 0.1, -DVec3::Y, 0.2, layer::WORLD, None,
                    ).context("missing support across the seam")?;
                    assert!(hit.point.y - island.ground.support(feet.x, feet.z).unwrap() > 0.35);
                    crossed += 1;
                }
            }
            assert_eq!(crossed, 3);
            assert!(f.pending.is_some());
            tests::settle(&mut f, &mut fly, &grid);
            assert_eq!(f.active().focus, to);
            return Ok(());
        }
        for _ in 0..24 {
            let before = fly.eye;
            f.navigate(&mut fly, &forward, 1);
            f.advance(before, &mut fly, &grid)?;
            if f.pending.is_some() { break; }
        }
        assert!(f.pending.is_some());
        tests::settle(&mut f, &mut fly, &grid);
        check(&f, to);
        // Feed the building-only result at the return seam. A failed
        // admission must keep the whole old cut, with no busy retries.
        let back = HashSet::from(["KeyS".to_owned()]);
        for _ in 0..4 {
            let before = fly.eye;
            f.navigate(&mut fly, &back, 1);
            let p = f.walker.as_ref().unwrap().position();
            if focus(p) == from {
                f.install(empty, p, &mut fly, &grid)?;
                break;
            }
            f.advance(before, &mut fly, &grid)?;
        }
        assert_eq!(focus(f.walker.as_ref().unwrap().position()), from);
        for _ in 0..5 {
            let before = fly.eye;
            f.navigate(&mut fly, &back, 1);
            f.advance(before, &mut fly, &grid)?;
            assert!(f.pending.is_none());
            check(&f, to);
        }
        for _ in 0..100 {
            let before = fly.eye;
            f.navigate(&mut fly, &back, 1);
            f.advance(before, &mut fly, &grid)?;
            if f.pending.is_some() { break; }
        }
        assert!(f.pending.is_some());
        tests::settle(&mut f, &mut fly, &grid);
        assert_eq!(f.active().focus, from);
        Ok(())
    })();
    fs::remove_dir_all(dir)?;
    result
}
