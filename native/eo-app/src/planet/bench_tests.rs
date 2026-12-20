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

/// Synthetic OSM-format package. At the 32-seat cap only one of the two
/// end seats fits. A real landing, replacement and cancellation share a cut.
#[test]
fn planet_furniture_walk_defers_occupied_replacement_and_cancels_return() -> Result<()> {
    use serde_json::json;
    use std::fs;

    let dir = std::env::temp_dir().join(format!("eo-seat-swap-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let cell = focus(parse_pos("52.5199759,13.4059575,0")?);
        let center = cell.point([0.5; 2]);
        let frame = LocalFrame::at(center);
        let point = |x, z| frame.world([x, 0., z]).geodetic().unwrap();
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
            let p = match id {
                1 => point(-15., 0.),
                2 => point(15., 0.),
                _ => point(((id - 3) % 6) as f64 * 3. - 7.5, ((id - 3) / 6) as f64 * 3. - 7.5),
            };
            elements.push(json!({
                "type":"node","id":id,"lat":p.lat(),"lon":p.lon(),"tags":{
                    "amenity":"bench","level":"0","addr:floor":"0","seats":"4","access":"yes",
                    "material":"wood","direction":"0","source":"survey","armrest":"no","backrest":"yes"}
            }));
        }
        let input = dir.join("seats.json");
        fs::write(&input, serde_json::to_vec(&json!({"elements":elements}))?)?;
        let path = package::cook_recipe(
            &input, center.lat(), center.lon(), eo_assets::region::OsmProfile::Berlin,
            false, false, false, true,
        )?;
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
        Ok(())
    })();
    fs::remove_dir_all(dir)?;
    result
}
