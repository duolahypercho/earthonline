//! Bounded CPU replay. Use the whole-play tests for registered material
//! coverage. This smaller test can repeat eviction without loading SF assets.
use super::*;
use std::{collections::HashSet, time::Instant};

#[test]
fn planet_residency_transitions() -> Result<()> {
    for (name, position, sites) in [
        ("CANBERRA", "-35.278,149.1186,895", 4),
        ("BERLIN", "52.51994,13.405,100", 3),
    ] {
        let Some(path) = std::env::var_os(format!("EO_PLANET_{name}")) else {
            eprintln!("optional {name} schedule fixture absent");
            continue;
        };
        let options = tests::region_options(&PathBuf::from(path), false, position)?;
        let grid = tests::grid();
        let mut fly = FlyMode::default();
        let start = Instant::now();
        let mut flight = Flight::start(
            &options,
            None,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        let first = start.elapsed();
        let here = options.start.unwrap();
        let owner = focus(here);
        let near = flight
            .active()
            .scene
            .objects
            .iter()
            .map(|(p, _)| p)
            .find(|p| p.owner() != owner)
            .context("adjacent surveyed site")?
            .anchor;
        let near = GeoPos::new(near.lat(), near.lon(), here.height()).unwrap();
        let held = HashSet::from(["KeyW".to_string()]);
        for cycle in 0..3 {
            assert_eq!(flight.active().focus, owner);
            let scene = flight.active().scene.clone();
            let ground = Arc::downgrade(&flight.active().ground);
            assert_eq!(scene.objects.len(), sites);
            let start = Instant::now();
            assert!(flight.key("KeyT"));
            tests::settle(&mut flight, &mut fly, &grid);
            let landing = start.elapsed();
            let swapped = !Arc::ptr_eq(&scene, &flight.active().scene);
            assert!(!swapped && flight.take_camera_cut());
            assert!(!flight.take_camera_cut());
            let island = flight
                .active()
                .island
                .as_ref()
                .context("missing collision")?;
            assert!(Arc::ptr_eq(&ground.upgrade().unwrap(), &island.ground));
            assert!(flight.walker.is_some());
            let body = flight.walker.as_ref().unwrap().position().ecef();
            let start = Instant::now();
            for _ in 0..60 {
                let before = fly.eye;
                flight.navigate(&mut fly, &held, 1);
                flight.advance(before, &mut fly, &grid)?;
                assert!(flight.pending.is_none());
                let (cam, scene, _) = flight.view(&fly, 1.).unwrap();
                let eye = flight.walker.as_ref().unwrap().eye();
                assert!(eye.distance(cam.eye.as_dvec3()) < 0.001);
                assert_eq!(
                    scene.frame.world([0.; 3]),
                    flight.active().ground.frame.world([0.; 3])
                );
            }
            let walking = start.elapsed();
            let distance = flight
                .walker
                .as_ref()
                .unwrap()
                .position()
                .ecef()
                .distance(body);
            assert!((1.5..1.7).contains(&distance));
            assert!(flight.key("KeyT"));
            let start = Instant::now();
            flight.jump = Some(near);
            tests::settle(&mut flight, &mut fly, &grid);
            let boundary = start.elapsed();
            assert_ne!(flight.active().focus, owner);
            assert_eq!(flight.active().scene.objects.len(), sites);
            assert!(flight.active().island.is_none());
            assert!(ground.upgrade().is_none());
            assert!(!flight.take_camera_cut());
            let start = Instant::now();
            assert!(flight.key("Digit4"));
            tests::settle(&mut flight, &mut fly, &grid);
            let away = start.elapsed();
            assert!(flight.active().scene.objects.is_empty());
            let start = Instant::now();
            flight.jump = Some(here);
            tests::settle(&mut flight, &mut fly, &grid);
            let reenter = start.elapsed();
            assert_eq!(flight.active().scene.objects.len(), sites);
            for ((a, range), (b, other)) in scene.objects.iter().zip(&flight.active().scene.objects)
            {
                assert_eq!(
                    (a.anchor, &a.object, &a.resource, range),
                    (b.anchor, &b.object, &b.resource, other)
                );
            }
            eprintln!(
                "residency {name} cycle={cycle} us first={} land={} swapped={swapped} walk60={} boundary={} pole={} return={} bytes={}",
                first.as_micros(),
                landing.as_micros(),
                walking.as_micros(),
                boundary.as_micros(),
                away.as_micros(),
                reenter.as_micros(),
                scene.bytes(),
            );
        }
        // A replacement can complete on the worker after cancellation.
        // Drop that response without publishing it. Its fitted records are
        // empty, so landing must rebuild for the still visible package.
        let old = flight.active().scene.clone();
        flight.request(
            orbit(),
            Work::Replace(orbit(), Some(old.frame), false),
            None,
        )?;
        flight
            .done
            .recv_timeout(std::time::Duration::from_secs(10))?;
        let cancelled = flight.reply.take().unwrap().try_recv()??;
        flight.pending = None;
        assert!(cancelled.scene.objects.is_empty());
        drop(cancelled);
        assert!(flight.key("KeyT"));
        tests::settle(&mut flight, &mut fly, &grid);
        assert!(!Arc::ptr_eq(&old, &flight.active().scene));
        assert_eq!(flight.active().scene.objects.len(), sites);
        assert!(flight.walker.is_some());
        let start = Instant::now();
        assert!(flight.key("Digit5"));
        tests::settle(&mut flight, &mut fly, &grid);
        assert!(flight.view(&fly, 1.).is_none());
        eprintln!("residency {name} SF us {}", start.elapsed().as_micros());
    }
    Ok(())
}

#[test]
fn planet_residency_prioritizes_sf_over_cancelled_work() -> Result<()> {
    let grid = tests::grid();
    let mut fly = FlyMode::default();
    let mut f = Flight::start(
        &Options {
            on: true,
            no_cache: true,
            ..Default::default()
        },
        None,
        GeoFrame::new(Frame::sf(), 1., 1.),
        &mut fly,
        &grid,
    )?;
    // Hold the response rather than relying on a timing race with the worker.
    let (finished, delayed) = mpsc::sync_channel(1);
    f.done = delayed;
    let (send, reply) = mpsc::sync_channel(1);
    f.reply = Some(reply);
    let remote = parse_pos("0,179.99,20")?;
    f.pending = Some(remote);
    assert!(f.key("Digit5"));
    f.advance(fly.eye, &mut fly, &grid)?;
    assert!(f.view(&fly, 1.).is_none() && f.pending.is_some());
    #[cfg(unix)]
    assert_eq!(f.live_view(&fly), live::View::City);
    let before = fly.eye;
    fly.eye.x += 1.;
    f.advance(before, &mut fly, &grid)?;
    assert_eq!(fly.eye.x, before.x + 1.);
    assert!(send.send(Err(anyhow::anyhow!("cancelled load"))).is_err());
    finished.send(()).unwrap();
    f.advance(fly.eye, &mut fly, &grid)?;
    assert!(f.pending.is_none() && f.view(&fly, 1.).is_none());
    // A fault in the desired generation must still reach the player.
    f.pending = Some(remote);
    let (send, reply) = mpsc::sync_channel(1);
    f.reply = Some(reply);
    send.send(Err(anyhow::anyhow!("active load"))).unwrap();
    finished.send(()).unwrap();
    assert_eq!(
        f.advance(fly.eye, &mut fly, &grid).unwrap_err().to_string(),
        "active load"
    );
    Ok(())
}

#[test]
fn planet_residency_offline_package_controls() -> Result<()> {
    let missing = std::env::temp_dir().join(format!("absent-planet-{}.region", std::process::id()));
    assert!(!missing.exists());
    let here = "-35.278,149.1186,895";
    let off = tests::region_options(&missing, true, here)?;
    let terrain = Arc::new(eo_farshore::planet::terrain(&DataPaths::discover()?, None)?);
    let mut cook = Cook::new(&off, Some(terrain.clone()))?;
    let bare = cook.build(off.start.unwrap(), None)?;
    assert!(bare.scene.objects.is_empty() && bare.scene.triangles() > 0);
    assert!(bare.ground.support(0., 0.).is_some());
    let requested = tests::region_options(&missing, false, here)?;
    assert!(Cook::new(&requested, Some(terrain)).is_err());
    let disabled = crate::play::planet_options_for_test(
        &[
            "--play",
            "--no-planet",
            "--planet",
            "--planet-package",
            missing.to_str().unwrap(),
        ]
        .map(String::from),
    )?;
    assert!(!disabled.enabled(true) && !Options::default().enabled(true));
    assert!(!requested.enabled(false));
    Ok(())
}

fn route_options(a: &std::path::Path, b: &std::path::Path, off: bool) -> Result<Options> {
    let sf = Frame::sf();
    let start = format!("{},{},700", sf.center_lat, sf.center_lon);
    let mut line = vec![
        "--play",
        "--planet",
        "--planet-at",
        &start,
        "--no-planet-cache",
        "--planet-package",
        a.to_str().unwrap(),
        "--planet-package",
        b.to_str().unwrap(),
    ];
    if off {
        line.insert(1, "--no-planet-package");
    }
    crate::play::planet_options_for_test(&line.into_iter().map(String::from).collect::<Vec<_>>())
}

#[test]
fn planet_residency_multi_rejects_ambiguous_packages_and_honors_rollback() -> Result<()> {
    tests::with_canberra("route", |path| {
        let terrain = Arc::new(eo_farshore::planet::terrain(&DataPaths::discover()?, None)?);
        let duplicate = route_options(path, path, false)?;
        assert!(
            matches!(Cook::new(&duplicate, Some(terrain.clone())), Err(e) if e.to_string().contains("duplicate regional identity"))
        );
        let mut too_many = duplicate;
        for _ in 0..3 {
            too_many.add_package(path.to_owned());
        }
        assert!(
            matches!(Cook::new(&too_many, Some(terrain.clone())), Err(e) if e.to_string().contains("at most four"))
        );
        let absent = path.with_extension("missing.region");
        assert!(Cook::new(&route_options(path, &absent, false)?, Some(terrain.clone())).is_err());
        let off = route_options(&absent, path, true)?;
        let mut bare = Cook::new(&off, Some(terrain))?;
        assert!(bare.route.is_none() && bare.package.is_none() && bare.osm.is_none());
        assert!(
            bare.build(parse_pos("-35.278,149.1186,895")?, None)?
                .scene
                .objects
                .is_empty()
        );
        Ok(())
    })
}

#[test]
fn planet_residency_multi_flight_collision_and_return() -> Result<()> {
    use eo_player::world::layer;
    let (Some(campus), Some(berlin)) = (
        std::env::var_os("EO_PLANET_CANBERRA").map(PathBuf::from),
        std::env::var_os("EO_PLANET_BERLIN").map(PathBuf::from),
    ) else {
        eprintln!("SKIP optional Canberra and Berlin regional route");
        return Ok(());
    };
    let opts = route_options(&campus, &berlin, false)?;
    let grid = tests::grid();
    let mut cook = Cook::new(&opts, None)?;
    assert!(cook.package.is_none() && cook.osm.is_none() && cook.models.is_empty());
    cook.palette = Some(regional_gpu::registry(
        &grid,
        &eo_assets::kit::KitLibrary::load()?,
    )?);
    let mut fly = FlyMode::default();
    let mut flight = Flight::start_cooked(
        cook,
        &opts,
        GeoFrame::new(Frame::sf(), 1., 1.),
        &mut fly,
        &grid,
    )?;
    assert!(flight.active.is_none() && !flight.key("Digit8"));
    let mut campus_resources = None;
    for (key, path, sites) in [
        ("Digit6", &campus, 4),
        ("Digit7", &berlin, 3),
        ("Digit6", &campus, 4),
    ] {
        let retired = flight
            .active
            .as_ref()
            .map(|c| (Arc::downgrade(&c.scene), Arc::downgrade(&c.ground)));
        assert!(flight.key(key));
        tests::settle(&mut flight, &mut fly, &grid);
        if let Some((old_scene, old_ground)) = retired {
            assert!(old_scene.upgrade().is_none() && old_ground.upgrade().is_none());
        }
        let pkg = Package::open(&DataPaths::discover()?.repo_root, path)?;
        let cut = flight.active();
        assert_eq!(cut.package_revision, Some(pkg.revision));
        assert!(cut.island.is_none() && cut.scene.previous.is_none());
        assert_eq!(cut.scene.objects.len(), sites);
        assert_eq!(cut.scene.buildings.producer_revisions.len(), sites);
        assert!(!cut.scene.buildings.objects.is_empty());
        let resources = cut
            .scene
            .objects
            .iter()
            .map(|(p, _)| {
                assert!(pkg.members(p.owner()).any(|id| id == &p.object));
                (p.object.clone(), p.resource.clone(), p.anchor)
            })
            .collect::<Vec<_>>();
        if key == "Digit6" {
            let identity = (resources, cut.scene.buildings.producer_revisions.clone());
            if let Some(first) = &campus_resources {
                assert_eq!(&identity, first);
            } else {
                campus_resources = Some(identity);
            }
        }
        let scene = Arc::downgrade(&cut.scene);
        assert!(flight.key("KeyT"));
        tests::settle(&mut flight, &mut fly, &grid);
        let cut = flight.active();
        let island = cut.island.as_ref().context("regional collision")?;
        assert!(flight.walker.is_some() && Arc::ptr_eq(&island.ground, &cut.ground));
        assert!(Arc::ptr_eq(&scene.upgrade().unwrap(), &cut.scene));
        assert_eq!(cut.package_revision, Some(pkg.revision));
        let roofs = cut
            .scene
            .objects
            .iter()
            .filter(|(site, _)| {
                let pose = site.in_frame(cut.scene.frame);
                let [x, y, z] = pose.translation;
                let top = pose.bounds.max[1];
                island
                    .world
                    .raycast(
                        DVec3::new(x, top + 1., z),
                        -DVec3::Y,
                        top + 2. - y,
                        layer::WORLD,
                        None,
                    )
                    .is_some_and(|hit| hit.point.y > y + 1. && hit.point.y <= top + 0.002)
            })
            .count();
        assert!(roofs > 0, "no regional roof contact for {key}");
        eprintln!(
            "regional {key} sites={sites} groups={} roofs={roofs} bytes={}",
            cut.scene.buildings.objects.len(),
            cut.scene.bytes()
        );
    }
    let old = Arc::downgrade(&flight.active().scene);
    let collision = Arc::downgrade(&flight.active().ground);
    assert!(flight.key("Digit5"));
    tests::settle(&mut flight, &mut fly, &grid);
    assert!(flight.active.is_none() && flight.walker.is_none() && flight.view(&fly, 1.).is_none());
    assert!(old.upgrade().is_none() && collision.upgrade().is_none());
    // The next request may already be queued behind retirement.
    assert!(flight.key("Digit7"));
    tests::settle(&mut flight, &mut fly, &grid);
    assert_eq!(flight.active().scene.objects.len(), 3);

    // Cancel an in-flight departure from SF before any remote scene is installed.
    assert!(flight.key("Digit5"));
    tests::settle(&mut flight, &mut fly, &grid);
    assert!(flight.key("Digit6"));
    flight.advance(fly.eye, &mut fly, &grid)?;
    assert!(flight.pending.is_some());
    assert!(flight.key("Digit5"));
    flight.advance(fly.eye, &mut fly, &grid)?;
    assert!(flight.active.is_none() && flight.pending.is_some() && flight.reply.is_none());
    assert!(flight.view(&fly, 1.).is_none());
    Ok(())
}

#[test]
fn planet_residency_multi_pins_sources_through_eviction() -> Result<()> {
    use std::fs;
    let Some(berlin) = std::env::var_os("EO_PLANET_BERLIN").map(PathBuf::from) else {
        eprintln!("SKIP optional Berlin regional route");
        return Ok(());
    };
    tests::with_canberra("pins", |original| {
        let dir = std::env::temp_dir().join(format!("eo-region-pins-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let result = (|| -> Result<()> {
            let local = dir.join("campus.region");
            let source = local.with_extension("json");
            fs::copy(original, &local)?;
            let mut bytes = fs::read(original.with_extension("json"))?;
            bytes.push(b' ');
            fs::write(&source, &bytes)?;
            // A distant survey does not enter the parser at startup. Its
            // digest is mandatory before any geometry or contact is published.
            let mut cook = Cook::new(&route_options(&berlin, &local, false)?, None)?;
            let first = cook.build(parse_pos("52.51994,13.405,100")?, None)?;
            let model = Arc::downgrade(&cook.models[0].model);
            let collision = Arc::downgrade(cook.models[0].collision.as_ref().unwrap());
            let here = parse_pos("-35.278,149.1186,895")?;
            assert!(matches!(cook.build(here, Some(first.scene.frame)),
                Err(e) if e.root_cause().to_string().contains("digest mismatch")));
            assert!(model.upgrade().is_none() && collision.upgrade().is_none());
            assert!(cook.models.is_empty() && cook.package.is_none() && cook.osm.is_none());

            bytes.pop();
            fs::write(source, bytes)?;
            let mut manifest = fs::read(original)?;
            manifest.push(b' ');
            fs::write(&local, manifest)?;
            assert!(matches!(cook.build(here, None),
                Err(e) if e.to_string().contains("manifest changed after indexing")));
            fs::copy(original, &local)?;
            let ready = cook.build(here, Some(first.scene.frame))?;
            assert_eq!(ready.scene.objects.len(), 4);
            assert!(ready.scene.previous.is_none());
            let away = cook.build(orbit(), Some(ready.scene.frame))?;
            assert!(away.scene.objects.is_empty() && away.package_revision.is_none());
            assert!(cook.models.is_empty() && cook.package.is_none() && cook.osm.is_none());
            Ok(())
        })();
        fs::remove_dir_all(dir)?;
        result
    })
}

#[test]
fn planet_residency_cancel_drops_ready_and_late_cuts_without_advancing() -> Result<()> {
    let grid = tests::grid();
    let opts = Options {
        on: true,
        no_cache: true,
        ..Default::default()
    };
    let mut cook = Cook::new(&opts, None)?;
    for ready in [true, false] {
        let mut fly = FlyMode::default();
        let mut flight = Flight::start(
            &opts,
            None,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        // Hold either side of publication deterministically, using the actual
        // request channel and a real terrain, scene and collision island.
        let (tx, commands) = mpsc::sync_channel(3);
        flight.tx = tx;
        let (finished, done) = mpsc::sync_channel(1);
        flight.done = done;
        fly.yaw = 1.2;
        fly.pitch = 0.25;
        let pose = (fly.eye, fly.yaw, fly.pitch);
        let displayed = Arc::downgrade(&flight.active().scene);
        assert!(flight.key("Digit2"));
        flight.advance(fly.eye, &mut fly, &grid)?;
        let Command::Build {
            work: Work::Replace(target, _, _),
            reply,
            ..
        } = commands.try_recv()?
        else {
            anyhow::bail!("expected a replacement");
        };
        flight.advance(fly.eye, &mut fly, &grid)?;
        assert_eq!(pose, (fly.eye, fly.yaw, fly.pitch));
        assert!(Arc::ptr_eq(
            &displayed.upgrade().unwrap(),
            &flight.active().scene
        ));
        let replacement = cook.cook(target, None, true)?;
        assert!(replacement.island.is_some());
        let scene = Arc::downgrade(&replacement.scene);
        let ground = Arc::downgrade(&replacement.ground);
        let publish = move || {
            let delivered = reply.send(Ok(replacement)).is_ok();
            drop(reply);
            finished.send(()).unwrap();
            delivered
        };
        if ready {
            assert!(publish());
            flight.city_view();
            fly.leave();
        } else {
            flight.city_view();
            fly.leave();
            assert!(!publish());
        }
        // A parked player never calls advance again. Even a full result slot
        // must release both the old presentation and the unpublished island.
        assert!(!fly.on && flight.active.is_none());
        assert_eq!((pose.1, pose.2), (fly.yaw, fly.pitch));
        assert!(displayed.upgrade().is_none());
        assert!(scene.upgrade().is_none() && ground.upgrade().is_none());
        assert!(matches!(commands.try_recv(), Ok(Command::Retire)));
    }
    Ok(())
}

fn with_split_canberra(label: &str, check: impl FnOnce([PathBuf; 2]) -> Result<()>) -> Result<()> {
    use std::fs;
    tests::with_canberra(label, |original| {
        let dir = std::env::temp_dir().join(format!("eo-{label}-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let result = (|| -> Result<()> {
            // Two subsets of the same licensed survey, with the original
            // extract, recipe, producer pins and identical tangent origin.
            let manifest: serde_json::Value = serde_json::from_slice(&fs::read(original)?)?;
            let placements = manifest["placements"].as_array().unwrap();
            assert_eq!(placements.len(), 4);
            let paths = [dir.join("west.region"), dir.join("east.region")];
            let meta = Package::open(&DataPaths::discover()?.repo_root, original)?
                .osm.context("Canberra survey missing")?;
            for (path, rows) in paths.iter().zip(placements.chunks_exact(2)) {
                if let Some(grades) = &meta.graded_roofs {
                    // A graded survey pins one roof range per source building.
                    // Split its actual extract and cook both subsets with the
                    // original recipe. Truncating placements alone is invalid.
                    let bytes = fs::read(original.with_extension("json"))?;
                    assert_eq!(eo_assets::glb::sha256_hex(&bytes), meta.sha256);
                    let mut subset: serde_json::Value = serde_json::from_slice(&bytes)?;
                    subset["elements"].as_array_mut().context("OSM elements")?.retain(|e| {
                        e["type"] != "way"
                            || !placements.iter().any(|p| p["key"] == e["id"])
                            || rows.iter().any(|p| p["key"] == e["id"])
                    });
                    let input = path.with_extension("json");
                    fs::write(&input, serde_json::to_vec(&subset)?)?;
                    let output = package::cook_recipe(
                        &input, meta.lat, meta.lon, meta.profile, meta.neighborhood, true,
                        meta.footways, meta.furniture_sha256.is_some(),
                    )?;
                    assert_eq!(&output, path);
                    let part: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
                    assert_eq!(part["placements"].as_array().unwrap(), rows);
                    for field in ["profile", "neighborhood", "footways", "furniture_sha256"] {
                        assert_eq!(part["osm"][field], manifest["osm"][field], "{field}");
                    }
                    for p in rows {
                        let key = p["key"].as_u64().unwrap();
                        assert_eq!(part["osm"]["graded_roofs"][key.to_string()],
                            serde_json::json!(grades[&key]));
                    }
                    continue;
                }
                let mut part = manifest.clone();
                part["placements"] = rows.to_vec().into();
                fs::write(path, serde_json::to_vec(&part)?)?;
                fs::copy(original.with_extension("json"), path.with_extension("json"))?;
            }
            check(paths)
        })();
        fs::remove_dir_all(dir)?;
        result
    })
}

#[test]
fn planet_residency_pending_land_cancels_on_takeoff_and_sf_return() -> Result<()> {
    with_split_canberra("land-cancel", |paths| {
        let opts = route_options(&paths[0], &paths[1], false)?;
        let grid = tests::grid();
        let data = DataPaths::discover()?;
        let terrain = Arc::new(eo_farshore::planet::terrain(&data, None)?);
        let root = data.repo_root;
        let first = Package::open(&root, &paths[0])?;
        let second = Package::open(&root, &paths[1])?;
        assert_ne!(first.revision, second.revision);
        for (city, ready) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut fly = FlyMode::default();
            let mut f = Flight::start(
                &opts,
                Some(terrain.clone()),
                GeoFrame::new(Frame::sf(), 1., 1.),
                &mut fly,
                &grid,
            )?;
            assert_eq!(f.arrivals[0].0, f.arrivals[1].0);
            assert!(f.key("Digit6"));
            tests::settle(&mut f, &mut fly, &grid);
            let cut = f.active();
            assert_eq!(cut.package_revision, Some(first.revision));
            assert!(cut.island.is_none() && f.walker.is_none());
            let old_scene = Arc::downgrade(&cut.scene);
            let old_ground = Arc::downgrade(&cut.ground);
            let owner = cut.focus;
            let pose = (fly.eye, fly.yaw, fly.pitch);

            // Hold the actual landing request on either side of cancellation.
            // The real worker fits the island and publishes its normal done
            // event. Relay only the one-shot result so we can inspect it.
            let (tx, commands) = mpsc::sync_channel(3);
            let worker = std::mem::replace(&mut f.tx, tx);
            assert!(f.key("KeyT"));
            f.advance(fly.eye, &mut fly, &grid)?;
            assert!(f.pending.is_some() && f.reply.is_some());
            let Command::Build { work, clearance, preferred, reply } = commands.try_recv()? else {
                anyhow::bail!("missing landing request");
            };
            assert!(matches!(&work, Work::Land { .. }));
            assert_eq!(preferred, Some(first.revision));
            let publish = || -> Result<bool> {
                let (relay, result) = mpsc::sync_channel(1);
                worker.try_send(Command::Build { work, clearance, preferred, reply: relay })
                    .map_err(|_| anyhow::anyhow!("landing worker unavailable"))?;
                let landed = result.recv_timeout(std::time::Duration::from_secs(10))??;
                let island = landed.island.as_ref().context("cancel test needs a real island")?;
                assert_eq!(island.owner, owner);
                assert_eq!(landed.package_revision, Some(first.revision));
                assert!(Arc::ptr_eq(&island.ground, &old_ground.upgrade().unwrap()));
                assert!(Arc::ptr_eq(&landed.scene, &old_scene.upgrade().unwrap()));
                Ok(reply.send(Ok(landed)).is_ok())
            };
            let delayed = if ready {
                assert!(publish()?);
                None
            } else {
                Some(publish)
            };
            assert!(f.key(if city { "Digit5" } else { "KeyT" }));
            if city {
                f.advance(fly.eye, &mut fly, &grid)?;
                assert!(f.active.is_none() && f.view(&fly, 1.).is_none());
                assert!(f.take_camera_cut() && !f.take_camera_cut());
                #[cfg(unix)]
                {
                    let status = f.live_status(&fly);
                    assert_eq!(status["view"], "city");
                    for key in ["cell", "collision", "contact", "resident_geometry", "package_revision"] {
                        assert!(status.get(key).is_none(), "{key}");
                    }
                }
            } else {
                assert_eq!(pose, (fly.eye, fly.yaw, fly.pitch));
                assert!(Arc::ptr_eq(&old_scene.upgrade().unwrap(), &f.active().scene));
                assert!(f.active().island.is_none());
                #[cfg(unix)]
                {
                    let status = f.live_status(&fly);
                    assert_eq!(status["view"], "flight");
                    assert_eq!(status["collision"], false);
                    assert!(status["contact"].is_null());
                }
            }
            assert!(f.pending.is_some() && f.reply.is_none() && !f.grounded && f.walker.is_none());
            let retire = commands.try_recv()?;
            assert!(matches!(&retire, Command::Retire));
            // Re-enter before the old completion drains. SF visits the other
            // package at exactly the same origin. Takeoff re-lands in place.
            assert!(f.key(if city { "Digit7" } else { "KeyT" }));
            if let Some(publish) = delayed {
                let before = fly.eye;
                f.advance(before, &mut fly, &grid)?;
                assert!(f.pending.is_some() && f.jump.is_some() && f.walker.is_none());
                assert_eq!(fly.eye, before);
                assert!(!publish()?);
            }
            // Preserve FIFO: the cancelled build precedes retirement.
            worker.try_send(retire).map_err(|_| anyhow::anyhow!("retirement unavailable"))?;
            assert!(matches!(commands.try_recv(), Err(mpsc::TryRecvError::Empty)));
            f.tx = worker;
            if city {
                assert!(old_scene.upgrade().is_none() && old_ground.upgrade().is_none());
            }
            tests::settle(&mut f, &mut fly, &grid);
            if city {
                assert_eq!(f.active().package_revision, Some(second.revision));
                assert!(f.active().island.is_none() && f.walker.is_none());
                assert!(f.key("KeyT"));
                tests::settle(&mut f, &mut fly, &grid);
            }
            let expected = if city { &second } else { &first };
            let current = f.active();
            assert_eq!(current.package_revision, Some(expected.revision));
            assert_eq!(current.pinned, Some(expected.revision));
            assert_eq!(current.focus, owner);
            assert_eq!(current.scene.objects.len(), 2);
            for (site, _) in &current.scene.objects {
                assert!(expected.members(site.owner()).any(|id| id == &site.object));
            }
            let island = current.island.as_ref().context("re-entry lost collision")?;
            assert!(Arc::ptr_eq(&island.ground, &current.ground));
            assert_eq!(island.owner, owner);
            assert!(f.pending.is_none() && f.reply.is_none() && f.grounded);
            assert!(f.walker.as_ref().context("re-entry lost walker")?.eye().distance(fly.eye) < 1e-6);
            #[cfg(unix)]
            {
                let status = f.live_status(&fly);
                assert_eq!(status["view"], "walking");
                assert_eq!(status["collision"], true);
                assert_eq!(status["contact"]["cell"], status["cell"]);
                assert_eq!(status["contact"]["grounded"], true);
            }
            let last_scene = Arc::downgrade(&current.scene);
            let last_ground = Arc::downgrade(&current.ground);
            f.city_view();
            fly.leave();
            assert!(last_scene.upgrade().is_none() && last_ground.upgrade().is_none());
            assert!(old_scene.upgrade().is_none() && old_ground.upgrade().is_none());
            assert!(f.active.is_none() && f.walker.is_none() && !f.grounded);
            #[cfg(unix)]
            assert_eq!(f.live_view(&fly), live::View::Player);
        }
        Ok(())
    })
}

#[test]
fn planet_residency_same_origin_keys_pin_disjoint_surveys() -> Result<()> {
    with_split_canberra("overlap", |paths| {
        let opts = route_options(&paths[0], &paths[1], false)?;
        let grid = tests::grid();
        let mut fly = FlyMode::default();
        let mut flight = Flight::start(
            &opts,
            None,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        assert_eq!(flight.arrivals[0].0, flight.arrivals[1].0);
        let root = DataPaths::discover()?.repo_root;
        for (key, slot) in [("Digit6", 0), ("Digit7", 1), ("Digit6", 0)] {
            let expected = Package::open(&root, &paths[slot])?;
            let old = flight.active.as_ref().map(|c| Arc::downgrade(&c.scene));
            fly.yaw = 1.1;
            fly.pitch = 0.15;
            let pose = (fly.eye, fly.yaw, fly.pitch);
            assert!(flight.key(key));
            flight.advance(fly.eye, &mut fly, &grid)?;
            assert!(flight.pending.is_some());
            assert_eq!(pose, (fly.eye, fly.yaw, fly.pitch));
            tests::settle(&mut flight, &mut fly, &grid);
            assert_eq!((fly.yaw, fly.pitch), (0., -0.35));
            assert!(old.is_none_or(|scene| scene.upgrade().is_none()));
            let cut = flight.active();
            assert_eq!(cut.package_revision, Some(expected.revision));
            assert!(cut.scene.previous.is_none() && cut.island.is_none());
            assert_eq!(cut.scene.objects.len(), 2);
            for (site, _) in &cut.scene.objects {
                assert!(expected.members(site.owner()).any(|id| id == &site.object));
            }
            assert!(flight.key("KeyT"));
            tests::settle(&mut flight, &mut fly, &grid);
            assert!(flight.walker.is_some() && flight.active().island.is_some());
            assert_eq!(flight.active().package_revision, Some(expected.revision));
        }
        Ok(())
    })
}

#[test]
fn planet_residency_rechecks_cancelled_destination_after_same_cell_return() -> Result<()> {
    use std::{fs, time::Duration};
    with_split_canberra("revisit", |paths| {
        let opts = route_options(&paths[0], &paths[1], false)?;
        let grid = tests::grid();
        let mut fly = FlyMode::default();
        let mut flight = Flight::start(
            &opts,
            None,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        let wait = Duration::from_secs(10);
        let sibling = paths[1].with_extension("json");
        let source = fs::read(&sibling)?;
        // The second survey and its pins must be valid before cancellation.
        assert!(flight.key("Digit7"));
        tests::settle(&mut flight, &mut fly, &grid);
        let second = flight
            .active()
            .package_revision
            .context("missing second survey")?;

        for ready in [true, false] {
            assert!(flight.key("Digit6"));
            tests::settle(&mut flight, &mut fly, &grid);
            assert!(flight.key("KeyT"));
            tests::settle(&mut flight, &mut fly, &grid);
            let displayed = flight.active().scene.clone();
            let ground = flight.active().ground.clone();
            assert_ne!(flight.active().package_revision, Some(second));
            assert!(flight.walker.is_some());

            assert!(flight.key("Digit7"));
            flight.advance(fly.eye, &mut fly, &grid)?;
            if ready {
                // The worker has replaced its catalog and sent the new cut.
                flight.done.recv_timeout(wait)?;
            }
            assert!(flight.key("Digit6"));
            if !ready {
                flight.done.recv_timeout(wait)?;
            }
            assert!(!flight.finish(&mut fly, &grid)?);
            flight.advance(fly.eye, &mut fly, &grid)?;
            assert!(flight.pending.is_none() && Arc::ptr_eq(&displayed, &flight.active().scene));

            #[cfg(unix)]
            {
                let flight_status = flight.live_status(&fly);
                assert_eq!(flight_status["view"], "flight");
                assert_eq!(flight_status["collision"], false);
                assert_eq!(flight_status["collision_retained"], true);
                assert!(flight_status["contact"].is_null());
            }

            // Walk on the retained island without another cook that could
            // accidentally mask the discarded survey remaining resident.
            assert!(flight.key("KeyT"));
            flight.advance(fly.eye, &mut fly, &grid)?;
            assert!(flight.pending.is_none());
            let feet = flight
                .walker
                .as_ref()
                .context("retained landing")?
                .position()
                .ecef();
            let before = fly.eye;
            flight.navigate(&mut fly, &HashSet::from(["KeyW".to_owned()]), 8);
            flight.advance(before, &mut fly, &grid)?;
            assert!(flight.pending.is_none() && Arc::ptr_eq(&ground, &flight.active().ground));
            let walker = flight.walker.as_ref().context("lost walker")?;
            assert!(walker.position().ecef().distance(feet) > 0.1);
            assert!(walker.eye().distance(fly.eye) < 0.001);

            #[cfg(unix)]
            {
                let landed = flight.live_status(&fly);
                assert_eq!(landed["view"], "walking");
                assert_eq!(landed["collision"], true);
                assert_eq!(landed["collision_retained"], false);
                assert_eq!(landed["contact"]["cell"], landed["cell"]);
            }
            let changed = if ready { &sibling } else { &paths[1] };
            let original = fs::read(changed)?;
            let mut stale = original.clone();
            stale.push(b' ');
            fs::write(changed, stale)?;
            assert!(flight.key("Digit7"));
            flight.advance(fly.eye, &mut fly, &grid)?;
            flight.done.recv_timeout(wait)?;
            let err = flight.finish(&mut fly, &grid).unwrap_err();
            let reason = if ready {
                "digest mismatch"
            } else {
                "manifest changed after indexing"
            };
            assert!(err.root_cause().to_string().contains(reason), "{err:#}");
            assert!(Arc::ptr_eq(&displayed, &flight.active().scene));
            fs::write(changed, original)?;
            assert!(flight.key("Digit7"));
            tests::settle(&mut flight, &mut fly, &grid);
            assert_eq!(flight.active().package_revision, Some(second));
        }
        assert_eq!(fs::read(sibling)?, source);
        Ok(())
    })
}
