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
            .active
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
            assert_eq!(flight.active.focus, owner);
            let scene = flight.active.scene.clone();
            let ground = Arc::downgrade(&flight.active.ground);
            assert_eq!(scene.objects.len(), sites);
            let start = Instant::now();
            assert!(flight.key("KeyT"));
            tests::settle(&mut flight, &mut fly, &grid);
            let landing = start.elapsed();
            let swapped = !Arc::ptr_eq(&scene, &flight.active.scene);
            assert!(!swapped && flight.take_camera_cut());
            assert!(!flight.take_camera_cut());
            let island = flight.active.island.as_ref().context("missing collision")?;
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
                    flight.active.ground.frame.world([0.; 3])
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
            assert_ne!(flight.active.focus, owner);
            assert_eq!(flight.active.scene.objects.len(), sites);
            assert!(flight.active.island.is_none());
            assert!(ground.upgrade().is_none());
            assert!(!flight.take_camera_cut());
            let start = Instant::now();
            assert!(flight.key("Digit4"));
            tests::settle(&mut flight, &mut fly, &grid);
            let away = start.elapsed();
            assert!(flight.active.scene.objects.is_empty());
            let start = Instant::now();
            flight.jump = Some(here);
            tests::settle(&mut flight, &mut fly, &grid);
            let reenter = start.elapsed();
            assert_eq!(flight.active.scene.objects.len(), sites);
            for ((a, range), (b, other)) in scene.objects.iter().zip(&flight.active.scene.objects) {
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
        let old = flight.active.scene.clone();
        flight
            .tx
            .try_send(Work::Replace(orbit(), Some(old.frame), false))
            .unwrap();
        let cancelled = flight
            .rx
            .recv_timeout(std::time::Duration::from_secs(10))??;
        assert!(cancelled.scene.objects.is_empty());
        drop(cancelled);
        assert!(flight.key("KeyT"));
        tests::settle(&mut flight, &mut fly, &grid);
        assert!(!Arc::ptr_eq(&old, &flight.active.scene));
        assert_eq!(flight.active.scene.objects.len(), sites);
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
    let (send, delayed) = mpsc::sync_channel(1);
    f.rx = delayed;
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
    send.send(Err(anyhow::anyhow!("cancelled load"))).unwrap();
    f.advance(fly.eye, &mut fly, &grid)?;
    assert!(f.pending.is_none() && f.view(&fly, 1.).is_none());
    // A fault in the desired generation must still reach the player.
    f.pending = Some(remote);
    f.cancelled = false;
    send.send(Err(anyhow::anyhow!("active load"))).unwrap();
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
