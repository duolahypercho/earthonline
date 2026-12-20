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
