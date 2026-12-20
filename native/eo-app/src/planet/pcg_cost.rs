//! CPU worker measurement on pinned, local extracts. Run alone with
//! --nocapture. There is no elapsed-time assertion on a shared machine.
use super::*;
use eo_assets::region::generated_revision;
use std::time::Instant;

fn micros(start: Instant) -> u128 {
    start.elapsed().as_micros()
}

#[test]
fn pcg_worker_cost() -> Result<()> {
    let (Some(campus), Some(berlin)) = (
        std::env::var_os("EO_PLANET_CANBERRA"),
        std::env::var_os("EO_PLANET_BERLIN"),
    ) else {
        eprintln!("optional local pair absent");
        return Ok(());
    };
    let grid = tests::grid();
    let registry = regional_gpu::registry(&grid, &eo_assets::kit::KitLibrary::load()?)?;
    let paths = DataPaths::discover()?;
    let terrain = Arc::new(eo_farshore::planet::terrain(&paths, None)?);
    for (name, file, at, next, draw, solid) in [
        (
            "canberra",
            campus,
            "-35.278,149.1186,895",
            "-35.27795,149.1196,895",
            66086,
            59966,
        ),
        (
            "berlin",
            berlin,
            "52.51994,13.405,100",
            "52.52062289,13.40471312,100",
            111624,
            103608,
        ),
    ] {
        let path = PathBuf::from(file);
        let opts = tests::region_options(&path, false, at)?;
        let p = opts.start.unwrap();
        let q = parse_pos(next)?;
        let start = Instant::now();
        let mut cook = Cook::new(&opts, Some(terrain.clone()))?;
        cook.palette = Some(registry.clone());
        let open = micros(start);
        let start = Instant::now();
        let a = cook.cook(p, None, true)?;
        let first = micros(start);
        let prev = cook.models.clone();
        let start = Instant::now();
        let b = cook.cook(q, Some(a.scene.frame), true)?;
        let warm = micros(start);
        assert_ne!(a.focus, b.focus);
        for cut in [&a, &b] {
            assert_eq!(cut.scene.buildings.indices.len(), 3 * draw);
            assert!(cut.island.is_some());
        }
        let mut bytes = 0usize;
        let mut verts = 0;
        let mut phys = 0;
        for site in &cook.models {
            let prior = prev
                .iter()
                .find(|e| e.placement.object == site.placement.object)
                .unwrap();
            assert!(Arc::ptr_eq(&prior.model, &site.model));
            assert_eq!(site.geometry_revision(), prior.geometry_revision());
            let m = &site.model;
            let c = site.collision.as_ref().unwrap();
            assert_eq!(generated_revision(m), site.placement.resource.revision);
            verts += m.positions.len();
            phys += c.indices.len();
            bytes += m.positions.capacity() * 12
                + m.normals.capacity() * 4
                + m.uv0.capacity() * 8
                + m.indices.capacity() * 4
                + c.indices.len() * 4;
            if site.geometry_revision() != site.placement.resource.revision {
                bytes += site.positions().len() * 16;
            }
            eprintln!(
                "identity {name} {} {:02x?}",
                site.placement.object.key,
                site.geometry_revision()
            );
        }
        assert_eq!(phys, 3 * solid);
        let pkg = cook.package.as_ref().unwrap();
        let cat = cook.osm.as_ref().unwrap();
        let mut build = 0;
        let mut resolve = 0;
        let mut fit = 0;
        let mut hot = 0;
        for _ in 0..3 {
            let start = Instant::now();
            let mut models = pkg.resolve_generated(&cook.stream, &[], None, |key, _| {
                let timer = Instant::now();
                let asset = cat.build(key)?;
                build += micros(timer);
                Ok(asset)
            })?;
            resolve += micros(start);
            let start = Instant::now();
            cat.fit_foundations(&cook.stream, &mut models, &[]);
            fit += micros(start);
            let start = Instant::now();
            let mut reuse = pkg.resolve_generated(&cook.stream, &models, None, |_, _| {
                anyhow::bail!("resident model rebuilt")
            })?;
            cat.fit_foundations(&cook.stream, &mut reuse, &models);
            hot += micros(start);
            assert_eq!(models.len(), cook.models.len());
            for ((a, b), c) in models.iter().zip(&reuse).zip(&cook.models) {
                assert_eq!(a.geometry_revision(), b.geometry_revision());
                assert!(std::ptr::eq(a.positions(), b.positions()));
                assert_eq!(b.geometry_revision(), c.geometry_revision());
            }
        }
        eprintln!(
            "pcg_cost {name} open_us={open} first_us={first} warm_us={warm} build_us={} resolve_us={} fit_us={} hot_us={} buffers={bytes} verts={verts} draw={draw} collision={solid}",
            build / 3,
            resolve / 3,
            fit / 3,
            hot / 3
        );
    }
    Ok(())
}

#[test]
fn pcg_sf_cost() -> Result<()> {
    let (builder, manifest, expected) = kit::pcg_fixture(27.35, 86.925)?;
    let mut elapsed = 0;
    let mut triangles = 0;
    for row in manifest["placements"].as_array().unwrap() {
        let key = row["key"].as_u64().unwrap().to_string();
        let pin = row["sha256"].as_str().unwrap();
        let digest =
            std::array::from_fn(|i| u8::from_str_radix(&pin[i * 2..i * 2 + 2], 16).unwrap());
        let t = Instant::now();
        let asset = builder.pinned(&key, digest)?;
        elapsed += micros(t);
        assert_eq!(generated_revision(&asset.model), digest);
        assert!(asset.collision.is_some());
        triangles += asset.model.indices.len() / 3;
    }
    assert_eq!(triangles, expected);
    eprintln!("pcg_cost sf build_us={elapsed} draw={triangles}");
    Ok(())
}
