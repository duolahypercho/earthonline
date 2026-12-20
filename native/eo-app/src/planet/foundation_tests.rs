//! Offline contact and rigid placement checks using real OSM wall runs.
use super::*;
use eo_assets::glb::unpack_normal;
use eo_player::world::layer;

fn check_site(e: &Exterior, cut: &Cut) -> Result<()> {
    let model = &e.model;
    let points = e.positions();
    let pose = e.placement.in_frame(cut.scene.frame);
    let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
    let origin = DVec3::from_array(pose.translation);
    let world = |p: [f32; 3]| origin + axes * DVec3::from_array(p.map(f64::from));
    let island = cut.island.as_ref().unwrap();
    let key = e.placement.object.key;
    assert_eq!(
        eo_assets::region::generated_revision(model),
        e.placement.resource.revision
    );
    assert_ne!(e.geometry_revision(), e.placement.resource.revision);
    assert_eq!(
        Bounds::from_points(points.iter().map(|v| v.map(f64::from))).unwrap(),
        e.placement.local_bounds
    );
    let mut before = 0f64;
    let mut after = 0f64;
    let mut contact = 0;
    let support = |p: DVec3| cut.ground.support(p.x, p.z).context("outside terrain");
    for ((&src, &fitted), &n) in model.positions.iter().zip(points).zip(e.normals()) {
        assert_eq!([src[0], src[2]], [fitted[0], fitted[2]]);
        assert_eq!(n >> 24, 0);
        assert!((unpack_normal(n).length() - 1.).abs() < 0.01);
        if src[1] >= 0.8 {
            assert_eq!(src, fitted);
        }
        if src[1] <= 0.02 {
            contact += 1;
            let p = world(fitted);
            let h = support(p)?;
            // The threshold extends below grade, the door clears it.
            before = before.max((world(src).y - h - f64::from(src[1])).abs());
            after = after.max((p.y - h - f64::from(src[1])).abs());
        }
    }
    let mut threshold = None;
    for t in e.collision.as_ref().unwrap().indices.chunks_exact(3) {
        let ids = [t[0], t[1], t[2]].map(|i| i as usize);
        let [a, b, c] = ids.map(|i| world(points[i]));
        let [u, v, w] = ids.map(|i| world(model.positions[i]));
        let n = (b - a).cross(c - a);
        assert!(
            n.dot((v - u).cross(w - u)) > 0.,
            "collapsed or reversed triangle on {key}"
        );
        // Verify the physical door landing, independent of the roof ray.
        if ids.iter().all(|&i| model.positions[i][1] == 0.02) && n.y > 0.01 {
            threshold = Some((a + b + c) / 3.);
        }
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            if model.positions[ids[i]][1] == 0. && model.positions[ids[j]][1] == 0. {
                let mid = (world(points[ids[i]]) + world(points[ids[j]])) * 0.5;
                after = after.max((mid.y - support(mid)?).abs());
            }
        }
    }
    let sill = threshold.context("no colliding threshold")?;
    let hit = island
        .world
        .raycast(sill + DVec3::Y * 0.01, -DVec3::Y, 0.02, layer::WORLD, None)
        .context("missing threshold contact")?;
    let err = hit.point.distance(sill);
    eprintln!(
        "foundation {key} {contact} low vertices, max grade error {before:.6} -> {after:.6} m, threshold collision {err:.6} m"
    );
    assert!(contact > 0 && before > 0.10 && after < 0.002 && err < 0.002);
    Ok(())
}

pub(super) fn check_rebase(cook: &mut Cook, cut: &Cut) -> Result<()> {
    let mut fits = std::collections::BTreeMap::new();
    for e in &cook.models {
        check_site(e, cut)?;
        fits.insert(e.placement.object.clone(), e.geometry_revision());
    }
    let next = cook.cook(
        GeoPos::new(-35.27795, 149.1196, 895.).unwrap(),
        Some(cut.scene.frame),
        true,
    )?;
    assert_ne!(cut.focus, next.focus);
    assert_eq!(cook.models.len(), fits.len());
    for e in &cook.models {
        assert_eq!(e.geometry_revision(), fits[&e.placement.object]);
        check_site(e, &next)?;
    }
    Ok(())
}

#[test]
fn pcg_fit_requires_same_pose_and_resident_support() -> Result<()> {
    tests::with_canberra("fit", |path| {
        let options = tests::region_options(path, false, "-35.278,149.1186,895")?;
        let mut cook = Cook::new(&options, None)?;
        let p = options.start.unwrap();
        let cut = cook.build(p, None)?;
        let previous = cook.models.clone();
        let next = GeoPos::new(-35.27795, 149.1196, 895.).unwrap();
        let rebased = cook.build(next, Some(cut.scene.frame))?;
        assert_ne!(cut.focus, rebased.focus);
        assert_eq!(previous.len(), 4);
        assert_eq!(cook.models.len(), previous.len());
        for (before, after) in previous.iter().zip(&cook.models) {
            assert_ne!(
                before.geometry_revision(),
                before.placement.resource.revision
            );
            assert!(std::ptr::eq(before.positions(), after.positions()));
            assert!(std::ptr::eq(before.normals(), after.normals()));
            assert_eq!(
                before.placement.local_bounds.min,
                after.placement.local_bounds.min
            );
            assert_eq!(
                before.placement.local_bounds.max,
                after.placement.local_bounds.max
            );
        }
        let mut shifted = previous[0].clone();
        let a = shifted.placement.anchor;
        shifted.placement.anchor = GeoPos::new(a.lat(), a.lon(), a.height() + 0.05).unwrap();
        shifted.fit_foundation_from(&cook.stream, &previous);
        assert_ne!(shifted.geometry_revision(), previous[0].geometry_revision());
        let mut fresh = shifted.clone();
        fresh.fit_foundation(&cook.stream);
        assert_eq!(fresh.geometry_revision(), shifted.geometry_revision());
        cook.build(GeoPos::new(-90., 0., 70.).unwrap(), None)?;
        let mut missing = previous[0].clone();
        missing.fit_foundation_from(&cook.stream, &previous);
        assert_eq!(
            missing.geometry_revision(),
            missing.placement.resource.revision
        );
        assert_eq!(missing.positions(), missing.model.positions);
        Ok(())
    })
}
