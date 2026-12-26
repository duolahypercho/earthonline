//! The procedural package adapter only consumes completed native rungs.
//! Street/frontage selection, planning, material grouping and the clamped
//! geometry all remain in eo-kit.
use super::model::ModelCook;
use anyhow::{Context, Result, ensure};
use eo_assets::glb::CookedModel;
use eo_kit::{city::KitCity, pipeline};
#[cfg(test)]
use glam::{DVec3, Vec3};
use std::sync::Arc;

pub(super) struct Builder {
    city: Arc<KitCity>,
    survey: Arc<eo_data::City>,
    models: ModelCook,
}

impl Builder {
    pub(super) fn new(city: Arc<KitCity>, survey: Arc<eo_data::City>) -> Result<Self> {
        Ok(Self {
            city,
            survey,
            models: ModelCook::new()?,
        })
    }

    fn geometry(&self, key: &str) -> Result<eo_kit::pcg::Geometry> {
        let i = self
            .city
            .records
            .iter()
            .position(|r| r.key == key)
            .context("unknown surveyed building")?;
        let building = self.survey.buildings.get(i).context("missing survey")?;
        ensure!(building.id == key, "survey and planner order disagree");
        let f = eo_data::osm_buildings::Footprint::from_city(building).context("not an OSM way")?;
        let r = eo_kit::pcg::record(
            f,
            eo_kit::pcg::SAN_FRANCISCO,
            Some(&self.city.records[i]),
            eo_data::lidar_buildings::get(key),
        )
        .map_err(anyhow::Error::msg)?;
        eo_kit::pcg::cook_package(&r, &self.city.world, i as u32).map_err(anyhow::Error::msg)
    }

    pub(super) fn pinned(&self, key: &str, pin: [u8; 32]) -> Result<eo_assets::region::Generated> {
        use eo_assets::region::{Generated, generated_revision};
        let pcg = self.geometry(key).and_then(|g| self.models.adapt(&g));
        if pcg
            .as_ref()
            .is_ok_and(|p| generated_revision(&p.model) == pin)
        {
            return pcg;
        }
        // Preserve existing packages only on an exact previous-cook digest.
        if let Ok(model) = self.build(key)
            && generated_revision(&model) == pin
        {
            return Ok(Generated {
                model,
                collision: None,
            });
        }
        pcg // The package resolver checks the digest before publication.
    }

    pub(super) fn build(&self, key: &str) -> Result<CookedModel> {
        let i = self
            .city
            .records
            .iter()
            .position(|r| r.key == key)
            .context("unknown surveyed building")?;
        let rec = &self.city.records[i];
        // Legacy digests describe the original city builder. Never let
        // a live city decoration switch alter the pinned fallback.
        let plan = eo_kit::pcg::with_city_infill(false, || {
            pipeline::plan_building(rec, &self.city.world, i as u32, 0.)
        })
        .context("building has no native plan")?;
        let origin = [plan.frame.centroid.x, 0., plan.frame.centroid.z];
        let mesh = eo_kit::condition::with(false, || pipeline::build_rung_with(&plan, 0, 0));
        self.models.from_rung(&mesh, origin)
    }
}

#[test]
fn planet_kit_uses_surveyed_groups_in_a_distant_cell() -> Result<()> {
    use super::{Cook, Options};
    use eo_assets::region::generated_revision;
    use eo_data::planet::*;
    let paths = eo_data::DataPaths::discover()?;
    let (survey, city) = KitCity::load(&paths.repo_root).map_err(anyhow::Error::msg)?;
    let builder = Builder::new(Arc::new(city), Arc::new(survey))?;
    let mut sites = Vec::new();
    let mut count = 0;
    for (i, key) in ["261416417", "268137823", "268147199"].iter().enumerate() {
        let a = builder.build(key)?;
        let rev = generated_revision(&a);
        assert_eq!(rev, generated_revision(&builder.build(key)?));
        // the live city's wall wear stays out of a pinned building
        assert_eq!(rev, generated_revision(&eo_kit::condition::with(true, || builder.build(key))?));
        assert!(a.parts.len() > 1 && a.indices.len() > 3);
        count += a.indices.len() / 3;
        let hash = eo_assets::glb::sha256_hex(&eo_assets::cache::encode(&a));
        eprintln!(
            "planet kit {key} {} groups {} triangles {hash}",
            a.parts.len(),
            a.indices.len() / 3
        );
        sites.push(serde_json::json!({"key":key.parse::<u64>()?,"building":format!("kit:{key}"),"sha256":hash,
            "lat":27.35,"lon":86.925+(i as f64-1.)*0.00035,"offset_m":0.,"yaw_deg":0.}));
    }
    let file = std::env::temp_dir().join(format!("eo-planet-kit-{}.json", std::process::id()));
    let mut doc = serde_json::json!({"source":"osm/way","version":2,"attribution":"OpenStreetMap contributors, test placements",
        "license":"ODbL 1.0","placements":sites});
    std::fs::write(&file, doc.to_string())?;
    let opts = Options {
        on: true,
        no_cache: true,
        package: Some(file.clone()),
        ..Default::default()
    };
    let mut cook = Cook::new(&opts, None)?;
    cook.builder = Some(builder);
    let pos = GeoPos::new(27.35, 86.925, 0.).unwrap();
    let cut = cook.cook(pos, None, true)?;
    assert_eq!(cut.scene.objects.len(), 3);
    assert_eq!(
        cut.scene
            .objects
            .iter()
            .map(|(_, r)| r.len() / 3)
            .sum::<usize>(),
        count
    );
    assert!(cut.island.is_some());
    for (placement, _) in &cut.scene.objects {
        let pose = placement.in_frame(cut.scene.frame);
        let [x, y, z] = pose.translation;
        assert!((cut.ground.support(x, z).unwrap() - y).abs() < 0.01);
        assert!(pose.bounds.min[1] < pose.bounds.max[1]);
    }
    let away = cook.build(GeoPos::new(-80., 90., 20.).unwrap(), Some(cut.scene.frame))?;
    assert!(away.scene.objects.is_empty() && cook.models.is_empty());
    doc["placements"][0]["sha256"] = serde_json::Value::String("0".repeat(64));
    std::fs::write(&file, doc.to_string())?;
    cook.package = Some(eo_assets::region::Package::open(&paths.repo_root, &file)?);
    std::fs::remove_file(file)?;
    assert!(
        matches!(cook.build(pos,Some(away.scene.frame)),Err(e) if e.to_string().contains("stale generated geometry"))
    );
    Ok(())
}

#[cfg(test)]
pub(super) fn pcg_fixture(lat: f64, lon: f64) -> Result<(Builder, serde_json::Value, usize)> {
    use eo_assets::region::generated_revision;
    use eo_data::{DataPaths, lidar_buildings, roof_colours};
    let root = DataPaths::discover()?.repo_root;
    let (survey, city) = KitCity::load(&root).map_err(anyhow::Error::msg)?;
    roof_colours::install(&root);
    let lidar = lidar_buildings::install(&root, Some(&eo_data::native_cache_dir()));
    let builder = Builder::new(Arc::new(city), Arc::new(survey))?;
    let mut sites = vec![];
    let mut triangles = 0;
    for (i, key) in ["261416417", "268137823", "268147199"].iter().enumerate() {
        let g = builder.geometry(key)?;
        let a = builder.models.adapt(&g)?;
        let rev = generated_revision(&a.model);
        assert_eq!(g.key, key.parse::<u64>()?);
        assert_eq!(g.source, "osm/way");
        assert_eq!(a.model.min, g.local_bounds[0].map(|x| x as f32));
        assert_eq!(a.model.max, g.local_bounds[1].map(|x| x as f32));
        assert_eq!(a.model.uv0.len(), a.model.positions.len());
        let mut corners = a.model.indices.iter();
        for (group, (_, _, mesh)) in g.mesh.groups.iter().enumerate() {
            for tri in 0..mesh.indices.len() / 3 {
                for expected in g.uv0(group, tri).unwrap() {
                    let i = *corners.next().unwrap() as usize;
                    assert_eq!(a.model.uv0[i], expected.map(|x| x as f32));
                }
            }
        }
        assert!(corners.next().is_none());
        let collision = a.collision.as_ref().unwrap();
        assert_eq!(collision.producer_revision, g.revision);
        let c = &collision.indices;
        assert_eq!(c.len(), 3 * g.collision().count());
        assert!(!c.is_empty() && c.len() < a.model.indices.len());
        for (idx, expected) in c.chunks_exact(3).zip(g.collision()) {
            for k in 0..3 {
                assert_eq!(
                    a.model.positions[idx[k] as usize],
                    expected[k].map(|x| x as f32)
                );
            }
        }
        let hash = eo_assets::glb::sha256_hex(&eo_assets::cache::encode(&a.model));
        assert_eq!(
            hash,
            rev.iter().map(|v| format!("{v:02x}")).collect::<String>()
        );
        assert_ne!(g.revision, rev);
        triangles += a.model.indices.len() / 3;
        eprintln!(
            "combined key={key} lidar_installed={} survey={} groups={} triangles={} collisions={} pin={hash} pcg={}",
            lidar.is_some(),
            lidar_buildings::get(key).is_some(),
            a.model.parts.len(),
            a.model.indices.len() / 3,
            c.len() / 3,
            g.revision
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect::<String>()
        );
        let longitude = (lon + (i as f64 - 1.) * 0.00035 + 180.).rem_euclid(360.) - 180.;
        sites.push(
            serde_json::json!({"key":g.key,"building":format!("kit:{key}"),"sha256":hash,
            "lat":lat,"lon":longitude,"offset_m":0.,"yaw_deg":([-27.,35.,91.][i])}),
        );
    }
    Ok((
        builder,
        serde_json::json!({"source":"osm/way","version":2,
        "attribution":"OpenStreetMap contributors, temporary integration test sites",
        "license":"ODbL 1.0","placements":sites}),
        triangles,
    ))
}

#[test]
fn planet_pcg_v2_roofs_and_residency() -> Result<()> {
    use super::{Cook, Options};
    use eo_assets::region::{Package, generated_revision};
    use eo_data::planet::*;
    use eo_player::world::layer;
    let (builder, mut doc, count) = pcg_fixture(27.35, 86.925)?;
    let path = std::env::temp_dir().join(format!("eo-planet-combined-{}.json", std::process::id()));
    std::fs::write(&path, doc.to_string())?;
    let opts = Options {
        on: true,
        no_cache: true,
        package: Some(path.clone()),
        ..Default::default()
    };
    let mut cook = Cook::new(&opts, None)?;
    cook.builder = Some(builder);
    let pos = GeoPos::new(27.35, 86.925, 0.).unwrap();
    let cut = cook.cook(pos, None, true)?;
    let island = cut.island.as_ref().unwrap();
    assert_eq!(cut.scene.objects.len(), 3);
    assert_eq!(
        cut.scene
            .objects
            .iter()
            .map(|(_, r)| r.len() / 3)
            .sum::<usize>(),
        count
    );
    let mut max_error = 0f64;
    for exterior in &cook.models {
        let b = &exterior.placement;
        assert_eq!(b.resource.revision, generated_revision(&exterior.model));
        let pose = b.in_frame(cut.scene.frame);
        let [x, y, z] = pose.translation;
        assert!((cut.ground.support(x, z).unwrap() - y).abs() < 0.01);
        let hit = island
            .world
            .raycast(
                DVec3::new(x, pose.bounds.max[1] + 1., z),
                -DVec3::Y,
                100.,
                layer::WORLD,
                None,
            )
            .context("no roof")?;
        let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
        let roof = exterior
            .collision
            .as_ref()
            .unwrap()
            .indices
            .chunks_exact(3)
            .filter_map(|tri| {
                let [a, b, c] = [0, 1, 2].map(|j| {
                    axes * Vec3::from_array(exterior.model.positions[tri[j] as usize]).as_dvec3()
                });
                let (u, v) = (b - a, c - a);
                let det = u.x * v.z - u.z * v.x;
                if det.abs() < 1e-10 {
                    return None;
                }
                let s = (a.z * v.x - a.x * v.z) / det;
                let t = (a.x * u.z - a.z * u.x) / det;
                (s >= 0. && t >= 0. && s + t <= 1.).then_some(y + a.y + s * u.y + t * v.y)
            })
            .max_by(f64::total_cmp)
            .context("no collision triangles at centre")?;
        let delta = (hit.point.y - roof).abs();
        eprintln!(
            "combined key={} roof above grade {:.5} m, collision error {:.6} m",
            b.object.key,
            roof - y,
            delta
        );
        assert!(roof > y + 0.5 && delta < 0.002);
        max_error = max_error.max(delta);
    }
    let tracked: Vec<_> = cook
        .models
        .iter()
        .map(|e| {
            (
                e.placement.object.clone(),
                e.placement.resource.clone(),
                e.placement.anchor,
                Arc::downgrade(&e.model),
                Arc::downgrade(e.collision.as_ref().unwrap()),
                e.collision.as_ref().unwrap().producer_revision,
            )
        })
        .collect();
    // The same non-OSM PCG records must use the registered palette once
    // the host supplies it, without changing the fitted collision geometry.
    cook.palette = Some(super::regional_gpu::registry(
        &super::tests::grid(),
        &eo_assets::kit::KitLibrary::load()?,
    )?);
    let warm = cook.cook(
        GeoPos::new(27.35003, 86.925, 0.).unwrap(),
        Some(cut.scene.frame),
        true,
    )?;
    assert_eq!(warm.scene.objects.len(), 3);
    assert_eq!(warm.scene.buildings.indices.len() / 3, count);
    assert_eq!(warm.scene.buildings.producer_revisions.len(), 3);
    assert_eq!(
        warm.scene.buildings.uv0.len(),
        warm.scene.buildings.vertices.len()
    );
    for (i, site) in cook.models.iter().enumerate() {
        assert_eq!(
            warm.scene.buildings.producer_revisions[i],
            site.collision.as_ref().unwrap().producer_revision
        );
    }
    for (id, resource, anchor, model, collision, revision) in &tracked {
        let resident = cook
            .models
            .iter()
            .find(|e| &e.placement.object == id)
            .unwrap();
        assert_eq!(&resident.placement.resource, resource);
        assert!(resident.placement.anchor.ecef().distance(anchor.ecef()) < 1e-6);
        assert_eq!(
            &resident.collision.as_ref().unwrap().producer_revision,
            revision
        );
        assert_ne!(revision, &resource.revision);
        assert!(Arc::ptr_eq(&resident.model, &model.upgrade().unwrap()));
        assert!(Arc::ptr_eq(
            resident.collision.as_ref().unwrap(),
            &collision.upgrade().unwrap()
        ));
    }
    let away = cook.build(GeoPos::new(-90., 0., 100.).unwrap(), Some(warm.scene.frame))?;
    assert!(away.scene.objects.is_empty() && cook.models.is_empty());
    assert!(
        tracked
            .iter()
            .all(|(_, _, _, m, c, _)| m.upgrade().is_none() && c.upgrade().is_none())
    );
    let back = cook.cook(pos, Some(away.scene.frame), true)?;
    assert_eq!(back.scene.objects.len(), 3);
    for (id, resource, _, _, _, revision) in &tracked {
        let resident = cook
            .models
            .iter()
            .find(|e| &e.placement.object == id)
            .unwrap();
        assert_eq!(&resident.placement.resource, resource);
        assert_eq!(
            &resident.collision.as_ref().unwrap().producer_revision,
            revision
        );
    }
    let key = doc["placements"][0]["key"].as_u64().unwrap().to_string();
    let g = cook.builder.as_ref().unwrap().geometry(&key)?;
    doc["placements"][0]["sha256"] =
        serde_json::Value::String(g.revision.iter().map(|v| format!("{v:02x}")).collect());
    std::fs::write(&path, doc.to_string())?;
    cook.package = Some(Package::open(
        &eo_data::DataPaths::discover()?.repo_root,
        &path,
    )?);
    std::fs::remove_file(path)?;
    assert!(
        matches!(cook.build(pos,Some(back.scene.frame)),Err(e) if e.to_string().contains("stale generated geometry"))
    );
    eprintln!(
        "combined 3 objects triangles={count} max_roof_error_m={max_error:.6} warm reuse, eviction, reload and pin rejection passed"
    );
    Ok(())
}
