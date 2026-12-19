//! The procedural package adapter only consumes completed native rungs.
//! Street/frontage selection, planning, material grouping and the clamped
//! geometry all remain in eo-kit.
use anyhow::{Context, Result, ensure};
use eo_assets::{
    glb::{AlphaMode, CookedMaterial, CookedModel, CookedPart, pack_normal},
    kit::{KitLibrary, hex_to_linear},
};
use eo_kit::{
    city::KitCity,
    pipeline::{self, RungMesh},
};
use glam::{DVec3, Vec3};
use std::sync::Arc;

pub(super) struct Builder {
    city: Arc<KitCity>,
    materials: KitLibrary,
}

impl Builder {
    pub(super) fn new(city: Arc<KitCity>) -> Result<Self> {
        Ok(Self {
            city,
            materials: KitLibrary::load()?,
        })
    }

    pub(super) fn build(&self, key: &str) -> Result<CookedModel> {
        let i = self
            .city
            .records
            .iter()
            .position(|r| r.key == key)
            .context("unknown surveyed building")?;
        let rec = &self.city.records[i];
        let plan = pipeline::plan_building(rec, &self.city.world, i as u32, 0.)
            .context("building has no native plan")?;
        let origin = [plan.frame.centroid.x, 0., plan.frame.centroid.z];
        let mesh = pipeline::build_rung_with(&plan, 0, 0);
        self.from_rung(&mesh, origin)
    }

    /// Subtract the source site in double precision before indexing any
    /// destination cell. The receiving grade and yaw are applied later.
    fn from_rung(&self, mesh: &RungMesh, origin: [f64; 3]) -> Result<CookedModel> {
        let mut model = CookedModel {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
            ..Default::default()
        };
        for (name, tint, sink) in &mesh.groups {
            if sink.indices.is_empty() {
                continue;
            }
            ensure!(
                sink.positions.len() == sink.normals.len()
                    && sink.indices.len() % 3 == 0
                    && sink
                        .indices
                        .iter()
                        .all(|&i| (i as usize) < sink.positions.len()),
                "bad generated part"
            );
            let base = pipeline::base_material_name(name);
            let spec = self
                .materials
                .specs
                .get(base)
                .with_context(|| format!("unregistered kit material {base}"))?;
            let paint = tint
                .or_else(|| pipeline::material_tint(name))
                .and_then(|rgb| hex_to_linear(&format!("{rgb:06x}")));
            let color = paint
                .or_else(|| spec.base_tint.as_deref().and_then(hex_to_linear))
                .or(spec.atlas_mean_linear)
                .unwrap_or([1.; 3]);
            let alpha = spec
                .physical
                .as_ref()
                .filter(|p| p.transparent)
                .map_or(1., |p| p.opacity as f32);
            let material = model.materials.len() as u32;
            model.materials.push(CookedMaterial {
                name: name.clone(),
                base_color: [color[0] as f32, color[1] as f32, color[2] as f32, alpha],
                roughness: spec.rough as f32,
                metallic: spec.metal as f32,
                extensions: Default::default(),
                extension_maps: vec![],
                emissive: [0.; 3],
                emissive_strength: 1.,
                alpha_mode: if alpha < 1. {
                    AlphaMode::Blend
                } else {
                    AlphaMode::Opaque
                },
                alpha_cutoff: 0.5,
                double_sided: false,
            });
            let offset = model.positions.len() as u32;
            let first_index = model.indices.len() as u32;
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for (&pos, &normal) in sink.positions.iter().zip(&sink.normals) {
                let p = (DVec3::from_array(pos) - DVec3::from_array(origin)).as_vec3();
                let n = Vec3::from_array(normal);
                ensure!(
                    p.is_finite() && n.is_finite() && n.length_squared() > 0.,
                    "invalid generated vertex"
                );
                min = min.min(p);
                max = max.max(p);
                model.positions.push(p.to_array());
                model.normals.push(pack_normal(n.normalize()));
            }
            model
                .indices
                .extend(sink.indices.iter().map(|&i| i + offset));
            model.min = Vec3::from_array(model.min).min(min).to_array();
            model.max = Vec3::from_array(model.max).max(max).to_array();
            model.parts.push(CookedPart {
                material,
                first_index,
                index_count: sink.indices.len() as u32,
                min: min.to_array(),
                max: max.to_array(),
            });
            model.primitives += 1;
        }
        ensure!(!model.parts.is_empty(), "empty kit exterior");
        Ok(model)
    }
}

#[test]
fn planet_kit_uses_surveyed_groups_in_a_distant_cell() -> Result<()> {
    use super::{Cook, Options};
    use eo_assets::region::generated_revision;
    use eo_data::planet::*;
    let paths = eo_data::DataPaths::discover()?;
    let (_, city) = KitCity::load(&paths.repo_root).map_err(anyhow::Error::msg)?;
    let builder = Builder::new(Arc::new(city))?;
    let mut sites = Vec::new();
    let mut count = 0;
    for (i, key) in ["261416417", "268137823", "268147199"].iter().enumerate() {
        let a = builder.build(key)?;
        let rev = generated_revision(&a);
        assert_eq!(rev, generated_revision(&builder.build(key)?));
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
