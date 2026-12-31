//! Vehicle imports used only by the opt-in street proof.
use super::*;
use eo_agents::{
    catalog::{AgentsJs, Lod, read_verified},
    library::{CookOptions, Library, PeopleSource, cook_opts},
    motion::MotionRoots,
};
use std::borrow::Cow;

const BUS: &str = "/assets/vehicles/city-bus";

// The city-bus workshop annotates slots with descriptions after a pipe.
// Preserve all authored factors, indices, attributes and binary buffers.
fn normalize_slots(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut glb = gltf::binary::Glb::from_slice(bytes)?;
    let mut doc: Value = serde_json::from_slice(&glb.json)?;
    for material in doc["materials"].as_array_mut().context("bus materials")? {
        let name = material["name"].as_str().context("unnamed bus material")?;
        let label = name.split_once(" | ").map_or(name, |(slot, _)| slot);
        // The workshop suffix @own means retain the GLB factor, not an
        // engine finish preset. All remaining names go through registration.
        let role = label.strip_suffix("@own").unwrap_or(label);
        ensure!(
            eo_agents::automotive::SLOTS.iter().any(|s| s.0 == role),
            "unknown city-bus slot {role}"
        );
        material["name"] = json!(role);
    }
    glb.json = Cow::Owned(serde_json::to_vec(&doc)?);
    Ok(glb.to_vec()?)
}

// Unique, short-lived import root for the fleet loader. Only remove the
// three files created here, including on failed registration.
struct Import(PathBuf);
impl Drop for Import {
    fn drop(&mut self) {
        let folder = self.0.join("public").join(&BUS[1..]);
        for n in 0..3 {
            let _ = fs::remove_file(folder.join(format!("cityBus-lod{n}.glb")));
        }
        for dir in [
            folder,
            self.0.join("public/assets/vehicles"),
            self.0.join("public/assets"),
            self.0.join("public"),
            self.0.clone(),
        ] {
            let _ = fs::remove_dir(dir);
        }
    }
}

fn import_bus(root: &Path, cache: &Path, spec: &Value, lods: &mut Vec<Lod>) -> Result<Import> {
    let manifest: Value = serde_json::from_slice(&fs::read(
        root.join("public/assets/vehicles/city-bus/city-bus.provenance.json"),
    )?)?;
    fs::create_dir_all(cache)?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let dir = cache.join(format!(".bus-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir)?;
    let import = Import(dir);
    fs::create_dir_all(import.0.join("public").join(&BUS[1..]))?;
    lods.clear();
    for level in 0..3 {
        let url = format!("{BUS}/cityBus-lod{level}.glb");
        let entry = &manifest["outputs"][&url];
        let source = Lod {
            url,
            sha256: entry["sha256"]
                .as_str()
                .context("missing bus digest")?
                .to_owned(),
            bytes: entry["bytes"].as_u64().context("missing bus size")?,
        };
        if level == 0 {
            check_source(spec, &source)?;
        }
        let bytes = read_verified(root, &source.asset())?;
        let imported = normalize_slots(&bytes)?;
        let path = import.0.join(format!("public{}", source.url));
        fs::write(path, &imported)?;
        lods.push(Lod {
            url: source.url,
            sha256: eo_assets::glb::sha256_hex(&imported),
            bytes: imported.len() as u64,
        });
    }
    Ok(import)
}

fn check_source(spec: &Value, source: &Lod) -> Result<()> {
    ensure!(
        spec["asset"] == format!("public{}", source.url) && spec["sha256"] == source.sha256,
        "vehicle proof does not match the verified LOD0 asset"
    );
    Ok(())
}

pub(super) fn load(root: &Path, cache: &Path, spec: &Value) -> Result<Library> {
    let body = spec["body"].as_str().context("vehicle body")?;
    let mut js = AgentsJs::load_fleet(true)?;
    js.vehicles.retain(|id, _| id == body);
    let lods = &mut js.vehicles.get_mut(body).context("unknown body")?.lods;
    let import = if spec["asset"] == format!("public{BUS}/cityBus-lod0.glb") {
        ensure!(body == "cityBus", "invalid bus catalogue slot");
        Some(import_bus(root, cache, spec, lods)?)
    } else {
        check_source(spec, lods.first().context("missing fleet LOD0")?)?;
        None
    };
    let source = import.as_ref().map_or(root, |dir| dir.0.as_path());
    let lib = cook_opts(
        source,
        &js,
        &PeopleSource::Off,
        &MotionRoots::default(),
        CookOptions {
            fleet_v4: true,
            car_materials: true,
            gltf_materials: true,
            ..Default::default()
        },
    )?;
    ensure!(
        lib.meta.missing.is_empty(),
        "vehicle registration: {:?}",
        lib.meta.missing
    );
    Ok(lib)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workshop_labels_preserve_geometry_and_factors() -> Result<()> {
        let mut doc = json!({"materials":[{"name":"VehicleGlass@own | cabin","alphaMode":"BLEND","doubleSided":true}],
                            "meshes":[{"name":"wheel"}]});
        let input = gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Owned(serde_json::to_vec(&doc)?),
            bin: Some(Cow::Borrowed(&[0, 1, 2, 3])),
        }
        .to_vec()?;
        let bytes = normalize_slots(&input)?;
        let glb = gltf::binary::Glb::from_slice(&bytes)?;
        doc["materials"][0]["name"] = json!("VehicleGlass");
        assert_eq!(serde_json::from_slice::<Value>(&glb.json)?, doc);
        assert_eq!(glb.bin.as_deref(), Some(&[0, 1, 2, 3][..]));
        Ok(())
    }
}
