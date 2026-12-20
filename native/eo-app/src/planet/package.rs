//! Offline manifest writer shared by the command and the native fixture.
use super::osm;
use anyhow::{Context, Result, ensure};
use eo_assets::{
    glb::sha256_hex,
    region::{OsmProfile, OsmSource, generated_revision},
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|x| format!("{x:02x}")).collect()
}

pub(super) fn cook(input: &Path, lat: f64, lon: f64, profile: OsmProfile) -> Result<PathBuf> {
    cook_recipe(input, lat, lon, profile, false, false, false, false)
}

pub(super) fn cook_recipe(
    input: &Path,
    lat: f64,
    lon: f64,
    profile: OsmProfile,
    neighborhood: bool,
    graded_roofs: bool,
    footways: bool,
    furniture: bool,
) -> Result<PathBuf> {
    let path = input.with_extension("region");
    ensure!(
        fs::metadata(input)?.len() <= 16 * 1024 * 1024,
        "OSM source exceeds 16 MiB"
    );
    let hash = sha256_hex(&fs::read(input)?);
    let mut source = OsmSource {
        lat,
        lon,
        sha256: hash.clone(),
        profile,
        neighborhood,
        graded_roofs: None,
        footways,
        furniture_sha256: furniture.then(osm::bench::pin).transpose()?,
    };
    let frame = source.frame()?;
    let mut catalog = osm::Catalog::open(&path, &source)?;
    if graded_roofs {
        ensure!(neighborhood, "graded-roofs requires neighborhood");
        source.graded_roofs = Some(catalog.grade_ranges(frame)?);
        catalog = osm::Catalog::open(&path, &source)?;
    }
    let mut rows = vec![];
    let mut indices = 0;
    for key in catalog.keys() {
        let asset = catalog.build(key)?;
        let meta = asset.collision.context("missing producer metadata")?;
        let [x, _, z] = meta.origin;
        let p = frame.world([x, 0., z]).geodetic().context("bad site")?;
        indices += asset.model.indices.len();
        ensure!(indices <= 3_000_000, "exterior budget exceeded");
        println!(
            "osm/way {key} {:.8},{:.8} {} render, {} collision triangles",
            p.lat(),
            p.lon(),
            asset.model.indices.len() / 3,
            meta.indices.len() / 3
        );
        rows.push(serde_json::json!({"key":key.parse::<u64>()?, "building":format!("kit:{key}"),
            "lat":p.lat(),"lon":p.lon(),"offset_m":0.0,"yaw_deg":0.0,
            "sha256":hex(generated_revision(&asset.model)),"producer_sha256":hex(meta.producer_revision)}));
    }
    let attribution = "© OpenStreetMap contributors, https://www.openstreetmap.org/copyright";
    let license = "ODbL 1.0 https://opendatacommons.org/licenses/odbl/1-0/";
    let metadata = serde_json::to_value(&source)?;
    let bytes = serde_json::to_vec_pretty(&serde_json::json!({
        "version":2,"source":"osm/way","attribution":attribution,"license":license,
        "osm":metadata,"placements":rows
    }))?;
    let notice = path.with_extension("region.NOTICE.txt");
    ensure!(
        !notice.exists() && !path.exists(),
        "output exists, use a fresh source basename"
    );
    fs::File::create_new(&path)?.write_all(&bytes)?;
    writeln!(
        fs::File::create_new(notice)?,
        "{attribution}\n{license}\nOSM input {} SHA-256 {hash}\nRegion SHA-256 {}\nKeep the input extract and its source notice with this derived database.",
        input.file_name().unwrap().to_string_lossy(),
        sha256_hex(&bytes)
    )?;
    println!("{} ready", path.display());
    Ok(path)
}

#[cfg(test)]
#[test]
fn planet_package_footways_are_opt_in_and_pinned() -> Result<()> {
    use eo_assets::region::Package;
    use serde_json::{Value, json};

    let tmp = std::env::temp_dir().join(format!("eo-footway-package-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let result = (|| -> Result<()> {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/osm-derived/v1/canberra.json");
        let mut map: Value = serde_json::from_slice(&fs::read(fixture)?)?;
        // An additional synthetic OSM-format way exercises the same verified
        // extract and producer recipe as the existing building footprints.
        map["elements"].as_array_mut().unwrap().push(json!({
            "type":"way","id":9000000000000u64,
            "tags":{"highway":"footway","width":"1.5","surface":"asphalt"},
            "geometry":[{"lat":-35.278,"lon":149.1186},{"lat":-35.2781,"lon":149.1187}]
        }));
        let input = tmp.join("canberra.json");
        let bytes = serde_json::to_vec(&map)?;
        let source_hash = sha256_hex(&bytes);
        fs::write(&input, &bytes)?;
        let path = cook_recipe(&input, -35.278, 149.1186, OsmProfile::Canberra, false, false, true, false)?;
        let root = eo_data::DataPaths::discover()?.repo_root;
        let package = Package::open(&root, &path)?;
        let source = package.osm.as_ref().unwrap();
        assert!(source.footways);
        assert_eq!(source.sha256, source_hash);
        let catalog = osm::Catalog::open(&path, source)?;
        let paths = catalog.footways();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].key, 9000000000000);
        assert_eq!(paths[0].width_m, Some(1.5));
        assert_eq!(paths[0].surface.as_deref(), Some("asphalt"));
        assert!(paths[0].ground);
        let notice = fs::read_to_string(path.with_extension("region.NOTICE.txt"))?;
        assert!(notice.contains(&format!("OSM input canberra.json SHA-256 {source_hash}")));
        assert!(notice.contains(&format!("Region SHA-256 {}", sha256_hex(&fs::read(&path)?))));
        let mut manifest: Value = serde_json::from_slice(&fs::read(&path)?)?;
        let new_placements = manifest["placements"].clone();
        manifest["osm"].as_object_mut().unwrap().remove("footways");
        fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let legacy = Package::open(&root, &path)?;
        let legacy = legacy.osm.as_ref().unwrap();
        assert!(!legacy.footways);
        assert!(osm::Catalog::open(&path, legacy)?.footways().is_empty());
        assert_eq!(serde_json::to_value(legacy)?, manifest["osm"]);
        let no_footways = tmp.join("legacy.json");
        fs::write(&no_footways, &bytes)?;
        let legacy_path = cook(&no_footways, -35.278, 149.1186, OsmProfile::Canberra)?;
        let legacy_manifest: Value = serde_json::from_slice(&fs::read(legacy_path)?)?;
        assert_eq!(legacy_manifest["placements"], new_placements);
        assert_eq!(legacy_manifest["osm"], manifest["osm"]);
        let mut changed = bytes;
        changed.push(b' ');
        fs::write(&input, changed)?;
        assert!(osm::Catalog::open(&path, source).is_err());
        Ok(())
    })();
    fs::remove_dir_all(tmp)?;
    result
}
