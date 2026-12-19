//! Offline v2 manifest cook. Keep the source extract and its notice together.
#[path = "../src/planet/model.rs"]
mod model;
#[path = "../src/planet/osm.rs"]
mod osm;

use anyhow::{Context, Result, ensure};
use eo_assets::{
    glb::sha256_hex,
    region::{OsmSource, generated_revision},
};
use std::{fs, io::Write, path::PathBuf};

fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|x| format!("{x:02x}")).collect()
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let input = PathBuf::from(
        args.next()
            .context("expected OSM map.json, latitude, longitude")?,
    );
    let lat: f64 = args.next().context("missing latitude")?.parse()?;
    let lon: f64 = args.next().context("missing longitude")?.parse()?;
    ensure!(
        args.next().is_none() && input.extension().is_some_and(|s| s == "json"),
        "expected map.json latitude longitude"
    );
    let path = input.with_extension("region");
    ensure!(
        fs::metadata(&input)?.len() <= 16 * 1024 * 1024,
        "OSM source exceeds 16 MiB"
    );
    let hash = sha256_hex(&fs::read(&input)?);
    let source = OsmSource {
        lat,
        lon,
        sha256: hash.clone(),
        profile: "berlin".into(),
    };
    let frame = source.frame()?;
    let catalog = osm::Catalog::open(&path, &source)?;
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
    let bytes = serde_json::to_vec_pretty(&serde_json::json!({
        "version":2,"source":"osm/way","attribution":attribution,"license":license,
        "osm":{"lat":lat,"lon":lon,"sha256":hash,"profile":source.profile},"placements":rows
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
    Ok(())
}
