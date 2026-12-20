//! Offline v2 manifest cook. Keep the source extract and its notice together.
#[path = "../src/planet/model.rs"]
mod model;
#[path = "../src/planet/osm.rs"]
mod osm;

#[path = "../src/planet/package.rs"]
mod package;
use anyhow::{Context, Result, ensure};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let input = PathBuf::from(
        args.next()
            .context("expected OSM map.json, latitude, longitude")?,
    );
    let lat: f64 = args.next().context("missing latitude")?.parse()?;
    let lon: f64 = args.next().context("missing longitude")?.parse()?;
    let profile = serde_json::from_value(serde_json::Value::String(
        args.next().unwrap_or_else(|| "berlin".into()),
    ))
    .context("unknown OSM profile")?;
    let mut neighborhood = false;
    let mut graded_roofs = false;
    let mut footways = false;
    let mut furniture = false;
    for detail in args {
        match detail.as_str() {
            "neighborhood" if !neighborhood => neighborhood = true,
            "graded-roofs" if !graded_roofs => graded_roofs = true,
            "footways" if !footways => footways = true,
            "furniture" if !furniture => furniture = true,
            _ => anyhow::bail!("unknown or repeated regional recipe: {detail}"),
        }
    }
    ensure!(
        input.extension().is_some_and(|s| s == "json"),
        "expected map.json latitude longitude [berlin|canberra|bay-area] [neighborhood [graded-roofs]] [footways] [furniture]"
    );
    ensure!(!graded_roofs || neighborhood, "graded-roofs requires neighborhood");
    if neighborhood || footways || furniture {
        package::cook_recipe(&input, lat, lon, profile, neighborhood, graded_roofs, footways, furniture)?;
    } else {
        package::cook(&input, lat, lon, profile)?;
    }
    Ok(())
}
