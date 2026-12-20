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
    let detail = args.next();
    ensure!(
        args.next().is_none()
            && input.extension().is_some_and(|s| s == "json")
            && matches!(detail.as_deref(), None | Some("neighborhood")),
        "expected map.json latitude longitude [berlin|canberra] [neighborhood]"
    );
    if detail.is_some() {
        package::cook_recipe(&input, lat, lon, profile, true)?;
    } else {
        package::cook(&input, lat, lon, profile)?;
    }
    Ok(())
}
