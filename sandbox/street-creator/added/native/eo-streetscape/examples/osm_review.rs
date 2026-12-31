//! Compare any exported source tile with its original OSM way tags. This
//! does not load the game, emit geometry or change the input records.
#[path = "osm_review/allocations.rs"]
mod allocations;
use anyhow::{Context, Result, ensure};
use eo_streetscape::{
    ingest::SourceNetwork,
    osm_basis::{Tags, assess_tile},
};
use serde::Deserialize;
use std::{collections::HashMap, env, fs, path::PathBuf};
#[derive(Deserialize)]
struct Survey {
    ways: HashMap<String, Tags>,
}
fn main() -> Result<()> {
    let mut args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let snapshot = args.len() == 3 && args[2].as_os_str() == "--source-pass";
    if snapshot {
        args.pop();
    }
    ensure!(
        args.len() == 2,
        "osm_review tile/source.json survey.json [--source-pass]"
    );
    let network: SourceNetwork = serde_json::from_slice(&fs::read(&args[0])?).context("tile")?;
    let raw: Survey = serde_json::from_slice(&fs::read(&args[1])?).context("tags")?;
    let mut facts = assess_tile(&network.ways, &raw.ways);
    ensure!(
        facts.len() == network.ways.len(),
        "duplicate source ids within one tile"
    );
    if !snapshot {
        for w in &network.ways {
            if let Some(t) = raw.ways.get(&w.id) {
                allocations::check(facts.get_mut(&w.id).expect("source id"), w, t);
            }
        }
    }
    serde_json::to_writer(std::io::stdout().lock(), &facts)?;
    Ok(())
}
