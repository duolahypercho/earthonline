//! Emit the eligible SF catalogue rows, or the confirmed vacant list IDs, as JSON.
use eo_data::{DataPaths, tree_sizes::TreeSizes};
use eo_props::{JsProps, tree_survey::survey_rows};

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    anyhow::ensure!(
        args.is_empty() || args == ["--vacant"],
        "usage: survey_rows [--vacant]"
    );
    // The export follows the source inventory, before world scaling.
    eo_data::groundscale::pin(1.0);
    let table = TreeSizes::load(&DataPaths::discover()?)?;
    let (rows, vacant) = survey_rows(&JsProps::load()?, &table)?;
    if args.is_empty() {
        println!("{}", serde_json::to_string(&rows)?);
    } else {
        println!("{}", serde_json::to_string(&vacant)?);
    }
    Ok(())
}
