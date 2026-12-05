//! The stations' layout for the art build (`StationBuild::layout`), on the
//! city's ground as `AccessSet::build` places it (`--subway`). JSON to stdout.
//!
//!   cargo run --release -p eo-landmarks --example subway_layout > embarcadero.layout.json

fn main() -> anyhow::Result<()> {
    let paths = eo_data::DataPaths::discover()?;
    let elevation = eo_data::ElevationGrid::load(&paths)?;
    let dims = eo_landmarks::subway::dimensions()?;
    let s = eo_landmarks::subway::station("Embarcadero")?;
    let b = eo_landmarks::subway_deck::build(s, dims, &|x, z| elevation.sample(x, z).unwrap_or(0.0))?;
    print!("{}", b.layout_json());
    Ok(())
}
