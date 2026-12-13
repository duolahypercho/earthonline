//! Export the close Brisbane box geometry for an offline reference render.
//! Use `cargo run --release -p eo-props --example box_reference > ../tmp/box.json` from native.
use anyhow::{Context, Result, ensure};
use eo_props::{arbor::species::SpeciesTable, survey_models};
use serde::Serialize;
use std::io::{self, BufWriter, Write};

#[derive(Serialize)]
struct Reference<'a> {
    species: &'a str,
    positions: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    colors: &'a [[f32; 3]],
    uvs: &'a [[f32; 2]],
    part: &'a [u8],
    indices: &'a [u32],
}

fn main() -> Result<()> {
    let key = "Lophostemon confertus";
    let row = SpeciesTable::get()?
        .rows
        .iter()
        .position(|s| s.key == key)
        .context("missing Brisbane box survey row")?;
    let slot = survey_models::index(row).context("missing Brisbane box mesh")?;
    survey_models::configure(true, true);
    survey_models::set_natural_leaves(true);
    survey_models::set_leaf_geometry(true);
    survey_models::set_botanical_box(true);
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--box-growth" => survey_models::set_box_growth(true),
            "--no-box-growth" => survey_models::set_box_growth(false),
            _ => anyhow::bail!("unknown export option {arg}"),
        }
    }
    let (source, m) = survey_models::close_meshes()?
        .nth(slot)
        .context("missing close model")??;
    ensure!(source == row, "unexpected model order");
    eprintln!(
        "{key} row {row}, {} vertices and {} triangles",
        m.positions.len(),
        m.triangles()
    );
    let mut out = BufWriter::new(io::stdout().lock());
    serde_json::to_writer(
        &mut out,
        &Reference {
            species: key,
            positions: &m.positions,
            normals: &m.normals,
            colors: &m.colors,
            uvs: &m.uvs,
            part: &m.part,
            indices: &m.indices,
        },
    )?;
    out.flush()?;
    Ok(())
}
