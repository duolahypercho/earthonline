//! Export exact inventory eligibility and native tree geometry counts for the field guide.
//! cargo run --release -p eo-props --example tree_catalog > ../tmp/nursery/models.json
use anyhow::{Result, ensure};
use eo_data::{DataPaths, tree_sizes::TreeSizes};
use eo_props::{arbor::species::SpeciesTable, survey_models as sm, tree_survey::TreeJoin};
use serde_json::json;

fn main() -> Result<()> {
    let paths = DataPaths::discover()?;
    let pack = std::env::args().any(|x| x == "--street-tree-pack");
    let world = eo_props::load_world(&paths)?;
    let scale = eo_data::groundscale::scale();
    let stand = [-6455.476 * scale, 1086.174 * scale];
    let positions: Vec<_> = (0..4)
        .map(|i| {
            let x = stand[0] + (i as f64 - 1.5) * 30.;
            [x, world.ground(x, stand[1]), stand[1]]
        })
        .collect();
    eprintln!("nursery positions: {positions:?}, ground scale {scale}");
    let st = SpeciesTable::get()?;
    let join = TreeJoin::new(&world, TreeSizes::load(&paths)?);
    let mut matches = vec![0usize; st.rows.len()];
    for id in 0..join.record.len() as u32 {
        if let Some(row) = join.photoreal_row(&world, id) {
            matches[row] += 1;
        }
    }
    sm::configure(true, true);
    sm::set_natural_leaves(true);
    sm::set_leaf_geometry(true);
    sm::set_botanical_box(true);
    sm::set_box_growth(true);
    sm::leaf_shapes::set(true);
    sm::collection::set_street_pack(pack)?;
    let mut sites = Vec::new();
    if pack {
        for (i, d) in world
            .js
            .trees
            .data
            .chunks_exact(world.js.trees.stride)
            .enumerate()
        {
            if let Some(row) = join.photoreal_row(&world, i as u32) {
                let key = &st.rows[row].key;
                if matches!(key.as_str(), "Cupressus macrocarpa" | "Corymbia citriodora") {
                    let [x, z] = [d[0] as f64 / 10., d[1] as f64 / 10.];
                    sites.push(json!({"key":key, "id":i, "pos":[x,world.ground(x,z),z],"form":world.js.trees.forms[d[2] as usize],"dbh":join.dbh_in.get(i)}));
                }
            }
        }
        let extra = sm::collection::specimens()?;
        eprintln!(
            "{} display models, {} candidate street poses",
            extra.len(),
            sites.len()
        );
    }
    let models = sm::models()?;
    let mut records = Vec::new();
    for (i, result) in sm::close_meshes()?.enumerate() {
        let (row, close) = result?;
        let model = &models[i];
        ensure!(
            row == model.row && matches[row] > 0,
            "unmatched survey mesh {row}"
        );
        let counts = model.lods.each_ref().map(|mesh| mesh.triangles());
        records.push(
            json!({"row":row,"key":st.rows[row].key,"matches":matches[row],
            "triangles":close.triangles(),"lods":counts}),
        );
    }
    ensure!(
        records.len() == models.len() && models.len() == matches.iter().filter(|n| **n > 0).count()
    );
    println!(
        "{}",
        json!({"sites":sites,"specimens":positions,"scale":scale,"models":records,"vacant":sm::vacant_ids()?.len()})
    );
    Ok(())
}
