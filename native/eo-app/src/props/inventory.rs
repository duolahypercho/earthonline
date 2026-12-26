//! One optional inventory join at the end of the street tile cook. The packed
//! instance is an input to the renderer. Only the ray witness can confirm a
//! submitted TLAS, arena slot or shadow query on a particular rendered frame.
use super::{GpuPropInstance, Key, Model, PropsWorld};
use anyhow::{Context, Result, ensure};
use eo_render::hlod_trees::{FarTree, PatchKey};
use serde_json::{Value, json};
use std::sync::OnceLock;

const ENV: &str = "EO_WIND_TREE_LIST_ID";
const TOLERANCE: f32 = 0.001;
static RECEIPT: OnceLock<Value> = OnceLock::new();

fn only<T>(mut items: impl Iterator<Item = T>) -> Option<T> {
    let one = items.next()?;
    items.next().is_none().then_some(one)
}

fn placed(world: &PropsWorld, id: u32) -> Result<(u32, [f64; 2])> {
    let list = &world.js.trees;
    ensure!(list.stride >= 2 && (id as usize) < list.data.len() / list.stride, "invalid list index");
    let f = world.furniture();
    let owner = f.tree_owner(world, id).context("no owning street ribbon")?;
    let entry = f.entry(world, owner as usize);
    let fate = only(entry.tree_fates.iter().filter(|t| t.id == id)).context("absent or duplicate tree fate")?;
    ensure!(fate.why == "placed", "walk refused tree ({})", fate.why);
    Ok((owner, fate.at))
}

type Settled = (u32, Option<[f64; 2]>);

fn locate(id: u32, settled: &[Settled], foot: [f64; 2]) -> Result<()> {
    let at = only(settled.iter().filter(|(i, _)| *i == id)).context("missing or duplicate list index")?.1;
    ensure!(at == Some(foot), "settled placement differs from street walk");
    ensure!(settled.iter().filter(|(_, p)| *p == at).count() == 1, "shared settled foot");
    Ok(())
}

fn resolve(world: &PropsWorld, id: u32, key: Key, props: &[eo_props::Prop], settled: &[Settled],
    instances: &[GpuPropInstance], far: &[(PatchKey, FarTree)], expect_far: bool,
) -> Result<Value> {
    let (ribbon, foot) = placed(world, id)?;
    locate(id, settled, foot)?;
    ensure!(eo_street::tile_key(foot[0], foot[1]) == key, "wrong tile owner");
    let join = world.furniture().tree_join.as_ref().context("missing DataSF join")?;
    let row = join.record[id as usize].context("no survey row")?;
    let tree = &join.table.trees[row as usize];
    let list = &world.js.trees;
    let scale = eo_data::groundscale::scale();
    let pack = |a: f64| ((a * 10.).round() * scale).round() as i32;
    let cell = [pack(tree.x), pack(tree.z)];
    // A loose nearest-DBH join, even with a matching genus, cannot establish
    // identity. Check both original lists in their actual packed frame.
    ensure!(only(list.data.chunks_exact(list.stride).enumerate().filter(|(_, p)| p[..2] == cell))
        .is_some_and(|(i, _)| i == id as usize), "unmatched or duplicate exported cell");
    ensure!(only(join.table.trees.iter().filter(|t| t.treeid == tree.treeid
        || [pack(t.x), pack(t.z)] == cell)).is_some(), "duplicate DataSF cell or identifier");
    ensure!(join.record.iter().filter(|&&k| k == Some(row)).count() == 1, "ambiguous survey join");
    let prop = only(props.iter().filter(|p| matches!(p.model, Model::Tree | Model::Palm)
        && [p.pos[0], p.pos[2]] == foot)).context("missing or multiple tree props")?;
    ensure!(prop.model == Model::Tree, "not a street tree");
    let pos = prop.pos.map(|v| v as f32);
    let (offset, g) = only(instances.iter().enumerate().filter(|(_, g)| {
        eo_render::rt_leaf::is_traced_instance(g.model)
            && (g.pos[0] - pos[0]).hypot(g.pos[2] - pos[2]) <= TOLERANCE
    })).context("missing or ambiguous traced prop")?;
    let (street, arbor) = eo_props::arbor::untag_variant(prop.variant);
    ensure!(g.pos == pos && g.yaw == prop.yaw as f32 && g.variant == u32::from(street)
        && eo_render::props_lib::is_rt_tree_model(g.model), "packed pose mismatch");
    ensure!(g.pos.iter().chain(&g.scale).all(|a| a.is_finite()) && g.yaw.is_finite()
        && g.scale.iter().all(|&a| a != 0.), "invalid tree pose");
    let far_pos = if expect_far {
        let (_, f) = only(far.iter().filter(|(k, _)| *k == PatchKey::Street(id)))
            .context("missing or duplicate far owner")?;
        ensure!(f.height > 0. && f.crown > 0. && f.pos == pos, "hidden or displaced far owner");
        Some(f.pos)
    } else { None };
    let [x, _, z] = g.pos;
    Ok(json!({
        "stage":"cooked_prop", "gpu_submitted":false, "source":"DataSF/tkzw-k3nq",
        "tree_id":tree.treeid, "list_id":id, "survey_row":row, "species":join.species(id),
        "survey_unscaled_xz_m":[tree.x,tree.z], "list_scaled_dm":cell, "ground_scale":scale,
        "ribbon":ribbon, "tile":key, "placed_m":prop.pos, "far_pos":far_pos, "tile_offset":offset,
        "position":g.pos, "yaw":g.yaw, "scale":g.scale, "model":g.model, "variant":g.variant,
        "arbor_slot":arbor, "survey_model_row":join.photoreal_row(world, id),
        "selector":format!("{x},{z},{TOLERANCE},{},{}", g.model, g.variant),
    }))
}

pub(super) fn observe(world: &PropsWorld, key: Key, props: &[eo_props::Prop], settled: &[Settled],
    instances: &[GpuPropInstance], far: &[(PatchKey, FarTree)], expect_far: bool,
) {
    static ID: OnceLock<Option<u32>> = OnceLock::new();
    let Some(&id) = ID.get_or_init(|| {
        let text = std::env::var_os(ENV)?;
        let id = text.to_str().and_then(|s| s.parse::<u32>().ok());
        if id.is_none() { eprintln!("wind-inventory invalid list index"); }
        id
    }).as_ref() else { return };
    if RECEIPT.get().is_some() || !settled.iter().any(|(i, _)| *i == id) { return; }
    RECEIPT.get_or_init(|| {
        let v = resolve(world, id, key, props, settled, instances, far, expect_far)
            .unwrap_or_else(|e| json!({"list_id":id,"error":format!("{e:#}")}));
        eprintln!("wind-inventory {v}");
        v
    });
}

#[test]
fn inventory_rejects_shared_and_repeated_feet() {
    let at = [1., 2.];
    let a = (7, Some(at));
    assert!(locate(7, &[a], at).is_ok());
    assert!(locate(7, &[a, a], at).is_err());
    assert!(locate(7, &[a, (8, Some(at))], at).is_err());
    assert!(locate(7, &[(7, None)], at).is_err());
    assert!(locate(7, &[a], [1.01, 2.]).is_err());
}

// Only untagged street forms can use the small CPU fixture. The real loader
// still has to agree with the predicted selector, including model and variant.
#[test]
#[ignore = "Set EO_WIND_TREE_LIST_ID and run alone with the High play globals"]
fn wind_inventory_high_street_selector() -> Result<()> {
    let id: u32 = std::env::var(ENV)?.parse()?;
    let flags = ["--play", "--quality", "high", "--photoreal-trees", "--fig-assembly"].map(String::from);
    let args = crate::play::parse_play_for_test(&flags)?;
    args.play_globals.as_ref().context("missing play globals")?.apply();
    crate::set_tree_list_switches(&args);
    crate::configure_survey_foliage(&args)?;
    let p = args.props2;
    ensure!(p.eztree && p.furniture, "street trees disabled");
    eo_props::basins::set_tree_basins(p.tree_basins);
    eo_props::furniture::set_surveyed_first(p.surveyed_furniture);
    eo_props::furniture::set_poster_hoardings(p.poster_hoardings);
    eo_props::wall_meter::set_enabled(p.wall_meter_model && p.furniture);
    eo_props::overhead::set_lamp_standards(p.shared_poles && p.furniture && p.overhead);
    eo_props::overhead::set_joint_dedupe(p.joint_dedupe);
    eo_props::signs::set_merge_posts(p.sign_post_merge);
    eo_props::furniture::set_tree_keep(p.tree_keep);
    eo_props::furniture::set_tree_sizes(p.tree_sizes);
    eo_props::furniture::set_tree_species(p.tree_species);
    eo_props::furniture::set_species_table(p.species_table);
    eo_props::furniture::set_allometry_fix(p.allometry_fix);
    eo_props::furniture::set_young_trees(p.young_trees);
    eo_props::furniture::set_tree_walk_room(p.tree_walk_room);
    eo_props::furniture::set_steady_far_trees(p.steady_far_trees);
    eo_props::arbor::set_enabled(p.arbor);
    let paths = eo_data::DataPaths::discover()?;
    let city = eo_data::City::load(&paths)?;
    let world = eo_props::load_world(&paths)?;
    world.install_furniture(&city.buildings)?;
    if p.overhead || p.wires {
        eo_props::overhead::install(&world, eo_props::overhead::DropBuilding::from_city(&city.buildings))?;
    }
    let (_, [x, z]) = placed(&world, id)?;
    let key = eo_street::tile_key(x, z);
    let facts = super::LibFacts {
        species: eo_props::eztree::street_tree_species()?.len(),
        ..Default::default()
    };
    let source = eo_sim::native::load(&paths)?;
    let pack = super::cook(&world, &source, &Default::default(), key, &p, &facts);
    let v = RECEIPT.get().context("target did not reach street cook")?;
    ensure!(v.get("error").is_none(), "inventory join failed");
    ensure!(v["arbor_slot"].is_null() && v["survey_model_row"].is_null(),
        "requires full model library");
    let g = &pack.instances[v["tile_offset"].as_u64().context("missing tile offset")? as usize];
    ensure!(g.model == super::lib2::TREE_BASE + g.variant, "unresolved street variant");
    if id == 23731 { ensure!(v["tree_id"] == 69227, "Hawthorn identity changed"); }
    Ok(())
}
