//! Opt-in, single-site close geometry. A list index only identifies a site
//! after the current world resolves the recorded TreeID and species. The
//! settled tile is still the sole owner of placement and of the far tree.
use super::{INSTANCE_CAPACITY, LibFacts, Model, PropLibrary, Props2Args, PropsWorld, surveyed};
use anyhow::{Context, Result, ensure};
use eo_props::Prop;
use eo_render::rigid_vegetation::{
    draw::FigSelection,
    source::{Placement, SURVEY_ROW, TREE_ID, VerifiedFig},
};
use eo_render::wgpu;
use std::sync::{Arc, Once};

#[derive(Clone)]
pub(super) struct Active {
    list_id: u32,
    selection: FigSelection,
    first: Arc<Once>,
    #[cfg(test)]
    swept: eo_render::rigid_vegetation::motion::Bounds,
}

fn only<T>(mut values: impl Iterator<Item = T>) -> Option<T> {
    let value = values.next()?;
    values.next().is_none().then_some(value)
}

fn list_id(world: &PropsWorld) -> Result<u32> {
    let join = world
        .furniture()
        .tree_join
        .as_ref()
        .context("missing DataSF join")?;
    let row = only(
        join.table
            .trees
            .iter()
            .enumerate()
            .filter(|(_, t)| t.treeid == i64::from(TREE_ID)),
    )
    .context("absent or ambiguous TreeID")?
    .0;
    let row = u32::try_from(row)?;
    let id = only(
        join.record
            .iter()
            .enumerate()
            .filter(|(_, v)| **v == Some(row)),
    )
    .context("absent or ambiguous list owner")?
    .0;
    let id = u32::try_from(id)?;
    // The nearest size record alone cannot establish identity. The strict
    // species join also requires the same unique occupied survey cell.
    let surveyed = join.photoreal_row(world, id);
    let species = join.species(id).context("missing species")?;
    let table = eo_props::arbor::species::SpeciesTable::get()?;
    ensure!(
        surveyed == Some(SURVEY_ROW)
            && table.row_index(species) == surveyed
            && table.rows[SURVEY_ROW].key == "Ficus microcarpa",
        "wrong or unresolved survey species {species:?}"
    );
    Ok(id)
}

#[cfg(test)]
thread_local! {
    static PREPARES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The registered assembly is independent of the optional Nanite cut.
/// Respect the same camera path and shared-storage kill switches as the city.
pub(super) fn requested(args: &crate::Args, flag: impl Fn(&str) -> Option<bool>) -> bool {
    args.props
        && args.props2.fig_assembly
        && args.multiply == 1
        && args.geometry == crate::cluster_scene::Geometry::Virtual
        && flag("shared-geometry") != Some(false)
        && flag("virtual-geometry") != Some(false)
        && flag("nanite-pages") == Some(true)
        && flag("nanite-lod") == Some(true)
}

fn prepare(
    world: &PropsWorld,
    lib: &mut PropLibrary,
    args: Props2Args,
    limits: &wgpu::Limits,
    bricks: bool,
) -> Result<Active> {
    #[cfg(test)]
    PREPARES.with(|n| n.set(n.get() + 1));
    ensure!(args.eztree, "incompatible with --no-props2");
    ensure!(args.photoreal_trees, "requires --photoreal-trees");
    ensure!(
        eo_props::survey_models::enabled(),
        "survey library disabled or over device limits"
    );
    ensure!(
        !lib.tree_species.is_empty(),
        "street tree models unavailable"
    );
    let list_id = list_id(world)?;
    let source = VerifiedFig::load()?.context("optional external/vegetation set missing")?;
    #[cfg(test)]
    let swept =
        eo_render::rigid_vegetation::skeleton::Skeleton::new(source.rig_digest, &source.joints)?
            .swept()[0]
            .context("missing swept skeleton")?;
    let selection = lib.admit_fig_with_bricks(&source, limits, INSTANCE_CAPACITY, bricks)?;
    lib.configure_fig_bricks(args.fig_visible_normals, args.fig_trace);
    Ok(Active {
        list_id,
        selection,
        first: Arc::new(Once::new()),
        #[cfg(test)]
        swept,
    })
}

/// Called once in the existing library worker before any GPU uploads.
/// Failed admission leaves the original model, tree and distant patch alone.
pub(super) fn admit(
    world: &PropsWorld,
    lib: &mut PropLibrary,
    args: Props2Args,
    limits: &wgpu::Limits,
    bricks: bool,
) -> Option<Active> {
    if !args.fig_assembly {
        return None;
    }
    match prepare(world, lib, args, limits, bricks) {
        Ok(active) => {
            eprintln!(
                "fig assembly prepared TreeID {TREE_ID}, list {}, slot {}, awaiting settled site",
                active.list_id,
                active.selection.model()
            );
            Some(active)
        }
        Err(e) => {
            eprintln!("fig assembly skipped TreeID {TREE_ID}, original model retained ({e:#})");
            None
        }
    }
}

type Settled = (u32, Option<[f64; 2]>);

fn owner(
    list_id: u32,
    props: &[Prop],
    settled: &[Settled],
    rows: &surveyed::Rows,
) -> Option<usize> {
    let [x, z] = only(settled.iter().filter(|(id, _)| *id == list_id))?.1?;
    // Use only the confirmed row. A similar crown from a fallback form
    // or a second tree at this adjusted foot must never borrow the ID.
    if rows.get(&(x.to_bits(), z.to_bits())) != Some(&SURVEY_ROW) {
        return None;
    }
    let (i, p) = only(props.iter().enumerate().filter(|(_, p)| {
        matches!(p.model, Model::Tree | Model::Palm) && [p.pos[0], p.pos[2]] == [x, z]
    }))?;
    (p.model == Model::Tree).then_some(i)
}

pub(super) fn selected(
    facts: &LibFacts,
    props: &[Prop],
    settled: &[Settled],
    rows: &surveyed::Rows,
) -> Option<usize> {
    owner(facts.fig.as_ref()?.list_id, props, settled, rows)
}

pub(super) fn model(
    facts: &LibFacts,
    rows: &surveyed::Rows,
    p: &Prop,
    selected: bool,
) -> Option<(u32, [f32; 3])> {
    if !eo_props::survey_models::enabled() {
        return None;
    }
    let row = surveyed::row(rows, p)?;
    let original = surveyed::model(facts, p, row)?;
    if selected
        && let Some(fig) = facts.fig.as_ref()
        && let Some(site) = Placement::selected(TREE_ID, row, p.pos, p.yaw as f32, original.1)
    {
        let slot = fig.selection.at(&site);
        fig.first.call_once(|| eprintln!("fig assembly settled TreeID {TREE_ID}, row {row}, slot {slot}, origin {:?}, yaw {}, scale {:?}", site.origin_m, site.yaw, site.scale));
        return Some((slot, site.scale));
    }
    Some(original)
}
#[cfg(test)]
#[path = "fig_views.rs"]
mod fig_views;

#[cfg(test)]
mod tests {
    use super::super::{TiFacts, cook, lib2};
    use super::*;
    use eo_render::hlod_trees::PatchKey;
    use std::collections::{BTreeSet, HashMap};
    use std::sync::Mutex;

    fn high(extra: &[&str]) -> Vec<String> {
        ["--quality", "high"]
            .into_iter()
            .chain(extra.iter().copied())
            .map(String::from)
            .collect()
    }

    #[test]
    fn fig_assembly_is_an_independent_opt_in_for_players_and_captures() -> Result<()> {
        for (extra, requested) in [
            (&[][..], false),
            (&["--fig-assembly"][..], true),
            (&["--no-fig-assembly", "--fig-assembly"][..], true),
            (&["--fig-assembly", "--no-fig-assembly"][..], false),
        ] {
            let raw = high(extra);
            let player =
                crate::play::parse_play_for_test(&[vec!["--play".into()], raw.clone()].concat())?;
            let capture = crate::parse_args_from(&[vec!["--play-look".into()], raw].concat())?;
            for a in [player, capture] {
                assert_eq!(a.props2.fig_assembly, requested);
                assert!(a.props && a.props2.eztree && a.props2.photoreal_trees);
                assert!(a.props2.tree_impostors && a.props2.photoreal_impostors);
            }
        }
        let args = crate::parse_args_from(&high(&["--fig-assembly", "--no-photoreal-trees"]))?;
        assert!(args.props2.fig_assembly && !args.props2.photoreal_trees);
        Ok(())
    }

    #[test]
    fn fig_controls_are_independent_and_disabled_by_default() -> Result<()> {
        for (extra, visible, trace) in [
            (&[][..], false, false),
            (&["--fig-assembly", "--nanite-pages", "--nanite-lod"][..], false, false),
            (&["--fig-visible-normals", "--no-fig-trace"][..], true, false),
            (&["--fig-trace", "--no-fig-visible-normals"][..], false, true),
            (&["--no-fig-trace", "--fig-trace", "--fig-visible-normals"][..], true, true),
            (&["--fig-visible-normals", "--fig-trace", "--no-fig-trace", "--no-fig-visible-normals"][..], false, false),
        ] {
            let raw = high(extra);
            let player = crate::play::parse_play_for_test(&[vec!["--play".into()], raw.clone()].concat())?;
            let capture = crate::parse_args_from(&[vec!["--play-look".into()], raw].concat())?;
            for args in [player, capture] {
                assert_eq!(args.props2.fig_visible_normals, visible);
                assert_eq!(args.props2.fig_trace, trace);
                assert_eq!(args.props2.fig_assembly, extra.contains(&"--fig-assembly"));
            }
        }
        Ok(())
    }

    #[test]
    fn fig_bricks_require_the_explicit_pair_in_both_entry_points() -> Result<()> {
        for (extra, enabled) in [
            (&[][..], true),
            (&["--no-fig-assembly"][..], false),
            (&["--no-nanite-pages"][..], false),
            (&["--no-nanite-lod"][..], false),
            (&["--no-virtual-geometry"][..], false),
            (&["--no-shared-geometry"][..], false),
            (&["--no-nanite-lod", "--nanite-lod"][..], true),
        ] {
            let mut raw = high(&["--fig-assembly", "--nanite-pages", "--nanite-lod"]);
            raw.extend(extra.iter().map(|s| s.to_string()));
            let player =
                crate::play::parse_play_for_test(&[vec!["--play".into()], raw.clone()].concat())?;
            let capture =
                crate::parse_args_from(&[vec!["--play-look".into()], raw.clone()].concat())?;
            for a in [player, capture] {
                assert_eq!(
                    requested(&a, |s| crate::last_switch_in(&raw, s)),
                    enabled,
                    "{raw:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fig_assembly_requires_a_unique_settled_foot_and_confirmed_row() {
        let tree = |x| Prop {
            pos: [x, 0., 2.],
            yaw: 0.,
            scale: [1.; 3],
            model: Model::Tree,
            variant: 0,
            live: eo_props::Live::None,
        };
        let a = tree(4.);
        let b = tree(10.);
        let sites = [(7, Some([4., 2.])), (8, Some([10., 2.]))];
        let key = (4f64.to_bits(), 2f64.to_bits());
        let mut rows = surveyed::Rows::from([
            (key, SURVEY_ROW),
            ((10f64.to_bits(), 2f64.to_bits()), SURVEY_ROW),
        ]);
        assert_eq!(owner(7, &[a, b], &sites, &rows), Some(0));
        assert_eq!(owner(7, &[b, a], &[sites[1], sites[0]], &rows), Some(1));
        for subset in [
            vec![],
            vec![sites[1]],
            vec![(7, None)],
            vec![sites[0], sites[0]],
        ] {
            assert_eq!(owner(7, &[a, b], &subset, &rows), None);
        }
        assert_eq!(owner(7, &[a, a, b], &sites, &rows), None);
        assert_eq!(
            owner(
                7,
                &[Prop {
                    model: Model::Palm,
                    ..a
                }],
                &sites,
                &rows
            ),
            None
        );
        rows.insert(key, SURVEY_ROW + 1);
        assert_eq!(owner(7, &[a, b], &sites, &rows), None);
        rows.remove(&key);
        assert_eq!(owner(7, &[a, b], &sites, &rows), None);
    }

    // This test configures process-wide production settings. Run it separately.
    // No window, renderer or GPU is constructed. The limits are a CPU fixture.
    fn sites(installed: bool, capture: bool, bricks: bool) -> Result<()> {
        let args = if bricks {
            let flags = high(&["--play", "--fig-assembly", "--nanite-pages", "--nanite-lod"]);
            let a = crate::play::parse_play_for_test(&flags)?;
            assert!(requested(&a, |s| crate::last_switch_in(&flags, s)));
            a
        } else if capture {
            crate::parse_args_from(&high(&[
                "--play-look",
                "--tag-materials",
                "--weather-fx",
                "--taa",
                "--photoreal-trees",
                "--clump-sward",
                "--fig-assembly",
            ]))?
        } else {
            crate::play::parse_play_for_test(&high(&["--play", "--fig-assembly"]))?
        };
        args.play_globals
            .as_ref()
            .context("missing player globals")?
            .apply();
        assert!(eo_assets::mesh_polish::subdivide_curved_enabled());
        let mut p2 = args.props2;
        assert!(p2.fig_assembly && args.props && p2.photoreal_trees && p2.tree_impostors);
        crate::set_tree_list_switches(&args);
        crate::configure_survey_foliage(&args)?;
        eo_props::basins::set_tree_basins(p2.tree_basins);
        eo_props::furniture::set_tree_keep(p2.tree_keep);
        eo_props::furniture::set_tree_sizes(p2.tree_sizes);
        eo_props::furniture::set_tree_species(p2.tree_species);
        eo_props::furniture::set_species_table(p2.species_table);
        eo_props::furniture::set_allometry_fix(p2.allometry_fix);
        eo_props::furniture::set_young_trees(p2.young_trees);
        eo_props::furniture::set_tree_walk_room(p2.tree_walk_room);
        eo_props::furniture::set_steady_far_trees(p2.steady_far_trees);
        let paths = eo_data::DataPaths::discover()?;
        let world = eo_props::load_world(&paths)?;
        let ca = eo_data::CaStandards::load(&paths)?;
        let city = eo_data::City::load(&paths)?;
        eo_props::overhead::set_lamp_standards(p2.shared_poles && p2.furniture && p2.overhead);
        eo_props::overhead::set_joint_dedupe(p2.joint_dedupe);
        world.install_furniture(&city.buildings)?;
        // Furniture clearance queries the installed pole footprints from the
        // first plan. A lazy installation during cook would change later plans.
        if p2.overhead || p2.wires {
            eo_props::overhead::install(
                &world,
                eo_props::overhead::DropBuilding::from_city(&city.buildings),
            )?;
        }
        let cache = eo_assets::default_cache_dir();
        let ez = eo_props::eztree::cook_all(Some(&cache))?;
        let extras = lib2::LibExtras {
            ez: Some(&ez),
            stand_ins: p2.stand_ins,
            tree_impostors: p2.tree_impostors,
            tree_crowns: eo_props::eztree::crown::tree_crowns_enabled(),
            species_lod: eo_props::eztree::species_lod_enabled(),
            ..Default::default()
        };
        let mut lib = PropLibrary::load_full(
            &paths.repo_root,
            &world.js,
            ca.metric_key("signal-lens-size", "circularNewFaces")?,
            &extras,
            lib2::dome_standards(&ca)?,
            None,
        )?;
        let limits = wgpu::Limits {
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 1 << 30,
            max_texture_array_layers: 2048,
            ..Default::default()
        };
        eo_render::props::check_survey_buffers(&lib, &limits)?;
        let (layout, dims) = eo_render::impostor_bake::layout_dims(&ez, None, &paths.repo_root)?;
        let facts = LibFacts {
            species: lib.tree_species.len(),
            tree_dims: lib.tree_dims.clone(),
            ti: Some(TiFacts { layout, dims }),
            ..Default::default()
        };
        let mut after = facts.clone();
        let count = |lib: &PropLibrary| {
            [
                lib.models.len(),
                lib.meshes.len(),
                lib.vertices.len(),
                lib.indices.len(),
                lib.materials.len(),
                lib.layers.len(),
                lib.hero_pbr.len(),
            ]
        };
        let initial = count(&lib);
        let preparations = PREPARES.with(|n| n.get());
        p2.fig_assembly = false;
        assert!(admit(&world, &mut lib, p2, &limits, true).is_none());
        assert_eq!(initial, count(&lib));
        assert_eq!(preparations, PREPARES.with(|n| n.get()));
        p2.fig_assembly = true;
        after.fig = admit(&world, &mut lib, p2, &limits, bricks);
        assert_eq!(lib.fig_bricks_active(), installed && bricks);
        assert_eq!(after.fig.is_some(), installed);
        assert_eq!(preparations + 1, PREPARES.with(|n| n.get()));
        if let Some(fig) = &after.fig {
            assert_eq!(fig.selection.model() as usize, initial[0]);
            assert_eq!(lib.models.len(), initial[0] + 1);
            assert_eq!(lib.materials.len(), initial[4] + 6);
            assert_eq!(lib.layers.len(), initial[5] + 2);
            assert_eq!(lib.hero_pbr.len(), initial[6] + 2);
        } else {
            assert_eq!(initial, count(&lib));
        }
        let registered = count(&lib);
        p2.fig_assembly = false;
        assert!(admit(&world, &mut lib, p2, &limits, true).is_none());
        assert_eq!(registered, count(&lib));
        assert_eq!(preparations + 1, PREPARES.with(|n| n.get()));
        p2.fig_assembly = true;
        let join = world.furniture().tree_join.as_ref().unwrap();
        let mut ids = HashMap::new();
        let mut keys = BTreeSet::new();
        for tree in [TREE_ID, 190158] {
            let id = only(join.record.iter().enumerate().filter_map(|(id, entry)| {
                let record = &join.table.trees[(*entry)? as usize];
                (record.treeid == i64::from(tree)).then_some(id as u32)
            }))
            .context("one owner per DataSF tree")?;
            assert_eq!(join.photoreal_row(&world, id), Some(SURVEY_ROW));
            ids.insert(id, tree);
            let record = eo_props::trees::record(&world, id);
            keys.insert(eo_street::tile_key(record.x, record.z));
        }
        let source = eo_sim::native::load(&paths)?;
        let junctions = Mutex::new(HashMap::new());
        let mut changed = 0;
        let mut verified = BTreeSet::new();
        for key in keys {
            let mut tile = world.plan_tile(key);
            for seed in 0..12 {
                if seed == 1 {
                    tile.props.reverse();
                    tile.trees.reverse();
                } else if seed > 1 {
                    permute(&mut tile.props, seed);
                    permute(&mut tile.trees, seed ^ 0x439);
                }
                let rows = surveyed::rows(&world, &tile.props, &tile.trees);
                let chosen = selected(&after, &tile.props, &tile.trees, &rows);
                for &(id, at) in &tile.trees {
                    let Some(&tree) = ids.get(&id) else { continue };
                    let foot = at.context("settled measured fig")?;
                    let i =
                        only(tile.props.iter().enumerate().filter(|(_, p)| {
                            p.model == Model::Tree && [p.pos[0], p.pos[2]] == foot
                        }))
                        .context("single surveyed tree")?
                        .0;
                    assert_eq!(chosen == Some(i), installed && tree == TREE_ID);
                }
            }
            // Exercise the actual loader twice. Compare all 48 bytes of each instance
            // after mapping only the selected slot back to its precise donor ID.
            let mut off = p2;
            off.fig_assembly = false;
            let before = cook(&world, &source, &junctions, key, &off, &facts);
            let repeat = cook(&world, &source, &junctions, key, &off, &facts);
            let on = cook(&world, &source, &junctions, key, &p2, &after);
            let new_model = after.fig.as_ref().map(|f| f.selection.model());
            let donor = tile
                .trees
                .iter()
                .find(|(id, _)| ids.get(id) == Some(&TREE_ID))
                .and_then(|(_, foot)| *foot)
                .and_then(|foot| {
                    only(
                        tile.props
                            .iter()
                            .filter(|p| p.model == Model::Tree && [p.pos[0], p.pos[2]] == foot),
                    )
                })
                .and_then(|p| surveyed::model(&facts, p, SURVEY_ROW))
                .map(|p| p.0)
                .context("settled donor model")?;
            let canonical = |instance: &eo_render::props::GpuPropInstance| {
                let mut value = *instance;
                if Some(value.model) == new_model {
                    value.model = donor;
                }
                bytemuck::cast::<_, [u32; 12]>(value)
            };
            assert_eq!(before.far, repeat.far);
            assert_eq!(before.far, on.far);
            assert_eq!(before.instances.len(), repeat.instances.len());
            assert_eq!(before.instances.len(), on.instances.len());
            for (i, ((a, b), c)) in before
                .instances
                .iter()
                .zip(&repeat.instances)
                .zip(&on.instances)
                .enumerate()
            {
                assert_ne!(Some(a.model), new_model);
                let exact = bytemuck::cast::<_, [u32; 12]>(*a);
                assert_eq!(
                    exact,
                    bytemuck::cast::<_, [u32; 12]>(*b),
                    "off replay {i} changed: {a:?} -> {b:?}"
                );
                assert_eq!(exact, canonical(c), "on replay {i} changed: {a:?} -> {c:?}");
                changed += usize::from(Some(c.model) == new_model);
            }
            for (id, at) in tile.trees {
                let Some(&tree) = ids.get(&id) else { continue };
                let foot = at.unwrap().map(|x| x as f32);
                let placed = only(
                    tile.props
                        .iter()
                        .filter(|p| p.model == Model::Tree && [p.pos[0], p.pos[2]] == at.unwrap()),
                )
                .context("settled prop at surveyed foot")?;
                let (base, _) = surveyed::model(&facts, placed, SURVEY_ROW)
                    .context("survey model at installed site")?;
                let i = only(
                    before
                        .instances
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.model == base && [p.pos[0], p.pos[2]] == foot),
                )
                .context("survey model in real tile")?
                .0;
                let selected = on.instances[i];
                let expected = if tree == TREE_ID && installed {
                    after.fig.as_ref().unwrap().selection.model()
                } else {
                    base
                };
                assert_eq!(selected.model, expected);
                let old = &lib.models[base as usize];
                let new = &lib.models[selected.model as usize];
                assert_eq!(old.meshes[..3], new.meshes[..3]);
                assert_eq!(old.cast[2], new.cast[2]);
                if selected.model != base {
                    let rt = eo_render::rt_leaf::build(&lib);
                    let pick = |id| only(rt.picks.iter().filter(|p| p.model_id == id)).copied();
                    let donor = pick(base).context("missing donor RT pick")?;
                    let actual = pick(selected.model).context("missing selected RT pick")?;
                    assert_eq!(
                        actual,
                        eo_render::rt_leaf::RtLeafPick {
                            model_id: selected.model,
                            ..donor
                        }
                    );
                    let template = new.meshes[3];
                    assert_ne!(template, old.meshes[3]);
                    assert!(rt.models.iter().all(|m| m.mesh != template));
                    println!(
                        "fig-static-rt model={} donor={} pick={actual:?} excluded-template={template}",
                        selected.model, base
                    );
                }
                assert_eq!(old.lod[..2], new.lod[..2]);
                let far = only(on.far.iter().filter(|(k, _)| *k == PatchKey::Street(id)))
                    .context("retained far patch")?
                    .1;
                assert!(far.height > 0. && far.crown > 0.);
                let swept = after
                    .fig
                    .as_ref()
                    .filter(|_| tree == TREE_ID)
                    .map(|f| [f.swept.min, f.swept.max]);
                println!(
                    "fig-site {}",
                    serde_json::json!({"tree_id":tree,"list_id":id,"tile":key,
                    "anchor_m":placed.pos,"pos":selected.pos,"yaw":selected.yaw,"scale":selected.scale,"model":selected.model,
                    "original":base,"center":new.center,"radius":new.radius,"meshes":new.meshes,"lod":new.lod,
                    "swept_local":swept,"far_pos":far.pos,"far_height":far.height,"far_crown":far.crown,
                    "far_species":far.species,"gpu_submitted":false})
                );
                assert!(verified.insert(tree));
            }
        }
        assert_eq!(verified, BTreeSet::from([TREE_ID, 190158]));
        assert_eq!(changed, usize::from(installed));
        Ok(())
    }

    fn permute<T>(items: &mut [T], mut state: u32) {
        for k in (1..items.len()).rev() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            items.swap(k, (state as usize) % (k + 1));
        }
    }

    #[test]
    #[ignore = "Uses production city data and the installed optional, pinned tree"]
    fn fig_assembly_installed_high_settled_sites() -> Result<()> {
        sites(true, false, false)
    }

    #[test]
    #[ignore = "Uses the installed fig and the normal High scene"]
    fn fig_bricks_installed_high_settled_sites() -> Result<()> {
        sites(true, false, true)
    }

    #[test]
    #[ignore = "Uses the capture look with the installed optional, pinned tree"]
    fn fig_assembly_installed_capture_settled_sites() -> Result<()> {
        sites(true, true, false)
    }

    #[test]
    #[ignore = "Set EO_VEGETATION_ROOT to a nonexistent folder and run separately"]
    fn fig_assembly_absent_high_settled_sites() -> Result<()> {
        ensure!(
            std::env::var_os("EO_VEGETATION_ROOT")
                .is_some_and(|p| !std::path::Path::new(&p).exists()),
            "set EO_VEGETATION_ROOT to a nonexistent folder"
        );
        sites(false, false, false)
    }

    #[test]
    #[ignore = "Set EO_VEGETATION_ROOT to a nonexistent folder and run separately"]
    fn fig_bricks_absent_high_settled_sites() -> Result<()> {
        ensure!(
            std::env::var_os("EO_VEGETATION_ROOT")
                .is_some_and(|p| !std::path::Path::new(&p).exists()),
            "set EO_VEGETATION_ROOT to a nonexistent folder"
        );
        sites(false, false, true)
    }
}
