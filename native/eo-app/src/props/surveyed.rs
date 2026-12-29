//! Model choice only after the walk has accepted a particular list tree.
//! A park tree, overlay or duplicate at the same foot cannot borrow that ID.
use super::{LibFacts, Model, PropsWorld, lib2};
use eo_props::{Prop, survey_models};
use std::collections::HashMap;

type Foot = (u64, u64);
pub(super) type Rows = HashMap<Foot, usize>;

fn foot(x: f64, z: f64) -> Foot {
    (x.to_bits(), z.to_bits())
}

fn placed(
    props: &[Prop],
    settled: &[(u32, Option<[f64; 2]>)],
    match_id: impl Fn(u32) -> Option<usize>,
) -> Rows {
    let mut by_foot = HashMap::new();
    for &(id, at) in settled {
        let Some([x, z]) = at else { continue };
        by_foot
            .entry(foot(x, z))
            .and_modify(|slot| *slot = None)
            .or_insert(Some(id));
    }
    let mut rows = Rows::new();
    for p in props
        .iter()
        .filter(|p| matches!(p.model, Model::Tree | Model::Palm))
    {
        let key = foot(p.pos[0], p.pos[2]);
        if let Some(Some(id)) = by_foot.remove(&key) {
            if p.model == Model::Tree {
                if let Some(row) = match_id(id) {
                    rows.insert(key, row);
                }
            }
        } else {
            rows.remove(&key);
        }
    }
    rows
}

/// The survey row list tree `id` draws its model and impostor from once placed: what a tile's
/// trees and (`--steady-far-trees`) the far estimate both ask.
pub(super) fn listed_row(world: &PropsWorld, id: u32) -> Option<usize> {
    if !survey_models::survey_required() {
        return None;
    }
    world.furniture().tree_join.as_ref()?.photoreal_row(world, id)
}

pub(super) fn rows(
    world: &PropsWorld,
    props: &[Prop],
    settled: &[(u32, Option<[f64; 2]>)],
) -> Rows {
    if !survey_models::survey_required() || settled.is_empty() {
        return Rows::new();
    }
    placed(props, settled, |id| listed_row(world, id))
}

pub(super) fn row(rows: &Rows, p: &Prop) -> Option<usize> {
    rows.get(&foot(p.pos[0], p.pos[2])).copied()
}

// The accepted tree's height and crown width, and the depth the existing fit
// leaves before the facade. Preserve specifically pollarded crowns and bare
// winter trees.
fn size(facts: &LibFacts, p: &Prop) -> Option<[f32; 3]> {
    let street = eo_props::arbor::untag_variant(p.variant).0 as usize;
    let &[height, reach] = facts.tree_dims.get(street)?;
    let ez = eo_props::eztree::EzData::get().ok()?;
    let key = ez.street.species.get(street)?;
    if key.starts_with("street-pollard") {
        return None;
    }
    let r = ez
        .species
        .get(key)?
        .facade_reach_m
        .map_or(reach, |cap| reach.min(cap as f32));
    let (full, fitted) = (reach * p.scale[2], r * p.scale[2]);
    let half = match &facts.walls {
        Some(street) if fitted < full => half_depth(full, fitted, wall(street, p)),
        _ => fitted,
    };
    Some([2. * reach * p.scale[0], height * p.scale[1], 2. * half])
}

/// How far from its trunk a crown looks for a wall, the clear width it keeps from one (a footprint
/// leaves out the bays and cornices over it), both metres.
const WALL_LOOK_M: f64 = 8.;
const WALL_CLEAR_M: f32 = 0.3;

/// (`--full-crowns`) The nearest building wall square to a tree's street, on either side of it (a
/// crown is as deep on both). The fit takes one distance for every tree of a street form, that of
/// the narrowest sidewalk, and squeezed crowns that have room.
fn wall(street: &eo_street::StreetWorld, p: &Prop) -> Option<f32> {
    let (s, c) = p.yaw.sin_cos();
    let at = [p.pos[0], p.pos[2]];
    let hit = |way: f64| street.buildings.ray_wall(at, [way * s, way * c], WALL_LOOK_M).map(|h| h.t as f32);
    [hit(1.), hit(-1.)].into_iter().flatten().min_by(f32::total_cmp)
}

/// Half a crown's depth: `full` where nothing is in the way, else up to its wall, never less than
/// the form's own fit.
fn half_depth(full: f32, fitted: f32, wall: Option<f32>) -> f32 {
    wall.map_or(full, |d| (d - WALL_CLEAR_M).clamp(fitted, full))
}

/// What `survey_models::index` and the impostors' layer lookup take for this
/// tree, and its drawn size. With `--tree-forms` that is the shape nearest its
/// own placed size, with its crown width kept and its depth held to the facade;
/// off, the row and `size`.
pub(super) fn sized(facts: &LibFacts, p: &Prop, row: usize) -> Option<(usize, [f32; 3])> {
    let [width, height, depth] = stature(size(facts, p)?, place(p));
    // (`--tree-individual`) its own crown, and its form picked as for another tree
    let ([width, height, depth], pick) = if eo_render::tree_individual::on() {
        individual([width, height, depth], place(p))
    } else {
        ([width, height, depth], [height, width])
    };
    Some(match survey_models::forms::shape(row, place(p), pick) {
        Some(shape) => (shape.row_ref, shape.placed(height, width, depth)),
        None => (row, [width, height, depth]),
    })
}

/// (`--tree-individual`) The tree's own drawn size, and the height and width its form is picked
/// for: crowns 0.75 to 1.3 as wide and 0.85 to 1.15 as tall as the record gives, one in twelve
/// young or ailing (0.65), and the form of a tree up to a third taller or wider than itself, so
/// neighbours of one species and trunk do not share a mesh. The depth toward a wall grows less.
fn individual([width, height, depth]: [f32; 3], place: u64) -> ([f32; 3], [f32; 2]) {
    let unit = |salt: u64| (((place ^ salt).wrapping_mul(0xd1b5_4a32_d192_ed03) >> 40) & 0xffff) as f32 / 65535.0;
    let thin = if unit(1) < 0.083 { 0.65 } else { 1.0 };
    let across = (0.75 + 0.55 * unit(2)) * thin;
    let up = (0.85 + 0.30 * unit(3)) * thin;
    let drawn = [width * across, height * up, depth * across.min(1.1)];
    let pick = [drawn[1] * (0.72 + 0.56 * unit(4)), drawn[0] * (0.68 + 0.64 * unit(5))];
    (drawn, pick)
}

/// (`--tree-stature`, off by default) Each tree its own height and crown width: the city's record
/// gives a trunk diameter and the allometry the middle size for it, and trees of one diameter
/// stand from about four fifths to six fifths of that. A hash of the tree's place, so it is the
/// same tree at every distance.
fn stature([width, height, depth]: [f32; 3], place: u64) -> [f32; 3] {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::args().rev().find(|a| tree_stature_accepts(a)).is_some_and(|a| a == "--tree-stature")) {
        return [width, height, depth];
    }
    let [up, across] = stature_factors(place);
    [width * across, height * up, depth * across]
}

/// The words every parser takes for [`stature`].
pub(crate) fn tree_stature_accepts(s: &str) -> bool {
    s == "--tree-stature" || s == "--no-tree-stature"
}

/// Height and width factors: height 0.78 to 1.2, the middle likeliest; width follows the height
/// in part and varies by itself.
fn stature_factors(place: u64) -> [f32; 2] {
    let unit = |shift: u32| (place.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> shift & 0xffff) as f32 / 65535.0;
    let mid = 0.5 * (unit(8) + unit(24));
    let up = 0.78 + 0.42 * mid;
    [up, (1.0 + 0.5 * (up - 1.0)) * (0.88 + 0.24 * unit(40))]
}

// The same tree at every distance: a hash of where it stands. The low bits
// already tint it.
fn place(p: &Prop) -> u64 {
    eo_props::arbor::instance_hash(p.pos[0], p.pos[2]) >> 40
}

pub(super) fn model(facts: &LibFacts, p: &Prop, row: usize) -> Option<(u32, [f32; 3])> {
    let (shape, [x, y, z]) = sized(facts, p, row)?;
    let index = survey_models::index(shape)?;
    let scale = [x / survey_models::WIDTH, y / survey_models::HEIGHT, z / survey_models::WIDTH];
    // Optional reference export. Only report nearby box transforms on
    // request, and leave every placement unmodified.
    static BOX_POSE: std::sync::OnceLock<Option<(f64, f64)>> = std::sync::OnceLock::new();
    if survey_models::botanical_box()
        && let Some(&(x, z)) = BOX_POSE.get_or_init(|| {
            let point = std::env::var("EO_BOX_POSE").ok()?;
            let (x, z) = point.split_once(',')?;
            Some((x.parse().ok()?, z.parse().ok()?))
        }).as_ref()
        && (p.pos[0] - x).hypot(p.pos[2] - z) < 20.
        && Some(row) == survey_models::brisbane_box_row().ok()
    {
        eprintln!("box pose: pos={:?} yaw={} scale={scale:?}", p.pos, p.yaw);
    }
    Some((lib2::SURVEY_BASE + index as u32, scale))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_of_one_diameter_stands_uneven_but_within_the_allometry_s_spread() {
        let row: Vec<[f32; 2]> = (0..400u64).map(stature_factors).collect();
        let (lo, hi) = row.iter().fold((2.0f32, 0.0f32), |(l, h), f| (l.min(f[0]), h.max(f[0])));
        assert!(lo >= 0.78 && lo < 0.9 && hi <= 1.2 && hi > 1.08, "{lo} {hi}");
        assert!(row.iter().all(|f| (0.75..1.25).contains(&f[1])));
    }
    use crate::props::Props2Args;

    #[test]
    fn individual_trees_of_one_record_differ() {
        let row: Vec<_> = (0..200u64).map(|k| individual([6.0, 8.0, 6.0], k * 7919 + 3)).collect();
        let widths = row.iter().map(|r| r.0[0]).fold((f32::MAX, f32::MIN), |(l, h), w| (l.min(w), h.max(w)));
        assert!(widths.0 < 4.0 && widths.1 > 7.4, "{widths:?}");
        assert!(row.windows(2).filter(|p| (p[0].1[0] - p[1].1[0]).abs() > 0.4).count() > 140, "neighbours pick other forms");
        assert!(row.iter().all(|r| r.0[2] <= 6.0 * 1.1 + 1e-3));
    }

    #[test]
    fn survey_models_require_one_placed_tree_and_one_confirmed_record() {
        let tree = |x| Prop {
            model: Model::Tree,
            pos: [x, 1., 0.],
            yaw: 0.,
            scale: [1.; 3],
            variant: 0,
            live: eo_props::Live::None,
        };
        let props = [
            tree(1.),
            tree(2.),
            tree(3.),
            tree(4.),
            tree(4.),
            tree(5.),
            tree(6.),
            Prop {
                model: Model::Palm,
                ..tree(7.)
            },
        ];
        let sites = [
            (1, Some([1., 0.])),
            (2, None),
            (3, Some([3., 0.])),
            (4, Some([4., 0.])),
            (5, Some([5., 0.])),
            (8, Some([5., 0.])),
            (7, Some([7., 0.])),
        ];
        let got = placed(&props, &sites, |id| (id != 3).then_some(id as usize));
        assert_eq!(got, HashMap::from([(foot(1., 0.), 1)]));
    }

    #[test]
    fn survey_models_plane_crowns_do_not_select_another_tree() {
        let mut a = Props2Args::default();
        assert!(!a.plane_crowns);
        assert!(a.parse_flag("--plane-crowns") && a.plane_crowns);
        assert!(!a.box_growth && !a.botanical_box && !a.geometry_impostors);
        assert!(a.parse_flag("--box-growth") && a.box_growth);
        assert!(a.parse_flag("--no-plane-crowns") && !a.plane_crowns);
        assert!(a.box_growth);
    }

    #[test]
    fn survey_models_box_growth_is_independent_and_reversible() {
        let mut a = Props2Args::default();
        assert!(!a.box_growth);
        assert!(a.parse_flag("--box-growth") && a.box_growth);
        assert!(!a.botanical_box && !a.leaf_geometry_enabled());
        assert!(a.parse_flag("--botanical-box") && a.botanical_box);
        assert!(a.parse_flag("--no-box-growth") && !a.box_growth);
        assert!(a.botanical_box);
    }

    #[test]
    fn survey_models_full_crowns_go_up_to_their_own_wall() {
        // no wall: as deep as it is wide; a wall: up to it; a near one: the fit of today
        assert_eq!(half_depth(3.7, 2.45, None), 3.7);
        assert_eq!(half_depth(3.7, 2.45, Some(3.3)), 3.3 - WALL_CLEAR_M);
        assert_eq!(half_depth(3.7, 2.45, Some(1.9)), 2.45);
        assert_eq!(half_depth(3.7, 2.45, Some(7.)), 3.7);
    }

    #[test]
    fn survey_models_species_switches_are_off_by_default_and_reversible() {
        let read = |a: &Props2Args| [a.tree_forms, a.measured_leaves, a.species_bark, a.full_crowns];
        for (k, (on, off)) in [("--tree-forms", "--no-tree-forms"), ("--measured-leaves", "--no-measured-leaves"), ("--species-bark", "--no-species-bark"), ("--full-crowns", "--no-full-crowns")].into_iter().enumerate() {
            let mut a = Props2Args::default();
            assert_eq!(read(&a), [false; 4]);
            assert!(a.parse_flag(on));
            assert_eq!(read(&a), std::array::from_fn(|i| i == k), "{on} selects itself only");
            assert!(!a.photoreal_trees && !a.leaf_geometry_enabled() && !a.natural_leaves && !a.leaf_shapes);
            assert!(a.parse_flag("--no-props2") && read(&a)[k], "the props2 reset keeps the choice");
            assert!(a.parse_flag(off));
            assert_eq!(read(&a), [false; 4]);
        }
    }

    #[test]
    fn survey_models_leaf_shapes_is_off_by_default_and_reversible() {
        let mut a = Props2Args::default();
        assert!(!a.leaf_shapes);
        assert!(a.parse_flag("--leaf-shapes") && a.leaf_shapes);
        // its own switch: it selects no other tree feature
        assert!(!a.leaf_geometry_enabled() && !a.botanical_box && !a.box_growth && !a.natural_leaves);
        assert!(a.parse_flag("--no-props2") && a.leaf_shapes, "the props2 reset keeps the choice");
        assert!(a.parse_flag("--no-leaf-shapes") && !a.leaf_shapes);
        // (`--leaf-relief`) off by default, reversible, and kept by the props2 reset
        assert!(!a.leaf_relief);
        assert!(a.parse_flag("--leaf-relief") && a.leaf_relief);
        assert!(a.parse_flag("--no-props2") && a.leaf_relief);
        assert!(a.parse_flag("--no-leaf-relief") && !a.leaf_relief);
    }

    #[test]
    fn survey_models_botanical_box_is_independent_and_reversible() {
        let mut a = Props2Args::default();
        assert!(!a.botanical_box);
        assert!(a.parse_flag("--botanical-box") && a.botanical_box);
        assert!(!a.leaf_geometry_enabled());
        assert!(a.parse_flag("--no-botanical-box") && !a.botanical_box);
    }

    #[test]
    fn survey_models_leaf_geometry_requires_both_flags() {
        let mut a = Props2Args::default();
        assert!(!a.leaf_geometry_enabled());
        assert!(!a.geometry_impostors);
        assert!(a.parse_flag("--geometry-impostors") && a.geometry_impostors);
        assert!(!a.leaf_geometry_enabled() && !a.photoreal_impostors);
        assert!(a.parse_flag("--no-geometry-impostors") && !a.geometry_impostors);
        for (flag, enabled) in [
            ("--leaf-geometry", false),
            ("--natural-leaves", false),
            ("--photoreal-trees", true),
            ("--no-photoreal-impostors", true),
            ("--no-natural-leaves", false),
            ("--natural-leaves", true),
            ("--no-leaf-geometry", false),
            ("--leaf-geometry", true),
            ("--no-photoreal-trees", false),
            ("--photoreal-trees", true),
            ("--no-props2", false),
        ] {
            assert!(a.parse_flag(flag));
            assert_eq!(a.leaf_geometry_enabled(), enabled, "{flag}");
        }
    }

    #[test]
    fn survey_models_geometry_impostors_keep_the_prop_sphere() {
        use crate::props::TiFacts;
        use eo_render::props_lib::GpuPropModel;

        let mut tf = TiFacts {
            layout: eo_render::impostor_bake::Layout { street: 1, coastal: 0, arbor: 1, photoreal: true, geometry: 0 },
            dims: vec![[8., 3.]; 6],
        };
        let mut models = vec![GpuPropModel::default(); lib2::SURVEY_BASE as usize + 2];
        let layers = [lib2::TREE_BASE, lib2::arbor_models::ARBOR_BASE, lib2::SURVEY_BASE, lib2::SURVEY_BASE + 1];
        for (i, slot) in layers.into_iter().enumerate() {
            models[slot as usize].center = [0.5, i as f32, -0.25];
            models[slot as usize].radius = 8. + i as f32;
        }
        let legacy = (0..tf.layout.count()).map(|k| tf.fade_sphere(k, &models)).collect::<Vec<_>>();
        assert_eq!(legacy, [[0.5, 0., -0.25, 8.], [0.5, 1., -0.25, 9.], [0., 4., 0., 5.], [0., 4., 0., 5.]]);
        tf.layout.geometry = 2;
        for (k, sphere) in legacy.into_iter().enumerate() {
            assert_eq!(tf.fade_sphere(k as u32, &models), sphere);
        }
        assert_eq!(tf.fade_sphere(4, &models), [0.5, 2., -0.25, 10.]);
        assert_eq!(tf.fade_sphere(5, &models), [0.5, 3., -0.25, 11.]);
    }

    #[test]
    fn survey_models_are_opt_in_and_reversible() {
        let mut a = Props2Args::default();
        assert!(!a.photoreal_trees && !a.photoreal_impostors && !a.natural_leaves);
        assert!(a.parse_flag("--natural-leaves") && a.natural_leaves && !a.photoreal_trees);
        assert!(a.parse_flag("--no-natural-leaves") && !a.natural_leaves);
        assert!(a.parse_flag("--photoreal-trees") && a.photoreal_trees && a.photoreal_impostors);
        assert!(
            a.parse_flag("--no-photoreal-impostors") && a.photoreal_trees && !a.photoreal_impostors
        );
        assert!(
            a.parse_flag("--no-photoreal-trees") && !a.photoreal_trees && !a.photoreal_impostors
        );
    }
}
