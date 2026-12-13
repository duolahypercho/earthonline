//! (`--shade-fix`, off by default in every tier and in the play look) The traced sun shadow made
//! safe to keep: the play look's `--rt-shadows` composite painted full sun back into the raster
//! leaf and palm shadows wherever a crown was missing from the traced scene, or its traced
//! stand-in was smaller than its leaves (straight-edged sunlit blocks cut into a lacy tree shadow,
//! bright lawn under the Dolores palms with the blades alone left dark).
//!
//! * The composite (`rt_composite.wgsl`, the `sf:SHADE_FIX` block after the distant-blocker hand
//!   back) clamps the traced visibility to the raster one: the traced pass only adds shadow (cars,
//!   poles, people and buildings the shadow map misses, sharper contact) and never removes a
//!   raster shadow whose caster it cannot see. One `min`, no new pass.
//! * The park specimens join the traced scene ([`extra_traced_tree`], asked by
//!   `props_lib::is_rt_tree_model`): the Dolores fan and date palms, plum, hedge, flax and weeping
//!   eucalyptus. Their leaf cards enter as foliage (stepped past by the shadow ray), never as
//!   opaque geometry; the specimen palms keep their fronds verbatim as foliage, as `Model::Palm`
//!   does ([`traced_palm`]). They cast traced trunk shadows and show in the traced glass
//!   reflections. The forked park trees and the tea trees stay out ([`left_out_ranges`]): the
//!   traced scene's shared dynamic pool (`rt_scene::DYN_VERT_CAP`) is already full today (the
//!   play look drops about 230 pedestrian poses), and their LOD1 wood alone (5.3-6.5 k vertices a
//!   forked tree) pushed a vehicle model out of it. With the clamp above, a crown outside the
//!   traced set keeps its raster shadow; it only lacks a traced trunk and a reflection.
//!
//! Off: the `sf:SHADE_FIX` block is compiled out of every pipeline and the traced set is the one
//! before, so the frame and its cost are today's. Without `--rt-shadows` the composite block is
//! inert (the shadow branch does not run); only the traced membership acts.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// The switch and its kill switch (eo-app's parsers accept both; the last one given wins).
pub const SWITCH: &str = "--shade-fix";
pub const NO_SWITCH: &str = "--no-shade-fix";
pub const SWITCHES: [&str; 2] = [SWITCH, NO_SWITCH];

static ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Sets the process-wide flag (eo-app, before the renderer, its pipelines or the traced prop
/// library are made).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Sets the flag from a command line: the last of `--shade-fix` / `--no-shade-fix`, else off.
pub fn set_from_args<S: AsRef<str>>(args: &[S]) {
    set_enabled(last_given(args).unwrap_or(false));
}

/// The last of `--shade-fix` / `--no-shade-fix` in `args`: on, off or not given.
pub fn last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().map(|a| a.as_ref()).find(|a| *a == SWITCH || *a == NO_SWITCH).map(|a| a == SWITCH)
}

/// Whether `--shade-fix` is on (on this thread: a [`with_enabled`] scope's value, else the
/// process's).
pub fn enabled() -> bool {
    SCOPED.with(|s| s.get()).unwrap_or_else(|| ENABLED.load(Ordering::Relaxed))
}

/// Runs `body` with the flag set to `on` on this thread only (tests: parallel tests never see
/// each other's flag, and the process's flag is left alone).
pub fn with_enabled<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// The park specimens that are palms (`eo_landmarks::vegetation::PARK_*`; the same set as
/// `vegetation_models.rs`'s `PR_VEG_PALM_MASK`): their fronds are cut-out cards over an opaque
/// trunk and petioles.
pub const SPECIMEN_PALMS: [u8; 6] = {
    use eo_landmarks::vegetation as v;
    [v::PARK_FAN_PALM_STOUT, v::PARK_FAN_PALM_TALL, v::PARK_DATE_PALM, v::PARK_FAN_PALM_STOUT_B, v::PARK_FAN_PALM_MED, v::PARK_FAN_PALM_STOUT_C]
};

/// How many forked park tree models there are (`vegetation_models::COUNT` ends at `V_FORK + 3`).
pub const FORK_MODELS: u32 = 3;
/// How many tea tree models there are (three hedge forms, two sprays; `WORN_TURF_BASE` follows).
pub const TEA_TREE_MODELS: u32 = 5;

/// The model range `--shade-fix` adds to the traced trees: the park specimens (half-open).
pub fn extra_tree_ranges() -> [std::ops::Range<u32>; 1] {
    use crate::props_lib2::vegetation_models::{V_SPECIMEN, V_SPECIMENS};
    [V_SPECIMEN..V_SPECIMEN + V_SPECIMENS]
}

/// The drawn crowns that stay out of the traced scene even with the switch (the forked park
/// trees, the tea trees): the shared dynamic pool has no room for their wood (module notes).
pub fn left_out_ranges() -> [std::ops::Range<u32>; 2] {
    use crate::props_lib2::{TEA_TREE_BASE, vegetation_models::V_FORK};
    [V_FORK..V_FORK + FORK_MODELS, TEA_TREE_BASE..TEA_TREE_BASE + TEA_TREE_MODELS]
}

/// The most vertices the added models may take in the traced scene's dynamic pool (measured
/// 8.6 k: the specimens' LOD1 opaque wood, the six palms' fronds verbatim, four canopy stand-ins
/// of at most 378 vertices). The pool (`rt_scene::DYN_VERT_CAP`, 786 432) already overflows into
/// the pedestrian poses today; a forked park tree alone is 5.3-6.5 k of wood.
pub const EXTRA_TRACED_VERTS_BUDGET: usize = 9_000;

/// Whether `--shade-fix` adds `model` to the traced trees (`props_lib::is_rt_tree_model`): the
/// park crowns the traced scene left out. Always false when off.
pub fn extra_traced_tree(model: u32) -> bool {
    enabled() && extra_tree_ranges().iter().any(|r| r.contains(&model))
}

/// Whether `model` is a park specimen palm (on or off).
pub fn is_specimen_palm(model: u32) -> bool {
    use crate::props_lib2::vegetation_models::{V_SPECIMEN, V_SPECIMENS};
    (V_SPECIMEN..V_SPECIMEN + V_SPECIMENS).contains(&model) && SPECIMEN_PALMS.contains(&((model - V_SPECIMEN) as u8))
}

/// Whether the traced library keeps `model`'s cut-out fronds verbatim as foliage, as it does
/// `Model::Palm`'s (`props_lib::PropsLib::build_rt_library`'s `is_palm`): the specimen palms when
/// on. Always false when off.
pub fn traced_palm(model: u32) -> bool {
    enabled() && is_specimen_palm(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props_lib::{is_rt_prop_model, is_rt_tree_model};
    use crate::props_lib2::{
        MAX_TREE_SPECIES, TEA_TREE_BASE, TREE_BASE, WORN_TURF_BASE,
        arbor_models::ARBOR_BASE,
        vegetation_models::{V_FORK, V_GARDEN, V_GARDEN_SHRUBS, V_GARDEN_TREE, V_GARDEN_TREES, V_GRASS, V_LAWN, V_SHRUB, V_SPECIMEN, V_SPECIMENS, V_TREE, V_TREES, VEG_BASE},
    };

    /// Every model id the library can hold, with room to spare past the arbor trees.
    fn all_ids() -> std::ops::Range<u32> {
        0..ARBOR_BASE + 4096
    }

    #[test]
    fn switch_parses_last_wins() {
        assert_eq!(last_given::<&str>(&[]), None);
        assert_eq!(last_given(&["--play-look", "--shade-fix"]), Some(true));
        assert_eq!(last_given(&["--shade-fix", "--no-shade-fix"]), Some(false));
        assert_eq!(last_given(&["--no-shade-fix", "--rt-shadows", "--shade-fix"]), Some(true));
        assert_eq!(last_given(&["--shade-fixes"]), None);
    }

    #[test]
    fn scoped_flag_is_per_thread() {
        with_enabled(true, || {
            assert!(enabled());
            let other = std::thread::spawn(enabled).join().unwrap();
            assert!(!other, "another thread sees the process flag (off), not this scope's");
            with_enabled(false, || assert!(!enabled()));
            assert!(enabled());
        });
    }

    #[test]
    fn off_traced_set_is_todays() {
        with_enabled(false, || {
            for m in all_ids() {
                assert!(!extra_traced_tree(m), "model {m} added with the switch off");
                assert!(!traced_palm(m), "model {m} retagged as a palm with the switch off");
            }
            // today's set, written out (props_lib.rs `is_rt_tree_model` before the switch).
            let today = |m: u32| {
                m == eo_props::Model::Tree as u32
                    || m == eo_props::Model::Palm as u32
                    || (TREE_BASE..TREE_BASE + MAX_TREE_SPECIES).contains(&m)
                    || (V_TREE..V_TREE + V_TREES).contains(&m)
                    || (V_SHRUB..V_SHRUB + 2).contains(&m)
                    || (V_GARDEN..V_GARDEN + V_GARDEN_SHRUBS).contains(&m)
                    || (V_GARDEN_TREE..V_GARDEN_TREE + V_GARDEN_TREES).contains(&m)
                    || m >= ARBOR_BASE
            };
            for m in all_ids() {
                assert_eq!(is_rt_tree_model(m), today(m), "model {m}: the traced trees changed with the switch off");
            }
            // the park crowns stay out when off (today's gap).
            assert!(!is_rt_prop_model(V_SPECIMEN));
            assert!(!is_rt_prop_model(V_FORK));
            assert!(!is_rt_prop_model(TEA_TREE_BASE));
        });
    }

    #[test]
    fn on_the_park_specimens_are_traced() {
        with_enabled(true, || {
            // the park specimens (palms, plum, hedge, flax, eucalyptus).
            for k in 0..V_SPECIMENS {
                assert!(is_rt_tree_model(V_SPECIMEN + k), "park specimen {k} not traced");
                assert!(is_rt_prop_model(V_SPECIMEN + k));
            }
            // the forked park trees and the tea trees stay out (the dynamic pool's room).
            for k in 0..FORK_MODELS {
                assert!(!is_rt_prop_model(V_FORK + k), "forked park tree {k} traced");
            }
            for k in 0..TEA_TREE_MODELS {
                assert!(!is_rt_prop_model(TEA_TREE_BASE + k), "tea tree {k} traced");
            }
            for r in left_out_ranges() {
                assert!(r.clone().all(|m| !extra_traced_tree(m)));
            }
            // and everything traced before still is.
            for k in 0..V_TREES {
                assert!(is_rt_tree_model(V_TREE + k), "coastal / near lidar tree {k}");
            }
            for k in 0..MAX_TREE_SPECIES {
                assert!(is_rt_tree_model(TREE_BASE + k), "street tree species {k}");
            }
            assert!(is_rt_tree_model(eo_props::Model::Palm as u32));
            assert!(is_rt_tree_model(ARBOR_BASE));
            // the ranges end where the next model families start: no grass, lawn or turf joins.
            assert_eq!(V_FORK + FORK_MODELS, VEG_BASE + crate::props_lib2::vegetation_models::COUNT);
            assert_eq!(TEA_TREE_BASE + TEA_TREE_MODELS, WORN_TURF_BASE);
            assert!(!is_rt_prop_model(V_GRASS));
            assert!(!is_rt_prop_model(V_LAWN));
            assert!(!is_rt_prop_model(WORN_TURF_BASE));
        });
    }

    #[test]
    fn specimen_palms_keep_their_fronds_as_foliage_only_when_on() {
        use eo_landmarks::vegetation as v;
        let palms: Vec<u32> = (0..V_SPECIMENS).filter(|k| is_specimen_palm(V_SPECIMEN + k)).collect();
        assert_eq!(palms.len(), 6, "the six park palms (fan A, B, C, mid-park, Dolores St, Canary date)");
        for k in [v::PARK_BLOSSOM_TREE, v::PARK_SHRUB_HEDGE, v::PARK_FLAX_AGAVE, v::PARK_EUCALYPTUS_WEEPING] {
            assert!(!is_specimen_palm(V_SPECIMEN + k as u32), "specimen {k} is not a palm: its leaves go through the canopy stand-in");
        }
        with_enabled(true, || {
            for k in &palms {
                assert!(traced_palm(V_SPECIMEN + k));
            }
            assert!(!traced_palm(eo_props::Model::Palm as u32), "Model::Palm keeps its own test");
        });
        with_enabled(false, || assert!(palms.iter().all(|k| !traced_palm(V_SPECIMEN + k))));
    }

    /// The city pass's raster floor: the contact term leaves the sun only in the near city
    /// pipelines, with `--rt-shadows` and the switch both on (the far layer and the props keep it).
    #[test]
    fn city_drops_the_contact_term_only_under_the_traced_shadow() {
        let mark = "key = lk_key_unsh * kv.x;";
        for base in [crate::look::ShaderFeatures::NONE, crate::look::ShaderFeatures::ALL] {
            for rt_shadows in [false, true] {
                for on in [false, true] {
                    let f = crate::look::ShaderFeatures { rt_shadows, rt_reflect: rt_shadows, glass_rt: rt_shadows, ..base };
                    let label = format!("rt_shadows={rt_shadows} shade_fix={on}");
                    with_enabled(on, || {
                        crate::look::with_shader_features(f, || {
                            let city = crate::look::city_shader_source();
                            assert_eq!(city.contains(mark), on && rt_shadows, "{label}: city");
                            assert!(!crate::look::city_shader_source_far().contains(mark), "{label}: far layer");
                            let props = crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, crate::look::ShadowLevels::Near, false);
                            assert!(!props.contains(mark), "{label}: props");
                            let m = wgpu::naga::front::wgsl::parse_str(&city).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&city)));
                            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                                .validate(&m)
                                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
                        })
                    });
                }
            }
        }
    }

    /// The composite with the block in and out: both validate, the `min` is only in the on
    /// source, and the off source is byte-for-byte the source without the block's lines.
    #[test]
    fn composite_validates_on_and_off() {
        let raw = crate::wgsl!("rt_composite.wgsl");
        assert_eq!(raw.matches("// sf:SHADE_FIX+").count(), 1, "one isolated block");
        let clamp = "vis_rt = min(vis_rt, vis_csm);";
        for rt_refine in [false, true] {
            for interior_pbr in [false, true] {
                for rt_shadows in [false, true] {
                    let f = crate::look::ShaderFeatures {
                        rt_reflect: true,
                        glass_rt: true,
                        rt_shadows,
                        rt_refine,
                        supermarket: interior_pbr,
                        interior_pbr,
                        ..crate::look::ShaderFeatures::NONE
                    };
                    let label = format!("rt_refine={rt_refine} interior_pbr={interior_pbr} rt_shadows={rt_shadows}");
                    let src = |on: bool| with_enabled(on, || crate::look::with_shader_features(f, crate::rt_composite::shader_source));
                    let (off, on) = (src(false), src(true));
                    assert!(!off.contains(clamp), "{label}: the clamp is compiled in with the switch off");
                    assert!(on.contains(clamp), "{label}: no clamp with the switch on");
                    // off is the source without the block's lines: the same length less the block.
                    assert_eq!(on.lines().count(), off.lines().count() + 4, "{label}: the block is one comment of three lines and the clamp");
                    // the strings rt_composite.rs's own tests look for stay in both.
                    for s in [&off, &on] {
                        assert!(s.contains("min(vis_rt_opaque, vis_csm)"));
                        assert!(s.contains("smoothstep(85.0, 130.0, s.v.g)"));
                    }
                    // the clamp sits after the distant-blocker hand-back and before the sun term (the
                    // debug views 1-3 then show the clamped visibility).
                    let at = |s: &str| on.find(s).unwrap_or_else(|| panic!("{label}: {s} not in the on source"));
                    assert!(at("smoothstep(85.0, 130.0, s.v.g)") < at(clamp));
                    assert!(at(clamp) < at("let sun_unshad"));
                    for (which, s) in [("off", &off), ("on", &on)] {
                        let module = wgpu::naga::front::wgsl::parse_str(s).unwrap_or_else(|e| panic!("{label} {which}: {}", e.emit_to_string(s)));
                        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                            .validate(&module)
                            .unwrap_or_else(|e| panic!("{label} {which} validate: {e:?}"));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod pool_budget {
    use super::*;
    use crate::props_lib::{GpuPropModel, NONE};
    use crate::props_lib2::vegetation_models::{V_SPECIMEN, V_SPECIMENS};

    /// The added models' share of the traced scene's dynamic pool, counted as
    /// `PropsLib::build_rt_library` builds them (LOD1; the opaque wood's unique vertices, a palm's
    /// cut-out fronds verbatim, any other crown's canopy stand-in at its 9 x 42-vertex bound),
    /// stays under [`EXTRA_TRACED_VERTS_BUDGET`].
    #[test]
    fn the_added_models_fit_the_budget() {
        let (mut meshes, mut v, mut i, mut materials, mut layers, mut sources, mut missing) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut models = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; crate::props_lib2::RENDER_MODEL_COUNT.max(eo_props::MODEL_COUNT)];
        let mut out = crate::props_lib2::Out { b: Default::default(), meshes: &mut meshes, v: &mut v, i: &mut i, models: &mut models, materials: &mut materials, layers: &mut layers, sources: &mut sources, missing: &mut missing };
        crate::props_lib2::vegetation_models::cook(&mut out, None, 0, 0, &serde_json::Value::Null, &|| None);
        let uniq = |f: u32, c: u32| out.i[f as usize..(f + c) as usize].iter().copied().collect::<std::collections::HashSet<u32>>().len();
        let mut total = 0usize;
        for k in 0..V_SPECIMENS {
            let model = V_SPECIMEN + k;
            let m = out.models[model as usize];
            assert_ne!(m.meshes[1], NONE, "specimen {k} has no LOD1");
            let gm = out.meshes[m.meshes[1] as usize];
            let crown = if is_specimen_palm(model) { uniq(gm.cut_first, gm.cut_count) } else { 9 * 42 };
            total += uniq(gm.first, gm.count) + crown;
        }
        assert!(total <= EXTRA_TRACED_VERTS_BUDGET, "the park specimens take {total} traced vertices, over {EXTRA_TRACED_VERTS_BUDGET}");
        assert!(EXTRA_TRACED_VERTS_BUDGET * 80 < crate::rt_scene::DYN_VERT_CAP, "a sliver of the pool");
    }
}
