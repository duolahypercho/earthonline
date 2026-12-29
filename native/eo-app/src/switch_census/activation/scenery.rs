//! Resolve the same command-line choices that the scenery readers cache at
//! startup. A profile must never read the profile before it from a OnceLock.
use super::{Args, Values, last_switch_in};

pub(super) fn apply(args: &Args, raw: &[String], values: &mut Values) {
    let enabled = |switch: &str| !raw.iter().any(|s| s == switch);
    let far = eo_render::far_city::FarCity::from_args(raw);
    let layer = eo_render::hlod::HlodOptions::from_args(raw);
    let glass = layer.on && layer.bake.glass_body;
    let night = layer.on && layer.night;
    let sward = args.look.turf_sward || args.look.clump_sward;
    let turf = args.look.nature & eo_render::look::NATURE_TURF != 0;
    let p = crate::survey_foliage(args);
    use crate::window::{OpeningView, opening_view};
    let camera = opening_view(args, args.golden_gate_park && args.landmarks);
    let water_start = !args.bench && args.look.water;
    let shapes = p.leaf_shapes && p.leaf_geometry;
    let measured = p.measured_leaves && p.natural_leaves;
    let (canopy, underground, emissive) = if raw.iter().any(|s| s == "--play") {
        let trace = crate::play::trace_scene(args, raw);
        (trace.canopy, trace.underground, trace.emissive)
    } else if raw.iter().any(|s| matches!(s.as_str(), "--ui" | "--connect")) {
        // Neither launcher requests these passes. Ignore settings cached by a previous profile.
        (false, false, false)
    } else {
        // The capture parser has already installed its choices.
        use eo_render::rt_scene;
        (rt_scene::rt_canopy(), rt_scene::rt_underground(), rt_scene::rt_emissive_bounce())
    };
    values.extend([
        ("tree-impostors", p.tree_impostors),
        ("start-underwater", water_start && camera == OpeningView::Underwater),
        ("dive-site", water_start && matches!(camera, OpeningView::Site(_))),
        ("tree-impostor-shadow", p.tree_impostor_shadow),
        ("full-far-crowns", p.full_far_crowns),
        ("tree-screen-size", p.tree_screen_size),
        ("plant-pictures", p.plant_pictures),
        ("park-tree-pictures", p.park_tree_pictures),
        ("tree-shadow-detail", p.tree_shadow_detail),
        ("leaf-light", p.leaf_light),
        ("prop-room-light", p.prop_room_light),
        ("leaf-glint", p.leaf_glint),
        ("natural-leaves", p.natural_leaves),
        ("photoreal-trees", p.photoreal_trees),
        ("photoreal-impostors", p.photoreal_impostors),
        ("street-tree-pack", p.street_tree_pack),
        ("leaf-geometry", p.leaf_geometry),
        ("botanical-box", p.botanical_box && p.leaf_geometry),
        ("box-growth", p.box_growth && p.botanical_box && p.leaf_geometry),
        ("leaf-shapes", shapes),
        ("leaf-relief", p.leaf_relief && shapes),
        ("tree-forms", p.tree_forms),
        ("measured-leaves", measured),
        ("full-crowns", p.full_crowns && measured),
        ("species-bark", p.species_bark),
        ("geometry-impostors", p.geometry_impostors),
        ("plane-crowns", p.plane_crowns),
        ("rt-canopy", canopy),
        ("rt-underground", underground),
        ("rt-emissive-bounce", emissive),
        ("hlod", layer.on),
        ("hlod-districts", layer.on && layer.districts),
        ("hlod-lamps", layer.on && layer.lamps),
        ("hlod-trees", layer.on && layer.trees),
        ("far-glass", glass),
        ("far-windows", glass && layer.windows),
        // The near window material has its own tower-glass choice.
        ("tower-panels", glass && layer.tower_glass && layer.panels),
        ("far-night", night),
        ("tower-night", night && layer.tower_night),
        ("tower-crowns", night && layer.tower_crowns),
        ("gg2-far", enabled("--no-gg2-far")),
        ("far-fallback", far.fallback),
        ("landmark-far-models", far.landmark_models),
        ("far-tree-density", far.tree_density),
        ("presidio-rule", far.presidio_rule),
        ("far-paint", far.far_paint),
        ("city-canopy-trees", enabled(crate::props::vegetation::CITY_CANOPY_TREES_SWITCH)),
        ("lidar-trees", enabled(crate::props::lidar_trees::SWITCH)),
        ("tree-variety", enabled(crate::props::lidar_trees::VARIETY_SWITCH)),
        ("city-grass", enabled(eo_landmarks::vegetation::CITY_GRASS_SWITCH)),
        ("dolores-foliage", enabled(eo_landmarks::vegetation::DOLORES_FOLIAGE_SWITCH)),
        ("tunnel-plant-clearance", enabled("--no-tunnel-plant-clearance")),
        ("sward-park-map", sward && enabled(eo_landmarks::park_verge_life::NO_SWARD_PARK_MAP_SWITCH)),
        ("lawn-blades", eo_render::lawn_blades::enabled_in(raw.iter(), turf)),
        ("lawn-mask-threads", last_switch_in(raw, "lawn-mask-threads").unwrap_or(true)),
    ].map(|(name, on)| (name.to_owned(), on)));
}
