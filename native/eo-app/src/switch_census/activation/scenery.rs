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
    let coastal = eo_landmarks::vegetation::Switches::from_args(raw).coastal_trees;
    let site = args.golden_gate_park && args.landmarks;
    let park = crate::park::SiteOptions::from_args(args, coastal);
    let conservatory = args.landmarks && park.conservatory;
    let cycle_edge = park.cycle_verge && park.polo_track && park.margins;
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
        ("site-driveways", args.use_site_driveways()),
        ("golden-gate-park", site),
        ("park-materials", site && args.park_materials),
        ("park-trees", site && args.landmarks2 && args.park_trees && coastal),
        ("park-canopy", site && park.canopy),
        ("park-far-dedupe", site && park.canopy && enabled(crate::props::lidar_trees::SWITCH)
            && enabled(crate::props::lidar_trees::PARK_FAR_DEDUPE_SWITCH)),
        ("park-crown-views", site && park.canopy && args.park_crown_views),
        ("park-ground-cover", site && park.ground_cover),
        ("park-habitat", site && park.habitat),
        ("park-margins", site && park.margins),
        ("park-aerial-ground", site && args.park_aerial_ground && args.park_materials),
        ("park-polo-track", site && park.polo_track),
        ("park-cycle-alignment", site && args.streets && park.polo_track && park.cycle_alignment),
        ("park-cycle-grade", site && args.streets && park.graded_cycle_track()),
        ("park-cycle-verge", site && park.margins && park.cycle_verge),
        ("park-upper-track", site && park.margins && park.upper_track),
        ("park-upper-wear", site && park.worn_track()),
        ("park-verge-life", site && park.verge_life),
        ("park-turf-fibres", site && (cycle_edge || park.worn_track()) && park.turf_fibres),
        ("park-polo-hedge", site && park.polo_hedge),
        ("park-conservatory", conservatory),
        ("park-flower-detail", conservatory && park.flower_detail),
        ("park-bed-edges", site && conservatory && park.bed_edges),
        ("park-bank-relief", site && park.sculpted_banks()),
        ("park-bank-flowers", site && park.water && park.bank_flowers),
        ("park-birds", site && (park.water || conservatory) && park.birds),
        ("park-trails", site && park.trails),
        ("park-lake-optics", site && park.lake_shores()),
        ("park-widths", args.golden_gate_park && park.widths && (args.streets || site && park.trails)),
        ("park-aaa-assets", (site || conservatory && crate::uses_kit_library(args)) && args.park_aaa_assets),
        ("start-underwater", water_start && camera == OpeningView::Underwater),
        ("dive-site", water_start && matches!(camera, OpeningView::Site(_))),
        ("tree-impostor-shadow", p.tree_impostor_shadow),
        ("full-far-crowns", p.full_far_crowns),
        ("tree-screen-size", p.tree_screen_size),
        ("plant-pictures", p.plant_pictures),
        ("park-tree-pictures", p.park_tree_pictures),
        ("tree-shadow-detail", p.tree_shadow_detail),
        ("tree-tone", p.tree_tone),
        ("palm-leaf-albedo", p.palm_leaf_albedo),
        ("natural-grass", args.look.natural_grass && turf),
        ("water-waves", args.look.water_waves),
        ("wave-optics", args.look.wave_optics),
        ("tree-volume", p.tree_volume),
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
    let all = args.clone().park_layers_mut().iter().all(|(off, _)|
        off.strip_prefix("--no-").is_some_and(|k| values.get(k) == Some(&true)));
    values.insert("golden-gate-park-all".into(), all);
}

pub(super) fn ground(args: &Args, raw: &[String], values: &mut Values) {
    use eo_landmarks::{features, filbert_steps, fillmore_geary_detail, market_street_detail, palace, russian_hill_detail};
    let allows = |off: &str| !raw.iter().any(|s| s == off);
    let second = args.landmarks && args.landmarks2;
    let streets = second && args.streets;
    let steps = second && allows(filbert_steps::SWITCH);
    let hill = streets && russian_hill_detail::enabled_in_args(raw);
    let site = streets && last_switch_in(raw, "fillmore-geary-detail") != Some(false);
    let dome = second && allows(palace::SWITCH);
    let market = streets && last_switch_in(raw, "market-street-detail") != Some(false);
    let rock = second && values.get("scan-rocks") == Some(&true) && allows("--no-hill-outcrops");
    let cache = crate::cache_dir(args).is_some();
    let furniture = args.props && args.props2.furniture;
    let data = [
        ("city-planting", eo_landmarks::vegetation::Gg3::from_args(raw).naip_planting && allows("--no-city-planting")),
        ("dolores-palm-records", allows(eo_landmarks::vegetation::DOLORES_PALM_RECORDS_SWITCH)),
        ("city-lithology", allows(crate::props::vegetation::CITY_LITHOLOGY_SWITCH)),
        ("chinatown", allows("--no-chinatown")),
        ("open-scrub", raw.iter().any(|s| s == "--open-scrub")),
        ("hillside-grounding", allows("--no-hillside-grounding")),
        ("osm-way-tags", allows("--no-osm-way-tags")),
        ("real-stature", allows("--no-real-stature")),
        ("mountain-collision", allows("--no-mountain-collision")),
        ("night-lift", allows("--no-night-lift")),
        ("underpass-dressing", last_switch_in(raw, "underpass-dressing") == Some(true)),
        ("filbert-steps", steps),
        ("filbert-steps-cache", steps && cache && allows(filbert_steps::CACHE_SWITCH)),
        ("russian-hill-detail", hill),
        ("russian-hill-detail-cache", hill && cache && russian_hill_detail::cache_enabled_in_args(raw)),
        ("fillmore-geary-detail", site),
        ("fillmore-geary-detail-cache", site && cache && allows(fillmore_geary_detail::NO_CACHE_SWITCH)),
        ("palace-of-fine-arts", dome),
        ("palace-cache", dome && cache && allows(palace::CACHE_SWITCH)),
        ("palace-approach", dome && palace::approach_args(raw)),
        ("palace-event-hall", dome && palace::hall_args(raw.iter().cloned())),
        ("palace-verge", dome && palace::verge_args(raw)),
        ("dolores-park", second && allows(eo_landmarks::dolores_park::SWITCH)),
        ("dolores-landmarks", second && eo_landmarks::dolores_landmarks::enabled_in_args(raw)),
        ("dolores-life", second && allows(eo_landmarks::dolores_life::SWITCH)),
        ("embarcadero-detail", second && allows(eo_landmarks::embarcadero_detail::SWITCH)),
        ("market-street-detail", market),
        ("market-street-detail-cache", market && cache && allows(market_street_detail::NO_CACHE_SWITCH)),
        ("market-corridor-look", features::market_corridor_look()),
        ("hill-outcrops", rock),
        ("outcrop-cache", rock && cache && allows("--no-outcrop-cache")),
        ("gg2-ground", allows("--no-gg2-ground")),
        ("gg3-ground", allows("--no-gg3-ground") && allows("--no-gg3")),
        ("ped-posts-from-signals", furniture && eo_props::furniture::ped_posts_from_signals()),
        ("standpipes-from-facades", furniture && eo_props::furniture::standpipes_from_facades()),
    ];
    values.extend(data.into_iter().map(|(name, on)| (name.to_owned(), on)));
    for name in features::SHORE_GROUND_SWITCHES {
        let built = !matches!(name, "rocks" | "riprap" | "pier-lines") || second;
        values.insert(name.into(), built && features::shore_ground_in(raw, name));
    }
    for name in ["facet-normal-fix", "terrain-detail", "terrain-materials", "sand-detail2"] {
        let built = name != "terrain-detail" || second;
        values.insert(name.into(), built && features::gg3_ground_in(raw, name));
    }
}
