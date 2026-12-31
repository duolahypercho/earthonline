//! Launch controls read directly by the atmosphere, bridge and water
//! builders. Accept only known options and keep player physics local.
use eo_landmarks::suspension;
use eo_look::features as light;
use eo_water::switches as water;

pub(crate) fn visual(flag: &str) -> bool {
    [
        suspension::SWITCHES, suspension::GG3_SWITCHES, suspension::AGING_SWITCHES,
        light::SWITCHES, light::GG3_SWITCHES, light::SKY_FIT_SWITCHES,
        light::OVERCAST_SKY_LIGHT_SWITCHES, light::OVERCAST_MEASURED_SWITCHES,
        light::DECK_LAW_SWITCHES, light::SPECTRAL_AIR_SWITCHES,
    ].iter().any(|set| set.contains(&flag))
}

pub(crate) fn local(flag: &str) -> bool {
    // --no-gg3 includes water and other non-visual consumers.
    visual(flag) || water::SWITCHES.iter().any(|(name, _)| flag == *name)
        || flag == eo_water::sea::EXACT_HEIGHT_SWITCH
        || flag == eo_render::water::SEA_EASE_SWITCH
        || eo_landmarks::flora2::FLORA2_SWITCHES.contains(&flag)
        || eo_landmarks::hill_rock::SWITCHES.contains(&flag)
        || eo_landmarks::vegetation::SWITCHES.contains(&flag)
}

/// The player, title screen and cameras share the same surface mask.
/// Basin chop also changes the water a boat rides on, so a connected
/// client cannot change that part of the sea on its own.
pub(crate) fn water_surface(flag: &str, features: &mut u32, connected: bool) -> bool {
    use eo_render::water::*;
    match flag {
        "--no-water-glint" => *features &= !FEAT_GLINT,
        "--no-basin-chop" if !connected => *features &= !FEAT_BASIN,
        "--no-dry-hulls" => *features &= !FEAT_HULLS,
        "--water-foam-lit" => *features |= FEAT_FOAM_LIT,
        "--no-water-foam-lit" => *features &= !FEAT_FOAM_LIT,
        "--no-water-foam-lace" => *features &= !FEAT_FOAM_LACE,
        _ => return false,
    }
    true
}

pub(crate) fn water_parts(args: &[String], tier_off: u32) -> u32 {
    water::from_args(args) & !tier_off
}

pub(crate) fn options(args: &[String], parts: u32) -> impl Iterator<Item = (&'static str, bool)> + use<> {
    let (bridge, groups) = suspension::BridgeFeatures::with_groups(args);
    let day = light::DaylightFeatures::from_args(args);
    let colour = light::ColourFeatures::from_args(args);
    let flora = eo_landmarks::flora2::Flora2::from_args(args);
    let vegetation = eo_landmarks::vegetation::Switches::from_args(args);
    let rocks = eo_landmarks::rocks::scan::Switches::from_args(args);
    let enabled = |off: &str| !args.iter().any(|s| s == off);
    let gg3 = enabled("--no-gg3");
    let fixed = [
        ("gg3", gg3),
        ("sea-ease", enabled(eo_render::water::SEA_EASE_SWITCH)),
        ("sea-exact-height", matches!(eo_water::sea::inverse_for(args), eo_water::sea::Inverse::Steps(_))),
        ("flora2", enabled("--no-flora2")),
        ("knoll-ground", flora.knoll), ("knoll-relief", flora.relief),
        ("bluff-rock", flora.bluff_rock), ("boulder-surf", flora.boulders),
        ("gg2-vegetation", enabled("--no-gg2-vegetation")),
        ("coastal-trees", vegetation.coastal_trees), ("ground-cover", vegetation.ground_cover),
        ("hill-rock", vegetation.hill_rock),
        ("gg3-rock", gg3 && enabled("--no-gg3-rock")),
        ("scan-rocks", rocks.scan), ("cliff-dressing", rocks.cliff),
        ("surf-rocks", rocks.surf), ("scan-riprap", rocks.riprap),
        ("rock-geology", rocks.geology), ("rock-variety", rocks.variety),
        ("gg2-daylight", enabled("--no-gg2-daylight")),
        ("ground-albedo", day.ground_albedo), ("photo-date", day.photo_date),
        ("clear-sky-state", day.clear_sky_state), ("cirrus", day.cirrus),
        ("vol-sky-state", day.vol_sky_state), ("measured-aerosol", day.measured_aerosol),
        ("wb-high-sun", day.wb_high_sun),
        ("gg3-colour", gg3 && enabled("--no-gg3-colour")),
        ("sun-spectrum2", colour.sun_spectrum2), ("meter-highlights", colour.meter_highlights),
        ("sky-fit", light::sky_fit_from_args(args)),
        ("overcast-sky-light", light::overcast_sky_light_from_args(args)),
        ("overcast-measured", light::overcast_measured_from_args(args)),
        ("deck-law", light::deck_law_from_args(args)),
        ("spectral-air", light::spectral_air_from_args(args)),
        // The architectural preview ("bridge-detail") has a separate
        // settings reader. These are the builder's individual passes.
        ("bridge-scale", bridge.scale), ("bridge-paint", bridge.paint),
        ("bridge-wires", bridge.wires), ("bridge-night", bridge.night),
        ("bridge-air", bridge.air), ("bridge-finish", bridge.finish),
        ("bridge-members", bridge.members), ("bridge-floods", bridge.floods),
        ("bridge-curtain", bridge.curtain), ("bridge-wire-sky", bridge.wire_sky),
        ("bridge-shade2", bridge.shade2), ("bridge-dielectric", bridge.dielectric),
        ("bridge-haunch", bridge.haunch), ("bridge-bracing", bridge.bracing),
        ("bridge-pylons", bridge.pylons), ("bridge-arch2", bridge.arch2),
        ("bridge-fender2", bridge.fender2), ("bridge-crest", bridge.crest),
        ("bridge-collar", bridge.collar), ("paint-brdf2", bridge.paint2),
        ("paint-weathering", bridge.weathering), ("concrete2", bridge.concrete2),
        ("leg-cells", bridge.leg_cells && bridge.detail), ("cable-detail", bridge.cable_detail),
        ("gg-matte", bridge.matte), ("gg-fade", bridge.fade),
        ("gg-grime", bridge.grime), ("gg-underside", bridge.underside),
        ("gg-concrete-age", bridge.concrete_age),
    ];
    fixed.into_iter().chain(groups).chain(eo_water::transport::launch_options(args))
        .chain(water::SWITCHES.into_iter().filter(|(name, _)| *name != "--no-gg3")
            .map(move |(off, mask)| (off.trim_start_matches("--no-"), parts & mask != 0)))
}
