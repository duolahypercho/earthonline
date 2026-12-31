//! The same street builders receive defaults at startup and during a fresh profile check.
use crate::last_switch_in;
use eo_street::options as street;

/// The last of `--<sub_name>`/`--no-<sub_name>` or `--<group>`/`--no-<group>` on the command line.
fn group_switch(raw: &[String], sub: &str, group: &str) -> Option<bool> {
    let (s_on, s_off) = (format!("--{sub}"), format!("--no-{sub}"));
    let (g_on, g_off) = (format!("--{group}"), format!("--no-{group}"));
    raw.iter().map(String::as_str)
        .rev()
        .find(|a| *a == s_on || *a == s_off || *a == g_on || *a == g_off)
        .map(|a| a == s_on || a == g_on)
}

pub(crate) fn apply(raw: &[String]) {
    // `--street-survey` expands to the 4 surveyed street switches (individual switches override).
    street::set_tapers(group_switch(raw, "street-tapers", "street-survey").unwrap_or(false));
    street::set_bikeways(group_switch(raw, "bikeways", "street-survey").unwrap_or(false));
    // `--bike-lane-green` (with `--bikeways`; on in `--play` and `--play-look`,
    // play.rs): the bike lane's green drawn at the standards' colour (eo-street
    // `bikeway::srgb_bytes`); `--no-bike-lane-green` draws it as before.
    street::set_bike_lane_green(last_switch_in(raw, "bike-lane-green").unwrap_or(false));
    // `--white-posts` (opt-in in every mode, not in the play look): a bike lane's
    // tubular markers keep their white paint, none of the road paint's wear
    // (eo-render `weathering::white_posts`); `--no-white-posts` as before.
    eo_render::weathering::set_white_posts(last_switch_in(raw, "white-posts").unwrap_or(false));
    eo_render::weathering::set_matte_lane_paint(crate::matte_lane_paint_in(raw));
    street::set_survey_parking(group_switch(raw, "survey-parking", "street-survey").unwrap_or(false));
    street::set_midblock(group_switch(raw, "midblock-crossings", "street-survey").unwrap_or(false));
    // `--streetscape`: opt-in worldwide `eo-streetscape` layout & semantic tile
    // pass (propagated to `StreetOptions::streetscape` and `TileMesh::semantics`).
    // Off by default; the last of it and `--no-streetscape` wins.
    let layout = last_switch_in(raw, "streetscape").unwrap_or(false);
    street::set_streetscape(layout);
    // `--pad-cap-hull` / `--no-pad-cap-hull`: a junction holds the ground carpet down under its
    // pad only (eo-street `options::pad_cap_hull`); off by default (S16), the last switch wins.
    street::set_pad_cap_hull(last_switch_in(raw, "pad-cap-hull").unwrap_or(false));
    // `--far-walk-yield` / `--no-far-walk-yield`: the far and coarse street levels yield and
    // narrow walks as the near level does (eo-street `options::far_walk_yield`); on by
    // default, the last switch wins.
    street::set_far_walk_yield(last_switch_in(raw, "far-walk-yield").unwrap_or(true));
    // `--streetscape-level-sections` / `--no-streetscape-level-sections`: (`--streetscape`) ground
    // streets laid level across from their centreline ground (eo-street
    // `options::streetscape_level_sections`); on by default, the last switch wins.
    street::set_streetscape_level_sections(last_switch_in(raw, "streetscape-level-sections").unwrap_or(true));
    // `--streetscape-close-kerbs` / `--no-streetscape-close-kerbs`: (`--streetscape`) open kerb
    // edges over the carriageway get their kerb face (eo-street `options::streetscape_close_kerbs`);
    // on by default, the last switch wins.
    street::set_streetscape_close_kerbs(last_switch_in(raw, "streetscape-close-kerbs").unwrap_or(true));
    // `--streetscape-apron-ownership` / `--no-streetscape-apron-ownership`: (`--streetscape`) a
    // frontage apron or bank covers only the ground nearer its own walk edge than a facing one
    // (eo-street `options::streetscape_apron_ownership`); on by default, the last switch wins.
    street::set_streetscape_apron_ownership(last_switch_in(raw, "streetscape-apron-ownership").unwrap_or(true));
    // `--streetscape-verge-banks` / `--no-streetscape-verge-banks`: (`--streetscape`) ground
    // falling away behind a walk gets an earth bank where it fits (eo-street
    // `options::streetscape_verge_banks`); off by default (S16), the last switch wins.
    street::set_streetscape_verge_banks(last_switch_in(raw, "streetscape-verge-banks").unwrap_or(false));
    // `--streetscape-paint-over` / `--no-streetscape-paint-over`: (`--streetscape`) green bike
    // crossings are paint on the junction asphalt and every ground marking clears the asphalt
    // across its whole face (eo-street `options::streetscape_paint_over`); on by default, the last
    // switch wins.
    street::set_streetscape_paint_over(last_switch_in(raw, "streetscape-paint-over").unwrap_or(true));
    eo_render::street::set_streetscape_look(crate::streetscape_look_in(raw));
    // the global creator's kit and props defaults (on with `--streetscape`; off: as before its merge)
    // `--kit-wall-feet` / `--no-kit-wall-feet`: the fronts' base courses carried below the floor
    // (eo-kit `typology::wall_feet`, `WALL_FOOT_BELOW_FLOOR_M`). On with `--streetscape`, off
    // without it (the kit as before the global street creator's merge); the last switch wins.
    eo_kit::typology::set_wall_feet(last_switch_in(raw, "kit-wall-feet").unwrap_or(layout));
    // `--signal-corridor-finishes` / `--no-signal-corridor-finishes`: the signal poles' corridor
    // finishes (eo-props `signal_poles::corridor_finishes`). On with `--streetscape`, off without
    // it; the last switch wins.
    eo_props::signal_poles::set_corridor_finishes(last_switch_in(raw, "signal-corridor-finishes").unwrap_or(layout));
    // `--fit-name-blades` / `--no-fit-name-blades`: mast arm name signs scaled to fit their gap
    // (eo-props `signal_poles::fit_name_blades`). On with `--streetscape`, off without it; the
    // last switch wins.
    eo_props::signal_poles::set_fit_name_blades(last_switch_in(raw, "fit-name-blades").unwrap_or(layout));
    // `--sign-art-fallback` / `--no-sign-art-fallback`: the procedural sign art when the official
    // art is missing (eo-props `sign_atlas::art::set_fallback`). On with `--streetscape`, off
    // without it; the last switch wins.
    eo_props::sign_atlas::art::set_fallback(last_switch_in(raw, "sign-art-fallback").unwrap_or(layout));
    let aged_on = crate::aged_signs_in(raw);
    eo_render::props::set_aged_signs(aged_on);
    eo_props::signs::set_aged_signs(aged_on);
    // `--streetscape-far-lod` (under `--streetscape`): cook the static far and coarse street
    // levels of every tile from a full `eo-streetscape` solve at startup, as before
    // (`street::streetscape_far_lod`). Off by default: those levels are the default
    // builder's and only the near level streamed round the camera is the `eo-streetscape`
    // layout. The last of it and `--no-streetscape-far-lod` wins.
    street::set_streetscape_far_lod(last_switch_in(raw, "streetscape-far-lod").unwrap_or(false));
    // `--auto-merge` / `--no-auto-merge` (under `--streetscape`): Phase I safe near-miss
    // endpoint snapping & auto-merge (`street::auto_merge_gaps`). Default true.
    street::set_auto_merge_gaps(last_switch_in(raw, "auto-merge").unwrap_or(true));
    // `--procedural-signs` / `--no-procedural-signs` (under `--streetscape`): S7 + `eo-props`
    // procedural sign fill behind SF's surveyed inventory (`street::procedural_signs`).
    // Default true.
    street::set_procedural_signs(last_switch_in(raw, "procedural-signs").unwrap_or(true));
    // `--streetscape-traffic-laws` / `--no-streetscape-traffic-laws` (under `--streetscape`):
    // stream lossless merged `StreetContract` traffic laws into `eo-sim`. Default true.
    street::set_streetscape_traffic_laws(last_switch_in(raw, "streetscape-traffic-laws").unwrap_or(true));
    // `--sidewalk-blend`: automatic walkable sidewalk-to-ground blending and flush
    // urban plaza stitching (`street::sidewalk_blend`). Off by default.
    street::set_sidewalk_blend(last_switch_in(raw, "sidewalk-blend").unwrap_or(false));
    street::set_surveyed_frontages(last_switch_in(raw, "surveyed-frontages").unwrap_or(false));
    street::set_bike_separators(last_switch_in(raw, "bike-separators").unwrap_or(false));
    // `--driveway-cuts`: real 3D depressed driveway, drive-through, and parking-lot
    // curb cuts with flared wings in `--streetscape` (`street::driveway_cuts`).
    // Off by default.
    street::set_driveway_cuts(last_switch_in(raw, "driveway-cuts").unwrap_or(false));
    street::set_real_paving(crate::real_paving_in(raw));
    eo_render::street_pbr::set_real_paving(crate::real_paving_in(raw));
    // `--switchback-streets`: universal Z-style serpentine switchback roadways, concentric
    // rounded curb rims, curved retaining walls & watertight teardrop planter terraces in
    // `--streetscape` (`street::switchback_streets`). Off by default.
    street::set_switchback_streets(last_switch_in(raw, "switchback-streets").unwrap_or(false));
    street::set_real_switchbacks(last_switch_in(raw, "real-switchbacks").unwrap_or(false));
    street::set_market_brick(crate::market_brick_in(raw));
}

pub(crate) fn values() -> impl Iterator<Item = (&'static str, bool)> {
    [
        ("street-tapers", street::tapers()),
        ("bikeways", street::bikeways()),
        ("survey-parking", street::survey_parking()),
        ("midblock-crossings", street::midblock()),
        ("bike-lane-green", street::bike_lane_green()),
        ("white-posts", eo_render::weathering::white_posts()),
        ("matte-lane-paint", eo_render::weathering::matte_lane_paint()),
        ("streetscape", street::streetscape()),
        ("streetscape-look", eo_render::street::streetscape_look()),
        ("pad-cap-hull", street::pad_cap_hull()),
        ("far-walk-yield", street::far_walk_yield()),
        ("streetscape-level-sections", street::streetscape_level_sections()),
        ("streetscape-close-kerbs", street::streetscape_close_kerbs()),
        ("streetscape-apron-ownership", street::streetscape_apron_ownership()),
        ("streetscape-verge-banks", street::streetscape_verge_banks()),
        ("streetscape-paint-over", street::streetscape_paint_over()),
        ("kit-wall-feet", eo_kit::typology::wall_feet()),
        ("signal-corridor-finishes", eo_props::signal_poles::corridor_finishes()),
        ("fit-name-blades", eo_props::signal_poles::fit_name_blades()),
        ("sign-art-fallback", eo_props::sign_atlas::art::fallback()),
        ("aged-signs", eo_render::props::aged_signs()),
        ("streetscape-far-lod", street::streetscape_far_lod()),
        ("auto-merge", street::auto_merge_gaps()),
        ("procedural-signs", street::procedural_signs()),
        ("streetscape-traffic-laws", street::streetscape_traffic_laws()),
        ("sidewalk-blend", street::sidewalk_blend()),
        ("surveyed-frontages", street::surveyed_frontages()),
        ("bike-separators", street::bike_separators()),
        ("driveway-cuts", street::driveway_cuts()),
        ("real-paving", street::real_paving()),
        ("switchback-streets", street::switchback_streets()),
        ("real-switchbacks", street::real_switchbacks()),
        ("market-brick", street::market_brick()),
    ].into_iter()
}
