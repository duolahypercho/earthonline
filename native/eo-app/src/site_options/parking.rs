//! A launch applies the same surface, stall and garage options as the
//! isolated profile check. Ask the builders about linked parts after the
//! play profile supplies its garage and lighting settings.
use crate::last_switch_in;
use eo_kit::garages;
use eo_render::{cc0, cc0_decals, garage_lights};

fn excavate(raw: &[String]) -> bool {
    last_switch_in(raw, "garage-excavation").unwrap_or(true)
}

pub(crate) fn apply(raw: &[String], landmark_garage: bool) {
    eo_street::options::set_lot_surface(last_switch_in(raw, "lot-surface").unwrap_or(false));
    eo_street::options::set_lot_oil(last_switch_in(raw, "lot-oil").unwrap_or(true));
    eo_props::lots::set_lot_cars(last_switch_in(raw, "lot-cars").unwrap_or(false));
    // Mesh producers can start before the kit, including in modes without buildings.
    let continuous = last_switch_in(raw, "continuous-surfaces").unwrap_or(false);
    eo_kit::clutter::set_continuous_surfaces(continuous);
    eo_landmarks::geometry::set_continuous_surfaces(continuous);
    garages::set_enabled(last_switch_in(raw, "garage-structures").unwrap_or(false));
    garages::set_stockton_garage(landmark_garage);
    eo_render::kit::set_garage_excavation(excavate(raw));
    garages::set_lights(last_switch_in(raw, "garage-lights").unwrap_or(false));
    garage_lights::set_deck_fill(last_switch_in(raw, "garage-deck-fill").unwrap_or(true));
    garage_lights::set_enclosure(last_switch_in(raw, "garage-enclosure").unwrap_or(true));
    garage_lights::set_cinematic(last_switch_in(raw, "garage-cinematic").unwrap_or(true));
    garage_lights::set_ref_lookdev(last_switch_in(raw, "ref-lookdev").unwrap_or(false));
    garages::set_grime(last_switch_in(raw, "garage-grime").unwrap_or(true));
    garages::set_deck_finish(last_switch_in(raw, "garage-deck-finish").unwrap_or(true));
    cc0::set_garage_floor(last_switch_in(raw, "garage-floor").unwrap_or(true));
    cc0_decals::set_garage_floor_decals(last_switch_in(raw, "garage-floor-decals").unwrap_or(true));
    cc0_decals::set_world_decals_enabled(crate::world_decals_enabled_in(raw));
    cc0::set_garage_patina(last_switch_in(raw, "garage-patina").unwrap_or(true));
    garages::set_aisle_arrows(last_switch_in(raw, "garage-arrows").unwrap_or(true));
    garages::set_pillars(last_switch_in(raw, "garage-pillars").unwrap_or(true));
    garages::set_bays(last_switch_in(raw, "garage-bays").unwrap_or(true));
    garages::set_recorded_levels(last_switch_in(raw, "garage-recorded-levels").unwrap_or(true));
    garages::set_cores(last_switch_in(raw, "garage-cores").unwrap_or(true));
    garages::set_ceiling(last_switch_in(raw, "garage-ceiling").unwrap_or(true));
    eo_street::options::set_kerb_stalls(last_switch_in(raw, "kerb-stalls").unwrap_or(false));
}

pub(crate) fn values(raw: &[String]) -> [(&'static str, bool); 25] {
    [
        ("lot-surface", eo_street::options::lot_surface()),
        ("lot-oil", eo_street::options::lot_oil()),
        ("lot-cars", eo_props::lots::lot_cars()),
        ("kerb-stalls", eo_street::options::kerb_stalls()),
        ("continuous-surfaces", eo_kit::clutter::continuous_surfaces()),
        ("garage-structures", garages::enabled()),
        ("garage-excavation", garages::enabled() && excavate(raw)),
        ("garage-lights", garages::lights()),
        ("garage-deck-fill", garage_lights::deck_fill()),
        ("garage-enclosure", garage_lights::enclosure()),
        ("garage-cinematic", garage_lights::cinematic()),
        ("ref-lookdev", garage_lights::ref_lookdev()),
        ("garage-grime", garages::grime()),
        ("garage-deck-finish", garages::deck_finish()),
        ("garage-floor", cc0::garage_floor()),
        ("garage-floor-decals", cc0_decals::garage_floor_decals()),
        ("garage-patina", cc0::garage_patina()),
        ("garage-arrows", garages::aisle_arrows()),
        ("garage-pillars", garages::pillars()),
        ("garage-bays", garages::bays()),
        ("garage-recorded-levels", garages::recorded_levels()),
        ("garage-cores", garages::cores()),
        ("garage-ceiling", garages::ceiling()),
        ("stockton-tunnel", garages::stockton_garage()),
        ("world-decals", cc0_decals::world_decals_enabled()),
    ]
}
