//! Every eo-props integration test, one binary (`autotests = false`; list each file here).

/// The furniture's switches (eo-props `furniture::set_*`, `arbor::set_enabled`, ...) are
/// process-wide and read when a world's furniture is installed. A test that sets them holds
/// this from its first set until its `install_furniture` returns (and its switches are set
/// back), and every other test installs under it (`installing`), so tests run side by side
/// never install under each other's switches.
pub fn furniture_switches() -> std::sync::MutexGuard<'static, ()> {
    static HELD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// `f` (an `install_furniture`) under `furniture_switches`.
pub fn installing<T>(f: impl FnOnce() -> T) -> T {
    let _held = furniture_switches();
    f()
}

mod arbor_fit;
mod boats;
mod embarcadero_props;
mod ground_plants_city;
mod hydrant_seating;
mod inventory_trees;
mod kerb_stalls;
mod lot_cars;
mod off_fingerprint;
mod pole_lamps;
mod props_v2;
mod shared_poles;
mod sign_art;
mod sign_atlas;
mod sign_legends;
mod sign_models;
mod sign_post_merge;
mod sign_strokes;
mod signal_models;
mod signal_poles;
mod signal_poles_round2;
mod signal_poles_round3;
mod signal_poles_round4;
mod signal_poles_round5;
mod species_table;
mod street_trees;
mod structures;
mod surveyed_furniture;
mod switchback_plants;
mod tree_basins;
mod tree_impostor_fates;
mod tunnels;
mod wall_meter;
mod wire_gauge;
mod wire_junctions;

/// The overhead's switches are process-wide: a test that sets one holds this while it plans.
pub static OVERHEAD_SWITCHES: std::sync::Mutex<()> = std::sync::Mutex::new(());
