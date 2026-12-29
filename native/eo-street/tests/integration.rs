mod bikeways;
mod foundation_support;
mod geometry_gate;
mod geometry_gate_ground_level;
mod ground_banks;
mod ground_openings;
mod kerb_stalls;
mod lots;
mod market_brick;
mod sidewalk_ground_blend;
mod street_survey;
mod street_tapers;
mod streetscape_invariants;
mod streetscape_tile_seams;
mod structure_joins;
mod surface;
mod switchback_streets;
mod way_traffic;

/// Turns a process-wide street switch on for one test and puts its old value
/// back when the test ends, panics included. The switches outlive the test
/// that sets them: without this, every later test in the process builds with
/// the switch on (CI saw structure_joins read the kerb-stalls tag).
struct Switch(fn(bool), bool);

impl Switch {
    fn on(get: fn() -> bool, set: fn(bool)) -> Switch {
        let was = get();
        set(true);
        Switch(set, was)
    }
}

impl Drop for Switch {
    fn drop(&mut self) {
        (self.0)(self.1);
    }
}
