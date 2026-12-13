//! Kill switches (design 9) and the owner-decision policies the planner reads
//! (design 14).
//!
//! Every switch's cache tag is empty when its feature is off, so the off state
//! reads today's cache folders. The eo-app flags are wired in commit J1 (track
//! W2-5); until then the setters here are the only way in.

use std::sync::atomic::{AtomicBool, Ordering};

macro_rules! switch {
    ($flag:ident, $set:ident, $get:ident, $default:expr, $doc:literal) => {
        static $flag: AtomicBool = AtomicBool::new($default);
        #[doc = $doc]
        pub fn $set(on: bool) {
            $flag.store(on, Ordering::Relaxed);
        }
        #[doc = $doc]
        pub fn $get() -> bool {
            $flag.load(Ordering::Relaxed)
        }
    };
}

switch!(FRONTAGE, set_frontage, frontage, false, "`--frontage` / `--no-frontage`: off until gates G1-G17 pass (J2); off restores today's play frontage in full.");
switch!(GROUND, set_ground, ground, true, "`--no-frontage-ground`: no overlay; `ground_at` is the base ground.");
switch!(DATUM, set_datum, datum, true, "`--no-frontage-datum`: the kit's own base_y and floor band.");
switch!(GRADE, set_grade, grade, true, "`--no-frontage-grade`: today's floor rule; elements solved to today's floor.");
switch!(STOOPS, set_stoops, stoops, true, "`--no-frontage-stoops`: the archetype stoops, porches and posts.");
switch!(DRIVES, set_drives, drives, true, "`--no-frontage-drives`: no cuts, warps, drives or sill steps at kit garages.");
switch!(WALLS, set_walls, walls, true, "`--no-frontage-walls`: no walls, terraces or guards.");
switch!(PLANTING, set_planting, planting, true, "`--no-frontage-planting`: soft areas drawn as private paving.");
switch!(PLINTH, set_plinth, plinth, true, "`--no-frontage-plinth`: today's skirt from the floor down.");
switch!(COLLISION, set_collision, collision, true, "`--no-frontage-collision`: no frontage solids, ring overrides or ground cuts.");
switch!(RING, set_ring, ring, true, "`--no-frontage-ring`: storey 0 drawn and collided on the footprint.");
switch!(PROPS, set_props, props, true, "`--no-frontage-props`: no railing, fence or diverter panels.");
switch!(LOT_JOINTS, set_lot_joints, lot_joints, true, "`--no-frontage-lot-joints`: the walk scoring as today.");
switch!(CACHE, set_cache, cache, true, "`--no-frontage-cache`: rebuild F0 and F1 (start-up rule).");
switch!(SPLIT_STOREY, set_split_storey, split_storey, false, "`--frontage-split-storey`: off until reviewed (D5); T4 hill fronts held.");

// Owner-decision policies (design 14), each at the design's recommended option.
switch!(
    SURVEY_OVER_ROWS,
    set_survey_over_rows,
    survey_over_rows,
    false,
    "Decision 2: draw a measured stair that breaks today's rows as measured. Off: such a stair is held."
);
switch!(
    ENCROACH,
    set_encroach,
    encroach,
    false,
    "Decision 7: stairs into the public frontage zone within the SFPW minor encroachment shares. Off (no approval recorded): placement step d is skipped and the stair is held (no placement). On: step d is reached and held with reason Decision 7 until the decision is approved and the shares are checked."
);
switch!(ABE3, set_abe3, abe3, false, "Decision 9: ABE-3 sawtooth entrance zones. Off (recommended): recessed entries only.");

/// The planner's switch tag for cache keys: empty with `--no-frontage`.
pub fn cache_tag() -> String {
    if !frontage() {
        return String::new();
    }
    let flags = [
        ("ground", ground()),
        ("datum", datum()),
        ("grade", grade()),
        ("stoops", stoops()),
        ("drives", drives()),
        ("walls", walls()),
        ("planting", planting()),
        ("plinth", plinth()),
        ("collision", collision()),
        ("ring", ring()),
        ("props", props()),
        ("lot-joints", lot_joints()),
        ("split-storey", split_storey()),
        ("survey-over-rows", survey_over_rows()),
        ("encroach", encroach()),
        ("abe3", abe3()),
    ];
    let on: Vec<&str> = flags.iter().filter(|(_, v)| *v).map(|(k, _)| *k).collect();
    format!("frontage-v1[{}]", on.join(","))
}
