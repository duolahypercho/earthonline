//! (`--car-openings` with the crash record) A hit beside a door or lid loosens it, hangs it or
//! takes it off (eo-agents `occupants/openings.rs` `strike`), and a part lying in the road is
//! solid. Once a frame, for the player's own cars.

use eo_agents::occupants::openings;
use eo_player::damage::PLAYER_KEY;
use eo_player::loose_boxes::LooseBoxes;
use eo_player::{CollisionWorld, Player};
use std::collections::BTreeMap;
use std::sync::Mutex;

#[derive(Default)]
struct State {
    /// By car: the record's revision, and each dent's energy already told (by its first contact).
    told: BTreeMap<usize, (u16, BTreeMap<u64, f64>)>,
    /// The parts lying still, solid.
    lying: LooseBoxes,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

pub(crate) fn frame(player: &Player, world: &mut CollisionWorld) {
    if !openings::on() {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_default();
    let mut store = openings::live();
    let scale = eo_data::groundscale::vehicles();
    for index in 0..player.vehicles.len() {
        let Some(record) = world.damage.book.get(PLAYER_KEY | index as u64) else { continue };
        let Some(car) = store.cars.get_mut(&index) else { continue };
        let (rev, told) = state.told.entry(index).or_default();
        if std::mem::replace(rev, record.rev) == record.rev {
            continue;
        }
        for d in record.dents.iter().filter(|d| d.energy_j > 0.0) {
            let before = told.insert(d.time_s.to_bits(), d.energy_j).unwrap_or(0.0);
            if d.energy_j > before {
                car.strike((d.point / scale).as_vec3(), (d.radius_m / scale) as f32, d.energy_j as f32);
            }
        }
    }
    let lying = store.fallen.iter().filter(|f| f.resting).map(|f| ((f.index as u64) << 8 | f.slot as u64, f.at, f.turn, f.half));
    state.lying.sync(world, lying);
}
