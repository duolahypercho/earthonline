//! The driver's own hands on the steering wheel (eo-agents wheel_grip.rs): the seated player is
//! posed live each frame. Off switch: the live setting `car/hands.on` (0: the baked seated pose).

use eo_agents::{GpuAgent, library::Library};
use eo_assets::material_live::scoped_revision;
use eo_data::scoped::Here;
use std::sync::Mutex;

const RECORD: &str = "car/hands";

fn on() -> bool {
    static MADE: Mutex<Option<(u64, bool)>> = Mutex::new(None);
    let revision = scoped_revision();
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, on)) = *made && at == revision {
        return on;
    }
    let on = crate::scoped_settings::store().and_then(|mut s| {
        s.set_drawn(RECORD);
        let here = Here { ..crate::scoped_settings::in_city(&s) };
        Ok(s.resolve_number(&format!("{RECORD}.on"), &here, 1.0)? >= 0.5)
    }).inspect_err(|e| eprintln!("driver's hands: {e:#}")).unwrap_or(true);
    *made = Some((revision, on));
    on
}

/// Put the hands of the seated `person` on `car`'s wheel; `rows` is the live palette.
pub(crate) fn hold(lib: &Library, car: &GpuAgent, person: &mut GpuAgent, rows: &mut Vec<[f32; 4]>) {
    if on() {
        eo_agents::wheel_grip::hold(lib, car, person, rows);
    }
}
