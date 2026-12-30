//! The driver's own hands on the steering wheel (eo-agents wheel_grip.rs): the seated player is
//! posed live each frame. Off switch: the live setting `car/hands.on` (0: the baked seated pose).

use eo_agents::{GpuAgent, library::Library, wheel_grip::Motion};
use eo_assets::material_live::scoped_revision;
use eo_data::scoped::Here;
use std::sync::Mutex;
use std::time::{Duration, Instant};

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

/// The driver's motion, and when it was last stepped.
static MOTION: Mutex<Option<(Instant, Motion)>> = Mutex::new(None);

/// The driver's motion brought up to now; one not drawn for half a second has just got in.
fn moved(speed: f32, steer: f32) -> Motion {
    let now = Instant::now();
    let mut kept = MOTION.lock().unwrap_or_else(|e| e.into_inner());
    let (dt, mut motion) = match *kept {
        Some((at, motion)) if now - at < Duration::from_millis(500) => ((now - at).as_secs_f32(), motion),
        _ => (0.0, Motion::boarded()),
    };
    if dt > 0.0 || kept.is_none() {
        motion.step(speed, steer, dt);
    }
    *kept = Some((now, motion));
    motion
}

/// Put the hands of the seated `person` on `car`'s wheel; `rows` is the live palette.
pub(crate) fn hold(lib: &Library, car: &GpuAgent, person: &mut GpuAgent, rows: &mut Vec<[f32; 4]>) {
    if on() {
        eo_agents::wheel_grip::hold_moving(lib, car, person, rows, &moved(car.speed, car.steer));
    }
}
