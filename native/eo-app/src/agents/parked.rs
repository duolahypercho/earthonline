//! The switches for who sits in the cars and how the parked ones are hit.
//!
//! `--all-drivers` (on in the play look; `--no-all-drivers`): every driven car within the reach of
//! the cars' near bodies has its driver, not only the nearest eight within 32 m.
//! `--parked-knock` (on in the play look; `--no-parked-knock`): a parked car is a physical car when
//! another struck one comes at it too, and a resident's parked car stays where it was pushed.
//! `--parked-occupants` (off everywhere; `--no-parked-occupants`): parked cars have someone at the
//! wheel as well.
use eo_agents::GpuAgent;
use eo_agents::library::Library;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static ALL_DRIVERS: AtomicBool = AtomicBool::new(false);
static PARKED_KNOCK: AtomicBool = AtomicBool::new(false);
static PARKED_OCCUPANTS: AtomicBool = AtomicBool::new(false);

pub fn set_all_drivers(on: bool) {
    ALL_DRIVERS.store(on, Ordering::Relaxed);
}

pub fn set_parked_knock(on: bool) {
    PARKED_KNOCK.store(on, Ordering::Relaxed);
}

pub fn set_parked_occupants(on: bool) {
    PARKED_OCCUPANTS.store(on, Ordering::Relaxed);
}

pub(crate) fn parked_knock() -> bool {
    PARKED_KNOCK.load(Ordering::Relaxed)
}

pub(crate) fn parked_occupants() -> bool {
    PARKED_OCCUPANTS.load(Ordering::Relaxed)
}

/// How far drivers are seated (m): the cars' LOD 1 radius at this `--car-detail`. None: off.
pub(crate) fn driver_reach(car_detail: u8) -> Option<f32> {
    if !ALL_DRIVERS.load(Ordering::Relaxed) {
        return None;
    }
    static TIERS: OnceLock<eo_render::agents::Tiers> = OnceLock::new();
    let tiers = *TIERS.get_or_init(|| {
        let js = eo_agents::catalog::AgentsJs::load().expect("the catalogue is compiled in");
        eo_render::agents::Tiers::from_js(&js)
    });
    Some(tiers.with_car_detail(car_detail).veh_radius[1])
}

/// (`--parked-occupants`) Seat someone in each of `cars` (drawn pose and id of the street's parked
/// cars) within `reach` of `eye`, at the end of `out`.
pub(crate) fn seat(out: &mut Vec<GpuAgent>, lib: &Library, cars: impl Iterator<Item = (u64, GpuAgent)>, eye: glam::Vec3, reach: Option<f32>) {
    let far = reach.unwrap_or(0.0).max(eo_agents::occupants::DRIVER_RADIUS_M);
    for (id, car) in cars {
        if eye.distance_squared(car.pos.into()) <= far * far
            && let Some(mut body) = eo_agents::feed::parked_occupant(lib, &car, id as u32)
        {
            if reach.is_some() {
                body.flags |= eo_agents::AGENT_CABIN_WIDE;
            }
            out.push(body);
        }
    }
}
