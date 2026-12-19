//! Independently compiled gameplay generation. The release game compiles
//! camera and gameplay directly. Only this library touches its private heap.
mod abi;
mod camera;
mod gameplay;
mod world;
mod world_abi;
#[path = "../../../../eo-player/src/momentum/abi.rs"]
mod motion_abi;
#[path = "../../../../eo-player/src/momentum/physics.rs"]
mod physics;
#[path = "../../../../eo-render/src/view_detail/abi.rs"]
mod view_abi;
#[path = "../../../../eo-render/src/view_detail/predict.rs"]
mod predict;

use abi::*;
use gameplay::Gameplay;
use std::ffi::c_void;

// SAFETY contract for the table below: the render thread supplies live,
// aligned wire records for one call. Only this generation receives the
// unique pointer from create and destroy consumes it exactly once.
unsafe extern "C" fn create(saved: *const Snapshot) -> *mut c_void {
    Box::into_raw(Box::new(Gameplay::restore(unsafe { *saved }))).cast()
}

unsafe extern "C" fn save(state: *const c_void, out: *mut Snapshot) -> bool {
    unsafe { *out = (*state.cast::<Gameplay>()).snapshot() }
    true
}

unsafe extern "C" fn destroy(state: *mut c_void) {
    unsafe { drop(Box::from_raw(state.cast::<Gameplay>())) }
}

unsafe extern "C" fn frame(state: *mut c_void, dt: f64, active: bool, step: f64) -> Snapshot {
    unsafe { (*state.cast::<Gameplay>()).frame(dt, active, step) }
}

unsafe extern "C" fn fly(input: *const FlyInput) -> FlyOutput {
    camera::fly(unsafe { &*input })
}

unsafe extern "C" fn focus(input: *const FocusInput) -> f64 {
    camera::focus(unsafe { &*input })
}

// One call owns all its temporaries. History belongs to the specific
// camera, character or world stream whose input the host provides.
unsafe extern "C" fn view(input: *const ViewInput) -> ViewOutput {
    predict::predict(unsafe { &*input })
}

unsafe extern "C" fn motion(input: *const MotionInput) -> MotionOutput {
    physics::motion(unsafe { &*input })
}

unsafe extern "C" fn world(input: *const WorldInput) -> WorldOutput {
    world::world(unsafe { &*input })
}

unsafe extern "C" fn water(input: *const WaterInput) -> WaterOutput {
    world::water(unsafe { &*input })
}

#[unsafe(no_mangle)]
pub extern "C" fn eo_resident_v2() -> *const Api {
    &Api {
        version: VERSION,
        size: API_SIZE,
        create,
        save,
        destroy,
        frame,
        fly,
        focus,
        view,
        motion,
        world,
        water,
    }
}
