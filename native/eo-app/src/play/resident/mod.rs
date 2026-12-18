//! Ownership boundary for reloadable gameplay. A normal build calls the
//! same Rust functions directly. The shared engine links only the wire
//! types, so its object patcher can never redirect an old module destructor.
#[cfg_attr(not(eo_resident_host), allow(dead_code))]
pub(crate) mod abi;
pub(crate) mod world_abi;
use eo_player::momentum::abi as motion_abi;
use eo_render::view_detail::abi as view_abi;
#[cfg(not(eo_resident_host))]
mod world;
#[cfg(not(eo_resident_host))]
pub(crate) use world::{world, water};
#[cfg(not(eo_resident_host))]
mod camera;
#[cfg(not(eo_resident_host))]
mod gameplay;
#[cfg(not(eo_resident_host))]
pub(crate) use camera::{fly, focus};

#[cfg(any(eo_resident_host, all(test, target_os = "macos")))]
#[cfg_attr(not(eo_resident_host), allow(dead_code))]
mod host;
#[cfg(any(eo_resident_host, all(test, target_os = "macos")))]
mod loader;
#[cfg(eo_resident_host)]
pub(crate) use host::{fly, focus, frame, poll, replay, select, start, status, water, world};

#[cfg(not(eo_resident_host))]
pub(super) fn frame(saved: abi::Snapshot, dt: f64, active: bool, step: f64) -> abi::Snapshot {
    gameplay::Gameplay::restore(saved).frame(dt, active, step)
}
