//! The host owns this interface. Change VERSION and restart to change its contract.
//! No references, Rust containers, allocator ownership or GPU handles cross it.
pub use super::{motion_abi::*, view_abi::*, world_abi::*};
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub frames: u64,
    pub play_frames: u64,
    pub short_frames: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FlyInput {
    pub eye: [f64; 3],
    pub yaw: f64,
    pub pitch: f64,
    pub yaw_delta: f64,
    pub pitch_delta: f64,
    pub pitch_limit: f64,
    pub axes: [f64; 3],
    pub speed: f64,
    pub dt: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlyOutput {
    pub eye: [f64; 3],
    pub yaw: f64,
    pub pitch: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FocusInput {
    pub shoulders: [f64; 3],
    pub eye: [f64; 3],
    pub forward: [f64; 3],
}

use std::ffi::c_void;

pub const VERSION: u64 = 2;
pub const API_SIZE: u64 = std::mem::size_of::<Api>() as u64;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Api {
    pub version: u64,
    pub size: u64,
    pub create: unsafe extern "C" fn(*const Snapshot) -> *mut c_void,
    pub save: unsafe extern "C" fn(*const c_void, *mut Snapshot) -> bool,
    pub destroy: unsafe extern "C" fn(*mut c_void),
    pub frame: unsafe extern "C" fn(*mut c_void, f64, bool, f64) -> Snapshot,
    pub fly: unsafe extern "C" fn(*const FlyInput) -> FlyOutput,
    pub focus: unsafe extern "C" fn(*const FocusInput) -> f64,
    pub view: unsafe extern "C" fn(*const ViewInput) -> ViewOutput,
    pub motion: unsafe extern "C" fn(*const MotionInput) -> MotionOutput,
    pub world: unsafe extern "C" fn(*const WorldInput) -> WorldOutput,
    pub water: unsafe extern "C" fn(*const WaterInput) -> WaterOutput,
}
