//! On-foot motion at the host boundary. The player keeps the complete
//! state between calls, including after a teleport or network correction.

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Motion {
    pub velocity: [f64; 2],
    pub acceleration: [f64; 2],
    pub last: [f64; 2],
    pub plant_yaw: f64,
    pub has_last: bool,
    pub has_plant: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionInput {
    pub motion: Motion,
    /// Desired velocity in m/s before collision, achieved displacement in m after.
    pub desired_or_moved: [f64; 2],
    pub position: [f64; 2],
    pub dt: f64,
    pub combat: bool,
    pub settle: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionOutput {
    pub motion: Motion,
    /// Requested displacement in metres (zero for collision feedback).
    pub displacement: [f64; 2],
}
