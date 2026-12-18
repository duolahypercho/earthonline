//! Per-instance state stays with its owner across world policy changes.
//! Each call returns the next state alongside its requests for this frame.

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldSnapshot {
    pub last: [f64; 2],
    pub heading: [f64; 2],
    pub has_last: bool,
    pub has_heading: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldInput {
    pub state: WorldSnapshot,
    pub focus: [f64; 2],
    pub dt: f64,
    pub tile_m: f64,
    pub radius_m: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldOutput {
    pub state: WorldSnapshot,
    pub travel: [f64; 2],
    pub turn: [f64; 2],
    pub valid: bool,
    pub has_turn: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterState {
    pub previous: [f64; 3],
    pub stride: f32,
    pub initialized: bool,
}

pub const WALK: u32 = 0;
pub const DRIVE: u32 = 1;
pub const CYCLE: u32 = 2;
pub const BOAT: u32 = 3;
pub const SWIM: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterInput {
    pub state: WaterState,
    /// The simulation follows the position used to frame this view.
    pub player_xz: [f64; 2],
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    /// The live editor can transfer the player after the view was chosen.
    pub position: [f64; 3],
    pub dt: f64,
    pub yaw: f64,
    pub facing: f64,
    pub phase: f64,
    pub effort: f64,
    pub draft: f64,
    pub mode: u32,
    pub detached: bool,
    pub enabled: bool,
    pub floating: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Impulse {
    pub pos_r: [f32; 4],
    pub vel_s: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterOutput {
    pub state: WaterState,
    pub focus: [f64; 3],
    pub impulses: [Impulse; 4],
    pub count: u32,
}
