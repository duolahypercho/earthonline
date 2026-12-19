//! One tracker's last timed camera and smoothed turn survive module swaps.
//! The renderer keeps the clock, streamers, GPU resources and current cone.

#[repr(C)]
#[derive(Default, Debug, Copy, Clone, PartialEq)]
pub struct ViewState {
    pub t: f64,
    pub yaw: f32,
    pub pitch: f32,
    pub yaw_rate: f32,
    pub pitch_rate: f32,
    pub initialized: u32,
}

#[repr(C)]
#[derive(Default, Debug, Copy, Clone, PartialEq)]
pub struct ViewInput {
    pub state: ViewState,
    pub t: f64,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_deg: f32,
    pub aspect: f32,
    pub margin_deg: f32,
    pub predict_s: f32,
}

#[repr(C)]
#[derive(Default, Debug, Copy, Clone, PartialEq)]
pub struct ViewOutput {
    pub state: ViewState,
    pub left: f32,
    pub right: f32,
    pub up: f32,
    pub down: f32,
    pub half_h: f32,
}
