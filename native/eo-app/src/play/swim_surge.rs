//! (`--swim-surge`) The beaches' drawn surf where the swimmer floats: its
//! height and the push of a broken wave's bore toward the beach (eo-water
//! `beach_surf`, the CPU twin of the water's analytic surf over the city's
//! shore field), for eo-player's swimmer (`swim::Surge`).

use eo_player::swim::{SurfAt, Surge};
use std::sync::Arc;

pub(super) struct SurfPush {
    water: Arc<eo_water::WaterData>,
}

impl SurfPush {
    pub fn new(world: &crate::World) -> Option<Self> {
        Some(Self { water: world.water.clone()? })
    }
}

impl Surge for SurfPush {
    fn at(&self, x: f64, z: f64, t: f64, storm: f64) -> Option<SurfAt> {
        self.over_bed(x, z, t, storm, f64::NAN)
    }

    fn over_bed(&self, x: f64, z: f64, t: f64, storm: f64, depth: f64) -> Option<SurfAt> {
        let (p, shoreward) = eo_water::beach_surf::at(&self.water.field, x, z, t, storm, f64::from(eo_render::water::BAY_SWELL))?;
        let push = if depth.is_finite() { eo_water::beach_surf::push_over_bed(&p, depth) } else { eo_water::beach_surf::push(&p) };
        Some(SurfAt { height: p.height, push: [shoreward[0] * push, shoreward[1] * push] })
    }
}

/// The weather's share of a storm as the water's surf reads it (water.wgsl
/// `w_storm`: none under a 6 m/s wind, all at 12 m/s and over).
pub(super) fn storm(renderer: &eo_render::Renderer) -> f64 {
    let w = renderer.look.sky.weather().wind;
    storm_for(w)
}

pub(super) fn storm_for(w: [f64; 2]) -> f64 {
    let t = ((w[0].hypot(w[1]) - 6.0) / 6.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
