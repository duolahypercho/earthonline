//! Water seen by rigid bodies during one fixed step. Tide and surf use the same
//! samples as the swimmer. All velocities are in world metres per second.
use crate::harbour::SeaAt;
use crate::swim::{Surge, SwimWater};
use eo_water::{
    near_water::{Local, Window},
    transport::{self, COAST, DRIFT, SEDIMENT, WAKES},
};
use glam::DVec3;
use std::sync::Arc;

#[derive(Default)]
pub struct WaterMotion {
    pub waves: Option<SwimWater>,
    pub tide_mps: f64,
    pub surf: Option<Arc<dyn Surge>>,
    pub storm: f64,
    pub(crate) rigid: bool,
    pub(crate) flags: u8,
    pub window: Option<Box<Window>>,
}

#[derive(Default)]
pub(crate) struct Flow {
    pub height: f64,
    pub velocity: DVec3,
}

impl WaterMotion {
    /// Use the same fixed step as the bodies. No field on dry land, over
    /// bridges, in lakes, or in the networked controller.
    pub(crate) fn advance(
        &mut self,
        p: &crate::Player,
        world: &crate::world::CollisionWorld,
        dt: f64,
    ) {
        self.waves = p.swim_water.clone();
        self.tide_mps = p.tide_mps;
        self.surf = p.swim_surge.clone();
        self.storm = p.swim_storm;
        self.rigid = p.swim_options.rigid_bodies;
        self.flags = transport::enabled();
        let centre = p.position(world);
        let ground = &world.ground;
        if self.flags & (COAST | DRIFT | WAKES | SEDIMENT) == 0
            || !ground
                .water_column(centre.x, centre.z)
                .is_some_and(|(_, y)| centre.y < y + 5.)
            || ground.inland_water(centre.x, centre.z)
        {
            self.window = None;
            return;
        }
        let window = self.window.get_or_insert_with(Default::default);
        let band = self.waves.as_ref().map_or_else(Default::default, |w| {
            w.sea.incident(centre.x.round(), centre.z.round())
        });
        window.prepare(
            [centre.x, centre.z],
            band,
            self.tide_mps,
            self.flags,
            |x, z| {
                ground
                    .water_column(x, z)
                    .filter(|_| !ground.inland_water(x, z))
                    .map_or(0., |(bed, top)| top - bed)
            },
        );
        if self.flags & (WAKES | SEDIMENT) != 0 {
            if p.swim.active {
                let s = p.swim.stroke;
                let depth = ground
                    .water_column(centre.x, centre.z)
                    .map_or(0., |(_, y)| (y - centre.y - crate::swim::DRAFT_M).max(0.));
                window.displace(
                    [centre.x, centre.z],
                    [s.x, s.z],
                    0.17 * (-depth).exp(),
                    dt,
                    self.flags,
                );
            }
            let mut emit = |pos: DVec3, v: DVec3, area: f64| {
                if (pos.x - centre.x).powi(2) + (pos.z - centre.z).powi(2) > 24. * 24. {
                    return;
                }
                let Some((bed, still)) = ground.water_column(pos.x, pos.z) else {
                    return;
                };
                if pos.y > still + 0.8 || pos.y < bed {
                    return;
                }
                let [tx, tz] = eo_water::current::velocity(
                    pos.x,
                    pos.z,
                    self.tide_mps,
                    still - bed,
                    pos.y - bed,
                );
                window.displace(
                    [pos.x, pos.z],
                    [v.x - tx, v.z - tz],
                    area * (pos.y - still).min(0.).exp(),
                    dt,
                    self.flags,
                );
            };
            for car in &p.vehicles {
                if let Some(body) = world.physics.bodies.get(car.body) {
                    let pos = DVec3::from_array(body.translation().to_array().map(f64::from));
                    let v = DVec3::from_array(body.linvel().to_array().map(f64::from));
                    emit(pos, v, car.spec.width * 0.45);
                }
            }
            if let Some(h) = &world.harbour {
                h.wake_sources(&world.physics, &mut emit);
            }
        }
        window.step(dt, self.flags);
    }

    pub(crate) fn local(&self, at: DVec3, still: f64) -> Local {
        self.window
            .as_ref()
            .map_or_else(Local::default, |w| w.read([at.x, at.z], still - at.y))
    }

    /// Wave height relative to the still surface, plus water particle velocity.
    pub(crate) fn sample(
        &self,
        sea: Option<&SeaAt>,
        time: f64,
        at: DVec3,
        floor: f64,
        still: f64,
    ) -> Flow {
        let depth = still - floor;
        let [u, v] = eo_water::current::velocity(at.x, at.z, self.tide_mps, depth, at.y - floor);
        if self.flags != 0 {
            let local = self.local(at, still);
            let (wave, orbital, drift) = sea.map_or_else(Default::default, |s| {
                s.particles(at, depth, still, self.tide_mps, &local, self.flags)
            });
            let mut flow = Flow {
                height: wave.height + local.height,
                velocity: orbital
                    + drift
                    + DVec3::new(u + local.velocity[0], 0., v + local.velocity[1]),
            };
            if let Some(s) = self
                .surf
                .as_ref()
                .and_then(|s| s.over_bed(at.x, at.z, time, self.storm, depth))
            {
                flow.height += s.height;
                let attenuation = ((at.y - still - flow.height).min(0.) / 2.).exp();
                flow.velocity += DVec3::new(s.push[0], 0., s.push[1]) * attenuation;
            }
            return flow;
        }
        let mut flow = Flow::default();
        if let Some(sea) = sea {
            let (height, orbital) = sea.motion(at.x, at.z);
            flow.height = height;
            flow.velocity = orbital;
        }
        if let Some(s) = self
            .surf
            .as_ref()
            .and_then(|s| s.over_bed(at.x, at.z, time, self.storm, depth))
        {
            flow.height += s.height;
            flow.velocity += DVec3::new(s.push[0], 0.0, s.push[1]);
        }
        // Effective attenuation of short waves (inferred 2 m e-folding
        // length). The mean tidal current already has a depth profile.
        let attenuation = ((at.y - still - flow.height).min(0.0) / 2.0).exp();
        flow.velocity = DVec3::new(u, 0.0, v) + flow.velocity * attenuation;
        flow
    }
}
