//! What the swimmer's switches read from the drawn world each frame
//! (eo-player swim.rs): the drawn sea and its clock (`--swim-waves`,
//! `--swim-surge`), the surf's push (`--swim-surge`) and the Golden Gate's
//! tidal current (`--swim-current`). Nothing is built or read without them.

use eo_player::Player;
use eo_player::harbour::{self, Sea};
use eo_player::swim::SwimOptions;
use eo_render::Renderer;
use std::sync::Arc;

/// The sea the swimmer floats on: the boats' when they float on one (the
/// same field), else its own, built the same way (eo-app boats.rs
/// `pump_sea`): the water's plan's field on a thread whenever the plan moves.
pub(super) struct SwimWaterFeed {
    options: SwimOptions,
    water: Option<Arc<eo_water::WaterData>>,
    sea: Option<Arc<Sea>>,
    state: Option<eo_water::waves::SeaState>,
    building: Option<(eo_water::waves::SeaState, std::thread::JoinHandle<eo_water::sea::SeaField>)>,
    surge: Option<Arc<dyn eo_player::swim::Surge>>,
    /// (`--swim-rocks`) the stones' field, made once the habitat is attached.
    rocks: Option<Arc<HabitatRocks>>,
    marine: bool,
}

impl SwimWaterFeed {
    pub fn new(options: SwimOptions, world: &crate::World) -> Self {
        let surge = ((options.surge || options.rigid_bodies) && world.water.is_some()).then(|| super::swim_surge::SurfPush::new(world)).flatten().map(|s| Arc::new(s) as Arc<dyn eo_player::swim::Surge>);
        Self { options, water: world.water.clone(), sea: None, state: None, building: None, surge, rocks: None, marine: world.marine_floor.is_some() }
    }

    fn pump_sea(&mut self, renderer: &Renderer) {
        let Some(plan) = renderer.water.get().and_then(|w| w.plan()) else { return };
        if self.state == Some(plan.state) {
            return;
        }
        let Some(water) = self.water.clone() else { return };
        if let Some((st, job)) = self.building.take() {
            if st == plan.state && job.is_finished() {
                if let Ok(field) = job.join() {
                    self.sea = Some(Sea::new(Arc::new(field), water as Arc<dyn harbour::ShoreLookup>));
                    self.state = Some(st);
                }
                return;
            }
            if st == plan.state {
                self.building = Some((st, job));
                return;
            }
        }
        let st = plan.state;
        self.building = Some((st, std::thread::Builder::new().name("eo-swim-sea".into()).spawn(move || eo_water::sea::SeaField::new(&plan)).expect("spawn sea field")));
    }

    /// Before the frame's fixed steps: the player's sea, clock, surf and tide.
    /// `boats`: the sea the moored boats float on, if they do (the same plan's field).
    pub fn feed(&mut self, player: &mut Player, renderer: &Renderer, boats: Option<Arc<Sea>>) {
        player.swim_options = self.options;
        if self.options.rocks && player.swim_rocks.is_none() && let Some(r) = self.rocks.clone() {
            player.swim_rocks = Some(eo_player::swim::SwimRocks::new(r));
        }
        if self.options.waves || self.options.surge || self.options.rigid_bodies {
            let sea = match boats {
                Some(s) => Some(s),
                None => {
                    self.pump_sea(renderer);
                    self.sea.clone()
                }
            };
            if let Some(sea) = sea {
                let clock = renderer.water_clock();
                // keep the sea's grids about now built ahead (on their threads) while the body is
                // on foot too: its first swimming step then reads them without waiting for one
                let p = player.position_now();
                let _ = sea.try_sample(p.x, p.z, clock);
                player.set_swim_water(sea, clock);
            }
            player.swim_surge = self.surge.clone();
            if self.options.surge || self.options.rigid_bodies {
                player.swim_storm = super::swim_surge::storm(renderer);
            }
        }
        if self.options.current || self.options.rigid_bodies {
            player.tide_mps = tide(renderer.look.time_of_day());
        }
    }

    /// (`--swim-rocks`) Make the stones' field once the renderer has the habitat.
    pub fn attach_rocks(&mut self, renderer: &Renderer, world: &crate::World) {
        if self.options.rocks && self.marine && self.rocks.is_none() {
            self.rocks = HabitatRocks::new(renderer, world).map(Arc::new);
        }
    }

    /// Wait (up to `timeout_s`) until the sea the swimmer needs is built (the bench's start).
    pub fn wait_ready(&mut self, player: &mut Player, renderer: &Renderer, boats: impl Fn() -> Option<Arc<Sea>>, timeout_s: f64) {
        if !(self.options.waves || self.options.surge || self.options.rigid_bodies) {
            return;
        }
        let t = std::time::Instant::now();
        // the sea, and its grids about now at the body (a start in the water steps at once)
        let ready = |p: &Player| p.swim_water.as_ref().is_some_and(|w| {
            let f = p.position_now();
            w.sea.try_sample(f.x, f.z, renderer.water_clock()).is_some()
        });
        while !ready(player) && t.elapsed().as_secs_f64() < timeout_s {
            self.feed(player, renderer, boats());
            if !ready(player) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    }
}

/// The Golden Gate's tidal current now (m/s, + flood): NOAA SFB1203's
/// prediction for the game's day and the hour the sky is drawn at (the
/// renderer's water reads the same, eo-render water.rs).
pub(super) fn tide(hour: f64) -> f64 {
    eo_water::climate::tidal_current(eo_look::sun::day_of_year(), hour)
}

/// (`--swim-rocks`) The habitat's drawn stones by tile, as the swimmer meets
/// them: eo-render's placement (`ocean_life::stones`, the window's calls) and
/// each kind's mesh bounds, as ellipsoids (eo-player `swim::Rock`).
pub(super) struct HabitatRocks {
    forms: eo_render::ocean_life::StoneForms,
    sampler: eo_render::ocean_life::field::Sampler,
}

impl HabitatRocks {
    pub fn new(renderer: &Renderer, world: &crate::World) -> Option<Self> {
        Some(Self { forms: renderer.ocean_life.get()?.stone_forms(), sampler: world.marine_floor.clone()? })
    }
}

impl eo_player::swim::RockField for HabitatRocks {
    fn tile_m(&self) -> f64 {
        f64::from(eo_render::ocean_life::field::TILE)
    }

    fn tile(&self, x: i32, z: i32) -> Vec<eo_player::swim::Rock> {
        eo_render::ocean_life::stones(&self.forms, &self.sampler, x, z)
            .into_iter()
            .map(|s| {
                let i = s.instance;
                let scale = glam::Vec3::new(i.shape[0], i.shape[1], i.shape[2]).as_dvec3();
                let (lo, hi) = (s.min.as_dvec3() * scale, s.max.as_dvec3() * scale);
                let mid = (lo + hi) * 0.5;
                let yaw = f64::from(i.at[3]);
                let (sn, c) = yaw.sin_cos();
                // habitat.wgsl `rotate_xz`
                let centre = glam::DVec3::new(c * mid.x - sn * mid.z, mid.y, sn * mid.x + c * mid.z) + glam::Vec3::new(i.at[0], i.at[1], i.at[2]).as_dvec3();
                eo_player::swim::Rock { centre, half: (hi - lo) * 0.5, yaw }
            })
            .collect()
    }
}
