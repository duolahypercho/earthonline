//! Opt-in geographic flight in the play loop. The SF body never becomes
//! a local render coordinate. One worker owns disk, cooking and residency.
mod kit;
use crate::fly::FlyMode;
use anyhow::{Context, Result, ensure};
use eo_assets::region::{Exterior, Package};
use eo_data::{DataPaths, ElevationGrid, Frame, geo::GeoFrame, planet::*};
use eo_player::{
    StepInput,
    planet::{PlanetGround, WalkIsland, Walker},
    solids::MeshSolids,
};
use eo_render::{camera::Camera, planet::Scene};
use glam::DVec3;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        mpsc::{self, Receiver, SyncSender},
    },
};

#[derive(Default)]
pub struct Options {
    pub on: bool,
    pub off: bool,
    pub no_cache: bool,
    pub start: Option<GeoPos>,
    pub package: Option<PathBuf>,
}

pub fn parse_pos(value: &str) -> Result<GeoPos> {
    let mut parts = value.split(',').map(|s| s.parse::<f64>());
    let [lat, lon, h] = [0, 1, 2].map(|_| parts.next().and_then(Result::ok));
    ensure!(parts.next().is_none(), "expected lat,lon,height");
    let p = GeoPos::new(
        lat.context("latitude")?,
        lon.context("longitude")?,
        h.context("height")?,
    )
    .context("invalid planet position")?;
    ensure!(
        (-10000.0..=50_000_000.).contains(&p.height()),
        "unsupported flight height"
    );
    Ok(p)
}

fn focus(p: GeoPos) -> CellId {
    // A camera requested below a mountain needs detail before clamping.
    let level = if p.height() < 12_000. {
        DETAIL_LEVEL
    } else {
        level_for_range(p.height()).unwrap().max(3)
    };
    CellId::at(p, level).unwrap()
}

struct Cut {
    focus: CellId,
    scene: Arc<Scene>,
    ground: Arc<PlanetGround>,
    island: Option<WalkIsland>,
}

struct Cook {
    stream: Stream,
    package: Option<Package>,
    models: Vec<Exterior>,
    builder: Option<kit::Builder>,
    cache: Option<PathBuf>,
}

impl Cook {
    fn new(options: &Options, shared: Option<Arc<Terrain>>) -> Result<Self> {
        let paths = DataPaths::discover()?;
        let terrain = match shared {
            Some(t) => t,
            None => Arc::new(eo_farshore::planet::terrain(&paths, None)?),
        };
        let cache = (!options.no_cache).then(eo_data::native_cache_dir);
        let stream = Stream::globe(TileStore::new(terrain, cache.as_deref()))?;
        let package = options
            .package
            .as_ref()
            .map(|path| Package::open(&paths.repo_root, path))
            .transpose()?;
        if let Some(p) = &package {
            eprintln!("planet package {} ({})", p.attribution, p.license);
        }
        Ok(Self {
            stream,
            package,
            models: vec![],
            builder: None,
            cache,
        })
    }

    fn build(&mut self, p: GeoPos, previous: Option<LocalFrame>) -> Result<Cut> {
        self.cook(p, previous, false)
    }

    fn cook(&mut self, p: GeoPos, previous: Option<LocalFrame>, walking: bool) -> Result<Cut> {
        let focus = focus(p);
        let start = std::time::Instant::now();
        let delta = self.stream.pump(p, focus, 1280)?;
        ensure!(
            delta.settled && self.stream.patches().contains_key(&focus),
            "incomplete planetary cut"
        );
        let frame = LocalFrame::at(GeoPos::new(p.lat(), p.lon(), 0.).unwrap());
        let ground = Arc::new(PlanetGround::new(&self.stream, frame));
        if let Some(pkg) = &self.package {
            self.models =
                pkg.resolve_with(&self.stream, &self.models, self.cache.as_deref(), |key| {
                    self.builder
                        .as_ref()
                        .context("planet package needs the native kit planner")?
                        .build(key)
                })?;
        }
        let scene = Arc::new(Scene::new(&self.stream, frame, previous, &self.models));
        // Reuse the engine's static mesh colliders. Only an admitted walking
        // cut needs them. Publish as one generation with the render geometry.
        let island = (walking && focus.level() == DETAIL_LEVEL).then(|| {
            let mut solids = MeshSolids::new();
            for exterior in &self.models {
                let pose = exterior.placement.in_frame(frame);
                let origin = DVec3::from_array(pose.translation);
                let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
                let xyz: Vec<f32> = exterior
                    .model
                    .positions
                    .iter()
                    .flat_map(|p| {
                        let point = DVec3::from_array(p.map(f64::from));
                        (origin + axes * point).as_vec3().to_array()
                    })
                    .collect();
                solids.push(&xyz, &exterior.model.indices);
            }
            WalkIsland::cook(ground.clone(), focus, solids)
        });
        eprintln!(
            "planet {:016x} {} leaves {} resident {} reads {} objects {} triangles {} bytes {:.1} ms worker",
            focus.raw(),
            self.stream.patches().len(),
            self.stream.resident_count(),
            delta.loads,
            scene.objects.len(),
            scene.triangles(),
            scene.bytes(),
            start.elapsed().as_secs_f64() * 1000.
        );
        Ok(Cut {
            focus,
            scene,
            ground,
            island,
        })
    }
}

fn orbit() -> GeoPos {
    let sf = Frame::sf();
    GeoPos::new(sf.center_lat, sf.center_lon, 18_000_000.).unwrap()
}

pub struct Flight {
    city: GeoFrame,
    // A single outstanding request. Keep rendering the previous cut and
    // its matching eye until the next is ready, even on a polar jump.
    tx: SyncSender<(GeoPos, Option<LocalFrame>, bool)>,
    rx: Receiver<Result<Cut>>,
    active: Cut,
    pending: Option<GeoPos>,
    cancelled: bool,
    jumping: bool,
    jump: Option<GeoPos>,
    eye: Option<GeoPos>,
    grounded: bool,
    walker: Option<Walker>,
    jump_held: bool,
    jump_pressed: bool,
}

impl Flight {
    pub fn in_world(
        options: &Options,
        terrain: Arc<Terrain>,
        world: &mut crate::World,
        fly: &mut FlyMode,
    ) -> Result<Self> {
        let mut cook = Cook::new(options, Some(terrain))?;
        if cook.package.as_ref().is_some_and(|p| p.needs_kit()) {
            // Only a package that references procedural buildings needs the
            // existing planner at startup. Give its original result back to
            // the city renderer even when the solids tee is disabled.
            let city = if let Some(c) = world.kit_city_shared.get() {
                c.clone()
            } else {
                let rx = world
                    .kit_city_rx
                    .as_ref()
                    .context("kit package requires city kit generation")?;
                let result = rx
                    .recv()
                    .context("kit worker stopped")?
                    .map_err(anyhow::Error::msg)?;
                let c = result.0.clone();
                let (send, recv) = mpsc::channel();
                send.send(Ok(result))
                    .map_err(|_| anyhow::anyhow!("kit delivery"))?;
                world.kit_city_rx = Some(recv);
                c
            };
            cook.builder = Some(kit::Builder::new(city)?);
        }
        Self::start_cooked(
            cook,
            options,
            GeoFrame::of_city(&world.city.meta),
            fly,
            &world.elevation,
        )
    }

    #[cfg(test)]
    fn start(
        options: &Options,
        terrain: Option<Arc<Terrain>>,
        city: GeoFrame,
        fly: &mut FlyMode,
        grid: &ElevationGrid,
    ) -> Result<Self> {
        Self::start_cooked(Cook::new(options, terrain)?, options, city, fly, grid)
    }

    fn start_cooked(
        mut cook: Cook,
        options: &Options,
        city: GeoFrame,
        fly: &mut FlyMode,
        grid: &ElevationGrid,
    ) -> Result<Self> {
        let p = options.start.unwrap_or_else(orbit);
        let active = cook.build(p, None)?;
        let (tx, commands) = mpsc::sync_channel(1);
        let (send, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("planet-cook".into())
            .spawn(move || {
                while let Ok((target, previous, walking)) = commands.recv() {
                    if send.send(cook.cook(target, previous, walking)).is_err() {
                        break;
                    }
                }
            })?;
        fly.on = true;
        fly.pitch = if p.height() > 12000. { -1.5 } else { -0.35 };
        let mut flight = Self {
            city,
            tx,
            rx,
            active,
            pending: None,
            cancelled: false,
            jumping: false,
            jump: None,
            eye: None,
            grounded: false,
            walker: None,
            jump_held: false,
            jump_pressed: false,
        };
        flight.commit(p, fly, grid)?;
        Ok(flight)
    }

    pub fn city_view(&mut self) {
        self.jump = None;
        self.cancelled = self.pending.is_some();
        self.eye = None;
        self.leave_walk();
    }

    fn leave_walk(&mut self) {
        self.grounded = false;
        self.walker = None;
        self.jump_held = false;
        self.jump_pressed = false;
    }

    pub fn key(&mut self, key: &str) -> bool {
        let p = match key {
            "Digit1" => orbit(),
            "Digit2" => GeoPos::new(27.35, 86.925, 7200.).unwrap(),
            "Digit3" => GeoPos::new(0., 179.9999, 60.).unwrap(),
            "Digit4" => GeoPos::new(89.9999, 0., 60.).unwrap(),
            "Digit5" => GeoPos::new(Frame::sf().center_lat, Frame::sf().center_lon, 700.).unwrap(),
            "KeyT" if self.eye.is_some() => {
                if self.grounded {
                    self.leave_walk();
                    self.jump = None;
                    self.cancelled = self.pending.is_some();
                } else {
                    self.grounded = true;
                    let p = self.eye.unwrap();
                    self.jump = GeoPos::new(p.lat(), p.lon(), 0.);
                }
                return true;
            }
            _ => return false,
        };
        self.leave_walk();
        self.jump = Some(p);
        true
    }

    fn is_city(&self, p: GeoPos, grid: &ElevationGrid) -> bool {
        let [x, z] = self.city.plan_xz(p.lat(), p.lon());
        p.height() < 3500. && grid.sample(x, z).is_some()
    }

    fn commit(&mut self, p: GeoPos, fly: &mut FlyMode, grid: &ElevationGrid) -> Result<()> {
        if self.is_city(p, grid) {
            fly.eye = DVec3::from_array(p.to_game(&self.city, Some(grid), 0.).p);
            fly.eye.y = fly
                .eye
                .y
                .max(grid.sample(fly.eye.x, fly.eye.z).unwrap() + 1.7);
            self.city_view();
            return Ok(());
        }
        let frame = self.active.ground.frame;
        if self.grounded
            && let Some(island) = &self.active.island
        {
            if self.walker.is_none() {
                self.walker = island.land(p);
            }
            if let Some(walker) = &self.walker {
                fly.eye = walker.eye();
                self.eye = frame.world(fly.eye.to_array()).geodetic();
                return Ok(());
            }
        }
        let [x, mut y, z] = frame.local(p.ecef());
        if self.active.focus.level() == DETAIL_LEVEL {
            let floor = self
                .active
                .ground
                .support(x, z)
                .context("no resident ground under flight")?;
            y = if self.grounded {
                floor + 1.7
            } else {
                y.max(floor + 1.7)
            };
        }
        fly.eye = DVec3::new(x, y, z);
        self.eye = Some(
            frame
                .world(fly.eye.to_array())
                .geodetic()
                .context("flight position")?,
        );
        Ok(())
    }

    /// The local player's completed ticks are the sole time source. When a
    /// worker is replacing the island the camera and body wait together.
    pub fn navigate(
        &mut self,
        fly: &mut FlyMode,
        held: &std::collections::HashSet<String>,
        ticks: u64,
    ) {
        let Some(walker) = &mut self.walker else {
            return;
        };
        let Some(island) = &self.active.island else {
            return;
        };
        let jump = held.contains("Space");
        self.jump_pressed |= jump && !self.jump_held;
        self.jump_held = jump;
        if self.pending.is_none() && self.jump.is_none() {
            let axis =
                |a: &str, b: &str| (held.contains(a) as i32 - held.contains(b) as i32) as f64;
            let mut input = StepInput {
                move_x: axis("KeyD", "KeyA"),
                move_y: axis("KeyW", "KeyS"),
                sprint: held.contains("ShiftLeft") || held.contains("ShiftRight"),
                ..Default::default()
            };
            for _ in 0..ticks {
                input.jump = std::mem::take(&mut self.jump_pressed);
                walker.step(island, fly.yaw, &input);
                if CellId::at(walker.position(), DETAIL_LEVEL) != Some(island.owner) {
                    break;
                }
            }
            fly.eye = walker.eye();
        }
    }

    fn install(
        &mut self,
        next: Cut,
        p: GeoPos,
        fly: &mut FlyMode,
        grid: &ElevationGrid,
    ) -> Result<()> {
        if !self.jumping {
            self.reorient(fly, next.scene.frame);
        }
        if let Some(walker) = &mut self.walker {
            ensure!(
                next.island
                    .as_ref()
                    .is_some_and(|island| walker.rebase(island)),
                "no receiving collision surface"
            );
        }
        self.active = next;
        self.commit(p, fly, grid)
    }

    /// Called with the before/after positions from the ordinary flight
    /// controller. Re-express motion at each new tangent, never the SF body.
    pub fn advance(
        &mut self,
        before: DVec3,
        fly: &mut FlyMode,
        grid: &ElevationGrid,
    ) -> Result<()> {
        let delta = fly.eye - before;
        fly.eye = before;
        if let Some(p) = self.pending {
            let next = match self.rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return Ok(()),
                result => result.context("planet worker stopped")??,
            };
            self.pending = None;
            if !self.cancelled && self.jump.is_none() {
                return self.install(next, p, fly, grid);
            }
        }
        self.jumping = self.jump.is_some();
        let p = if let Some(p) = self.jump.take() {
            fly.pitch = if p.height() > 12000. {
                -1.5
            } else if p.height() > 3000. {
                -0.13
            } else {
                -0.35
            };
            fly.yaw = 0.;
            p
        } else if let Some(p) = self.eye {
            if delta == DVec3::ZERO {
                return Ok(());
            }
            let range = (p.height() - 10_000.).max(0.);
            let step = delta * (1. + range / 100.);
            let frame = self.active.ground.frame;
            let mut at = frame
                .world((before + step).to_array())
                .geodetic()
                .context("invalid movement")?;
            if self.grounded {
                at = GeoPos::new(at.lat(), at.lon(), 0.).unwrap();
            }
            if at.height() > 50_000_000. {
                return Ok(());
            }
            at
        } else {
            let to = before + delta;
            let p = GeoPos::from_game(&self.city, to.to_array(), Some(grid), 0.)
                .context("city position")?;
            if self.is_city(p, grid) {
                fly.eye = to;
                return Ok(());
            }
            p
        };
        if self.is_city(p, grid)
            || (self.active.focus == focus(p) && (!self.grounded || self.active.island.is_some()))
        {
            return self.commit(p, fly, grid);
        }
        self.tx
            .try_send((p, self.eye.map(|_| self.active.scene.frame), self.grounded))
            .context("planet worker unavailable")?;
        self.pending = Some(p);
        self.cancelled = false;
        Ok(())
    }

    fn reorient(&self, fly: &mut FlyMode, next: LocalFrame) {
        if self.eye.is_none() {
            return;
        }
        let old = self.active.scene.frame;
        let [x, _, z] = old.rotate_into(next, [fly.yaw.sin(), 0., -fly.yaw.cos()]);
        fly.yaw = x.atan2(-z);
    }

    pub fn view(&self, fly: &FlyMode, aspect: f32) -> Option<(Camera, &Arc<Scene>, bool)> {
        let eye = self.eye?;
        let mut cam = fly.camera(aspect, 80_000_000.);
        cam.near = if eye.height() > 100_000. { 100. } else { 0.1 };
        Some((cam, &self.active.scene, eye.height() > 100_000.))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_player::world::{BuildingSet, CollisionWorld, layer};
    use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};

    fn grid() -> ElevationGrid {
        let paths = DataPaths::discover().unwrap();
        ElevationGrid::decode(&eo_data::read_maybe_gzip(&paths.sf("sf-elevation.bin.gz")).unwrap())
            .unwrap()
    }

    fn settle(f: &mut Flight, fl: &mut FlyMode, grid: &ElevationGrid) {
        let before = fl.eye;
        f.advance(before, fl, grid).unwrap();
        if let Some(p) = f.pending.take() {
            let next =
                f.rx.recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap()
                    .unwrap();
            f.install(next, p, fl, grid).unwrap();
        }
    }

    #[test]
    fn planet_play_moves_and_returns_to_the_city() {
        let grid = grid();
        let mut fl = FlyMode::default();
        let o = Options {
            on: true,
            no_cache: true,
            ..Default::default()
        };
        let mut f =
            Flight::start(&o, None, GeoFrame::new(Frame::sf(), 1., 1.), &mut fl, &grid).unwrap();
        assert!(f.view(&fl, 1.).unwrap().2);
        for key in ["Digit2", "Digit4", "Digit3"] {
            assert!(f.key(key));
            settle(&mut f, &mut fl, &grid);
            let (cam, scene, space) = f.view(&fl, 1.).unwrap();
            assert!(!space);
            let p = f.eye.unwrap();
            assert!(
                scene
                    .frame
                    .world(cam.eye.as_dvec3().to_array())
                    .distance(p.ecef())
                    < 0.001
            );
            assert!(scene.triangles() > 100_000);
            assert!(f.key("KeyT"));
            settle(&mut f, &mut fl, &grid);
            assert!(
                (fl.eye.y - f.active.ground.support(fl.eye.x, fl.eye.z).unwrap() - 1.7).abs()
                    < 1e-6
            );
        }
        let before = fl.eye;
        fl.eye.x += 40.;
        f.advance(before, &mut fl, &grid).unwrap();
        if f.pending.is_some() {
            settle(&mut f, &mut fl, &grid);
        }
        assert!(f.eye.unwrap().lon() < -179.99);
        assert!(f.key("Digit5"));
        settle(&mut f, &mut fl, &grid);
        assert!(f.view(&fl, 1.).is_none());
        assert!(fl.eye.x.abs().max(fl.eye.z.abs()) < 0.01);
        let before = fl.eye;
        fl.eye.z = grid.max_z() + 5.;
        f.advance(before, &mut fl, &grid).unwrap();
        if f.pending.is_some() {
            settle(&mut f, &mut fl, &grid);
        }
        assert!(f.view(&fl, 1.).is_some());
        let before = fl.eye;
        fl.eye.z -= 15.;
        f.advance(before, &mut fl, &grid).unwrap();
        assert!(f.view(&fl, 1.).is_none());
        assert!((fl.eye.z - grid.max_z() + 10.).abs() < 0.5);
    }

    #[test]
    fn planet_walk_uses_player_ticks_and_returns_to_flight() -> Result<()> {
        let grid = grid();
        let mut fl = FlyMode::default();
        let opts = Options {
            on: true,
            no_cache: true,
            start: Some(parse_pos("27.35,86.925,7200")?),
            ..Default::default()
        };
        let mut f = Flight::start(
            &opts,
            None,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fl,
            &grid,
        )?;
        assert!(f.key("KeyT"));
        settle(&mut f, &mut fl, &grid);
        let start = f.walker.as_ref().unwrap().position().ecef();
        let held = std::collections::HashSet::from(["KeyW".to_owned()]);
        for ticks in [0, 2, 1, 1, 0, 2].into_iter().cycle().take(60) {
            let before = fl.eye;
            f.navigate(&mut fl, &held, ticks);
            f.advance(before, &mut fl, &grid)?;
            if f.pending.is_some() {
                settle(&mut f, &mut fl, &grid);
            }
            let body = f.walker.as_ref().unwrap();
            assert!(body.eye().distance(fl.eye) < 1e-6);
            let camera = f.view(&fl, 1.).unwrap().0;
            assert!(camera.eye.as_dvec3().distance(body.eye()) < 0.001);
        }
        let distance = f.walker.as_ref().unwrap().position().ecef().distance(start);
        assert!((1.5..1.7).contains(&distance), "{distance}");
        assert!(f.key("KeyT") && f.walker.is_none());
        Ok(())
    }

    #[test]
    fn planet_package_loads_at_grade_and_retires() -> Result<()> {
        let paths = DataPaths::discover()?;
        let model = eo_assets::manifest::load_blender_buildings(&paths.repo_root)?
            .into_iter()
            .min_by_key(|m| m.assets.exterior.bytes)
            .unwrap();
        let path = std::env::temp_dir().join(format!("eo-planet-{}.json", std::process::id()));
        let row = serde_json::json!({"key":47,"building":model.id,"sha256":model.assets.exterior.sha256,
            "lat":1.0,"lon":179.99998,"offset_m":0.,"yaw_deg":35.});
        let mut doc = serde_json::json!({"source":"test-fixture","version":1,"attribution":"test placement",
            "license":"local test only","placements":[row.clone()]});
        std::fs::write(&path, doc.to_string())?;
        let o = Options {
            on: true,
            no_cache: true,
            package: Some(path.clone()),
            ..Default::default()
        };
        let mut cook = Cook::new(&o, None)?;
        doc["placements"] = serde_json::json!([row.clone(), row]);
        std::fs::write(&path, doc.to_string())?;
        assert!(Package::open(&paths.repo_root, &path).is_err());
        std::fs::remove_file(path)?;
        let p = GeoPos::new(1., 179.99998, 10.).unwrap();
        let cut = cook.cook(p, None, true)?;
        let island = cut.island.as_ref().unwrap();
        let (placement, range) = &cut.scene.objects[0];
        assert!(!range.is_empty());
        let visit = eo_net::planet::Visit::at(0, 7, p, cook.package.as_ref());
        assert_eq!(
            visit.members(cook.package.as_ref()).unwrap(),
            [placement.object.clone()]
        );
        let anchor = placement.in_frame(cut.scene.frame);
        let [x, y, z] = anchor.translation;
        let roof = island
            .world
            .raycast(
                DVec3::new(x, anchor.bounds.max[1] + 1., z),
                -DVec3::Y,
                100.,
                layer::WORLD,
                None,
            )
            .context("resident exterior had no collider")?;
        assert!(
            roof.point.y > y + 0.5 && roof.point.y <= anchor.bounds.max[1] + 0.001,
            "contact {roof:?} bounds {:?}",
            anchor.bounds
        );
        assert!((cut.ground.support(x, z).unwrap() - y).abs() < 0.001);
        let mut world = CollisionWorld::new(cut.ground.clone(), Arc::new(BuildingSet::empty()), 1);
        let eye = DVec3::new(x, y + 2., z);
        world.load_blocking(eye, 1.);
        let hit = world
            .raycast(eye, -DVec3::Y, 4., layer::WORLD, None)
            .unwrap();
        assert!((hit.point.y - y).abs() < 0.001);
        let away = cook.build(GeoPos::new(-90., 0., 30.).unwrap(), Some(cut.scene.frame))?;
        assert!(away.scene.objects.is_empty() && cook.models.is_empty());
        let back = cook.build(p, Some(away.scene.frame))?;
        assert_eq!(placement.object, back.scene.objects[0].0.object);
        assert_eq!(placement.resource, back.scene.objects[0].0.resource);
        Ok(())
    }

    /// Exercise the production render pass without starting an application,
    /// acquiring a window or joining the single live engine.
    #[test]
    fn planet_gpu_orbit_and_surface() -> Result<()> {
        use eo_render::scene::{GpuObject, ObjectKind, Vertex};
        let opts = GpuOptions::default();
        let Ok(ctx) = GpuContext::new(GpuContext::create_instance(&opts), None, opts) else {
            eprintln!("no GPU adapter, skipping planet draw");
            return Ok(());
        };
        let fixture = [[-10., 0., -10.], [10., 0., -10.], [0., 0., 10.]].map(|pos| Vertex {
            pos,
            normal: 0,
            color: 0xff808080,
        });
        let base = GpuObject::new(
            ObjectKind::Terrain,
            [-10., 0., -10.],
            [10., 0., 10.],
            0,
            3,
            0,
        );
        let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Renderer::from_parts(&ctx, &fixture, &[0, 2, 1], &[base], fmt, 1)?;
        let (w, h) = (512u32, 384u32);
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let targets = Targets::new(&ctx.device, w, h, fmt, 1);
        let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color = out.create_view(&Default::default());
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (w * h * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grid = grid();
        let mut fly = FlyMode::default();
        let paths = DataPaths::discover()?;
        let model = eo_assets::manifest::load_blender_buildings(&paths.repo_root)?
            .into_iter()
            .min_by_key(|m| m.assets.exterior.bytes)
            .unwrap();
        let path = std::env::temp_dir().join(format!("eo-planet-gpu-{}.json", std::process::id()));
        let doc = serde_json::json!({"source":"test-fixture","version":1,"attribution":"test placement",
            "license":"local test only","placements":[{"key":5,"building":model.id,
            "sha256":model.assets.exterior.sha256,"lat":0.00027,"lon":179.9999,"offset_m":0.,"yaw_deg":25.}]});
        std::fs::write(&path, doc.to_string())?;
        let mut flight = Flight::start(
            &Options {
                on: true,
                no_cache: true,
                package: Some(path.clone()),
                ..Default::default()
            },
            None,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        std::fs::remove_file(path)?;
        renderer.look.set_time_of_day(13.);
        let mut first = None;
        for (name, key) in [
            ("orbit", ""),
            ("mountains", "Digit2"),
            ("sea", "Digit3"),
            ("exterior", ""),
            ("city", "Digit5"),
        ] {
            if !key.is_empty() {
                assert!(flight.key(key));
                settle(&mut flight, &mut fly, &grid);
            }
            if name == "exterior" {
                assert_eq!(flight.active.scene.objects.len(), 1);
                flight.commit(GeoPos::new(0., 179.9999, 9.).unwrap(), &mut fly, &grid)?;
                fly.pitch = -0.12;
            }
            let aspect = w as f32 / h as f32;
            let cam = if let Some((cam, scene, space)) = flight.view(&fly, aspect) {
                renderer.set_planet(&ctx, Some(scene), space);
                cam
            } else {
                renderer.set_planet(&ctx, None, false);
                fly.camera(aspect, 4200.)
            };
            renderer.look.sky.snap_adaptation();
            for _ in 0..3 {
                renderer.update(&ctx.queue, &cam);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                renderer.encode(&mut enc, &color, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(
                out.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                },
                size,
            );
            ctx.queue.submit([enc.finish()]);
            let pixels = eo_render::read_mapped(&ctx, &buf)?;
            let at = |x: u32, y: u32| {
                let i = ((y * w + x) * 4) as usize;
                &pixels[i..i + 3]
            };
            let center = at(w / 2, h / 2);
            let corner = at(0, 0);
            eprintln!("planet {name} center {center:?} corner {corner:?}");
            if let Some(folder) = std::env::var_os("EO_PLANET_TEST_FRAMES") {
                let file = std::fs::File::create(
                    std::path::Path::new(&folder).join(format!("{name}.png")),
                )?;
                let mut png = png::Encoder::new(file, w, h);
                png.set_color(png::ColorType::Rgba);
                png.write_header()?.write_image_data(&pixels)?;
            }
            if name == "orbit" {
                assert!(center.iter().any(|v| *v > 20) && center != corner);
                first = Some(pixels);
            } else {
                assert!(first.as_deref() != Some(pixels.as_slice()));
                if name == "exterior" {
                    assert_ne!(center, corner);
                }
            }
        }
        Ok(())
    }
}
