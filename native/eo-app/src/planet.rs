//! Opt-in geographic flight in the play loop. The SF body never becomes
//! a local render coordinate. One worker owns disk, cooking and residency.
#[cfg(test)]
mod bay_anchor_tests;
#[cfg(test)]
mod bench_tests;
#[cfg(test)]
mod foundation_tests;
#[cfg(any(unix, test))]
pub(crate) mod cluster_submission;
mod kit;
#[cfg(any(unix, test))]
pub(crate) mod live;
mod model;
mod osm;
mod plants;
#[cfg(test)]
mod package;
#[cfg(test)]
mod pcg_cost;
#[cfg(test)]
mod regional_gpu;
#[cfg(test)]
mod residency;
mod route;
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

#[cfg(test)]
pub(crate) fn surveyed_lots(
    file: &std::path::Path,
    source: &eo_assets::region::OsmSource,
) -> Result<usize> {
    let catalog = osm::Catalog::open_for_surveys(file, source, false, false, true)?;
    Ok(catalog.parking_areas().len())
}

#[derive(Default)]
pub struct Options {
    pub on: bool,
    pub off: bool,
    pub no_cache: bool,
    pub start: Option<GeoPos>,
    pub package: Option<PathBuf>,
    pub(crate) more_packages: Vec<PathBuf>,
    pub package_off: bool,
    pub lumen: bool,
    pub clusters: bool,
    pub surface_detail: bool,
    pub footways: bool,
    pub cover: bool,
    pub parking: bool,
    pub turf: bool,
    pub furniture: bool,
    /// (`--planet-trees`) the package's mapped trees.
    pub trees: bool,
}

impl Options {
    pub(crate) fn add_package(&mut self, file: PathBuf) {
        if self.package.is_none() {
            self.package = Some(file);
        } else {
            self.more_packages.push(file);
        }
    }

    // Without the surveyed paving, an unbound path could read as lawn.
    pub(crate) fn surveyed_turf(&self) -> bool {
        self.turf && self.surface_detail && self.footways && self.cover
    }

    pub fn enabled(&self, fly: bool) -> bool {
        self.on && !self.off && fly
    }

    fn package_selected(&self) -> bool {
        self.package.is_some() && !self.package_off
    }

    /// Report startup eligibility. Only the stream can report a verified
    /// survey, an uploaded surface or an active regional draw.
    pub(crate) fn launch(&self, raw: &[String], fly: bool) -> [(&'static str, bool); 16] {
        let planet = self.enabled(fly);
        let package = planet && self.package_selected();
        let surface = planet && self.surface_detail;
        let survey = package && surface;
        let asked = |key| crate::last_switch_in(raw, key) == Some(true);
        [
            ("planet", planet), ("planet-at", planet && self.start.is_some()),
            ("planet-cache", planet && !self.no_cache), ("planet-package", package),
            ("planet-lumen", planet && self.lumen), ("planet-clusters", planet && self.clusters),
            ("planet-surface-detail", surface), ("planet-footways", survey && self.footways),
            ("planet-cover", survey && self.cover), ("planet-parking", survey && self.parking),
            ("planet-turf", package && self.surveyed_turf()),
            ("planet-trees", package && self.trees), ("planet-furniture", package && self.furniture),
            ("planet-ground-albedo", surface && asked("planet-ground-albedo")),
            ("planet-trace-finishes", surface && self.lumen && asked("planet-trace-finishes")),
            ("planet-roof-laps", package && asked("planet-roof-laps")),
        ]
    }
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

type Revision = [u8; 32];

struct Cut {
    focus: CellId,
    package_revision: Option<Revision>,
    pinned: Option<Revision>,
    scene: Arc<Scene>,
    ground: Arc<PlanetGround>,
    island: Option<WalkIsland>,
    benches: Option<Arc<osm::bench::Window>>,
}

struct Cook {
    lumen: bool,
    clusters: bool,
    surface_detail: bool,
    footways: bool,
    splines: Option<bool>,
    cover: bool,
    parking: bool,
    turf: bool,
    furniture: bool,
    trees: bool,
    plants: Option<plants::Plants>,
    stream: Stream,
    package: Option<Package>,
    route: Option<route::Route>,
    models: Vec<Exterior>,
    builder: Option<kit::Builder>,
    osm: Option<osm::Catalog>,
    palette: Option<(
        Arc<eo_render::kit::KitSet>,
        Arc<eo_render::authored::AuthoredSet>,
    )>,
    cache: Option<PathBuf>,
}

/// Optional: a survey that cannot be read keeps the region without trees.
fn read_plants(on: bool, file: &std::path::Path, source: &eo_assets::region::OsmSource) -> Option<plants::Plants> {
    if !on {
        return None;
    }
    plants::Plants::open(file, source)
        .map_err(|e| eprintln!("planet: skipping trees of {}: {e:#}", file.display()))
        .ok()
}

/// Only the on-grade part of the selected package can share terrain depth,
/// ray hits and collision. A centreline alone does not specify a path width.
fn regional_path(w: &osm::Footway) -> Option<eo_render::planet::SurveyedPath<'_>> {
    use eo_render::planet::{PathFinish, SurveyedPath};
    let width_m = w.width_m?;
    if !w.ground || !(0.1..=32.).contains(&width_m) {
        return None;
    }
    let finish = match w.surface.as_deref()? {
        "asphalt" => PathFinish::Asphalt,
        "concrete" => PathFinish::Concrete,
        "paving_stones" => PathFinish::Pavers,
        "gravel" => PathFinish::Gravel,
        _ => return None,
    };
    Some(SurveyedPath { key: w.key, points: &w.points, width_m, finish })
}

// Each regional cut, including re-entry, must use the same startup
// layer. A pending editor change must not bend just the next cut.
pub(crate) fn footway_splines(start: Option<&eo_data::scoped::Layer>) -> Option<bool> {
    use eo_assets::material_record::Value;
    let mut store = crate::scoped_settings::store().ok()?;
    let key = "geometry/footways.splines";
    let (_, param) = store.setting(key)?;
    // This restart setting accepts world scope only. The startup layer
    // has already passed the same validation as the live record store.
    let value = start.and_then(|s| s.at.get("world"))
        .and_then(|world| world.values.get(key)).unwrap_or(&param.value);
    let Value::Number(value) = value else { return None };
    let enabled = *value >= 0.5;
    store.set_drawn("geometry/footways");
    Some(enabled)
}

impl Cook {
    fn new(options: &Options, shared: Option<Arc<Terrain>>) -> Result<Self> {
        eo_render::planet::set_trees_wanted(options.trees);
        let paths = DataPaths::discover()?;
        let terrain = match shared {
            Some(t) => t,
            None => Arc::new(eo_farshore::planet::terrain(&paths, None)?),
        };
        let cache = (!options.no_cache).then(eo_data::native_cache_dir);
        let route = (options.package_selected() && !options.more_packages.is_empty())
            .then(|| route::Route::open(options, paths.repo_root.clone(), &terrain))
            .transpose()?;
        let stream = Stream::globe(TileStore::new(terrain, cache.as_deref()))?;
        let path = options
            .package
            .as_deref()
            .filter(|_| options.package_selected() && route.is_none());
        let package = path
            .map(|p| Package::open(&paths.repo_root, p))
            .transpose()?;
        let osm = match (path, package.as_ref().and_then(|p| p.osm.as_ref())) {
            (Some(file), Some(source)) => Some(osm::Catalog::open_for_surveys_with_turf(
                file, source, options.furniture, options.cover, options.parking,
                options.surveyed_turf() && source.footways,
            )?),
            _ => None,
        };
        if let Some(p) = &package {
            eprintln!("planet package {} ({})", p.attribution, p.license);
        }
        Ok(Self {
            lumen: options.lumen,
            clusters: options.clusters,
            surface_detail: options.surface_detail,
            footways: options.footways,
            splines: if options.footways { footway_splines(crate::scoped_settings::start()) } else { Some(false) },
            cover: options.cover,
            parking: options.parking,
            turf: options.surveyed_turf(),
            furniture: options.furniture,
            trees: options.trees,
            plants: path.zip(package.as_ref().and_then(|p| p.osm.as_ref()))
                .and_then(|(file, source)| read_plants(options.trees, file, source)),
            stream,
            package,
            route,
            models: vec![],
            builder: None,
            palette: None,
            osm,
            cache,
        })
    }

    fn package_revision(&self) -> Option<[u8; 32]> {
        self.package
            .as_ref()
            .filter(|_| !self.models.is_empty())
            .map(|p| p.revision)
    }

    // Use exactly the fitted vertices and frame that supplied this draw.
    fn walk_island(&self, ground: Arc<PlanetGround>, focus: CellId) -> WalkIsland {
        let frame = ground.frame;
        let mut solids = MeshSolids::new();
        let mut supports = Vec::new();
        for exterior in &self.models {
            let pose = exterior.placement.in_frame(frame);
            if exterior.placement.resource.family.as_ref() == osm::bench::FAMILY {
                supports.push(pose.bounds);
            }
            let origin = DVec3::from_array(pose.translation);
            let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
            let xyz: Vec<f32> = exterior
                .positions()
                .iter()
                .flat_map(|p| {
                    let point = DVec3::from_array(p.map(f64::from));
                    (origin + axes * point).as_vec3().to_array()
                })
                .collect();
            solids.push(
                &xyz,
                exterior
                    .collision
                    .as_deref()
                    .map_or(exterior.model.indices.as_slice(), |c| &c.indices),
            );
        }
        WalkIsland::cook_with_support(ground, focus, solids, supports)
    }

    fn build(&mut self, p: GeoPos, previous: Option<LocalFrame>) -> Result<Cut> {
        self.cook(p, previous, false)
    }

    fn cook(&mut self, p: GeoPos, previous: Option<LocalFrame>, walking: bool) -> Result<Cut> {
        self.cook_for(p, previous, walking, None, None)
    }

    fn cook_for(
        &mut self,
        p: GeoPos,
        previous: Option<LocalFrame>,
        walking: bool,
        preferred: Option<Revision>,
        clearance: Option<(Bounds, Arc<Scene>)>,
    ) -> Result<Cut> {
        let focus = focus(p);
        let start = std::time::Instant::now();
        let delta = self.stream.pump(p, focus, 1280)?;
        ensure!(
            delta.settled && self.stream.patches().contains_key(&focus),
            "incomplete planetary cut"
        );
        let frame = LocalFrame::at(GeoPos::new(p.lat(), p.lon(), 0.).unwrap());
        let ground = Arc::new(PlanetGround::new(&self.stream, frame));
        #[cfg(test)]
        let surface = start.elapsed();
        let previous = if self.select_region(focus, preferred)? {
            None
        } else {
            previous
        };
        let mut optional = 0;
        let mut benches = None;
        if let Some(pkg) = &self.package {
            let mut models = pkg.resolve_generated(
                &self.stream,
                &self.models,
                self.cache.as_deref(),
                |key, pin| {
                    if let Some(catalog) = &self.osm {
                        return catalog.build(key);
                    }
                    self.builder
                        .as_ref()
                        .context("planet package needs the native kit planner")?
                        .pinned(key, pin)
                },
            )?;
            if let Some(catalog) = &self.osm {
                catalog.fit_foundations(&self.stream, &mut models, &self.models);
                // Benches are dependencies of a resident building package.
                // Append after foundation fitting and before both consumers.
                if self.furniture && focus.level() == DETAIL_LEVEL && !models.is_empty()
                    && let Some(pin) = pkg.osm.as_ref().and_then(|o| o.furniture_sha256.as_deref())
                    && let Some((kit, _)) = &self.palette
                    && ["wood-siding", "painted-steel"].iter().all(|&k| kit.palette_index.contains_key(k))
                {
                    let required = models.len();
                    benches = catalog.append_benches(
                        &self.stream, p, pin, self.cache.as_deref(), &self.models, &mut models,
                        clearance.as_ref().map(|(b, scene)| (*b, scene.as_ref())),
                    )?;
                    optional = models.len() - required;
                }
            }
            self.models = models;
        }
        #[cfg(test)]
        let fitted = start.elapsed();
        // Only native PCG records carry the indexed UVs, paint groups and
        // producer identity required by the kit draw. Preserve v1/legacy previews.
        let palette = self.palette.as_ref().and_then(|(kit, authored)| {
            if self.models.iter().all(|e| e.collision.is_some()) {
                Some((kit.as_ref(), &authored.materials))
            } else {
                eprintln!("planet legacy or mixed package: exterior preview, no kit groups");
                None
            }
        });
        let scene = Scene::new(&self.stream, frame, previous, &self.models, palette)?;
        let scene = if self.surface_detail && focus.level() == DETAIL_LEVEL {
            let detailed = scene.with_surface_detail(&self.stream);
            if (self.footways || self.cover || self.parking) && !self.models.is_empty()
                && let Some(catalog) = &self.osm
                && let Some(source) = self.package.as_ref().and_then(|p| p.osm.as_ref())
            {
                let paths = if self.footways {
                    catalog.footways().iter().filter_map(regional_path).collect()
                } else {
                    Vec::new()
                };
                let areas = if self.cover { catalog.asphalt_areas() } else { &[] };
                let expected = paths.len();
                let masks = if self.cover { catalog.road_masks() } else { &[] };
                let lots = if self.parking { catalog.parking_areas() } else { &[] };
                let survey = source.frame()?;
                let roads = areas.iter().map(|a| {
                    (a.key, a.ring.as_slice(), a.sources.as_slice(), a.inferred)
                }).collect();
                let exclusions = masks.iter().map(|m| {
                    (m.relation, m.way, m.inner, m.ring.as_slice())
                }).collect();
                let parking = lots.iter().map(|a| (a.key, a.ring.as_slice())).collect();
                let grass = catalog.turf();
                let ground = (self.turf && !grass.areas.is_empty()).then(|| eo_render::planet::SurveyedTurf {
                    source_sha256: &source.sha256,
                    bounds: &grass.bounds,
                    areas: grass.areas.iter().map(|(k, p)| (*k, p.as_slice())).collect(),
                    exclusions: grass.exclusions.iter().map(|(k, p)| (*k, p.as_slice())).collect(),
                    uncertain_paths: grass.uncertain_paths.iter()
                        .map(|(k, p, r)| (*k, p.as_slice(), *r)).collect(),
                });
                let turf_requested = ground.is_some();
                let detailed = detailed.with_surveyed_ground(
                    survey, paths, roads, exclusions, parking, ground, self.splines,
                );
                if turf_requested && detailed.surveyed_turf_ways().len() != grass.areas.len() {
                    eprintln!("planet: declined grass survey, preserving existing ground finishes");
                }
                if detailed.surveyed_asphalt_parking().len() != lots.len() {
                    eprintln!("planet: {} surveyed parking areas failed geometry or grid admission", lots.len());
                }
                if detailed.surveyed_asphalt_areas().len() != areas.len() {
                    eprintln!("planet: {} road outlines failed geometry or grid admission", areas.len());
                }
                if detailed.surveyed_paths().len() != expected {
                    eprintln!("planet: {expected} measured paths could not fit the regional grid");
                }
                detailed
            } else {
                detailed
            }
        } else {
            scene
        };
        let scene = match &self.plants {
            // As benches: only with the package's buildings resident.
            Some(plants) if focus.level() == DETAIL_LEVEL && !self.models.is_empty() => {
                let (list, report) = plants.place(&self.stream, frame);
                scene.with_plants(list, report)
            }
            _ => scene,
        };
        let required = self.models.len() - optional;
        let scene = if self.lumen && focus.level() == DETAIL_LEVEL {
            if optional == 0 {
                scene.with_regional_lighting()
            } else {
                let scene = scene.with_optional_exteriors(required);
                self.models.truncate(scene.objects.len());
                scene
            }
        } else {
            scene
        };
        // Cut ownership follows the final admitted geometry, not the larger
        // set of candidate exteriors that may exceed the lighting budget.
        let scene = Arc::new(if self.clusters {
            let materials = palette.filter(|_| focus.level() == DETAIL_LEVEL).map(|(_, m)| m);
            scene.with_regional_clusters(materials)
        } else {
            scene
        });
        #[cfg(test)]
        let visual = start.elapsed();
        let island = (walking && focus.level() == DETAIL_LEVEL)
            .then(|| self.walk_island(ground.clone(), focus));
        #[cfg(test)]
        eprintln!(
            "planet stages us surface={} sites={} geometry={} collision={}",
            surface.as_micros(),
            (fitted - surface).as_micros(),
            (visual - fitted).as_micros(),
            (start.elapsed() - visual).as_micros(),
        );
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
        let package_revision = self.package_revision();
        Ok(Cut {
            focus,
            package_revision,
            pinned: preferred.filter(|r| Some(*r) == package_revision),
            scene,
            ground,
            island,
            benches: benches.and_then(|b| b.retained(self.models.len() - required)),
        })
    }
}

fn orbit() -> GeoPos {
    let sf = Frame::sf();
    GeoPos::new(sf.center_lat, sf.center_lon, 18_000_000.).unwrap()
}

enum Command {
    Retire,
    Build {
        work: Work,
        clearance: Option<(Bounds, Arc<Scene>)>,
        preferred: Option<Revision>,
        reply: SyncSender<Result<Cut>>,
    },
}

enum Work {
    Replace(GeoPos, Option<LocalFrame>, bool),
    Land {
        target: GeoPos,
        scene: Arc<Scene>,
        ground: Arc<PlanetGround>,
        benches: Option<Arc<osm::bench::Window>>,
    },
}

pub struct Flight {
    city: GeoFrame,
    // A single outstanding request. Keep rendering the previous cut and
    // its matching eye until the next is ready, even on a polar jump.
    tx: SyncSender<Command>,
    // Completion carries no scene. The request owns a separate one-shot
    // receiver so cancellation drops ready and future cuts even off camera.
    done: Receiver<()>,
    reply: Option<Receiver<Result<Cut>>>,
    // The worker may have a different fitted cut from the visible one.
    worker_has_cut: bool,
    active: Option<Cut>,
    // A selected package can have no models in this particular cut.
    package_requested: bool,
    arrivals: Vec<(GeoPos, Revision)>,
    pending: Option<GeoPos>,
    jumping: bool,
    camera_cut: bool,
    jump: Option<GeoPos>,
    jump_revision: Option<Revision>,
    eye: Option<GeoPos>,
    grounded: bool,
    walker: Option<Walker>,
    held_seats: Option<Box<[osm::bench::SeatBounds]>>,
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
        let needs_kit = cook.package.as_ref().is_some_and(Package::needs_kit);
        if cook.route.is_some() || needs_kit {
            cook.palette = world
                .kit
                .as_ref()
                .map(|k| (k.clone(), world.authored.clone()));
            if cook.palette.is_none() {
                eprintln!("planet kit unavailable: using exterior preview");
            }
        }
        if needs_kit && cook.osm.is_none() {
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
            // Resolve the survey before the first pinned cook even if no
            // city HLOD cell has been drawn. Honor the existing massing switch.
            eo_data::lidar_buildings::install(&world.paths.repo_root, cook.cache.as_deref());
            cook.builder = Some(kit::Builder::new(city, world.city.clone())?);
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
    pub(crate) fn start(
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
        let arrivals = cook
            .route
            .as_ref()
            .map(route::Route::arrivals)
            .unwrap_or_default();
        let active = (!Self::is_city(&city, p, grid))
            .then(|| cook.build(p, None))
            .transpose()?;
        // One outstanding cook can be flanked by a return to SF on either
        // side. Retirement never waits for a response or does I/O on the host.
        let (tx, commands) = mpsc::sync_channel(3);
        let (finished, done) = mpsc::sync_channel(1);
        // A cancelled replacement may have changed the worker's fitted
        // models without ever becoming the displayed cut. Match the exact
        // surface allocation, not the cell ID. A weak token pins no tiles.
        let mut fitted = active
            .as_ref()
            .map(|cut| Arc::downgrade(&cut.ground))
            .unwrap_or_default();
        let cards = eo_render::rt_gi::lumen_surface_cache_enabled();
        std::thread::Builder::new()
            .name("planet-cook".into())
            .spawn(move || {
                eo_render::rt_gi::with_lumen_surface_cache(cards, || {
                    while let Ok(command) = commands.recv() {
                        let Command::Build {
                            work,
                            clearance,
                            preferred,
                            reply,
                        } = command
                        else {
                            cook.retire();
                            fitted = Default::default();
                            continue;
                        };
                        let result = match work {
                            Work::Replace(p, previous, walk) => {
                                cook.cook_for(p, previous, walk, preferred, clearance)
                            }
                            Work::Land {
                                target,
                                scene,
                                ground,
                                benches,
                            } => {
                                if fitted.ptr_eq(&Arc::downgrade(&ground)) {
                                    let start = std::time::Instant::now();
                                    let focus = focus(target);
                                    let island = cook.walk_island(ground.clone(), focus);
                                    eprintln!(
                                        "planet {:016x} reused {} bytes, collision {:.3} ms worker",
                                        focus.raw(),
                                        scene.bytes(),
                                        start.elapsed().as_secs_f64() * 1000.
                                    );
                                    Ok(Cut {
                                        focus,
                                        package_revision: cook.package_revision(),
                                        pinned: preferred,
                                        scene,
                                        ground,
                                        island: Some(island),
                                        benches,
                                    })
                                } else {
                                    cook.cook_for(target, Some(ground.frame), true, preferred, clearance)
                                }
                            }
                        };
                        fitted = result
                            .as_ref()
                            .map(|c| Arc::downgrade(&c.ground))
                            .unwrap_or_default();
                        // A cancelled destination has no receiver. Drop its cut
                        // here and keep serving the current flight.
                        let _ = reply.send(result);
                        drop(reply);
                        if finished.send(()).is_err() {
                            break;
                        }
                    }
                })
            })?;
        fly.on = true;
        fly.pitch = if p.height() > 12000. { -1.5 } else { -0.35 };
        let mut flight = Self {
            city,
            tx,
            done,
            reply: None,
            worker_has_cut: active.is_some(),
            active,
            package_requested: options.package_selected(),
            arrivals,
            pending: None,
            jumping: false,
            camera_cut: false,
            jump: None,
            jump_revision: None,
            eye: None,
            grounded: false,
            walker: None,
            held_seats: None,
            jump_held: false,
            jump_pressed: false,
        };
        flight.commit(p, fly, grid)?;
        Ok(flight)
    }

    #[cfg(test)]
    fn active(&self) -> &Cut {
        self.active.as_ref().expect("expected a remote view")
    }

    // Consume once at camera submission, even if a jump skipped a frame.
    pub(crate) fn take_camera_cut(&mut self) -> bool {
        std::mem::take(&mut self.camera_cut)
    }

    fn retire_worker(&mut self) {
        self.reply = None;
        // One retirement per submitted cut. At most a previous retirement,
        // one build and its retirement can be queued. FIFO makes the next
        // visit reopen the survey even if the visible camera never moved.
        if std::mem::take(&mut self.worker_has_cut) {
            // A disconnected worker already dropped its fitted resources.
            let _ = self.tx.try_send(Command::Retire);
        }
    }

    pub fn city_view(&mut self) {
        self.clear_region();
        self.camera_cut = true;
    }

    fn clear_region(&mut self) {
        // Do not consume a cut on a skipped surface acquisition. A quick
        // remote detour can return to the exact same renderer scene.
        self.camera_cut |= self.eye.is_some();
        self.active = None;
        self.retire_worker();
        self.jump = None;
        self.jumping = false;
        self.jump_revision = None;
        self.eye = None;
        self.leave_walk();
    }

    fn leave_walk(&mut self) {
        self.grounded = false;
        self.walker = None;
        self.held_seats = None;
        self.jump_held = false;
        self.jump_pressed = false;
    }

    pub fn key(&mut self, key: &str) -> bool {
        let mut requested = None;
        let p = match key {
            "Digit1" => orbit(),
            "Digit2" => GeoPos::new(27.35, 86.925, 7200.).unwrap(),
            "Digit3" => GeoPos::new(0., 179.9999, 60.).unwrap(),
            "Digit4" => GeoPos::new(89.9999, 0., 60.).unwrap(),
            "Digit5" => GeoPos::new(Frame::sf().center_lat, Frame::sf().center_lon, 700.).unwrap(),
            "Digit6" | "Digit7" | "Digit8" | "Digit9" => {
                let slot = (key.as_bytes()[5] - b'6') as usize;
                let Some(&(arrival, revision)) = self.arrivals.get(slot) else {
                    return false;
                };
                requested = Some(revision);
                arrival
            }
            "KeyT" if self.eye.is_some() => {
                self.jump_revision = None;
                if self.grounded {
                    // A settled takeoff relinquishes collision but keeps the
                    // draw and ground. A cancelled replacement must leave the
                    // previously committed island usable, including its seats.
                    if self.pending.is_none() && let Some(cut) = &mut self.active {
                        cut.island = None;
                    }
                    self.leave_walk();
                    self.jump = None;
                    if self.pending.is_some() {
                        self.retire_worker();
                    }
                    self.jumping = false;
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
        self.jump_revision = requested;
        self.jump = Some(p);
        true
    }

    fn is_city(city: &GeoFrame, p: GeoPos, grid: &ElevationGrid) -> bool {
        let [x, z] = city.plan_xz(p.lat(), p.lon());
        p.height() < 3500. && grid.sample(x, z).is_some()
    }

    fn commit(&mut self, p: GeoPos, fly: &mut FlyMode, grid: &ElevationGrid) -> Result<()> {
        let jumping = std::mem::take(&mut self.jumping);
        self.commit_eye(p, fly, grid)?;
        self.camera_cut |= jumping && self.eye.is_none();
        // The destination orientation belongs to the replacement camera.
        // Keep displaying the old pose while the worker is cooking.
        if jumping {
            fly.pitch = if p.height() > 12000. {
                -1.5
            } else if p.height() > 3000. {
                -0.13
            } else {
                -0.35
            };
            fly.yaw = 0.;
        }
        Ok(())
    }

    fn commit_eye(&mut self, p: GeoPos, fly: &mut FlyMode, grid: &ElevationGrid) -> Result<()> {
        if Self::is_city(&self.city, p, grid) {
            fly.eye = DVec3::from_array(p.to_game(&self.city, Some(grid), 0.).p);
            fly.eye.y = fly
                .eye
                .y
                .max(grid.sample(fly.eye.x, fly.eye.z).unwrap() + 1.7);
            self.clear_region();
            return Ok(());
        }
        let active = self.active.as_ref().context("missing remote surface")?;
        let frame = active.ground.frame;
        if self.grounded
            && let Some(island) = &active.island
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
        if active.focus.level() == DETAIL_LEVEL {
            let floor = active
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
        let Some(island) = self.active.as_ref().and_then(|c| c.island.as_ref()) else {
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
                if CellId::at(walker.position(), DETAIL_LEVEL) != Some(island.owner)
                    && !self.held_seats.as_ref().is_some_and(|seats| {
                        let body = walker.contact_bounds_in(island.ground.frame);
                        seats.iter().any(|b| b.contacts(body))
                    })
                {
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
        // A mandatory terrain change cannot make the walker lose a support
        // that the new package or its lighting budget could not retain.
        if let (Some(w), Some(cut)) = (&self.walker, &self.active)
            && let Some(bounds) = osm::bench::lost_contact(
                &cut.scene, &next.scene, w.contact_bounds_in(cut.ground.frame),
            )
        {
            self.held_seats = Some(bounds);
            self.retire_worker();
            return self.commit(p, fly, grid);
        }
        self.held_seats = None;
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
        // Replacing a renderer scene already invalidates its histories.
        // Report only jumps within the same resource, and keep any cut
        // still awaiting publication from an earlier skipped frame.
        let reused = self.jumping && self.active.as_ref()
            .is_some_and(|a| Arc::ptr_eq(&next.scene, &a.scene));
        self.active = Some(next);
        self.commit(p, fly, grid)?;
        self.camera_cut |= reused;
        Ok(())
    }

    fn request(&mut self, p: GeoPos, work: Work, preferred: Option<Revision>) -> Result<()> {
        ensure!(self.pending.is_none(), "planet worker already busy");
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .try_send(Command::Build {
                work,
                // Navigation pauses while this cut is pending. Only an actual
                // walker has a body to protect, never a flight or first landing.
                clearance: self.walker.as_ref().zip(self.active.as_ref()).map(|(w, cut)| {
                    let frame = LocalFrame::at(GeoPos::new(p.lat(), p.lon(), 0.).unwrap());
                    (w.contact_bounds_in(frame), cut.scene.clone())
                }),
                preferred,
                reply,
            })
            .context("planet worker unavailable")?;
        self.worker_has_cut = true;
        self.pending = Some(p);
        self.reply = Some(rx);
        Ok(())
    }

    fn finish(&mut self, fly: &mut FlyMode, grid: &ElevationGrid) -> Result<bool> {
        let p = self.pending.take().context("unrequested planet reply")?;
        if self.jump.is_some() {
            // A newer jump can reuse the displayed cut without another cook.
            // The superseded destination must still release its fitted models.
            self.retire_worker();
            return Ok(false);
        }
        let Some(reply) = self.reply.take() else {
            return Ok(false);
        };
        let next = reply.try_recv().context("missing planet cut")??;
        self.install(next, p, fly, grid)?;
        Ok(true)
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
        // A direct return to SF must cancel the pending generation even if
        // its reply is already waiting and no remote cut was ever displayed.
        if self.pending.is_some()
            && !self
                .jump
                .is_some_and(|j| Self::is_city(&self.city, j, grid))
        {
            let in_city = self.reply.is_none() && self.eye.is_none() && self.jump.is_none();
            match self.done.try_recv() {
                Ok(()) => {
                    if self.finish(fly, grid)? {
                        return Ok(());
                    }
                }
                Err(mpsc::TryRecvError::Empty) if in_city => {}
                Err(mpsc::TryRecvError::Empty) => return Ok(()),
                Err(mpsc::TryRecvError::Disconnected) => anyhow::bail!("planet worker stopped"),
            }
        }
        self.jumping = self.jump.is_some();
        let requested = self.jump_revision.take();
        let p = if let Some(p) = self.jump.take() {
            p
        } else if let Some(p) = self.eye {
            if delta == DVec3::ZERO {
                return Ok(());
            }
            let range = (p.height() - 10_000.).max(0.);
            let step = delta * (1. + range / 100.);
            let frame = self
                .active
                .as_ref()
                .context("missing remote frame")?
                .ground
                .frame;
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
            if Self::is_city(&self.city, p, grid) {
                fly.eye = to;
                return Ok(());
            }
            p
        };
        if Self::is_city(&self.city, p, grid) {
            return self.commit(p, fly, grid);
        }
        // One failed replacement per continuous contact, including a
        // crossing from one missing support onto the next.
        if let (Some(seats), Some(w), Some(cut)) = (&self.held_seats, &self.walker, &self.active) {
            let body = w.contact_bounds_in(cut.ground.frame);
            if seats.iter().any(|b| b.contacts(body)) {
                return self.commit(p, fly, grid);
            }
        }
        self.held_seats = None;
        let preferred = requested.or_else(|| self.active.as_ref().and_then(|cut| cut.pinned));
        let same = self
            .active
            .as_ref()
            .filter(|c| c.focus == focus(p) && requested.is_none_or(|pin| c.pinned == Some(pin)))
            // Crossing a distance boundary in a crowded cell needs the same
            // atomic replacement of scenery and collision as crossing a tile.
            .filter(|c| c.benches.as_ref().is_none_or(|b| {
                b.current(p) || self.walker.as_ref().is_some_and(|w| {
                    b.occupied(w.contact_bounds_in(c.ground.frame))
                })
            }));
        if same.is_some_and(|c| !self.grounded || c.island.is_some()) {
            let jump = self.jumping;
            self.commit(p, fly, grid)?;
            // Until the first flight movement the player can cancel a
            // transfer and re-land on the original collision surface. Once
            // flying away, keep only the ground and draw for this cut.
            if !jump && !self.grounded && let Some(cut) = &mut self.active {
                cut.island = None;
            }
            self.camera_cut |= jump;
            return Ok(());
        }
        if self.pending.is_some() {
            // Reached the SF boundary while the single worker was draining.
            return Ok(());
        }
        let work =
            if let Some(cut) = same.filter(|c| self.grounded && c.focus.level() == DETAIL_LEVEL) {
                Work::Land {
                    target: p,
                    scene: cut.scene.clone(),
                    ground: cut.ground.clone(),
                    benches: cut.benches.clone(),
                }
            } else {
                let previous = self
                    .active
                    .as_ref()
                    .filter(|_| !self.jumping)
                    .map(|c| c.scene.frame);
                Work::Replace(p, previous, self.grounded)
            };
        self.request(p, work, preferred)
    }

    fn reorient(&self, fly: &mut FlyMode, next: LocalFrame) {
        let Some(active) = &self.active else { return };
        let old = active.scene.frame;
        let [x, _, z] = old.rotate_into(next, [fly.yaw.sin(), 0., -fly.yaw.cos()]);
        fly.yaw = x.atan2(-z);
    }

    pub fn view(&self, fly: &FlyMode, aspect: f32) -> Option<(Camera, &Arc<Scene>, bool)> {
        let eye = self.eye?;
        let mut cam = fly.camera(aspect, 80_000_000.);
        cam.near = if eye.height() > 100_000. { 100. } else { 0.1 };
        Some((cam, &self.active.as_ref()?.scene, eye.height() > 100_000.))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use eo_player::world::{BuildingSet, CollisionWorld, layer};
    use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};

    pub(crate) fn grid() -> ElevationGrid {
        let paths = DataPaths::discover().unwrap();
        ElevationGrid::decode(&eo_data::read_maybe_gzip(&paths.sf("sf-elevation.bin.gz")).unwrap())
            .unwrap()
    }

    pub(crate) fn settle(f: &mut Flight, fl: &mut FlyMode, grid: &ElevationGrid) {
        let before = fl.eye;
        f.advance(before, fl, grid).unwrap();
        if f.pending.is_some() {
            f.done
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap();
            f.finish(fl, grid).unwrap();
            if f.jump.is_some() {
                settle(f, fl, grid);
            }
        }
    }

    #[test]
    fn planet_bay_area_stops_use_regional_flight() {
        let grid = grid();
        let sf = Frame::sf();
        let city = GeoFrame::new(sf, 1., 1.);
        assert!(Flight::is_city(
            &city, GeoPos::new(sf.center_lat, sf.center_lon, 100.).unwrap(), &grid,
        ));
        for (lat, lon) in [(37.6549, -122.4122), (37.6261, -122.4118)] {
            let p = GeoPos::new(lat, lon, 100.).unwrap();
            assert!(!Flight::is_city(&city, p, &grid));
        }
    }

    #[test]
    fn planet_same_city_jump_cuts_once_at_publication() -> Result<()> {
        let grid = grid();
        let mut fly = FlyMode::default();
        let sf = Frame::sf();
        let options = Options {
            on: true,
            no_cache: true,
            start: GeoPos::new(sf.center_lat, sf.center_lon, 700.),
            ..Default::default()
        };
        let mut flight = Flight::start(
            &options, None, GeoFrame::new(sf, 1., 1.), &mut fly, &grid,
        )?;
        let origin = fly.eye;
        for dx in [80., 80., -80.] {
            let before = fly.eye;
            fly.eye.x += dx;
            flight.advance(before, &mut fly, &grid)?;
            assert!(flight.view(&fly, 1.).is_none());
            assert!(!flight.take_camera_cut());
        }
        assert!(flight.key("Digit5"));
        assert!(!flight.take_camera_cut());
        flight.advance(fly.eye, &mut fly, &grid)?;
        assert!(fly.eye.distance(origin) < 0.01);
        assert!(flight.view(&fly, 1.).is_none());
        assert!(flight.take_camera_cut());
        assert!(!flight.take_camera_cut());

        // Two complete transitions during a skipped presentation. The
        // renderer still owns SF and must retire that view exactly once.
        assert!(flight.key("Digit2"));
        settle(&mut flight, &mut fly, &grid);
        assert!(flight.view(&fly, 1.).is_some());
        assert!(flight.key("Digit5"));
        settle(&mut flight, &mut fly, &grid);
        assert!(flight.view(&fly, 1.).is_none());
        assert!(flight.take_camera_cut());
        assert!(!flight.take_camera_cut());
        Ok(())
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
                (fl.eye.y - f.active().ground.support(fl.eye.x, fl.eye.z).unwrap() - 1.7).abs()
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
        let scene = f.active().scene.clone();
        let eye = fl.eye;
        let focus = f.active().focus;
        assert!(f.active().island.is_some());
        assert!(f.key("KeyT") && f.walker.is_none());
        f.advance(eye, &mut fl, &grid)?;
        assert_eq!(fl.eye, eye);
        assert!(f.active().island.is_none());
        assert!(Arc::ptr_eq(&scene, &f.active().scene));
        assert!(f.key("KeyT"));
        settle(&mut f, &mut fl, &grid);
        let landed = f.walker.as_ref().context("same-cut landing lost ground contact")?;
        let current = f.active();
        assert_eq!(current.island.as_ref().unwrap().owner, focus);
        assert!(Arc::ptr_eq(&scene, &current.scene));
        assert!(landed.eye().distance(fl.eye) < 1e-6);
        assert!(landed.position().ecef().distance(start) < 1.71);
        assert!(f.key("KeyT"));
        assert!(f.active().island.is_none() && f.walker.is_none());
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
        gpu_case(false, None)
    }

    #[test]
    fn planet_pcg_gpu_dateline() -> Result<()> {
        gpu_case(true, None)
    }

    #[test]
    fn planet_berlin_gpu_play_and_city_return() -> Result<()> {
        let Some(path) = std::env::var_os("EO_PLANET_BERLIN") else {
            eprintln!("optional Berlin OSM package absent");
            return Ok(());
        };
        gpu_case(true, Some(PathBuf::from(path)))
    }

    fn berlin_options(path: &std::path::Path, off: bool) -> Result<Options> {
        region_options(path, off, "52.51994,13.405,100")
    }

    pub(super) fn region_options(
        path: &std::path::Path,
        off: bool,
        position: &str,
    ) -> Result<Options> {
        let mut line = vec![
            "--play",
            "--planet",
            "--planet-at",
            position,
            "--no-planet-cache",
            "--planet-package",
            path.to_str().unwrap(),
        ];
        if off {
            line.push("--no-planet-package");
        }
        let opts = crate::play::planet_options_for_test(
            &line.into_iter().map(String::from).collect::<Vec<_>>(),
        )?;
        assert!(opts.enabled(true));
        assert_eq!(opts.package_off, off);
        Ok(opts)
    }

    /// The full SF build is much larger than the ordinary OSM fixture.
    /// Set EO_PLANET_BERLIN_WORLD to the cooked package and run this
    /// filter alone. No device, event loop, second clock or live host.
    #[test]
    fn planet_berlin_full_play_world() -> Result<()> {
        let Some(path) = std::env::var_os("EO_PLANET_BERLIN_WORLD").map(PathBuf::from) else {
            eprintln!("optional whole-world Berlin fixture absent");
            return Ok(());
        };
        full_play_world(path, "52.51994,13.405,100", 3, 111624)
    }

    #[test]
    fn planet_canberra_full_play_world() -> Result<()> {
        let Some(path) = std::env::var_os("EO_PLANET_CANBERRA_WORLD").map(PathBuf::from) else {
            eprintln!("optional whole-world Canberra fixture absent");
            return Ok(());
        };
        full_play_world(path, CANBERRA, 4, 66086)
    }

    fn check_registered(
        scene: &Scene,
        ground: &PlanetGround,
        world: &crate::World,
        path: &std::path::Path,
        canberra: bool,
    ) -> Result<()> {
        use eo_render::{authored::F_GLASS, cluster_geometry::submission};
        let pkg = Package::open(&world.paths.repo_root, path)?;
        let catalog = osm::Catalog::open(path, pkg.osm.as_ref().unwrap())?;
        let kit = world.kit.as_ref().context("missing play palette")?;
        let materials = &world.authored.materials;
        let b = &scene.buildings;
        let mut groups = 0;
        let mut glass = 0;
        let mut brick = 0;
        let mut max_error = 0f64;
        for (i, (placement, range)) in scene.objects.iter().enumerate() {
            let asset = catalog.build(&placement.object.key.to_string())?;
            let m = asset.model;
            let data = asset.collision.unwrap();
            assert_eq!(data.producer_revision, b.producer_revisions[i]);
            assert_eq!(
                eo_assets::region::generated_revision(&m),
                placement.resource.revision
            );
            assert_eq!(range.len(), m.indices.len());
            let pose = placement.in_frame(scene.frame);
            let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
            for (part, group) in m.parts.iter().enumerate() {
                let p = &b.primitives[groups];
                let object = &b.objects[p.scene_id as usize];
                let name = eo_kit::pipeline::base_material_name(
                    &m.materials[group.material as usize].name,
                );
                assert_eq!(
                    (&p.key.source, p.key.object, p.key.part),
                    (&placement.object.source, placement.object.key, part as u32)
                );
                assert_eq!(p.original_material, group.material);
                assert_eq!(materials.names[p.resolved_material as usize], name);
                assert_eq!(object.material, kit.palette_base);
                assert_eq!(object.lod_group as usize, i);
                assert_eq!(b.appearances[i][2], pose.translation[1] as f32);
                let is_glass = materials.gpu[p.resolved_material as usize].flags & F_GLASS != 0;
                assert_eq!(eo_render::kit::is_glass_part(object), is_glass);
                glass += usize::from(is_glass);
                if name == "brick-running-bond" {
                    assert!(eo_render::cc0::kit_class(name).is_some());
                    brick += 1;
                }
                let start = object.first_index as usize;
                let src = group.first_index as usize;
                let ids = &b.indices[start..start + object.index_count as usize];
                assert_eq!(ids, &m.indices[src..src + group.index_count as usize]);
                for &idx in ids {
                    let at = idx.checked_add_signed(object.base_vertex).unwrap() as usize;
                    let v = b.vertices[at];
                    let [r, g, blue, slot] = v.color.to_le_bytes();
                    assert_eq!(object.material + u32::from(slot), p.resolved_material);
                    assert_eq!(u32::from_be_bytes([0, r, g, blue]), data.kit_paint[part]);
                    assert_eq!(b.uv0[at], m.uv0[idx as usize]);
                    // Independent of the package sampler: intersect the player’s
                    // actual stitched terrain triangles in the active local frame.
                    let [x, y, z] = m.positions[idx as usize].map(f64::from);
                    let foot = DVec3::from_array(pose.translation) + axes * DVec3::new(x, 0., z);
                    let grade = ground
                        .support(foot.x, foot.z)
                        .context("missing facade grade")?
                        - foot.y;
                    let expected =
                        foot + axes.y_axis * eo_assets::region::foundation_height(y, grade);
                    max_error =
                        max_error.max(expected.distance(DVec3::from_array(v.pos.map(f64::from))));
                }
                groups += 1;
            }
        }
        assert!(max_error < 0.001 && glass > 0 && glass < groups);
        assert_eq!(groups, b.objects.len());
        assert_eq!(b.uv0.len(), b.vertices.len());
        if canberra {
            assert_eq!(brick, 4);
            // CPU-only check of the existing rigid submission contract. The
            // renderer still owns any future page activation and retirement.
            let (batch, _) = submission::validate_and_cook(
                &b.vertices,
                &b.indices,
                &b.objects,
                materials,
                &b.primitives,
                None,
                true,
            )?;
            assert_eq!(batch.object_ids.len(), groups - glass);
            for p in &b.primitives {
                assert_eq!(
                    batch.lookup(p.scene_id).is_none(),
                    eo_render::kit::is_glass_part(&b.objects[p.scene_id as usize])
                );
            }
        }
        eprintln!(
            "registered {groups} groups, {glass} glass, {brick} brick, {} UV0 vertices, max error {max_error:.7} m",
            b.vertices.len()
        );
        Ok(())
    }

    fn full_play_world(
        path: PathBuf,
        position: &str,
        sites: usize,
        triangles: usize,
    ) -> Result<()> {
        let _guard = crate::play::world_lock();
        let raw = [
            "--play",
            "--play-look",
            "--quality",
            "high",
            "--no-audio",
            "--planet",
            "--planet-at",
            position,
            "--no-planet-cache",
            "--planet-package",
            path.to_str().context("package path")?,
        ]
        .map(String::from);
        let (mut world, mut opts, terrain, mut city_collision) =
            crate::play::planet_world_for_test(&raw)?;
        let high_detail =
            || eo_kit::typology::detail_enabled() && eo_kit::mesh::edge_bevel_enabled();
        ensure!(
            high_detail(),
            "fixture needs play bevels and high kit detail"
        );
        let buildings = world.city.buildings.len();
        ensure!(
            buildings > 100_000 && world.street.is_some(),
            "incomplete city"
        );
        let original = world.city.clone();
        // Digit5 targets the survey centre. The first surface under this
        // ray can be a roof, so compare to the original city collider.
        let city_frame = GeoFrame::of_city(&world.city.meta);
        let sf = Frame::sf();
        let [x, z] = city_frame.plan_xz(sf.center_lat, sf.center_lon);
        let grade = world.elevation.sample(x, z).context("SF survey")?;
        let origin = DVec3::new(x, grade + 100., z);
        city_collision.load_blocking(DVec3::new(x, grade, z), 1.);
        let first_hit = || {
            city_collision
                .raycast(origin, -DVec3::Y, 150., layer::WORLD | layer::STREET, None)
                .context("missing SF collision")
        };
        let before = first_hit()?;
        let start = opts.start.unwrap();
        let mut fly = FlyMode::default();
        let mut flight = Flight::in_world(&opts, terrain.clone(), &mut world, &mut fly)?;
        let (camera, scene, space) = flight
            .view(&fly, 16. / 9.)
            .context("missing regional view")?;
        assert!(!space && fly.on);
        assert_eq!(scene.objects.len(), sites);
        assert_eq!(scene.buildings.indices.len() / 3, triangles);
        check_registered(
            scene,
            &flight.active().ground,
            &world,
            &path,
            position == CANBERRA,
        )?;
        let initial_scene = scene.clone();
        let drawn = scene.triangles();
        assert!(
            scene
                .frame
                .world(camera.eye.as_dvec3().to_array())
                .distance(start.ecef())
                < 0.001
        );
        assert!(flight.key("KeyT"));
        settle(&mut flight, &mut fly, &world.elevation);
        assert!(Arc::ptr_eq(&initial_scene, &flight.active().scene));
        assert!(flight.take_camera_cut());
        assert!(!flight.take_camera_cut());
        let feet = flight
            .walker
            .as_ref()
            .context("regional landing")?
            .position()
            .ecef();
        let [lx, ly, lz] = flight.active().ground.frame.local(feet);
        let support = flight
            .active()
            .ground
            .support(lx, lz)
            .context("regional ground")?;
        assert!((ly - support).abs() < 0.002);
        let held = std::collections::HashSet::from(["KeyW".to_owned()]);
        for _ in 0..60 {
            let before = fly.eye;
            flight.navigate(&mut fly, &held, 1);
            flight.advance(before, &mut fly, &world.elevation)?;
            if flight.pending.is_some() {
                settle(&mut flight, &mut fly, &world.elevation);
            }
            let body = flight.walker.as_ref().context("lost walker")?;
            let cam = flight.view(&fly, 16. / 9.).context("lost camera")?.0;
            assert!(cam.eye.as_dvec3().distance(body.eye()) < 0.001);
        }
        let distance = flight
            .walker
            .as_ref()
            .unwrap()
            .position()
            .ecef()
            .distance(feet);
        ensure!((1.5..1.7).contains(&distance), "walked {distance} m");
        assert!(flight.key("KeyT") && flight.walker.is_none());
        // Move the render origin without changing resource ownership.
        let receiving = initial_scene
            .objects
            .iter()
            .map(|(p, _)| p)
            .find(|p| p.owner() != flight.active().focus)
            .context("fixture needs another detail cell")?;
        flight.jump = GeoPos::new(
            receiving.anchor.lat(),
            receiving.anchor.lon(),
            start.height(),
        );
        settle(&mut flight, &mut fly, &world.elevation);
        let rebased = &flight.active().scene;
        assert_eq!(flight.active().focus, receiving.owner());
        assert_ne!(flight.active().focus, focus(start));
        eprintln!(
            "rebase {:016x} to {:016x}, shift {:.3} m",
            focus(start).raw(),
            flight.active().focus.raw(),
            rebased
                .frame
                .world([0.; 3])
                .distance(initial_scene.frame.world([0.; 3]))
        );
        assert!(
            rebased
                .frame
                .world([0.; 3])
                .distance(initial_scene.frame.world([0.; 3]))
                > 1.
        );
        let a = &initial_scene.buildings;
        let b = &rebased.buildings;
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.uv0, b.uv0);
        assert_eq!(a.primitives.len(), b.primitives.len());
        for (old, new) in a.primitives.iter().zip(&b.primitives) {
            assert_eq!(old.key, new.key);
            assert_eq!(old.revision, new.revision);
            assert_eq!(old.resolved_material, new.resolved_material);
        }
        for (old, new) in a.vertices.iter().zip(&b.vertices) {
            assert_eq!(old.color, new.color);
            let p = initial_scene.frame.world(old.pos.map(f64::from));
            assert!(p.distance(rebased.frame.world(new.pos.map(f64::from))) < 0.001);
        }
        assert!(flight.key("Digit5"));
        settle(&mut flight, &mut fly, &world.elevation);
        assert!(flight.view(&fly, 16. / 9.).is_none() && Arc::ptr_eq(&world.city, &original));
        assert!((fly.eye.x - x).hypot(fly.eye.z - z) < 0.001);
        assert_eq!(world.elevation.sample(x, z), Some(grade));
        let hit = first_hit()?;
        assert_eq!(before.collider, hit.collider);
        assert!(hit.point.distance(before.point) < 0.001);
        drop(flight);
        opts.package_off = true;
        let control = Flight::in_world(&opts, terrain, &mut world, &mut fly)?;
        let (control_cam, bare, _) = control.view(&fly, 16. / 9.).context("terrain control")?;
        assert_eq!(camera.eye, control_cam.eye);
        assert!(bare.objects.is_empty() && bare.buildings.objects.is_empty());
        assert_eq!(drawn - bare.triangles(), triangles);
        assert!(high_detail(), "region cook changed the host's kit settings");
        eprintln!(
            "whole play World: {buildings} SF buildings retained, {position} {drawn} triangles vs {} bare, {distance:.4} m in 60 ticks, SF survey {grade:.4} m, same collider {:.4} m before / {:.4} m after",
            bare.triangles(),
            before.point.y,
            hit.point.y
        );
        Ok(())
    }

    #[test]
    fn planet_berlin_pinned_collision_and_retirement() -> Result<()> {
        let Some(path) = std::env::var_os("EO_PLANET_BERLIN").map(PathBuf::from) else {
            eprintln!("optional Berlin OSM package absent");
            return Ok(());
        };
        pinned_region(
            &path,
            berlin_options(&path, false)?,
            &[
                (1563795583, 52.52062289, 13.40471312),
                (1563795587, 52.52079007, 13.40502898),
                (1571120657, 52.52076268, 13.40519141),
            ],
            103608,
        )
    }

    const CANBERRA: &str = "-35.278,149.1186,895";

    pub(super) fn with_canberra(
        label: &str,
        check: impl FnOnce(&std::path::Path) -> Result<()>,
    ) -> Result<()> {
        with_canberra_recipe(label, false, check)
    }

    /// Rebuild every site on the real resident cut. The resolver checks both the
    /// cooked model digest and the independent planner/collision revision.
    pub(crate) fn check_startup_package(options: &Options) -> Result<()> {
        let mut cook = Cook::new(options, None)?;
        let live_width = |cook: &Cook| cook.osm.as_ref().and_then(osm::Catalog::live_door_width);
        let width = live_width(&cook).context("expected a surveyed door leaf")?;
        let cut = cook.build(options.start.context("missing survey position")?, None)?;
        assert_eq!(live_width(&cook), Some(width), "regional cook changed the city door");
        // This probe runs in its own test process. Prove this source exercises
        // the 1 cm gap on each side, with the interactive city still enabled.
        assert!(eo_kit::archetypes::stucco_row::open_bay_windows());
        eo_render::kit::set_enterable_houses(false);
        let offline = live_width(&cook);
        eo_render::kit::set_enterable_houses(true);
        ensure!((width - offline.context("expected a static entry")? - 0.02).abs() < 1e-6);
        assert_eq!(live_width(&cook), Some(width));
        ensure!(cut.scene.objects.len() == 4 && cook.models.len() == 4);
        ensure!(cook.models.iter().all(|m| m.collision.is_some()));
        Ok(())
    }

    pub(crate) fn with_canberra_recipe(
        label: &str,
        surveys: bool,
        check: impl FnOnce(&std::path::Path) -> Result<()>,
    ) -> Result<()> {
        let dir = std::env::temp_dir().join(format!("eo-canberra-{label}-{}", std::process::id()));
        let path = if let Some(path) = std::env::var_os("EO_PLANET_CANBERRA") {
            PathBuf::from(path)
        } else {
            let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/osm-derived/v1");
            let src = std::fs::read(fixture.join("canberra.json"))?;
            let notice = std::fs::read_to_string(fixture.join("canberra.NOTICE.txt"))?;
            assert!(notice.contains(&format!(
                "canberra.json SHA-256 {}",
                eo_assets::glb::sha256_hex(&src)
            )));
            std::fs::create_dir(&dir)?;
            let input = dir.join("canberra.json");
            std::fs::write(&input, src)?;
            std::fs::write(input.with_extension("NOTICE.txt"), notice)?;
            package::cook_recipe(
                &input, -35.278, 149.1186, eo_assets::region::OsmProfile::Canberra,
                surveys, surveys, surveys, surveys,
            )?
        };
        let result = check(&path);
        if path.parent() == Some(dir.as_path()) {
            std::fs::remove_dir_all(dir)?;
        }
        result
    }

    #[test]
    fn planet_canberra_pinned_collision_and_retirement() -> Result<()> {
        // (the live city's wall wear stays out of a package's pinned buildings)
        with_canberra("collision", |path| eo_kit::condition::with(true, || {
            // Independent node means from the original, unclosed rings (16, 8, 8, 5 nodes).
            pinned_region(
                path,
                region_options(path, false, CANBERRA)?,
                &[
                    (37526819, -35.27718490625, 149.1182181875),
                    (37526820, -35.277809475, 149.11811895),
                    (215140864, -35.27752575, 149.1177043375),
                    (673018080, -35.27771752, 149.11970792),
                ],
                59966,
            )
        }))
    }

    fn pinned_region(
        path: &std::path::Path,
        options: Options,
        sites: &[(u64, f64, f64)],
        collisions: usize,
    ) -> Result<()> {
        let mut cook = Cook::new(&options, None)?;
        let p = options.start.unwrap();
        let cut = cook.cook(p, None, true)?;
        let island = cut.island.as_ref().context("missing regional island")?;
        assert_eq!(cut.scene.objects.len(), sites.len());
        let mut contacts = 0;
        let mut collision_count = 0;
        assert_eq!(cook.models.len(), sites.len());
        for &(key, lat, lon) in sites {
            let e = cook
                .models
                .iter()
                .find(|b| b.placement.object.key == key)
                .context("missing surveyed OSM way")?;
            let placement = &e.placement;
            assert_eq!(placement.object.source.as_ref(), "osm/way");
            let survey = placement.survey.context("missing surveyed position")?;
            assert_eq!(
                (survey.lat(), survey.lon()),
                (placement.anchor.lat(), placement.anchor.lon())
            );
            let expected = GeoPos::new(lat, lon, placement.anchor.height()).unwrap();
            assert!(expected.ecef().distance(placement.anchor.ecef()) < 0.002);
            assert_eq!(e.model.uv0.len(), e.model.positions.len());
            let pose = placement.in_frame(cut.scene.frame);
            let [x, y, z] = pose.translation;
            assert!((cut.ground.support(x, z).unwrap() - y).abs() < 0.002);
            let data = e.collision.as_ref().unwrap();
            collision_count += data.indices.len() / 3;
            let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
            let transform = |idx: u32| {
                DVec3::from_array(pose.translation)
                    + axes * glam::Vec3::from_array(e.model.positions[idx as usize]).as_dvec3()
            };
            let top = data
                .indices
                .chunks_exact(3)
                .filter_map(|tri| {
                    let [a, b, c] = [0, 1, 2].map(|i| transform(tri[i]));
                    let normal = (b - a).cross(c - a);
                    (normal.y > 0.2).then_some((a + b + c) / 3.)
                })
                .max_by(|a, b| a.y.total_cmp(&b.y))
                .context("no upper surface")?;
            let hit = island
                .world
                .raycast(top + DVec3::Y * 0.3, -DVec3::Y, 0.6, layer::WORLD, None)
                .context("roof contact missing")?;
            let error = hit.point.distance(top);
            eprintln!(
                "osm/way {key} at {lat},{lon} cell {:016x} grade {y:.3} m roof {:.3} m contact error {error:.6} m",
                placement.owner().raw(),
                top.y
            );
            assert!(top.y > y + 1. && error < 0.002);
            contacts += 1;
        }
        assert_eq!((contacts, collision_count), (sites.len(), collisions));
        if sites[0].0 == 37526819 {
            foundation_tests::check_rebase(&mut cook, &cut)?;
        }
        let old: Vec<_> = cook
            .models
            .iter()
            .map(|b| {
                (
                    b.placement.object.clone(),
                    b.placement.resource.clone(),
                    Arc::downgrade(&b.model),
                    Arc::downgrade(b.collision.as_ref().unwrap()),
                )
            })
            .collect();
        let warm = cook.cook(
            GeoPos::new(p.lat() + 0.00002, p.lon(), p.height()).unwrap(),
            Some(cut.scene.frame),
            true,
        )?;
        for (id, _, model, collision) in &old {
            let e = cook
                .models
                .iter()
                .find(|e| e.placement.object == *id)
                .unwrap();
            assert!(Arc::ptr_eq(&model.upgrade().unwrap(), &e.model));
            assert!(Arc::ptr_eq(
                &collision.upgrade().unwrap(),
                e.collision.as_ref().unwrap()
            ));
        }
        let away = cook.build(GeoPos::new(-90., 0., 70.).unwrap(), Some(warm.scene.frame))?;
        assert!(
            away.scene.objects.is_empty()
                && old
                    .iter()
                    .all(|(_, _, m, c)| m.upgrade().is_none() && c.upgrade().is_none())
        );
        let back = cook.build(p, Some(away.scene.frame))?;
        for (id, r, _, _) in &old {
            assert!(
                back.scene
                    .objects
                    .iter()
                    .any(|(b, _)| b.object == *id && b.resource == *r)
            );
        }
        let original: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let temp = std::env::temp_dir().join(format!(
            "eo-region-{}-{}.region",
            std::process::id(),
            sites[0].0
        ));
        for (field, value, reason) in [
            (
                "sha256",
                serde_json::json!("0".repeat(64)),
                "stale generated geometry",
            ),
            (
                "producer_sha256",
                serde_json::json!("0".repeat(64)),
                "stale producer revision",
            ),
            (
                "lat",
                serde_json::json!(sites[0].1 + 0.000007),
                "OSM site moved",
            ),
        ] {
            let mut stale = original.clone();
            stale["placements"][0][field] = value;
            std::fs::write(&temp, stale.to_string())?;
            cook.package = Some(Package::open(&DataPaths::discover()?.repo_root, &temp)?);
            assert!(matches!(cook.build(p,None),Err(e) if e.to_string().contains(reason)));
        }
        if sites[0].0 == 37526819 {
            // Same projected x/z as the library, opposite side of the ellipsoid.
            let mut far = original.clone();
            far["placements"][0]["lat"] = serde_json::json!(35.642115320419926);
            far["placements"][0]["lon"] = serde_json::json!(-30.881016459132283);
            std::fs::write(&temp, far.to_string())?;
            assert!(
                matches!(Package::open(&DataPaths::discover()?.repo_root, &temp),
                Err(e) if e.to_string().contains("outside the 2 km package frame"))
            );
        }
        let mut unknown = original;
        unknown["osm"]["profile"] = serde_json::json!("unknown");
        std::fs::write(&temp, unknown.to_string())?;
        assert!(Package::open(&DataPaths::discover()?.repo_root, &temp).is_err());
        std::fs::remove_file(temp)?;
        let mut meta = cook.package.unwrap().osm.unwrap();
        meta.sha256 = "0".repeat(64);
        assert!(osm::Catalog::open(&path, &meta).is_err());
        Ok(())
    }

    fn gpu_case(pcg: bool, berlin: Option<PathBuf>) -> Result<()> {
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
        let path = std::env::temp_dir().join(format!(
            "eo-planet-gpu-{pcg}-{}-{}.json",
            berlin.is_some(),
            std::process::id()
        ));
        let doc = serde_json::json!({"source":"test-fixture","version":1,"attribution":"test placement",
            "license":"local test only","placements":[{"key":5,"building":model.id,
            "sha256":model.assets.exterior.sha256,"lat":0.00027,"lon":179.9999,"offset_m":0.,"yaw_deg":25.}]});
        let (builder, doc, triangles) = if berlin.is_some() {
            (None, doc, 111624)
        } else if pcg {
            let (builder, doc, triangles) = kit::pcg_fixture(0.00094, 179.9999)?;
            (Some(builder), doc, triangles)
        } else {
            (None, doc, 0)
        };
        let options = if let Some(file) = &berlin {
            berlin_options(file, false)?
        } else {
            std::fs::write(&path, doc.to_string())?;
            Options {
                on: true,
                no_cache: true,
                package: Some(path.clone()),
                ..Default::default()
            }
        };
        let mut cook = Cook::new(&options, None)?;
        cook.builder = builder;
        let mut flight = Flight::start_cooked(
            cook,
            &options,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        let mut empty = None;
        let mut off = None;
        if berlin.is_none() {
            std::fs::remove_file(path)?;
        }
        renderer.look.set_time_of_day(13.);
        let mut first = None;
        let mut views = vec![("orbit", ""), ("mountains", "Digit2"), ("sea", "Digit3")];
        if berlin.is_some() {
            views.clear();
        }
        if pcg {
            views.push(("empty", ""));
        }
        views.extend([("exterior", ""), ("city", "Digit5")]);
        for (name, key) in views {
            if !key.is_empty() {
                assert!(flight.key(key));
                settle(&mut flight, &mut fly, &grid);
            }
            if let Some(file) = &berlin
                && name == "empty"
            {
                let mut control = Cook::new(&berlin_options(file, true)?, None)?;
                assert!(control.osm.is_none() && control.package.is_none());
                let c = control.build(options.start.unwrap(), None)?;
                assert!(c.scene.objects.is_empty());
                assert_eq!(flight.active().scene.objects.len(), 3);
                assert_eq!(
                    flight.active().scene.triangles(),
                    c.scene.triangles() + triangles
                );
                empty = Some(c.scene);
                fly.pitch = -0.47;
            } else if pcg && name == "empty" {
                let p = GeoPos::new(0., 179.9999, 60.).unwrap();
                let mut control = Cook::new(
                    &Options {
                        on: true,
                        no_cache: true,
                        ..Default::default()
                    },
                    None,
                )?;
                empty = Some(control.build(p, None)?.scene);
                assert_eq!(flight.active().scene.objects.len(), 3);
                let objects = &flight.active().scene.objects;
                assert!(objects.iter().any(|(b, _)| b.anchor.lon() < 0.));
                assert!(objects.iter().any(|(b, _)| b.anchor.lon() > 0.));
                assert_eq!(
                    objects.iter().map(|(_, r)| r.len() / 3).sum::<usize>(),
                    triangles
                );
                assert_eq!(
                    flight.active().scene.triangles(),
                    empty.as_ref().unwrap().triangles() + triangles
                );
                flight.commit(GeoPos::new(0., 179.9999, 30.).unwrap(), &mut fly, &grid)?;
                fly.pitch = -0.22;
            }
            if !pcg && name == "exterior" {
                assert_eq!(flight.active().scene.objects.len(), 1);
                flight.commit(GeoPos::new(0., 179.9999, 9.).unwrap(), &mut fly, &grid)?;
                fly.pitch = -0.12;
            }
            let aspect = w as f32 / h as f32;
            let cam = if let Some((cam, scene, space)) = flight.view(&fly, aspect) {
                let scene = if name == "empty" {
                    empty.as_ref().unwrap()
                } else {
                    scene
                };
                renderer.set_planet(&ctx, Some(scene), space);
                cam
            } else {
                renderer.set_planet(&ctx, None, false);
                assert_eq!(name, "city");
                assert!(renderer.planet_scene().is_none());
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
                let file = std::fs::File::create(std::path::Path::new(&folder).join(if pcg {
                    format!(
                        "{}-{name}.png",
                        if berlin.is_some() { "berlin" } else { "pcg" }
                    )
                } else {
                    format!("{name}.png")
                }))?;
                let mut png = png::Encoder::new(file, w, h);
                png.set_color(png::ColorType::Rgba);
                png.write_header()?.write_image_data(&pixels)?;
            }
            if pcg && name == "empty" {
                off = Some(pixels.clone());
            }
            if pcg && name == "exterior" {
                let before: &Vec<u8> = off.as_ref().unwrap();
                let mut thirds = [0usize; 3];
                for (idx, (a, b)) in pixels
                    .chunks_exact(4)
                    .zip(before.chunks_exact(4))
                    .enumerate()
                {
                    if (0..3).any(|i| a[i].abs_diff(b[i]) > 8) {
                        thirds[(idx % w as usize) * 3 / w as usize] += 1;
                    }
                }
                let changed: usize = thirds.iter().sum();
                eprintln!("combined left centre right pixels {thirds:?}");
                if berlin.is_none() {
                    assert!(thirds.iter().all(|n| *n > 100));
                }
                eprintln!(
                    "combined package visible delta {changed} pixels out of {} at 8/255",
                    w * h
                );
                assert!(changed > 1000);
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
