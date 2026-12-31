//! The renderer and dive camera sample the same mapped ocean domain.
use anyhow::{Context, Result};
use eo_render::ocean_life::field::{SEA, Sampler, Site};
use glam::Vec2;
use std::sync::Arc;

const WATER_NEAR_M: f32 = 0.045;

/// Waves can lift the camera above the static dive threshold while the
/// surface in front of the swimmer is still within the city near plane.
pub fn swim_lens(cam: &mut eo_render::camera::Camera, swimming_in_waves: bool) {
    if swimming_in_waves {
        cam.near = cam.near.min(WATER_NEAR_M);
    }
}

/// The city lens clips at half a metre. A diver can inspect objects within arm's reach.
pub fn dive_lens(world: &crate::World, cam: &mut eo_render::camera::Camera) {
    // (`--water-line`) crossing the surface anywhere at sea level: the half
    // metre near plane cut the sea beside the lens out of the frame.
    if eo_render::water_line::on() && (cam.eye.y - SEA).abs() < eo_render::water_line::NEAR_BAND_M {
        cam.near = cam.near.min(eo_render::water_line::NEAR_M);
    }
    if cam.eye.y <= SEA + 0.3
        && let Some(sample) = &world.marine_floor
        && sample(Vec2::new(cam.eye.x, cam.eye.z))
            .is_some_and(|s| s.shore > 0. && s.floor < cam.eye.y)
    {
        cam.near = cam.near.min(WATER_NEAR_M);
    }
}

#[test]
fn surface_swim_keeps_a_close_crest_inside_the_frame() {
    use eo_render::camera::Camera;
    use glam::Vec3;
    // A floating eye can be above the dive threshold with a crest only
    // 10 cm below it, 30 cm forward. Project the crest at the swim FOV.
    let mut camera = Camera::new(Vec3::Y * (SEA + 0.65), 0.0, 0.0, 16.0 / 9.0);
    camera.fov_y_deg = 50.0;
    let crest = camera.eye + camera.forward() * 0.3 - Vec3::Y * 0.1;
    let city = camera.proj();
    swim_lens(&mut camera, false);
    assert_eq!(city, camera.proj());
    swim_lens(&mut camera, true);
    let p = camera.view_proj().project_point3(crest);
    assert!(p.x.abs() < 1.0 && p.y.abs() < 1.0 && (0.0..=1.0).contains(&p.z), "{p:?}");
    camera.near = 0.02;
    swim_lens(&mut camera, true);
    assert_eq!(camera.near, 0.02);
}

pub fn sampler(world: &crate::World, cinematic: bool) -> Result<Sampler> {
    let grid = world.terrain_grid.clone().context("missing rendered ocean ground")?;
    let water = world
        .water
        .clone()
        .context("ocean habitats need the shoreline")?;
    let shelf = eo_data::shelf::Shelf::load(&world.paths)?;
    let m = &world.elevation.meta;
    let geo = eo_data::geo::GeoFrame::of_city(&world.city.meta);
    let scale = eo_data::groundscale::scale();
    let min = Vec2::new(m.origin_x as f32, m.origin_z as f32);
    let max = Vec2::new(
        world.elevation.max_x() as f32,
        world.elevation.max_z() as f32,
    );
    let cell = m.cell_size as f32;
    Ok(Arc::new(move |p| {
        let south = if cinematic {
            eo_render::water::CINEMATIC_SOUTH_REACH_M
        } else {
            0.
        };
        if p.x < min.x - 60000.
            || p.x > max.x + 60000.
            || p.y < min.y - 60000.
            || p.y > max.y + south
        {
            return None;
        }
        let x = p.x as f64;
        let z = p.y as f64;
        let pacific = ((-x / scale - 6000.) / 800.).clamp(0., 1.) as f32;
        if let Some(h) = grid.height(x, z) {
            return Some(Site {
                floor: h as f32,
                shore: water.field.signed_exact(x, z) as f32,
                beach: water.field.beach_at(x, z) as f32,
                pacific,
                offshore: false,
            });
        }
        let (lat, lon) = geo.lat_lon(x, z);
        let mut height = shelf.height_msl(lon, lat)? + SEA;
        // Join the outer relief to the exact city carpet over one coarse shelf cell.
        let edge = p.clamp(
            min + Vec2::splat(cell * 0.51),
            max - Vec2::splat(cell * 0.51),
        );
        let distance = p.distance(edge);
        if distance < 420.
            && let Some(h) = grid.height(edge.x as f64, edge.y as f64)
        {
            let u = distance / 420.;
            height = h as f32 + (height - h as f32) * u * u * (3. - 2. * u);
        }
        Some(Site {
            floor: height,
            shore: 400.,
            beach: 0.,
            pacific,
            offshore: true,
        })
    }))
}

use eo_player::world::{GroundProvider, SurfaceMesh, TileKey};
use glam::DVec3;

struct SeaGround {
    land: Arc<dyn GroundProvider>,
    sea: SeaFloor,
}

enum SeaFloor {
    Habitat(Sampler),
    Shore {
        water: Arc<eo_water::WaterData>,
        terrain: Option<Arc<crate::props::vegetation::TerrainGrid>>,
    },
}

impl GroundProvider for SeaGround {
    fn inland_water(&self, x: f64, z: f64) -> bool {
        self.land.inland_water(x, z)
    }
    fn water_column(&self, x: f64, z: f64) -> Option<(f64, f64)> {
        let sea_col = (|| {
            let floor = match &self.sea {
                SeaFloor::Habitat(sea) => {
                    let sample = sea(Vec2::new(x as f32, z as f32))?;
                    if sample.offshore && self.land.ground_y(x, z) >= f64::from(SEA) {
                        return None;
                    }
                    (sample.shore > 0.0).then_some(f64::from(sample.floor))?
                }
                SeaFloor::Shore { water, terrain } => {
                    if water.field.signed_exact(x, z) <= 0.0 {
                        return None;
                    }
                    terrain.as_ref().and_then(|grid| grid.height(x, z))
                        .unwrap_or_else(|| self.land.ground_y(x, z))
                }
            };
            let level = eo_water::tide::sea_y();
            (floor < level).then_some((floor, level))
        })();
        sea_col.or_else(|| self.land.water_column(x, z))
    }
    fn ground_y(&self, x: f64, z: f64) -> f64 {
        self.water_column(x, z)
            .map_or_else(|| self.land.ground_y(x, z), |column| column.0)
    }
    fn traffic_plan(&self) -> eo_data::sim_source::TrafficPlan {
        self.land.traffic_plan()
    }
    fn arrival_road_y(&self, x: f64, z: f64, near_y: f64) -> Option<f64> {
        self.land.arrival_road_y(x, z, near_y)
    }
    fn arrival_grade_y(&self, x: f64, z: f64) -> Option<f64> {
        self.land.arrival_grade_y(x, z).filter(|_| self.water_column(x, z).is_none())
    }
    fn arrival_on_ground_skirt(&self, x: f64, z: f64, y: f64) -> bool {
        self.land.arrival_on_ground_skirt(x, z, y)
    }
    fn multi_level(&self) -> bool {
        self.land.multi_level()
    }
    fn has_landmark_roads(&self) -> bool {
        self.land.has_landmark_roads()
    }
    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        self.land.surface_tile(key)
    }
    fn tile_spacing_m(&self, key: TileKey) -> Option<f64> {
        self.land.tile_spacing_m(key)
    }
    fn terrain_cuts_in(&self, min: [f64; 2], max: [f64; 2]) -> Vec<&eo_structures::TerrainCut> {
        self.land.terrain_cuts_in(min, max)
    }
    fn terrain_cut(&self, x: f64, z: f64) -> Option<f64> {
        self.land.terrain_cut(x, z)
    }
}
struct InlandWaterGround {
    land: Arc<dyn GroundProvider>,
    inland: Arc<eo_landmarks::InlandWater>,
}

impl GroundProvider for InlandWaterGround {
    fn inland_water(&self, x: f64, z: f64) -> bool {
        self.water_column(x, z).is_some()
    }
    fn ground_y(&self, x: f64, z: f64) -> f64 {
        self.inland.ground_under_water(x, z, self.land.ground_y(x, z))
    }
    fn water_column(&self, x: f64, z: f64) -> Option<(f64, f64)> {
        if let Some(col) = self.land.water_column(x, z) {
            return Some(col);
        }
        let (water_y, _) = self.inland.inland_water_at(x, z)?;
        let surface = f64::from(water_y);
        let floor = self.ground_y(x, z);
        (floor < surface).then_some((floor, surface))
    }
    fn traffic_plan(&self) -> eo_data::sim_source::TrafficPlan {
        self.land.traffic_plan()
    }
    fn arrival_road_y(&self, x: f64, z: f64, near_y: f64) -> Option<f64> {
        self.land.arrival_road_y(x, z, near_y)
    }
    fn arrival_grade_y(&self, x: f64, z: f64) -> Option<f64> {
        self.land.arrival_grade_y(x, z).filter(|_| self.water_column(x, z).is_none())
    }
    fn arrival_on_ground_skirt(&self, x: f64, z: f64, y: f64) -> bool {
        self.land.arrival_on_ground_skirt(x, z, y)
    }
    fn multi_level(&self) -> bool {
        self.land.multi_level()
    }
    fn has_landmark_roads(&self) -> bool {
        self.land.has_landmark_roads()
    }
    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        self.land.surface_tile(key)
    }
    fn tile_spacing_m(&self, key: TileKey) -> Option<f64> {
        self.land.tile_spacing_m(key)
    }
    fn terrain_cuts_in(&self, min: [f64; 2], max: [f64; 2]) -> Vec<&eo_structures::TerrainCut> {
        self.land.terrain_cuts_in(min, max)
    }
    fn terrain_cut(&self, x: f64, z: f64) -> Option<f64> {
        self.land.terrain_cut(x, z)
    }
}

#[test]
fn map_arrivals_keep_the_land_height_only_outside_a_lake_or_sea() {
    struct Bank;
    impl GroundProvider for Bank {
        fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
        fn arrival_grade_y(&self, _: f64, _: f64) -> Option<f64> { Some(6.0) }
    }
    let lake = eo_landmarks::plaza::Area {
        id: "test-basin".into(),
        kind: "lake".into(),
        ground: String::new(),
        surface: String::new(),
        polygon: vec![[-40., -40.], [40., -40.], [40., 40.], [-40., 40.]],
        holes: vec![],
    };
    let inland = eo_landmarks::InlandWater::from_areas(vec![lake], None, &|_, _| Some(1.), false).unwrap();
    let basin = InlandWaterGround { land: Arc::new(Bank), inland: Arc::new(inland) };
    assert!(basin.water_column(0., 0.).is_some());
    assert_eq!(basin.arrival_grade_y(0., 0.), None);
    assert_eq!(basin.arrival_grade_y(60., 0.), Some(6.));
    let beach = SeaGround {
        land: Arc::new(basin),
        sea: SeaFloor::Habitat(Arc::new(|p| {
            (p.x > 100.).then_some(Site { floor: SEA - 8., shore: 5., beach: 0., pacific: 0., offshore: false })
        })),
    };
    assert!(beach.water_column(120., 0.).is_some());
    assert_eq!(beach.arrival_grade_y(120., 0.), None);
    assert_eq!(beach.arrival_grade_y(0., 0.), None);
    assert_eq!(beach.arrival_grade_y(60., 0.), Some(6.));
}

pub fn swim_ground(world: &crate::World, land: Arc<dyn GroundProvider>) -> Arc<dyn GroundProvider> {
    let land: Arc<dyn GroundProvider> = match &world.inland_water {
        Some(inland) => Arc::new(InlandWaterGround { land, inland: inland.clone() }),
        None => land,
    };
    let sea = if let Some(sea) = &world.marine_floor {
        SeaFloor::Habitat(sea.clone())
    } else if !world.dock_walls.is_empty() && world.fleet.is_some() && let Some(water) = &world.water {
        // Leaving a powered boat needs a water column when habitat rendering is off.
        SeaFloor::Shore { water: water.clone(), terrain: world.terrain_grid.clone() }
    } else {
        return land;
    };
    Arc::new(SeaGround { land, sea })
}

// Named entries are camera bookmarks. The distribution itself has no site list.
// Fixed bookmarks in surveyed plan metres, with the measured floor at each.
// Keeping the reference lens independent of the feature gives matched bench paths.
pub const STARTS: &[(&str, f64, f64, f64, f64)] = &[
    ("reef", -8004.0, -1636.0, 0.8, -8.549),
    // A second entry on the same reef, beside the fronds in the dive preview.
    ("kelp", -7939.206, -1603.596, -2.455, -9.39),
    ("bay", -312.3512, -3311.1768, -0.8, -4.144),
    ("black-point", -639.4992, -3527.8256, -1.8, -5.412),
    ("pacific", -8513.0784, 866.3344, -1.4, -5.036),
    ("channel", -5310.3664, -4556.6784, -1.4, -91.197),
    ("east-bay", 5242.3696, -4386.96, 1.2, -8.642),
    ("south-bay", 5145.5968, 5992.596, -1.7, -7.576),
    ("shelf", -27328.528, 1437.4624, -2.1, -38.14),
];

pub fn reference_start(name: &str) -> Result<(DVec3, f64)> {
    let &(_, x, z, heading, floor) = STARTS
        .iter()
        .find(|s| s.0 == name)
        .context("unknown dive region")?;
    let scale = eo_data::groundscale::scale();
    Ok((DVec3::new(x * scale, floor + 0.18, z * scale), heading))
}

pub fn start(sample: &Sampler, name: &str) -> Result<(DVec3, f64)> {
    let (mut feet, heading) = reference_start(name)?;
    let column = sample(Vec2::new(feet.x as f32, feet.z as f32))
        .filter(|s| s.shore > 0. && s.floor < SEA - 1.6)
        .with_context(|| format!("no swimmable entry at {name}"))?;
    let floor = f64::from(column.floor);
    feet.y = match name {
        "reef" => (floor + 3.3).min(f64::from(SEA) - 1.6),
        "kelp" => (f64::from(SEA) - 7.08).max(floor + 0.18),
        _ => floor + 0.18,
    };
    Ok((feet, heading))
}
/// Restore the measured sounding to wet carpet vertices. Keep the constructed quay
/// tops and blend across the last few metres of the foreshore.
pub fn survey_floor(
    elev: &eo_data::ElevationGrid,
    shelf: &eo_data::shelf::Shelf,
    geo: eo_data::geo::GeoFrame,
    field: &eo_water::field::ShoreField,
    x: f32,
    z: f32,
    original: f32,
) -> f32 {
    if original > SEA + 0.05 {
        return original;
    }
    let (x, z) = (f64::from(x), f64::from(z));
    let shore = field.signed_exact(x, z);
    if shore <= 0. {
        return original;
    }
    let m = &elev.meta;
    let i = ((x - m.origin_x) / m.cell_size).floor() as isize;
    let j = ((z - m.origin_z) / m.cell_size).floor() as isize;
    let survey = if (0..m.width as isize).contains(&i) && (0..m.height as isize).contains(&j) {
        let v = elev.topobathy[j as usize * m.width + i as usize];
        (v != m.nodata as i16).then(|| {
            eo_data::groundscale::lift_by(
                f64::from(v) * 0.01 + eo_data::NAVD88_TO_GAME_Y,
                elev.height_scale,
            ) as f32
        })
    } else {
        None
    };
    let (lat, lon) = geo.lat_lon(x, z);
    let h = survey.filter(|&h| h < SEA).or_else(|| {
        shelf
            .height_msl(lon, lat)
            .map(|v| SEA + v)
            .filter(|&h| h < SEA)
    });
    let u = (shore as f32 / 24.).clamp(0., 1.);
    h.map_or(original, |h| {
        original + (h - original) * u * u * (3. - 2. * u)
    })
}
