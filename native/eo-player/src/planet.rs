//! Collision island pinned to one committed scene generation. Project the
//! stitched mesh once, then intersect in the same local XZ as the camera.
//! The high resolution ring alone authorizes contact.
use crate::world::{GroundProvider, SurfaceMesh, TILE_SIZE_M, TileKey};
use eo_data::planet::{Bounds, DETAIL_LEVEL, INTERVALS, LocalFrame, Stream};
use glam::DVec3;
use std::collections::HashMap;

type Face = [[f64; 3]; 3];
pub struct PlanetGround {
    pub frame: LocalFrame,
    tiles: HashMap<TileKey, Vec<Face>>,
}

impl PlanetGround {
    pub fn new(stream: &Stream, frame: LocalFrame) -> Self {
        let mut g = Self {
            frame,
            tiles: HashMap::new(),
        };
        for patch in stream
            .patches()
            .values()
            .filter(|p| p.tile.id.level() == DETAIL_LEVEL)
        {
            for y in 0..INTERVALS {
                for x in 0..INTERVALS {
                    let p = |i, j| frame.local(patch.point(i, j));
                    let [a, b, c, d] = [p(x, y), p(x + 1, y), p(x, y + 1), p(x + 1, y + 1)];
                    for tri in [[a, b, c], [b, d, c]] {
                        let [a, b, c] = tri.map(DVec3::from_array);
                        let lo = a.min(b).min(c);
                        let hi = a.max(b).max(c);
                        let min = TileKey::of(lo.x, lo.z);
                        let max = TileKey::of(hi.x, hi.z);
                        for z in min.z..=max.z {
                            for x in min.x..=max.x {
                                g.tiles.entry(TileKey { x, z }).or_default().push(tri);
                            }
                        }
                    }
                }
            }
        }
        g
    }

    pub fn support(&self, x: f64, z: f64) -> Option<f64> {
        for tri in self.tiles.get(&TileKey::of(x, z))? {
            let [a, b, c] = tri.map(DVec3::from_array);
            let (u, v) = (b - a, c - a);
            let (dx, dz) = (x - a.x, z - a.z);
            let det = u.x * v.z - u.z * v.x;
            if det.abs() < 1e-12 {
                continue;
            }
            let s = (dx * v.z - dz * v.x) / det;
            let t = (dz * u.x - dx * u.z) / det;
            if s >= -1e-9 && t >= -1e-9 && s + t <= 1. + 1e-9 {
                return Some(a.y + s * u.y + t * v.y);
            }
        }
        None
    }
}

impl GroundProvider for PlanetGround {
    fn ground_y(&self, x: f64, z: f64) -> f64 {
        // The generic tile cooker also samples the outside row. Never
        // authorize an arrival there. Callers check support before movement.
        self.support(x, z).unwrap_or(-100_000.)
    }

    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        let (x, z) = key.origin();
        // Assign each face to just one tile. Retain complete boundary
        // triangles without cutting a second, slightly different mesh.
        let street = self
            .tiles
            .get(&key)?
            .iter()
            .copied()
            .filter(|tri| {
                let [a, b, c] = tri.map(DVec3::from_array);
                let p = (a + b + c) / 3.;
                (x..x + TILE_SIZE_M).contains(&p.x) && (z..z + TILE_SIZE_M).contains(&p.z)
            })
            .collect();
        Some(SurfaceMesh {
            street,
            ..Default::default()
        })
    }
}

#[test]
fn planet_city_collision_pins_its_own_region() {
    use crate::world_ground::{PlanetDem, RegionalDem};
    use eo_data::{DataPaths, ElevationGrid, Frame, geo::GeoFrame, planet::*};
    use std::sync::Arc;
    let paths = DataPaths::discover().unwrap();
    let grid = Arc::new(ElevationGrid::load(&paths).unwrap());
    let terrain = Arc::new(eo_farshore::planet::terrain(&paths, None).unwrap());
    let frame = GeoFrame::new(Frame::sf(), 1., 1.);
    let dem = PlanetDem::city(terrain.clone(), grid.clone(), frame, None).unwrap();
    assert_eq!(dem.sample_game(0., 0.), None);
    let mut view = Stream::globe(TileStore::new(terrain, None)).unwrap();
    for z in [grid.max_z() + 1., grid.max_z() + 400., grid.max_z() + 1.] {
        let (lat, lon) = frame.lat_lon(0., z);
        let p = GeoPos::new(lat, lon, 0.).unwrap();
        view.pump(p, CellId::at(p, DETAIL_LEVEL).unwrap(), 1280)
            .unwrap();
        let y = dem.sample_game(0., z).unwrap();
        let visible =
            view.detail_surface(p).unwrap().geodetic().unwrap().height() + eo_data::SEA_LEVEL_Y;
        assert!((y - visible).abs() < 0.001);
    }
}

use crate::{
    character::Character,
    solids::MeshSolids,
    tuning,
    world::{BuildingSet, BuiltTile, CollisionWorld, TileFeed, cook_tile, layer},
};
use eo_data::planet::{CellId, GeoPos};
use std::sync::Arc;

/// One stationary collision island. Its only input is the same cut as
/// the draw. Fetch is synchronous on the existing planetary cook worker.
struct StaticTiles {
    ground: Arc<PlanetGround>,
    buildings: Arc<BuildingSet>,
}

impl TileFeed for StaticTiles {
    fn fetch(&self, key: TileKey, _center: (f64, f64)) -> Option<BuiltTile> {
        Some(cook_tile(key, self.ground.as_ref(), &self.buildings))
    }
}

pub struct WalkIsland {
    pub ground: Arc<PlanetGround>,
    pub world: CollisionWorld,
    pub owner: CellId,
}

// Extend the original load radius only along reachable chains of published
// supports. Seed from the owner disk, then flood overlapping horizontal
// capsule footprints, allowing one fixed stride between contacts. Reuse the
// input as the queue. The worker supplies at most 32 admitted bounds.
fn support_reach(radius: f64, mut supports: Vec<Bounds>) -> f64 {
    let r = tuning::capsule::RADIUS_M + tuning::capsule::CONTROLLER_OFFSET_M;
    let step = tuning::speed::RUN_MPS * tuning::FIXED_STEP_S;
    let mut end = 0;
    for i in 0..supports.len() {
        let b = supports[i];
        let near = |k: usize| (b.min[k].max(-b.max[k]) - r).max(0.);
        if near(0).hypot(near(2)) <= radius + step {
            supports.swap(i, end);
            end += 1;
        }
    }
    let mut reach = radius;
    let mut at = 0;
    while at < end {
        let a = supports[at];
        at += 1;
        let far = |k: usize| a.min[k].abs().max(a.max[k].abs()) + r;
        reach = reach.max(far(0).hypot(far(2)));
        for i in end..supports.len() {
            let b = supports[i];
            let gap = |k: usize| {
                ((a.min[k] - b.max[k]).max(b.min[k] - a.max[k]) - 2. * r).max(0.)
            };
            if gap(0).hypot(gap(2)) <= step {
                supports.swap(i, end);
                end += 1;
            }
        }
    }
    reach
}

impl WalkIsland {
    pub fn cook(ground: Arc<PlanetGround>, owner: CellId, solids: MeshSolids) -> Self {
        Self::cook_with_support(ground, owner, solids, Vec::new())
    }

    pub fn cook_with_support(
        ground: Arc<PlanetGround>,
        owner: CellId,
        solids: MeshSolids,
        supports: Vec<Bounds>,
    ) -> Self {
        assert_eq!(owner.level(), DETAIL_LEVEL);
        let buildings = Arc::new(BuildingSet::empty().with_solids(vec![Arc::new(solids)]));
        let feed = Arc::new(StaticTiles {
            ground: ground.clone(),
            buildings: buildings.clone(),
        });
        let mut world = CollisionWorld::fed(ground.clone(), buildings, feed);
        // All possible positions in this owner and room to sweep the capsule
        // through the boundary before the adjacent cut becomes current.
        let radius = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
            .into_iter()
            .map(|uv| {
                let [x, _, z] = ground.frame.local(owner.point(uv).ecef());
                x.hypot(z)
            })
            .fold(0.0, f64::max);
        let reach = support_reach(radius, supports);
        world.load_blocking(DVec3::ZERO, reach + 2. * tuning::capsule::RADIUS_M);
        Self {
            ground,
            world,
            owner,
        }
    }

    /// The pilot has no ocean swimming away from the city. Reject contact
    /// with the still-sea proxy, even at the edge of a land cell.
    fn dry(&self, x: f64, z: f64) -> Option<f64> {
        let y = self.ground.support(x, z)?;
        (self.ground.frame.world([x, y, z]).geodetic()?.height() > 0.01).then_some(y)
    }

    pub fn land(&self, p: GeoPos) -> Option<Walker> {
        let [x, _, z] = self.ground.frame.local(p.ecef());
        let y = self.dry(x, z)?;
        // Pick the first walkable roof or ground, never spawn inside an
        // attached building. The ordinary controller owns later contacts.
        let hit = self.world.raycast(
            DVec3::new(x, y + 3000., z),
            -DVec3::Y,
            3010.,
            layer::WORLD | layer::STREET,
            None,
        )?;
        if hit.normal.y < tuning::capsule::MAX_SLOPE_DEGREES.to_radians().cos()
            || hit.point.y < y - 0.05
        {
            return None;
        }
        // Rapier reports a float contact. Keep exact double precision for
        // the ground datum when the contact is the patch itself.
        let feet = if (hit.point.y - y).abs() < 0.002 {
            DVec3::new(x, y, z)
        } else {
            hit.point
        };
        let mut body = Character::new(feet);
        body.grounded = true;
        Some(Walker {
            body,
            frame: self.ground.frame,
        })
    }
}

/// A first-person controller. No accumulator, physics clock or world offset.
/// The caller supplies one stride for each already-completed game tick.
pub struct Walker {
    pub body: Character,
    frame: LocalFrame,
}

impl Walker {
    pub const EYE_M: f64 = 1.7;

    pub fn eye(&self) -> DVec3 {
        self.body.feet() + DVec3::Y * Self::EYE_M
    }

    pub fn position(&self) -> GeoPos {
        self.frame
            .world(self.body.feet().to_array())
            .geodetic()
            .unwrap()
    }

    /// Bounds of the live capsule after rebasing onto this tangent. Include
    /// the same controller skin above and below the segment as at its sides.
    pub fn clearance_in(&self, frame: LocalFrame) -> eo_data::planet::Bounds {
        let [x, y, z] = frame.local(self.frame.world(self.body.feet().to_array()));
        let skin = tuning::capsule::CONTROLLER_OFFSET_M;
        let radius = tuning::capsule::RADIUS_M + skin;
        eo_data::planet::Bounds {
            min: [x - radius, y, z - radius],
            max: [x + radius, y + 2. * (self.body.half_extent_y() + skin), z + radius],
        }
    }

    /// Grounded contact can persist slightly below the skin, including
    /// a rounded sole on the edge of a slat. Match Character::support_contact.
    pub fn contact_bounds_in(&self, frame: LocalFrame) -> eo_data::planet::Bounds {
        let mut bounds = self.clearance_in(frame);
        if self.body.grounded {
            bounds.min[1] -= tuning::capsule::CONTROLLER_OFFSET_M
                + tuning::kerb::GROUND_CONTACT_TOLERANCE_M;
        }
        bounds
    }

    pub fn rebase(&mut self, island: &WalkIsland) -> bool {
        let next = island.ground.frame;
        let [x, y, z] = next.local(self.frame.world(self.body.feet().to_array()));
        if island.dry(x, z).is_none() {
            return false;
        }
        let mut state = self.body.state();
        state.support_velocity = self.frame.rotate_into(next, state.support_velocity);
        state.position = [
            x,
            y + self.body.half_extent_y() + tuning::capsule::CONTROLLER_OFFSET_M,
            z,
        ];
        self.body.set_state(&state);
        self.frame = next;
        true
    }

    pub fn step(&mut self, island: &WalkIsland, yaw: f64, input: &crate::StepInput) {
        let (s, c) = yaw.sin_cos();
        let (right, forward) = (input.move_x, input.move_y);
        let speed = if input.sprint {
            tuning::speed::RUN_MPS
        } else {
            tuning::speed::WALK_MPS
        };
        let stride = speed * tuning::FIXED_STEP_S / right.hypot(forward).max(1.);
        let dx = (right * c + forward * s) * stride;
        let dz = (right * s - forward * c) * stride;
        let feet = self.body.feet();
        let dry = island.dry(feet.x + dx, feet.z + dz).is_some();
        self.body.jump_step(input.jump, tuning::speed::JUMP_MPS);
        let (dx, dz) = if dry { (dx, dz) } else { (0., 0.) };
        self.body.step(&island.world, dx, dz, true);
    }
}

#[test]
fn planet_walk_reaches_connected_supports_without_loading_isolated_rows() {
    let seat = |x: f64| Bounds { min: [x - 0.96, 0., -0.2], max: [x + 0.96, 0.9, 0.2] };
    let radius = 124.;
    // A reverse-ordered chain crosses the 128 m collision tile boundary.
    let row = [130.3, 128.2, 126.1, 124.].map(seat);
    let mut seats = row.to_vec();
    seats.extend([133.3, 135.4, 300.].map(seat));
    let reach = support_reach(radius, seats);
    assert!(reach > 131.6 && reach < 131.7, "{reach}");
    assert_eq!(support_reach(radius, row.to_vec()), reach);
    assert_eq!(support_reach(radius, vec![seat(130.)]), radius);
}

#[test]
fn planet_walk_preserves_a_jump_across_a_leaf() {
    use eo_data::{DataPaths, planet::*};
    let paths = DataPaths::discover().unwrap();
    let mut stream = Stream::new(
        TileStore::new(eo_farshore::planet::terrain(&paths, None).unwrap(), None),
        640,
    )
    .unwrap();
    let id = CellId::at(GeoPos::new(27.35, 86.925, 0.).unwrap(), DETAIL_LEVEL).unwrap();
    let frame = id.frame();
    let edge = DVec3::from_array(frame.local(id.point([1., 0.5]).ecef()));
    let dir = DVec3::new(edge.x, 0., edge.z).normalize();
    let start = frame
        .world((edge - dir * 0.45).to_array())
        .geodetic()
        .unwrap();
    assert_eq!(CellId::at(start, DETAIL_LEVEL), Some(id));
    let mut make = |p: GeoPos| {
        let owner = CellId::at(p, DETAIL_LEVEL).unwrap();
        stream.pump(p, owner, 640).unwrap();
        let g = PlanetGround::new(&stream, owner.frame());
        WalkIsland::cook(Arc::new(g), owner, MeshSolids::new())
    };
    let mut island = make(start);
    let mut walker = island.land(start).unwrap();
    let start = walker.position(); // actual contact above the ellipsoid
    let mut yaw = dir.x.atan2(-dir.z);
    let mut crossed = false;
    for step in 0..90 {
        walker.step(
            &island,
            yaw,
            &crate::StepInput {
                move_y: 1.,
                jump: step == 10,
                ..Default::default()
            },
        );
        let p = walker.position();
        if CellId::at(p, DETAIL_LEVEL) != Some(island.owner) {
            let next = make(p);
            assert!(!crossed);
            let speed = walker.body.vertical_velocity;
            assert!(!walker.body.grounded, "rebase should be in flight");
            let [x, _, z] = walker
                .frame
                .rotate_into(next.ground.frame, [yaw.sin(), 0., -yaw.cos()]);
            yaw = x.atan2(-z);
            let bounds = walker.clearance_in(next.ground.frame);
            assert!(walker.rebase(&next));
            let feet = walker.body.feet();
            let radius = tuning::capsule::RADIUS_M + tuning::capsule::CONTROLLER_OFFSET_M;
            let half = walker.body.half_extent_y() + tuning::capsule::CONTROLLER_OFFSET_M;
            let span = DVec3::new(radius, half, radius);
            assert!(DVec3::from_array(bounds.min).distance(feet + DVec3::Y * half - span) < 1e-6);
            assert!(DVec3::from_array(bounds.max).distance(feet + DVec3::Y * half + span) < 1e-6);
            assert_eq!(walker.body.vertical_velocity, speed);
            assert!(walker.position().ecef().distance(p.ecef()) < 1e-5);
            island = next;
            crossed = true;
        }
    }
    assert!(crossed && walker.body.grounded);
    let distance = walker.position().ecef().distance(start.ecef());
    eprintln!("planet walk 90 fixed ticks, {distance:.3} m, one airborne rebase");
    assert!((2.2..2.6).contains(&distance));
}
