//! Collision island pinned to one committed scene generation. Project the
//! stitched mesh once, then intersect in the same local XZ as the camera.
//! The high resolution ring alone authorizes contact.
use crate::world::{GroundProvider, SurfaceMesh, TILE_SIZE_M, TileKey};
use eo_data::planet::{DETAIL_LEVEL, INTERVALS, LocalFrame, Stream};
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
