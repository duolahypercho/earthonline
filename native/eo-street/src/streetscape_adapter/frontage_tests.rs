use super::*;
use crate::{BuildingIndex, StreetCity, StreetOptions, SurfaceTile, Terrain, tile_key};
use eo_data::{City, DataPaths, ElevationGrid};
use eo_streetscape::geom2d::{add, normalize, right_normal, scale, sub};

#[test]
fn surveyed_sacramento_frontage_has_no_gaps() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let mut streets = StreetCity::load().unwrap();
    let road = streets
        .segments
        .iter()
        .find(|s| s.key.as_deref() == Some("sf-street-224199018:0[0,1043]"))
        .unwrap();
    let [a, b] = [road.points[0], road.points[1]];
    let forward = normalize(sub(b, a));
    let out = right_normal(forward);
    let back = add(
        a,
        scale(out, road.width * 0.5 + road.sidewalk_left.unwrap()),
    );
    let point = |s: f64, d: f64| add(add(back, scale(forward, s)), scale(out, d));
    let key = tile_key(back[0], back[1]);
    let nearby = |x: f64, z: f64| {
        let (tx, tz) = tile_key(x, z);
        (key.0 - tx).abs() <= 2 && (key.1 - tz).abs() <= 2
    };
    streets
        .segments
        .retain(|s| s.points.iter().any(|p| nearby(p[0], p[1])));
    let rings = city
        .buildings
        .iter()
        .filter(|b| b.ring.iter().any(|p| nearby(p[0] as f64, p[1] as f64)))
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let mut o = StreetOptions::parse(crate::options::OPTIONS_JSON).unwrap();
    o.streetscape = true;
    o.real_paving = true;
    o.surveyed_frontages = true;
    o.pavement_repairs = true;
    let terrain = Terrain {
        grid: Arc::new(ElevationGrid::load(&paths).unwrap()),
        carpet_lift: o.open_ground_lift,
    };
    let world = StreetWorld::build(o, streets, terrain, BuildingIndex::new(rings));
    let frontage_limit = world.o.frontage_reach + world.o.frontage_past_line;
    let surfaces = [key, tile_key(b[0], b[1])].map(|k| {
        let mesh = world.cached_mesh(k);
        (k, SurfaceTile::build(&[&mesh], k))
    });
    // Two recessed buildings straddle an open lot. Where a facade is
    // present, test from the mapped sidewalk back to the wall. Select the
    // owning tile for each sample, including those across a tile seam.
    let mut facades = std::collections::BTreeSet::new();
    for station in 34..92 {
        let p = point(station as f64, 0.0);
        let Some(hit) = world.buildings.ray_wall(p, out, frontage_limit) else {
            continue;
        };
        facades.insert(hit.building);
        for sample in 1..12 {
            let [x, z] = point(station as f64, hit.t * sample as f64 / 12.0);
            let (_, surface) = surfaces.iter().find(|(k, _)| *k == tile_key(x, z)).unwrap();
            assert!(
                surface
                    .hits_at(x, z)
                    .any(|(layer, _)| layer == Layer::Sidewalk),
                "missing sidewalk at station {station}, sample {sample} of 12"
            );
        }
    }
    assert_eq!(facades.len(), 2);

    // Camera from the Sacramento Street capture. Both pixels previously
    // saw through the ground at the ends of the open lot's graded verge.

    let eye = [1962.533203125_f64, 4.13635778427124, -1833.7591552734375];
    let (sy, cy) = 4.502949237823486_f64.sin_cos();
    let (sp, cp) = 0.05235987901687622_f64.sin_cos();
    let f = 536. / (22f64.to_radians()).tan();
    let project = |[x, y, z]: [f32; 3]| -> [f64; 3] {
        let [x, y, z] = [x as f64 - eye[0], y as f64 - eye[1], z as f64 - eye[2]];
        let r = x * cy + z * sy;
        let u = -x * sy * sp + y * cp + z * cy * sp;
        let d = x * sy * cp + y * sp - z * cy * cp;
        [1280. + f * r / d, 536. - f * u / d, d]
    };

    let ground = world.ground_overlay(key);
    for (x, y) in [(1555., 868.), (1430., 713.)] {
        let covered = ground.indices.chunks_exact(3).any(|tri| {
            let pts = [0, 1, 2].map(|j| project(ground.positions[tri[j] as usize]));
            if pts.iter().any(|p| p[2] <= 0.) {
                return false;
            }
            let turns = [0, 1, 2].map(|j| {
                let [ax, ay, _] = pts[j];
                let [bx, by, _] = pts[(j + 1) % 3];
                (ax - x) * (by - y) - (ay - y) * (bx - x)
            });
            turns.iter().all(|v| *v > 0.) || turns.iter().all(|v| *v < 0.)
        });
        assert!(covered, "open ground at capture pixel {x} {y}");
    }
}
