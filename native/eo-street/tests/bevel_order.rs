//! Check the same frontage with both paving cache fill orders. The bevel flag
//! is process-wide, so this regression runs in its own test binary.
use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

#[test]
fn beveled_walk_support_is_independent_of_tile_order() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let grid = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    eo_street::mesh::set_edge_bevel(true);
    let mut options = StreetOptions::load().unwrap();
    options.bikeways = true;
    options.tapers = true;
    options.survey_parking = true;
    options.urban_curb_edges = true;
    let terrain = Terrain {
        grid,
        carpet_lift: options.open_ground_lift,
    };
    let street = StreetWorld::build(
        options,
        StreetCity::load_with_park_widths(true).unwrap(),
        terrain,
        BuildingIndex::new(rings),
    );

    // The Dolores frontage corner and three surveyed street tree seats along
    // the same walk. Both the pedestrian surface and the root elevations matter.
    let samples = [
        [-602.97, 1827.79],
        [-602.52, 1818.09],
        [-603.05, 1811.28],
        [-603.67, 1803.18],
    ]
    .map(eo_data::groundscale::plan);
    let (x, z) = eo_street::tile_key(samples[0][0], samples[0][1]);
    let heights = |first| {
        street.refresh_site_openings();
        street.cached_mesh(first);
        street.cached_mesh((x, z));
        samples.map(|[sx, sz]| {
            assert_eq!(
                street.paved_layer_at(sx, sz),
                Some(Layer::Sidewalk),
                "first tile {first:?} at {sx}, {sz}"
            );
            street.paved_at(sx, sz).unwrap()
        })
    };
    let direct = heights((x, z));
    for dx in -1..=1 {
        for dz in -1..=1 {
            assert_eq!(heights((x + dx, z + dz)), direct);
        }
    }
}
