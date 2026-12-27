//! (`--far-car-lights`) The world handed to the far city's lanes (eo-render far_traffic.rs).

use eo_render::far_cars::FarLane;

/// Every far lane of the city. None without the street network.
pub fn lanes(world: &crate::World) -> Vec<FarLane> {
    let Some(street) = &world.street else { return vec![] };
    let out = eo_render::far_traffic::lanes(&eo_render::far_traffic::Roads {
        segments: &street.world.city.segments,
        ground: &|x, z| world.elevation.ground(x, z),
        sea: eo_landmarks::LandmarksJs::get().sea_level_y,
        lift: world.city.meta.street_design.as_ref().and_then(|d| d.road_surface_lift).unwrap_or(0.0),
        deck: &|way, x, z| world.structures.as_ref().and_then(|s| s.deck_surface_at(way, x, z)).map(|d| d.0),
    });
    eprintln!("far-car-lights: {} lanes", out.len());
    out
}
