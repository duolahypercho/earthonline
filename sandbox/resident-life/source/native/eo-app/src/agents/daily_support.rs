//! Positive sidewalk evidence for scheduled trips. The ordinary pedestrian
//! map also permits some unclassified ground; keep that policy independent.

use eo_agents::feed::Ground;
use eo_sim::navigation::WalkMap;
use eo_sim::life::{LifeSim, park_walk::Surface};
use eo_street::{Layer, StreetWorld};
use std::sync::Arc;

/// Reject stacked or raised surfaces when the body would stand on a
/// different floor. Match the native vehicle contact tolerance.
const CONTACT_M: f64 = 0.015;

fn supported(layer: Option<Layer>, hard: Option<f64>, walker: f64) -> bool {
    matches!(layer, Some(Layer::Sidewalk | Layer::Ramp))
        && hard.is_some_and(|h| h.is_finite() && (h - walker).abs() <= CONTACT_M)
}

/// Use the same near street as the walker height callback. Call only on
/// the opt-in path, before sharing the map with the simulation.
pub(crate) fn attach(ground: &Ground, map: &mut WalkMap) {
    let Ground::Street(street) = ground else { return };
    if map.sidewalk.is_some() { return; }
    let street = Arc::clone(street);
    map.sidewalk = Some(Arc::new(move |[x, z]| {
        if !x.is_finite() || !z.is_finite() || street.buildings.contains(x, z) {
            return false;
        }
        let layer = street.paved_layer_at(x, z);
        if !matches!(layer, Some(Layer::Sidewalk | Layer::Ramp)) { return false; }
        supported(layer, street.paved_hard_at(x, z), street.walker_surface_at(x, z))
    }));
}

fn parking_height(sample: Option<(Layer, f64)>, road: bool) -> Option<f64> {
    let (layer, y) = sample?;
    let valid = layer == Layer::Carriageway
        || (!road && matches!(layer, Layer::Sidewalk | Layer::Ramp | Layer::CurbTop));
    (valid && y.is_finite()).then_some(y)
}

/// The parking controller owns the short strip beside each individual bay.
/// Only its pedestrian connection may sample that strip. Neither probe can
/// cook a tile, substitute terrain or resolve a stacked deck by guessing.
pub(super) fn parking_surfaces(street: &Arc<StreetWorld>) -> (Surface, Surface) {
    let probe = |road| -> Surface {
        let street = Arc::clone(street);
        Arc::new(move |[x, z]| {
            if !x.is_finite() || !z.is_finite() || street.buildings.contains(x, z) {
                return None;
            }
            parking_height(street.cached_paving_sample(x, z), road)
        })
    };
    (probe(false), probe(true))
}

/// Warm a small number of real tiles on the background builder. A missing
/// or evicted tile still fails the live query. Never warm an entire route.
pub(super) fn warm_parking(street: &StreetWorld, life: &LifeSim, ids: &[u32]) {
    const LIMIT: usize = 16;
    let mut tiles = eo_street::WarmTiles::default();
    let mut add = |[x, z]: [f64; 2]| {
        if x.is_finite() && z.is_finite() && tiles.surfaces.len() < LIMIT {
            let key = eo_street::tile_key(x, z);
            if !tiles.surfaces.contains(&key) { tiles.surfaces.push(key); }
        }
    };
    for &id in ids {
        let Some(c) = life.citizens.iter().find(|c| c.id == id) else { continue };
        let Some(car) = &c.owned_car else { continue };
        add(car.pos);
        for place in [c.home_place, c.work_place] {
            let Some(p) = life.places.get(place) else { continue };
            add(p.door.pos);
            if let Some(stall) = life.stalls.find_nearest_free(p.door.pos, 180., car.len)
                .and_then(|id| life.stalls.get(id))
            {
                add(stall.pos);
            }
        }
    }
    if !tiles.surfaces.is_empty() {
        street.warm_tiles(&tiles, 1);
    }
}

/// Rebind just the public supermarket unit. A multi-use building has a
/// frontage anchor shared by several units, while the loaded walkable shop
/// has its own sliding door. Never move the other units or mutate city data.
pub(crate) fn market_address(
    catalog: &eo_data::places::PlaceIndex,
    layout: &eo_sim::venues::VenueLayout,
) -> anyhow::Result<eo_data::places::PlaceIndex> {
    use anyhow::{Context, ensure};
    use eo_data::places::{DoorAnchor, PlaceIndex, PlaceKind};
    use eo_sim::venues::{BAY_MARKET_BUILDING_ID, VenueKind};
    ensure!(layout.building_id == BAY_MARKET_BUILDING_ID
        && layout.kind == VenueKind::Supermarket, "wrong market site");
    let mut matching = catalog.by_building(BAY_MARKET_BUILDING_ID).iter()
        .filter_map(|&id| catalog.get(id))
        .filter(|p| p.kind == PlaceKind::Supermarket);
    let unit = matching.next().context("no matching supermarket address")?;
    ensure!(matching.next().is_none(), "ambiguous supermarket address");
    let normal = layout.door_normal;
    let pos = [layout.door_center[0], layout.door_center[2]];
    let delta = [unit.door.pos[0] - pos[0], unit.door.pos[1] - pos[1]];
    let depth = delta[0]*normal[0] + delta[1]*normal[1];
    let along = delta[0]*normal[1] - delta[1]*normal[0];
    let dot = unit.door.normal[0]*normal[0] + unit.door.normal[1]*normal[1];
    // The entrance runs along the 24 m front of the loaded authored market.
    // Its glass center is at local x=12. Reject a different building face.
    ensure!((normal[0].hypot(normal[1])-1.).abs() < 1e-5
        && dot > 0.98 && depth.abs() <= 0.30 && along.abs() <= 12.30,
        "market catalog on another frontage (along {along:.3} m, depth {depth:.3} m, normal dot {dot:.3})");
    let mut all = catalog.all().to_vec();
    let index = unit.id as usize;
    ensure!(all.get(index).is_some_and(|p|p.id==unit.id), "unstable place index");
    all[index].door = DoorAnchor { pos, normal };
    // Rebuild the spatial cells once, in original ID order. The simulation
    // and its walk map must receive the same immutable catalog instance.
    Ok(PlaceIndex::from_places(all))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_sidewalks_and_ramps_on_the_contact_floor_qualify() {
        for layer in [Layer::Sidewalk, Layer::Ramp] {
            assert!(supported(Some(layer), Some(3.0), 3.0));
            assert!(!supported(Some(layer), None, 3.0));
            assert!(!supported(Some(layer), Some(f64::NAN), 3.0));
            assert!(!supported(Some(layer), Some(3.0), f64::INFINITY));
            assert!(!supported(Some(layer), Some(3.0), 3.1));
        }
        for layer in [Layer::Carriageway, Layer::CurbFace, Layer::CurbTop,
            Layer::Verge, Layer::Marking, Layer::Ground]
        {
            assert!(!supported(Some(layer), Some(3.0), 3.0));
        }
        assert!(!supported(None, Some(3.0), 3.0));
    }

    #[test]
    fn parking_keeps_the_driver_strip_distinct_from_the_chassis() {
        for layer in [Layer::Sidewalk, Layer::Ramp, Layer::CurbTop] {
            assert_eq!(parking_height(Some((layer, 3.)), false), Some(3.));
            assert_eq!(parking_height(Some((layer, 3.)), true), None);
        }
        for road in [true, false] {
            assert_eq!(parking_height(Some((Layer::Carriageway, 3.)), road), Some(3.));
            assert_eq!(parking_height(None, road), None);
            assert_eq!(parking_height(Some((Layer::Carriageway, f64::NAN)), road), None);
            for layer in [Layer::CurbFace, Layer::Verge, Layer::Ground, Layer::Marking] {
                assert_eq!(parking_height(Some((layer, 3.)), road), None);
            }
        }
    }

    #[test]
    fn a_flat_or_height_only_scene_keeps_its_original_entrance_policy() {
        let mut map = WalkMap::default();
        let pavement: Arc<dyn Fn([f64; 2]) -> bool + Send + Sync> = Arc::new(|_| true);
        map.pavement = Some(Arc::clone(&pavement));
        map.elevation = Some(Arc::new(|_| 3.0));
        attach(&Ground::Flat, &mut map);
        assert!(map.sidewalk.is_none());
        assert!(Arc::ptr_eq(map.pavement.as_ref().unwrap(), &pavement));
        assert_eq!(map.elevation.unwrap()([0., 0.]), 3.0);
    }
}
