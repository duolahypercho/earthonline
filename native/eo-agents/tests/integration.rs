use std::sync::{Arc, OnceLock};

use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use eo_structures::{StructureOptions, StructureWorld};

pub(crate) struct SharedCity {
    pub streets: Arc<StreetWorld>,
    pub structures: Arc<StructureWorld>,
    pub tunnels: Arc<StructureWorld>,
}

pub(crate) fn shared_city() -> &'static SharedCity {
    static C: OnceLock<SharedCity> = OnceLock::new();
    C.get_or_init(|| {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let o = StreetOptions::load().unwrap();
        let sc = StreetCity::load().unwrap();
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let streets = Arc::new(StreetWorld::from_plan(o, sc, plan, Terrain { grid, carpet_lift: lift }, BuildingIndex::new(rings)));
        let ca = eo_data::CaStandards::load(&paths).unwrap();
        let lm = eo_landmarks::LandmarksJs::get();
        let structures = Arc::new(StructureWorld::build(&streets, &city, &ca, lm, StructureOptions::default()).unwrap());
        let tunnels = Arc::new(StructureWorld::build(&streets, &city, &ca, lm, StructureOptions { tunnels: true }).unwrap());
        SharedCity { streets, structures, tunnels }
    })
}

mod bores;
mod car_decals;
mod car_materials;
mod crowd_bodies;
mod crowd_floors;
mod decks;
mod far_body;
mod fleet_v4;
mod studio_cars;
mod hero_rig;
mod people_motion;
mod street_traffic;
mod vehicle_occupants;
mod wheel_grip;
mod pull_out_hands;
mod train_cab;
