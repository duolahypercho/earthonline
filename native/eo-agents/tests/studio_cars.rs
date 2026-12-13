use eo_agents::catalog::{AgentsJs, read_verified};
use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_agents::vehicles::{LampColours, cook_body_opts};
use eo_agents::{
    M_BRAKE, M_DRL, M_HEAD, M_INDICATOR, M_PAINT, M_REVERSE, M_TAIL, PART_DRIVER_DOOR,
};

const IDS: [&str; 4] = ["compactHatchSport", "coupe", "sedanLuxe", "sedanSport"];

#[test]
fn studio_cars_cook_with_their_rigs_and_light_channels() {
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let manifest = root.join("public/assets/vehicles/studio-cars/studio-cars.provenance.json");
    let prov: serde_json::Value =
        serde_json::from_slice(&std::fs::read(manifest).unwrap()).unwrap();
    for (script, hash) in prov["recipeSha256"].as_object().unwrap() {
        assert_eq!(
            eo_assets::glb::sha256_hex(&std::fs::read(root.join(script)).unwrap()),
            hash.as_str().unwrap()
        );
    }
    let old = AgentsJs::load_fleet(true).unwrap();
    let mut current = AgentsJs::load_fleet(true).unwrap();
    current.apply_studio_cars().unwrap();
    let lamps = LampColours::from_js(&current);
    assert_eq!(prov["outputs"].as_object().unwrap().len(), 12);
    for (id, body) in &current.vehicles {
        let previous = &old.vehicles[id];
        if !IDS.contains(&id.as_str()) {
            assert_eq!(format!("{:?}", body.lods), format!("{:?}", previous.lods));
            continue;
        }
        let base = read_verified(&root, &previous.lods[0].asset()).unwrap();
        let original = cook_body_opts(&base, &lamps, true, true).unwrap();
        assert_eq!(body.lods.len(), 3);
        for (k, lod) in body.lods.iter().enumerate() {
            assert_eq!(
                lod.url,
                format!("/assets/vehicles/studio-cars/{id}-lod{k}.glb")
            );
            let receipt = &prov["outputs"][&lod.url];
            assert_eq!(receipt["sha256"], lod.sha256);
            assert_eq!(receipt["bytes"], lod.bytes);
            let glb = read_verified(&root, &lod.asset()).unwrap();
            let car = cook_body_opts(&glb, &lamps, true, true).unwrap();
            assert_eq!(receipt["triangles"], car.triangles);
            assert!(car.triangles <= [147_000, 22_000, 6_000][k]);
            assert!(
                car.min[1].abs() < 0.02,
                "{id} level {k} ground {:?}",
                car.min
            );
            for (a, b) in car.pivots.iter().zip(&original.pivots) {
                for (x, y) in a.unwrap().into_iter().zip(b.unwrap()) {
                    assert!((x - y).abs() < 0.005, "{id} wheel pivot");
                }
            }
            let door = car.driver_door.unwrap();
            assert!(
                door.pivot_and_angle[0] > 0.5
                    && car.passenger_door.unwrap().pivot_and_angle[0] < -0.5
            );
            assert!(door.axis[1] < 0.0 && door.pivot_and_angle[3] > 0.);
            assert_eq!(door.axis[0] > 0.8, id == "coupe", "only the coupe lifts");
            assert!(car.driver_seat.unwrap()[0] > 0. && car.passenger_seat.unwrap()[0] < 0.);
            assert!(
                car.driver_handle.is_some() && car.steering_wheel.is_some(),
                "{id} level {k} cabin"
            );
            let mut flags = 0;
            let mut spin = [false; 4];
            let mut panel = false;
            for v in &car.vertices {
                let part = (v.tag >> 16) & 255;
                let m = (v.tag & 65535) as usize;
                flags |= car.materials[m].flags;
                if car.material_names[m] == "VehicleTyre" {
                    assert!((1..=4).contains(&part), "{id} tyre not on rotating node");
                    spin[(part - 1) as usize] = true;
                }
                panel |= part == PART_DRIVER_DOOR && car.materials[m].flags & M_PAINT != 0;
            }
            assert!(panel && spin.into_iter().all(|s| s), "{id} level {k}");
            for flag in [M_HEAD, M_TAIL, M_DRL, M_REVERSE, M_BRAKE, M_INDICATOR] {
                assert_ne!(flags & flag, 0, "{id} level {k} flag {flag}");
            }
        }
    }
}

#[test]
fn studio_cars_are_drawn_by_the_vehicle_library() {
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let opts = CookOptions {
        fleet_v4: true,
        studio_cars: true,
        car_materials: true,
        car_panels: true,
        far_body: true,
        ..Default::default()
    };
    let lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).unwrap();
    let prov: serde_json::Value = serde_json::from_str(include_str!(
        "../../../public/assets/vehicles/studio-cars/studio-cars.provenance.json"
    ))
    .unwrap();
    for id in IDS {
        let model = &lib.models[lib.model(id).unwrap() as usize];
        for (k, mesh) in model.meshes[..3].iter().enumerate() {
            let url = format!("/assets/vehicles/studio-cars/{id}-lod{k}.glb");
            assert_eq!(
                prov["outputs"][url]["triangles"],
                lib.triangles(*mesh),
                "{id} level {k}"
            );
        }
    }
}
