use eo_agents::catalog::{AgentsJs, read_verified};
use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_agents::vehicles::{LampColours, cook_body_opts};
use eo_agents::{
    M_BRAKE, M_DRL, M_HEAD, M_INDICATOR, M_PAINT, M_REVERSE, M_TAIL, PART_DRIVER_DOOR,
};

const IDS: [&str; 5] = ["compactHatch", "compactHatchSport", "coupe", "sedanLuxe", "sedanSport"];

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
    assert_eq!(prov["outputs"].as_object().unwrap().len(), IDS.len() * 3);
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
            let mut rear = [0; 2];
            let mut high_stop = false;
            for v in &car.vertices {
                let part = (v.tag >> 16) & 255;
                let m = (v.tag & 65535) as usize;
                let channels = car.materials[m].flags;
                flags |= channels;
                let [x, y, z] = v.pos;
                if z < -1.7 && x.abs() > 0.25 {
                    rear[usize::from(x > 0.)] |= channels;
                }
                high_stop |= z < -1.4 && y > 1.3 && x.abs() < 0.2 && channels & M_BRAKE != 0;
                if car.material_names[m] == "VehicleTyre" {
                    assert!((1..=4).contains(&part), "{id} tyre not on rotating node");
                    spin[(part - 1) as usize] = true;
                }
                panel |= part == PART_DRIVER_DOOR && car.materials[m].flags & M_PAINT != 0;
            }
            assert!(panel && spin.into_iter().all(|s| s), "{id} level {k}");
            if id == "compactHatch" {
                // The game's 16-bit UVs must still span an area after packing.
                // Licence plates get their own procedural projection at load time.
                for tri in car.opaque.chunks_exact(3).chain(car.glass.chunks_exact(3)) {
                    let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| &car.vertices[i as usize]);
                    if car.material_names[(a.tag & 65535) as usize] == "VehiclePlate" {
                        continue;
                    }
                    let [[u, v], [s, t], [x, y]] = [a, b, c].map(|p| p.uv.map(i64::from));
                    assert_ne!((s - u) * (y - v), (t - v) * (x - u), "{id} level {k} flat UV");
                }
                // Front or mirror indicators alone must not satisfy the rear lamp contract.
                let required = M_TAIL | M_BRAKE | M_INDICATOR | M_REVERSE;
                for side in rear {
                    assert_eq!(side & required, required, "{id} level {k} rear lamps");
                }
                assert!(high_stop, "{id} level {k} high brake lamp");
            }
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
