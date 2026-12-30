use eo_agents::catalog::{AgentsJs, read_verified};
use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_agents::vehicles::{LampColours, cook_body_opts, hide_inner_paint, mend_normals};
use eo_agents::{
    M_BRAKE, M_DRL, M_HEAD, M_INDICATOR, M_PAINT, M_REVERSE, M_TAIL, PART_DRIVER_DOOR,
};

/// The cabin's plain pigments (`automotive/cabin_parts.rs` `PIGMENTS`).
const CABIN: [&str; 8] = [
    "VehicleInterior", "VehicleLeather", "VehicleHeadliner", "VehicleFloor", "VehicleWood", "VehicleSuede", "VehicleBelt", "VehicleSeat",
];

const IDS: [&str; 6] = ["boxTruck", "compactHatch", "compactHatchSport", "coupe", "deliveryVan", "sedanLuxe"];

#[test]
fn studio_cars_keep_the_rear_registration_plate_at_every_level() {
    use eo_agents::automotive::decals;
    use glam::Vec3;
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut fleet = AgentsJs::load_fleet(true).unwrap();
    fleet.apply_studio_cars().unwrap();
    let lamps = LampColours::from_js(&fleet);
    let frames = decals::frames().unwrap();
    for id in IDS {
        let lods = &fleet.vehicles[id].lods;
        let frame = &frames.bodies[&lods[0].url].frames["rear_plate"];
        for lod in lods {
            let bytes = read_verified(&root, &lod.asset()).unwrap();
            for materials in [false, true] {
                let body = cook_body_opts(&bytes, &lamps, materials, materials).unwrap();
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for v in &body.vertices {
                    if v.pos[2] >= 0. || body.material_names[(v.tag & 65535) as usize].split('@').next() != Some("VehiclePlate") {
                        continue;
                    }
                    let d = Vec3::from(v.pos) - Vec3::from(frame.origin);
                    let p = Vec3::from([frame.across, frame.up, frame.normal].map(|axis| d.dot(Vec3::from(axis))));
                    assert!(p.is_finite());
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                let size = hi - lo;
                assert!((size.x - 0.3048).abs() < 0.005 && (size.y - 0.1524).abs() < 0.005,
                    "{} with materials {materials}, rear plate {size:?}", lod.url);
                assert!((lo + hi).truncate().length() < 0.01 && hi.z.abs() < 0.005,
                    "{} registration frame misses plate {lo:?} to {hi:?}", lod.url);
            }
        }
    }
}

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
            for (w, (a, b)) in car.pivots.iter().zip(&original.pivots).enumerate() {
                let mut want = b.unwrap();
                // Owner's exception (2026-12-25): the box truck's front track is measured from
                // its reference pictures, 0.905 m each side where the old body has 0.99.
                if id == "boxTruck" && w < 2 {
                    want[0] = 0.905_f32.copysign(want[0]);
                }
                for (x, y) in a.unwrap().into_iter().zip(want) {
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
fn studio_cars_metro_keeps_the_split_rear_lights_on_both_sides() {
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut fleet = AgentsJs::load_fleet(true).unwrap();
    fleet.apply_studio_cars().unwrap();
    let lamps = LampColours::from_js(&fleet);
    for (level, lod) in fleet.vehicles["compactHatchSport"].lods.iter().enumerate() {
        let bytes = read_verified(&root, &lod.asset()).unwrap();
        let car = cook_body_opts(&bytes, &lamps, true, true).unwrap();
        for side in [-1.0, 1.0] {
            // The hatch seam lies between the inner blade and the quarter hook.
            // Check the drawn triangles, including the reduced distance meshes.
            let mut hatch = 0;
            let mut quarter = 0;
            let mut stop_rows = [false; 3];
            let mut painted_above_hook = false;
            for tri in car.opaque.chunks_exact(3) {
                let verts = [tri[0], tri[1], tri[2]].map(|i| car.vertices[i as usize]);
                let [x, y, z] = std::array::from_fn(|j| verts.iter().map(|v| v.pos[j]).sum::<f32>() / 3.0);
                if x * side <= 0. || z > -1.8 {
                    continue;
                }
                let flags = car.materials[(verts[0].tag & 0xffff) as usize].flags;
                // The short painted section below the pillar can disappear
                // at distance. Probe the rear projection just above the hook.
                if flags & M_PAINT != 0 && !painted_above_hook {
                    let probe = glam::vec2(side * 0.71, 0.996);
                    let [a, b, c] = verts.map(|v| glam::vec2(v.pos[0], v.pos[1]) - probe);
                    let edges = [a.perp_dot(b), b.perp_dot(c), c.perp_dot(a)];
                    painted_above_hook = edges.iter().all(|&e| e > 0.)
                        || edges.iter().all(|&e| e < 0.);
                }
                if !(0.83..0.98).contains(&y) {
                    continue;
                }
                if flags & M_TAIL != 0 {
                    let mat = car.materials[(verts[0].tag & 0xffff) as usize];
                    assert_eq!(mat.layer, eo_agents::vehicles::LAMP_GUIDE_LAYER);
                    // Every guide triangle spans the diffuser's luminous centre.
                    let v = verts.map(|v| v.uv[1]);
                    assert!(v.iter().any(|&y| y < 32768) && v.iter().any(|&y| y > 32768));
                }
                if x.abs() < 0.59 {
                    hatch |= flags;
                    if flags & M_BRAKE != 0 && (0.46..0.55).contains(&x.abs()) {
                        // Three distinct stop rows below the inner running light.
                        for (row, h) in [0.862, 0.875, 0.887].into_iter().enumerate() {
                            stop_rows[row] |= (y - h).abs() < 0.005;
                        }
                    }
                } else {
                    quarter |= flags;
                }
            }
            assert_eq!(hatch & (M_TAIL | M_REVERSE | M_BRAKE), M_TAIL | M_REVERSE | M_BRAKE);
            assert_eq!(quarter & (M_TAIL | M_INDICATOR), M_TAIL | M_INDICATOR);
            assert_eq!(quarter & (M_BRAKE | M_REVERSE), 0);
            assert!(painted_above_hook, "hole above lamp at LOD{level} on side {side}");
            if level == 0 {
                assert_eq!(stop_rows, [true; 3], "stop cells on side {side}");
            }
        }
    }
}

#[test]
fn studio_cars_metro_has_usable_uvs_and_smooth_door_skins() {
    use glam::{Vec2, Vec3};

    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut fleet = AgentsJs::load_fleet(true).unwrap();
    fleet.apply_studio_cars().unwrap();
    for lod in &fleet.vehicles["compactHatchSport"].lods {
        let bytes = read_verified(&root, &lod.asset()).unwrap();
        let glb = gltf::Gltf::from_slice(&bytes).unwrap();
        let mut doors = std::collections::BTreeSet::new();
        for node in glb.nodes() {
            let Some(mesh) = node.mesh() else { continue };
            let name = node.name().unwrap();
            let origin = Vec3::from(node.transform().decomposed().0);
            for part in mesh.primitives() {
                let read = part.reader(|_| glb.blob.as_deref());
                let p: Vec<_> = read.read_positions().unwrap().map(Vec3::from).collect();
                let n: Vec<_> = read.read_normals().unwrap().map(Vec3::from).collect();
                let uv: Vec<_> = read.read_tex_coords(0).unwrap().into_f32().map(Vec2::from).collect();
                let idx: Vec<_> = read.read_indices().unwrap().into_u32().collect();
                assert_eq!(p.len(), uv.len());
                assert_eq!(p.len(), n.len());
                assert!(n.iter().all(|v| v.is_normalized()), "{} {name}", lod.url);
                let door = name.starts_with("Door_") && part.material().name() == Some("VehiclePaint");
                for tri in idx.as_chunks::<3>().0 {
                    let ids = tri.map(|i| i as usize);
                    let [a, b, c] = ids.map(|i| uv[i]);
                    assert!((b - a).perp_dot(c - a).abs() > 1e-9, "{} {name} UV {tri:?}", lod.url);
                    // Sample the exterior between rocker and handle, right up to
                    // the panel cuts. An averaged return tips the highlight by
                    // about 45 degrees here, despite a nearly flat outer face.
                    if door && ids.iter().all(|&i| (0.36..0.75).contains(&(origin.y + p[i].y))) {
                        let [a, b, c] = ids.map(|i| p[i]);
                        let face = (b - a).cross(c - a).normalize_or_zero();
                        if face.x * origin.x.signum() > 0.9 {
                            doors.insert(name);
                            for i in ids {
                                assert!(n[i].dot(face) > 15f32.to_radians().cos(), "{} {name} vertex {i}", lod.url);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(doors.len(), 4, "{} door coverage", lod.url);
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
    let mut fleet = AgentsJs::load_fleet(true).unwrap();
    fleet.apply_studio_cars().unwrap();
    let lamps = LampColours::from_js(&fleet);
    for id in IDS {
        let model = &lib.models[lib.model(id).unwrap() as usize];
        for (k, mesh) in model.meshes[..3].iter().enumerate() {
            let url = format!("/assets/vehicles/studio-cars/{id}-lod{k}.glb");
            assert_eq!(
                prov["outputs"][url]["triangles"],
                lib.triangles(*mesh),
                "{id} level {k}"
            );
            if id == "compactHatchSport" {
                let bytes = read_verified(&root, &fleet.vehicles[id].lods[k].asset()).unwrap();
                let mut src = cook_body_opts(&bytes, &lamps, true, true).unwrap();
                // the two mends the library makes to every body it cooks
                mend_normals(&mut src);
                hide_inner_paint(&mut src);
                let m = &lib.meshes[*mesh as usize];
                let start = m.base_vertex as usize;
                let end = lib.meshes[model.meshes[k + 1] as usize].base_vertex as usize;
                let vertices = &lib.vertices[start..end];
                let mut rows = std::collections::HashMap::new();
                eprintln!("Metro LOD{k}: {} -> {} vertices", src.vertices.len(), vertices.len());
                assert!(vertices.len() < src.vertices.len());
                // Resolve local materials before comparing every corner in draw order.
                for (first, count, original) in [
                    (m.first_index, m.index_count, &src.opaque),
                    (m.glass_first, m.glass_count, &src.glass),
                ] {
                    assert_eq!(count as usize, original.len());
                    let indices = &lib.indices[first as usize..(first + count) as usize];
                    for (&before, &after) in original.iter().zip(indices) {
                        let mut v = src.vertices[before as usize];
                        let actual = vertices[after as usize];
                        let local = (v.tag & 0xffff) as usize;
                        let global = actual.tag & 0xffff;
                        let (mut want, got) = (src.materials[local], lib.materials[global as usize]);
                        let name = &src.material_names[local];
                        // the cabin alone may change: one material becomes seats, carpet and lining
                        // (`cabin_parts::split`), and a coarser level takes the finest one's colours (`keep_colours`)
                        if CABIN.iter().any(|slot| name.starts_with(slot)) {
                            want.base = got.base;
                        } else {
                            assert_eq!(*rows.entry(local).or_insert(global), global, "level {k}: {name} in two rows");
                        }
                        assert_eq!(want, got, "level {k}: {name}");
                        v.tag = (v.tag & !0xffff) | global;
                        assert_eq!(bytemuck::bytes_of(&v), bytemuck::bytes_of(&actual));
                    }
                }
            }
        }
    }
}
