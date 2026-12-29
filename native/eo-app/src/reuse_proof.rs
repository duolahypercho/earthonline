//! "A system, not a one car fix": the sedan's profile copied under a new name into a folder of its
//! own, with other numbers. Every shared system follows the file; no line of code names the car.

use eo_agents::catalog::AgentsJs;
use eo_agents::vehicle_rig;
use eo_data::vehicle_profile;
use eo_player::vehicle::profiled;
use glam::Vec3;

#[test]
fn a_copied_profile_is_a_new_car_to_every_shared_system() {
    // Profile registration and the engine selection are both process-wide.
    crate::switch_census::isolated_test("reuse_proof::a_copied_profile_is_a_new_car_to_every_shared_system", check_copy);
}

fn check_copy() {
    let launch = crate::measured::completed(&["--play".into()]).expect("normal play supplies the driving defaults");
    crate::play::parse_full_for_test(&launch).unwrap();
    assert!(eo_player::vehicle::settings::own_drive());
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let original = vehicle_profile::get("sedan").unwrap();
    let text = std::fs::read_to_string(eo_data::native_dir().join(vehicle_profile::DIR).join("sedan.json")).unwrap();
    let mut file: serde_json::Value = serde_json::from_str(&text).unwrap();
    file["body"] = "sedanTwin".into();
    file["driving"]["sound_set"] = "v8".into();
    file["driving"]["record"] = "vehicle/sedan_luxe".into();
    file["driving"]["params"] = serde_json::json!({"power_hp": 420, "curb_lb": 4100});
    file["driving"]["tank_l"] = 80.0.into();
    file["points"] = serde_json::json!({"eye": [0.35, 1.2, -0.3], "grip_clock": [2.0, 10.0], "seats": {"RL": [0.4, 0.5, -0.9]}});
    file["openings"] = serde_json::json!({"FL": {"angle_deg": 80.0, "handle": [0.9, 0.9, 0.0]}});
    let dir = std::env::temp_dir().join(format!("eo-reuse-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("sedanTwin.json"), file.to_string()).unwrap();
    vehicle_profile::add_dir(dir.clone());

    // the same model file stands for the new body's geometry
    let mut js = AgentsJs::load_fleet(true).unwrap();
    js.apply_studio_cars().unwrap();
    js.apply_fleet_v5().unwrap();
    let glb = eo_agents::catalog::read_verified(&root, &js.vehicles["sedan"].lods[0].asset()).unwrap();
    let (was, is) = (vehicle_rig::read("sedan", &glb).unwrap(), vehicle_rig::read("sedanTwin", &glb).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(is.passes(), "{}", is.report());

    // camera: the eye the driver's view takes (drive_eye.rs takes a profile's own point)
    assert_eq!(is.points.eye, Some(Vec3::new(0.35, 1.2, -0.3)));
    assert_ne!(was.points.eye, is.points.eye);
    // seats
    assert_eq!(is.points.seats["RL"], Vec3::new(0.4, 0.5, -0.9));
    assert_eq!(is.points.seats["FL"], was.points.seats["FL"], "what the file leaves out is the model's");
    // hands on the wheel (wheel_grip.rs)
    let (a, b) = (was.points.grips.unwrap(), is.points.grips.unwrap());
    assert!(a[0].distance(b[0]) > 0.04 && a[1].distance(b[1]) > 0.04, "{a:?} {b:?}");
    // openings (occupants/openings.rs, boarding.rs)
    assert!((is.openings["FL"].hinge.unwrap().1.abs() - 80_f32.to_radians()).abs() < 1e-5);
    assert_eq!(is.openings["FL"].handle, Some(Vec3::new(0.9, 0.9, 0.0)));
    assert_eq!(is.openings.len(), was.openings.len());
    // lamps and dials come from the model's nodes and materials
    assert_eq!(is.lamps.len(), was.lamps.len());
    assert_eq!(is.points.dials, was.points.dials);
    assert_eq!(eo_agents::cockpit::redline_rpm("sedanTwin"), eo_agents::cockpit::redline_rpm("sedanLuxe"), "the dial's red line is the record's");
    // sound (audio.rs takes the profile's set)
    assert_eq!(vehicle_profile::get("sedanTwin").unwrap().driving.sound_set.as_deref(), Some("v8"));
    assert_ne!(eo_audio::car::sound_set(Some("v8")), eo_audio::car::sound_set(original.driving.sound_set.as_deref()));
    // driving
    let (old, new) = (profiled::player_spec("sedan").unwrap(), profiled::player_spec("sedanTwin").unwrap());
    assert!((new.engine_power_w / 745.699872 - 420.0).abs() < 1e-9 && new.engine_power_w > old.engine_power_w);
    assert!(new.mass_kg > old.mass_kg + 200.0);
    assert_eq!(vehicle_profile::get("sedanTwin").unwrap().driving.tank_l, Some(80.0));
    // The optional shared-engine setting changes the stock car. An explicit
    // engine record in a player's file keeps its own curve and dial.
    assert_eq!(new.rated_rpm(), 5550.0);
    eo_player::vehicle::settings::set_own_drive(false);
    assert_eq!(eo_agents::cockpit::redline_rpm("sedanLuxe"), 6000.0);
    assert_eq!(eo_agents::cockpit::redline_rpm("sedanTwin"), 5550.0);
    assert_eq!(profiled::player_spec("sedanTwin").unwrap().rated_rpm(), 5550.0);
}
