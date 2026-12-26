//! The driver's hands on every body's own wheel, over the whole steering range, measured on the
//! player's skinned mesh.

use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_agents::{GpuAgent, pose_edit::joint, wheel_grip as wg};
use glam::{Vec3, Vec4};

fn library() -> Option<Library> {
    let source = PeopleSource::from_env();
    if matches!(source, PeopleSource::Off) { return None; }
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut lib = Library::load_opts(&repo, Some(&repo.join("native/cache")), &source,
        CookOptions { vehicle_poses: true, ..Default::default() }).unwrap();
    assert!(lib.install_player_live_rig().unwrap());
    Some(lib)
}

/// The player's finest mesh skinned by `rows`: place and the joint that moves it most.
fn skin(lib: &Library, model: u32, rows: &[[f32; 4]]) -> Vec<(Vec3, usize)> {
    let mesh = &lib.meshes[lib.models[model as usize].meshes[0] as usize];
    let range = mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize;
    lib.indices[range].iter().map(|&i| {
        let v = &lib.vertices[(i64::from(i) + i64::from(mesh.base_vertex)) as usize];
        let p = Vec3::from(v.pos).extend(1.0);
        let mut out = Vec3::ZERO;
        for (j, w) in v.joints.iter().zip(v.weights) {
            let r = |k: usize| Vec4::from(rows[usize::from(*j) * 3 + k]).dot(p);
            out += Vec3::new(r(0), r(1), r(2)) * (f32::from(w) / 255.0);
        }
        let main = (0..4).max_by_key(|&k| v.weights[k]).unwrap();
        (out, usize::from(v.joints[main]))
    }).collect()
}

/// The bodies with real interiors (DRIVE contract).
const NEW_CARS: [&str; 6] = ["sedan", "sedanSport", "sedanLuxe", "wagon", "deliveryVan", "patrolSedan"];

#[test]
fn both_hands_hold_every_wheel_over_the_whole_steering_range() {
    let Some(lib) = library() else { return };
    let rig = lib.player_live_rig.as_ref().unwrap();
    let (mut bodies, mut faults) = (0, Vec::new());
    for (name, &model) in &lib.meta.vehicle_models {
        let Some(wheel) = wg::Wheel::of(&lib, model) else { continue };
        bodies += 1;
        let cabin = &lib.meta.driver_cabins[&model];
        let seat = Vec3::from(cabin.seat);
        for steer in [-0.34_f32, -0.255, -0.17, -0.085, 0.0, 0.085, 0.17, 0.255, 0.34] {
            let car = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, steer, ..Default::default() };
            let mut person = eo_agents::occupants::seated(&lib, &car, lib.meta.player_model, 1.0).unwrap();
            let mut rows = Vec::new();
            assert!(wg::hold(&lib, &car, &mut person, &mut rows), "{name}: nothing held");
            assert_eq!((person.model, person.clip), (rig.model, 3), "the shader hides the head by clip 3");
            let local = wheel.in_space(seat, 1.0);
            let at = |n: &str| {
                let j = joint(n);
                let p = Vec3::from(rig.bind[j]).extend(1.0);
                Vec3::new(Vec4::from(rows[j * 3]).dot(p), Vec4::from(rows[j * 3 + 1]).dot(p), Vec4::from(rows[j * 3 + 2]).dot(p))
            };
            let mesh = skin(&lib, rig.model, &rows);
            let turn = wg::wheel_turn(steer);
            let mut line = format!("{name} steer {steer:+.2}:");
            for (side, s) in [(0, "L"), (1, "R")] {
                let tube = local.grips[side].tube;
                let (centre, _) = local.grip_at(side, turn);
                let base = joint(&format!("Bip01 {s} Hand"));
                // the hand's and fingers' skin against the rim's surface
                let gaps: Vec<f32> = mesh.iter().filter(|v| (base..base + 16).contains(&v.1))
                    .map(|v| local.from_rim(side, v.0) - tube).collect();
                let near = gaps.iter().copied().fold(f32::MAX, f32::min);
                // each part of the hand's own nearest skin: the palm, then thumb and four fingers
                let part: Vec<f32> = std::iter::once(base..base + 1).chain((0..5).map(|f| base + 1 + 3 * f..base + 4 + 3 * f))
                    .map(|r| mesh.iter().filter(|v| r.contains(&v.1)).map(|v| local.from_rim(side, v.0) - tube).fold(f32::MAX, f32::min))
                    .collect();
                if car.steer == 0.0 || std::env::var_os("EO_GRIP_ALL").is_some() {
                    eprintln!("{name} {steer:+.2} {s} palm/thumb/index..little mm: {:?}", part.iter().map(|g| (g * 1000.0).round() as i32).collect::<Vec<_>>());
                }
                for (k, g) in part.iter().enumerate() {
                    // (4 mm, and a tenth for the joints' 1 degree steps; the old fleet keeps the 6 mm above)
                    if NEW_CARS.contains(&name.as_str()) && g.abs() > 0.0041 { faults.push(format!("{name} {steer} {s} part {k}: {:.1} mm", g * 1000.0)); }
                }
                let touching = gaps.iter().filter(|&&g| g < 0.008).count();
                let (shoulder, elbow, wrist) = (at(&format!("Bip01 {s} UpperArm")), at(&format!("Bip01 {s} Forearm")), at(&format!("Bip01 {s} Hand")));
                let knuckle = at(&format!("Bip01 {s} Finger2"));
                let bend = (elbow - shoulder).angle_between(wrist - elbow).to_degrees();
                let wrist_bend = (wrist - elbow).angle_between(knuckle - wrist).to_degrees();
                let grip = wrist.distance(centre);
                line += &format!("  grip r {:.0} mm", local.grips[side].radius * 1000.0);
                line += &format!("  {s} gap {:.0} mm, {touching} touching, wrist {:.0} mm off, elbow {bend:.0}, wrist bend {wrist_bend:.0}, elbow x {:.2} of {:.2}",
                    near * 1000.0, grip * 1000.0, (elbow + seat).x, cabin.max[0]);
                if !(near < 0.006 && near > -0.014) { faults.push(format!("{name} {steer} {s}: skin {:.0} mm from rim", near * 1000.0)); }
                if grip > 0.14 { faults.push(format!("{name} {steer} {s}: wrist {:.0} mm from grip", grip * 1000.0)); }
                if !(5.0..=150.0).contains(&bend) { faults.push(format!("{name} {steer} {s}: elbow {bend:.0}")); }
                if wrist_bend > 80.0 { faults.push(format!("{name} {steer} {s}: wrist bend {wrist_bend:.0}")); }
                if (elbow + seat).x.abs() > cabin.max[0] - 0.05 { faults.push(format!("{name} {steer} {s}: elbow in the door")); }
                if local.from_rim(side, elbow) < tube + 0.04 { faults.push(format!("{name} {steer} {s}: elbow in the wheel")); }
            }
            // the driver's eye (drive_eye.rs): what the shader keeps is clear of the 3.5 cm near plane
            let eye = Vec3::new(0.0, 0.635, -0.02);
            let lens = mesh.iter().map(|v| v.0 - eye).filter(|o| !(o.x * o.x + o.z * o.z < 0.09 && o.y > -0.17))
                .map(Vec3::length).fold(f32::MAX, f32::min);
            line += &format!("  lens {lens:.2} m");
            if lens < 0.1 { faults.push(format!("{name} {steer}: {lens:.3} m from the lens")); }
            eprintln!("{line}");
        }
    }
    // `--hand-over-hand`, the wheel held at each lock and half way: hands on the rim, and no part
    // of an arm up toward the eye (the same test, for the switch is the process's)
    eo_data::drive_next::set("hand-over-hand", true);
    for body in ["sedan", "sedanLuxe", "wagon", "deliveryVan"] {
        let model = lib.meta.vehicle_models[body];
        let wheel = wg::Wheel::of(&lib, model).unwrap().in_space(Vec3::from(lib.meta.driver_cabins[&model].seat), 1.0);
        let mut motion = wg::Motion::default();
        for steer in [0.17_f32, 0.34, 0.0, -0.17, -0.34, 0.0] {
            motion.settle(steer);
            let car = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, steer, ..Default::default() };
            let mut person = eo_agents::occupants::seated(&lib, &car, lib.meta.player_model, 1.0).unwrap();
            let mut rows = Vec::new();
            assert!(wg::hold_moving(&lib, &car, &mut person, &mut rows, &motion));
            let mesh = skin(&lib, rig.model, &rows);
            for (side, s) in [(0, "L"), (1, "R")] {
                let base = joint(&format!("Bip01 {s} Hand"));
                let near = mesh.iter().filter(|v| (base..base + 16).contains(&v.1))
                    .map(|v| wheel.from_rim(side, v.0) - wheel.grips[side].tube).fold(f32::MAX, f32::min);
                if near.abs() > 0.006 { faults.push(format!("{body} long lock {steer} {s}: {:.1} mm from rim", near * 1000.0)); }
            }
            let arm = joint("Bip01 L UpperArm")..=joint("Bip01 R Hand");
            let eye = Vec3::new(0.0, 0.635, -0.12);
            let near = mesh.iter().filter(|v| arm.contains(&v.1)).map(|v| v.0.distance(eye)).fold(f32::MAX, f32::min);
            eprintln!("{body} long lock {steer:+.2}: arm {near:.3} m from the eye");
            if near < 0.15 { faults.push(format!("{body} long lock {steer}: an arm {near:.3} m from the eye")); }
        }
    }
    eo_data::drive_next::set("hand-over-hand", false);
    assert!(bodies >= 5, "{bodies} bodies with a wheel");
    assert!(faults.is_empty(), "{} faults:\n{}", faults.len(), faults.join("\n"));
}
