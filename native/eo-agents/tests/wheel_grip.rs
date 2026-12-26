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
        CookOptions { vehicle_poses: true, fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true, sf_city_bus: true, ..Default::default() }).unwrap();
    assert!(lib.install_player_live_rig().unwrap());
    // the cars the game draws, not the old fleet's: fleet-v5's sedan has over 300 000 triangles
    let mesh = &lib.meshes[lib.models[lib.meta.vehicle_models["sedan"] as usize].meshes[0] as usize];
    assert!(mesh.index_count > 900_000, "the old sedan: {} triangles", mesh.index_count / 3);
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
                // the hand keeps to its own arc and lets a turning wheel slide through: on the rim, wherever
                let grip = local.from_rim(side, wrist);
                line += &format!("  grip r {:.0} mm", local.grips[side].radius * 1000.0);
                line += &format!("  {s} gap {:.0} mm, {touching} touching, wrist {:.0} mm from the rim, elbow {bend:.0}, wrist bend {wrist_bend:.0}, elbow x {:.2} of {:.2}",
                    near * 1000.0, grip * 1000.0, (elbow + seat).x, cabin.max[0]);
                if !(near < 0.006 && near > -0.014) { faults.push(format!("{name} {steer} {s}: skin {:.0} mm from rim", near * 1000.0)); }
                if grip > 0.14 { faults.push(format!("{name} {steer} {s}: wrist {:.0} mm from the rim", grip * 1000.0)); }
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

/// What the arms of `mesh` (skinned, main joint beside each vertex) do in a 16:9 frame from `eye`
/// (seat space, looking ahead 3 degrees down, vertical field `fov` degrees): the share covered by
/// hands (wrist forward) and by arms, the share of each hand's vertices inside the frame, and how
/// much of the dials at `dials` (seat space) an arm or a hand stands in front of.
struct Seen {
    hands: f32,
    arms: f32,
    in_frame: [f32; 2],
    dials: f32,
}

fn seen(mesh: &[(Vec3, usize)], eye: Vec3, fov: f32, dials: &[Vec3]) -> Seen {
    const W: usize = 320;
    const H: usize = 180;
    let tan = (fov.to_radians() / 2.0).tan();
    let look = glam::Quat::from_rotation_x(-3.0_f32.to_radians());
    let at = |p: Vec3| {
        let d = look * (p - eye);
        (d.z > 0.035).then(|| (Vec3::new((-d.x / (d.z * tan * 16.0 / 9.0) + 1.0) * 0.5 * W as f32, (1.0 - d.y / (d.z * tan)) * 0.5 * H as f32, d.z)))
    };
    let hand = |s: &str| joint(&format!("Bip01 {s} Hand"))..=joint(&format!("Bip01 {s} Hand")) + 15;
    let upper = |j: usize| [joint("Bip01 L UpperArm"), joint("Bip01 L Forearm"), joint("Bip01 R UpperArm"), joint("Bip01 R Forearm")].contains(&j);
    // nearest depth at each pixel, and whether it is a hand's (1) or an arm's (2)
    let mut pixel = vec![(f32::MAX, 0_u8); W * H];
    for t in mesh.chunks_exact(3) {
        let kind = if t.iter().all(|v| hand("L").contains(&v.1) || hand("R").contains(&v.1)) { 1 } else if t.iter().any(|v| upper(v.1)) { 2 } else { continue };
        let (Some(a), Some(b), Some(c)) = (at(t[0].0), at(t[1].0), at(t[2].0)) else { continue };
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-6 {
            continue;
        }
        let edge = |p: Vec3, q: Vec3, x: f32, y: f32| ((q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x)) / area;
        for y in (a.y.min(b.y).min(c.y).max(0.0) as usize)..=(a.y.max(b.y).max(c.y).min(H as f32 - 1.0).max(0.0) as usize) {
            for x in (a.x.min(b.x).min(c.x).max(0.0) as usize)..=(a.x.max(b.x).max(c.x).min(W as f32 - 1.0).max(0.0) as usize) {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let (wc, wa, wb) = (edge(a, b, px, py), edge(b, c, px, py), edge(c, a, px, py));
                if wa >= 0.0 && wb >= 0.0 && wc >= 0.0 {
                    let depth = wa * a.z + wb * b.z + wc * c.z;
                    if depth < pixel[y * W + x].0 {
                        pixel[y * W + x] = (depth, kind);
                    }
                }
            }
        }
    }
    let share = |k: u8| pixel.iter().filter(|p| p.1 == k).count() as f32 / (W * H) as f32;
    let in_frame = ["L", "R"].map(|s| {
        let all: Vec<_> = mesh.iter().filter(|v| hand(s).contains(&v.1)).collect();
        let inside = all.iter().filter(|v| at(v.0).is_some_and(|p| (0.0..W as f32).contains(&p.x) && (0.0..H as f32).contains(&p.y))).count();
        inside as f32 / all.len().max(1) as f32
    });
    // each dial as a 5 cm disc facing the eye
    let (mut all, mut hidden) = (0, 0);
    for &d in dials {
        let Some(c) = at(d) else { continue };
        let r = 0.05 / (c.z * tan) * 0.5 * H as f32;
        for y in (c.y - r).max(0.0) as usize..=(c.y + r).min(H as f32 - 1.0).max(0.0) as usize {
            for x in (c.x - r).max(0.0) as usize..=(c.x + r).min(W as f32 - 1.0).max(0.0) as usize {
                if (x as f32 + 0.5 - c.x).hypot(y as f32 + 0.5 - c.y) <= r {
                    all += 1;
                    hidden += usize::from(pixel[y * W + x].1 != 0 && pixel[y * W + x].0 < c.z);
                }
            }
        }
    }
    Seen { hands: share(1), arms: share(2), in_frame, dials: hidden as f32 / all.max(1) as f32 }
}

/// How a driver's arms sit and read, at 0, 45, 90, 180 degrees of wheel and full lock both
/// ways: elbows low (0.20 to 0.31 m over the cushion at rest, under 0.36 turning), forearm sleeve
/// no thicker than a knit jacket's, both hands in the driver's view straight ahead, and no dial
/// more than a quarter hidden.
#[test]
fn the_arms_sit_low_and_slim_in_the_drivers_view() {
    let Some(lib) = library() else { return };
    let rig = lib.player_live_rig.as_ref().unwrap();
    let mut faults = Vec::new();
    for body in ["sedan", "deliveryVan"] {
        let model = lib.meta.vehicle_models[body];
        let seat = Vec3::from(lib.meta.driver_cabins[&model].seat);
        let hub = wg::Wheel::of(&lib, model).unwrap().hub - seat;
        let rig_points = eo_agents::vehicle_rig::of(&lib, body).unwrap();
        let dials: Vec<Vec3> = rig_points.points.dials.values().map(|&p| p - seat).collect();
        assert!(!dials.is_empty(), "{body}: no dials");
        for degrees in [0.0_f32, 45.0, 90.0, -45.0, -90.0, 180.0, -180.0, 215.0, -215.0] {
            eo_data::drive_next::set("hand-over-hand", degrees.abs() > 66.0);
            let steer = degrees.to_radians() / wg::lock_rad() * 0.34;
            let mut motion = wg::Motion::default();
            motion.settle(steer);
            let car = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, steer, ..Default::default() };
            let mut person = eo_agents::occupants::seated(&lib, &car, lib.meta.player_model, 1.0).unwrap();
            let mut rows = Vec::new();
            assert!(wg::hold_moving(&lib, &car, &mut person, &mut rows, &motion));
            let mesh = skin(&lib, rig.model, &rows);
            let at = |n: &str| {
                let j = joint(n);
                let p = Vec3::from(rig.bind[j]).extend(1.0);
                Vec3::new(Vec4::from(rows[j * 3]).dot(p), Vec4::from(rows[j * 3 + 1]).dot(p), Vec4::from(rows[j * 3 + 2]).dot(p))
            };
            // sleeve across, at a tenth and nine tenths of the forearm: twice the mean reach of the outer skin
            let across = |from: Vec3, to: Vec3, j: usize, share: f32| {
                let along = (to - from).normalize();
                let mut out: Vec<f32> = mesh.iter().filter(|v| v.1 == j).filter_map(|v| {
                    let d = v.0 - from;
                    let t = d.dot(along) / from.distance(to);
                    ((t - share).abs() < 0.08).then(|| (d - along * d.dot(along)).length())
                }).collect();
                out.sort_by(f32::total_cmp);
                out.get(out.len() * 9 / 10).map_or(0.0, |r| 2.0 * r)
            };
            let mut line = format!("{body} wheel {degrees:+.0}:");
            for s in ["L", "R"] {
                let (shoulder, elbow, wrist) = (at(&format!("Bip01 {s} UpperArm")), at(&format!("Bip01 {s} Forearm")), at(&format!("Bip01 {s} Hand")));
                let fore = joint(&format!("Bip01 {s} Forearm"));
                let (thick, thin) = (across(elbow, wrist, fore, 0.12), across(elbow, wrist, fore, 0.9));
                line += &format!("  {s} shoulder {:.2} {:.2} {:.2} elbow {:.2} {:.2} {:.2} (upper {:.2} fore {:.2} hand {:.2} {:.2} {:.2}) sleeve {:.3}/{:.3}",
                    shoulder.x, shoulder.y, shoulder.z, elbow.x, elbow.y, elbow.z, shoulder.distance(elbow), elbow.distance(wrist), wrist.x, wrist.y, wrist.z, thick, thin);
                if !(0.19..=if degrees == 0.0 { 0.31 } else { 0.36 }).contains(&elbow.y) { faults.push(format!("{body} {degrees} {s}: elbow {:.2} m over the cushion", elbow.y)); }
                if thick > 0.11 || thin > 0.085 { faults.push(format!("{body} {degrees} {s}: sleeve {thick:.3} by {thin:.3} m")); }
            }
            for fov in [55.0_f32, 45.0] {
                let today = seen(&mesh, Vec3::new(0.0, 0.635, -0.12), fov, &dials);
                line += &format!("  VIEW{fov:.0} hands {:.1}% arms {:.1}% in frame {:.0}%/{:.0}% dials hidden {:.0}%",
                    today.hands * 100.0, today.arms * 100.0, today.in_frame[0] * 100.0, today.in_frame[1] * 100.0, today.dials * 100.0);
                if degrees == 0.0 && (today.in_frame.iter().any(|&f| f < 0.5) || today.hands < 0.003) { faults.push(format!("{body} {fov}: hands out of the view: {:?}", today.in_frame)); }
                if today.arms > 0.14 { faults.push(format!("{body} {degrees} {fov}: arms cover {:.0}% of the view", today.arms * 100.0)); }
                if today.dials > 0.25 { faults.push(format!("{body} {degrees} {fov}: {:.0}% of the dials hidden", today.dials * 100.0)); }
            }
            eprintln!("{line}  hub {:.2} {:.2}", hub.y, hub.z);
        }
    }
    eo_data::drive_next::set("hand-over-hand", false);
    assert!(faults.is_empty(), "{} faults:\n{}", faults.len(), faults.join("\n"));
}
