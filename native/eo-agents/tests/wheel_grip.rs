//! The driver's hands on every body's own wheel, over the whole steering range, measured on the
//! player's skinned mesh.

use eo_agents::library::{CookOptions, Library};
use eo_agents::{GpuAgent, pose_edit::joint, wheel_grip as wg};
use glam::{Vec3, Vec4};

fn cook() -> Library {
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut lib = eo_agents::game_people::library(&repo, CookOptions { fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true, sf_city_bus: true, ..Default::default() }).unwrap();
    if lib.meta.model_names[lib.meta.player_model as usize] == "neutral motion test rig" {
        mount_contact_fixture(&mut lib);
    }
    // the cars the game draws, not the old fleet's: fleet-v5's sedan has over 300 000 triangles
    let mesh = &lib.meshes[lib.models[lib.meta.vehicle_models["sedan"] as usize].meshes[0] as usize];
    assert!(mesh.index_count > 900_000, "the old sedan: {} triangles", mesh.index_count / 3);
    lib
}

/// On CI the licensed mesh is absent. Exercise the same contact solver, skinning
/// and driver-view rasterizer on a fixed anthropometric envelope in bind space.
/// No part of this fixture is compiled into the game or derived from the car.
fn mount_contact_fixture(lib: &mut Library) {
    use eo_agents::{AgentVertex, pose_pool as pp};
    let rig = lib.player_live_rig.as_ref().unwrap();
    let bind = |j: usize| Vec3::from(rig.bind[j]);
    let mesh = &mut lib.meshes[lib.models[rig.model as usize].meshes[0] as usize];
    assert_eq!(mesh.index_count, 0);
    mesh.first_index = lib.indices.len() as u32;
    mesh.base_vertex = lib.vertices.len() as i32;
    // Tapered, closed rings in metres. Each piece follows its own joint.
    let mut shell = |j: usize, a: Vec3, b: Vec3, width: f32, depth: f32| {
        let axis = (b - a).normalize();
        let (u, v) = if axis.z.abs() < 0.9 {
            let u = axis.cross(Vec3::Z).normalize();
            (u, axis.cross(u))
        } else {
            let u = axis.cross(Vec3::Y).normalize();
            (u, axis.cross(u))
        };
        let start = lib.vertices.len() as u32 - mesh.base_vertex as u32;
        let slices = 16;
        for (ring, (t, r)) in [(0.0, 0.0), (0.10, 0.84), (0.3, 1.0), (0.62, 1.0), (0.90, 0.82), (1.0, 0.0)].into_iter().enumerate() {
            for i in 0..slices {
                let (sin, cos) = (std::f32::consts::TAU * i as f32 / slices as f32).sin_cos();
                // Taper from the wrist to the knuckles using the neutral hand
                // measurements. The first finger joint is 94 mm from the wrist.
                let (rx, ry) = if j == pp::J_L_HAND || j == pp::J_R_HAND {
                    [(0., 0.), (0.021, 0.031), (0.020, 0.034), (0.017, 0.040), (0.013, 0.041), (0., 0.)][ring]
                } else {
                    (width * r, depth * r)
                };
                let pos = a.lerp(b, t) + u * rx * cos + v * ry * sin;
                lib.vertices.push(AgentVertex { pos: pos.to_array(), joints: [j as u8, 0, 0, 0], weights: [255, 0, 0, 0], ..Default::default() });
                if ring > 0 {
                    let row = start + (ring as u32 - 1) * slices;
                    let (x, y) = (row + i, row + (i + 1) % slices);
                    if ring > 1 { lib.indices.extend([x, y, x + slices]); }
                    if ring < 5 { lib.indices.extend([y, y + slices, x + slices]); }
                }
            }
        }
    };
    shell(pp::J_PELVIS, bind(0) - Vec3::Y * 0.12, bind(1), 0.16, 0.115);
    shell(pp::J_SPINE1, bind(1), bind(3), 0.143, 0.118);
    shell(pp::J_SPINE2, bind(2), bind(4), 0.162, 0.112);
    shell(pp::J_HEAD, bind(5), bind(5) + Vec3::Y * 0.215, 0.083, 0.106);
    for hand in [pp::J_L_HAND, pp::J_R_HAND] {
        shell(hand - 2, bind(hand - 2), bind(hand - 1), 0.048, 0.048);
        shell(hand - 1, bind(hand - 1), bind(hand), 0.045, 0.045);
        let along = (bind(hand + 7) - bind(hand)).with_z(0.0).normalize();
        shell(hand, bind(hand), bind(hand) + along * 0.094, wg::PALM_HALF_M, 0.041);
        // The thumb and little finger differ appreciably in both diameter
        // and terminal segment length. Give each distal pad its own extent.
        for (finger, (length, radius)) in [(0.025, 0.0105), (0.021, 0.009), (0.022, 0.009),
                                           (0.021, 0.0085), (0.017, 0.0075)].into_iter().enumerate() {
            let base = hand + 1 + 3 * finger;
            for j in base..base + 3 {
                let end = if j < base + 2 { bind(j + 1) } else { bind(j) + (bind(j) - bind(j - 1)).normalize() * length };
                shell(j, bind(j), end, radius, radius);
            }
        }
    }
    for thigh in [pp::J_L_THIGH, pp::J_R_THIGH] {
        shell(thigh, bind(thigh), bind(thigh + 1), 0.077, 0.077);
        shell(thigh + 1, bind(thigh + 1), bind(thigh + 2), 0.055, 0.055);
        shell(thigh + 2, bind(thigh + 2) - Vec3::Z * 0.07, bind(thigh + 3) + Vec3::Z * 0.072, 0.055, 0.06);
    }
    mesh.index_count = lib.indices.len() as u32 - mesh.first_index;
}

fn library() -> Option<&'static Library> {
    static LIBRARY: std::sync::OnceLock<Library> = std::sync::OnceLock::new();
    Some(LIBRARY.get_or_init(cook))
}

/// Where the driver of `model` sits: the seat's anchor and its slide to the wheel.
fn origin(lib: &Library, model: u32) -> Vec3 {
    Vec3::from(lib.meta.driver_cabins[&model].seat) + Vec3::from(lib.meta.seat_slides.get(&model).copied().unwrap_or_default())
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
        let seat = origin(&lib, model);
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
                // the end of every finger rests on the rim, and no skin goes into it
                if NEW_CARS.contains(&name.as_str()) {
                    for f in 0..5 {
                        let end = base + 3 + 3 * f;
                        let g = mesh.iter().filter(|v| v.1 == end).map(|v| local.from_rim(side, v.0) - tube).fold(f32::MAX, f32::min);
                        if !(-0.003..=0.0045).contains(&g) { faults.push(format!("{name} {steer} {s} tip {f}: {:.1} mm", g * 1000.0)); }
                    }
                    if near < -0.004 { faults.push(format!("{name} {steer} {s}: {:.1} mm into the rim", near * 1000.0)); }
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
        let wheel = wg::Wheel::of(&lib, model).unwrap().in_space(origin(&lib, model), 1.0);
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
                if near.abs() > 0.006 {
                    let bones: Vec<i32> = (base..base + 16).map(|j| mesh.iter().filter(|v| v.1 == j).map(|v| wheel.from_rim(side, v.0) - wheel.grips[side].tube).fold(f32::MAX, f32::min)).map(|g| (g * 1000.0).round() as i32).collect();
                    faults.push(format!("{body} long lock {steer} {s}: {:.1} mm from rim, by bone {bones:?}", near * 1000.0));
                }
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

const TORSO: [&str; 6] = ["Bip01 Pelvis", "Bip01 Spine", "Bip01 Spine1", "Bip01 Spine2", "Bip01 L Clavicle", "Bip01 R Clavicle"];

/// What the arms of `mesh` (skinned, main joint beside each vertex) do in a 16:9 frame from `eye`
/// (seat space, looking ahead 3 degrees down, vertical field `fov` degrees): the share covered by
/// hands (wrist forward) and by arms, the share of each hand's vertices inside the frame, and how
/// much of the dials at `dials` (seat space) an arm or a hand stands in front of.
struct Seen {
    hands: f32,
    arms: f32,
    in_frame: [f32; 2],
    /// Chest, shoulders and hips (all of the body that is not arm or head) above the frame's
    /// lowest tenth.
    torso: f32,
    /// The same in the lowest tenth, where a driver does see a little of the own chest and lap.
    low: f32,
    /// The dials' hidden share, and what hides it: hand, arm, torso.
    dials: f32,
    by: [f32; 3],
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
        let kind = if t.iter().all(|v| hand("L").contains(&v.1) || hand("R").contains(&v.1)) { 1 } else if t.iter().any(|v| upper(v.1)) { 2 } else if t.iter().all(|v| TORSO.iter().any(|n| joint(n) == v.1)) { 3 } else { continue };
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
    let (mut all, mut hidden) = (0, [0_usize; 3]);
    for &d in dials {
        let Some(c) = at(d) else { continue };
        let r = 0.05 / (c.z * tan) * 0.5 * H as f32;
        for y in (c.y - r).max(0.0) as usize..=(c.y + r).min(H as f32 - 1.0).max(0.0) as usize {
            for x in (c.x - r).max(0.0) as usize..=(c.x + r).min(W as f32 - 1.0).max(0.0) as usize {
                if (x as f32 + 0.5 - c.x).hypot(y as f32 + 0.5 - c.y) <= r {
                    all += 1;
                    let (depth, kind) = pixel[y * W + x];
                    if kind != 0 && depth < c.z {
                        hidden[usize::from(kind - 1)] += 1;
                    }
                }
            }
        }
    }
    let torso = pixel[..W * H * 9 / 10].iter().filter(|p| p.1 == 3).count() as f32 / (W * H) as f32;
    let low = pixel[W * H * 9 / 10..].iter().filter(|p| p.1 == 3).count() as f32 / (W * H) as f32;
    let by = hidden.map(|n| n as f32 / all.max(1) as f32);
    Seen { hands: share(1), arms: share(2), in_frame, torso, low, dials: by.iter().sum(), by }
}

/// How a driver's arms sit and read, at 0, 45, 90, 180 degrees of wheel and full lock both
/// ways: elbows low (0.14 to 0.36 m over the cushion at rest: a man's elbow rests 23 cm over the seat,
/// 27 at the 95th percentile (ANSUR 1988), and an arm reaching forward lifts it some 7 cm more), the body on the cushion and its eyes level with the profile's, forearm sleeve
/// no thicker than a knit jacket's, both hands in the driver's view straight ahead and one at least at every angle, and no dial
/// more than a quarter hidden.
#[test]
fn the_arms_sit_low_and_slim_in_the_drivers_view() {
    let Some(lib) = library() else { return };
    let rig = lib.player_live_rig.as_ref().unwrap();
    let mut faults = Vec::new();
    for body in ["sedan", "deliveryVan"] {
        let model = lib.meta.vehicle_models[body];
        let seat = origin(&lib, model);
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
            let mut line = format!("{body} wheel {degrees:+.0}:");
            // the seat of the trousers on the cushion, which lies about 6 cm under the anchor
            let hip = at("Bip01 Pelvis");
            let under = mesh.iter().filter(|v| (v.0.x - hip.x).abs() < 0.1 && (v.0.z - hip.z).abs() < 0.06).map(|v| v.0.y).fold(f32::MAX, f32::min);
            line += &format!("  hip {:.3} underside {under:.3} (cushion -0.060)", hip.y);
            // the back against the seat back, at the shoulder blades
            let back = mesh.iter().filter(|v| (v.0.x - hip.x).abs() < 0.12 && (0.28..0.38).contains(&v.0.y) && TORSO.iter().any(|n| joint(n) == v.1)).map(|v| v.0.z).fold(f32::MAX, f32::min);
            line += &format!("  back {back:.3} wheel axis y {:.2}", wg::Wheel::of(&lib, model).unwrap().axis.y);
            if degrees == 0.0 && !(-0.12..=-0.05).contains(&under) { faults.push(format!("{body}: the underside is at {under:.3} m from the anchor, the cushion at -0.06")); }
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
            // the body's own eyes against the profile's eye point, where the camera sits
            let own = [7_usize, 8].map(|j| {
                let p = Vec3::from(rig.bind[j]).extend(1.0);
                Vec3::new(Vec4::from(rows[j * 3]).dot(p), Vec4::from(rows[j * 3 + 1]).dot(p), Vec4::from(rows[j * 3 + 2]).dot(p))
            });
            let own = (own[0] + own[1]) * 0.5;
            let wanted = rig_points.points.eye.map(|e| e - seat).unwrap();
            line += &format!("  own eye {:.2} {:.2} {:.2} (profile {:.2} {:.2} {:.2})", own.x, own.y, own.z, wanted.x, wanted.y, wanted.z);
            // height must match; the seat comes forward for the hands, so the eyes may be ahead
            if degrees == 0.0 && (own.y - wanted.y).abs() > 0.03 { faults.push(format!("{body}: its eyes are {:.0} cm over the profile's eye", (own.y - wanted.y) * 100.0)); }
            if degrees == 0.0 && (own.z - wanted.z).abs() > 0.12 { faults.push(format!("{body}: its eyes are {:.0} cm ahead of the profile's eye", (own.z - wanted.z) * 100.0)); }
            for s in ["L", "R"] {
                let (shoulder, elbow, wrist) = (at(&format!("Bip01 {s} UpperArm")), at(&format!("Bip01 {s} Forearm")), at(&format!("Bip01 {s} Hand")));
                let fore = joint(&format!("Bip01 {s} Forearm"));
                let (thick, thin) = (across(elbow, wrist, fore, 0.12), across(elbow, wrist, fore, 0.9));
                line += &format!("  {s} shoulder {:.2} {:.2} {:.2} elbow {:.2} {:.2} {:.2} (upper {:.2} fore {:.2} hand {:.2} {:.2} {:.2}) sleeve {:.3}/{:.3}",
                    shoulder.x, shoulder.y, shoulder.z, elbow.x, elbow.y, elbow.z, shoulder.distance(elbow), elbow.distance(wrist), wrist.x, wrist.y, wrist.z, thick, thin);
                let over = elbow.y + 0.06;
                if degrees == 0.0 && !(0.14..=0.36).contains(&over) { faults.push(format!("{body} {degrees} {s}: elbow {over:.2} m over the cushion")); }
                if thick > 0.11 || thin > 0.085 { faults.push(format!("{body} {degrees} {s}: sleeve {thick:.3} by {thin:.3} m")); }
            }
            // the eye as it was (55 degrees), and the camera owner's: 46 degrees, 3 cm toward the middle
            for (fov, side) in [(55.0_f32, 0.0_f32), (46.0, -0.03)] {
                let camera = Vec3::from(lib.meta.driver_cabins[&model].seat) - seat + Vec3::new(side, 0.635, -0.12);
                let today = seen(&mesh, camera, fov, &dials);
                line += &format!("  VIEW{fov:.0} hands {:.1}% arms {:.1}% torso {:.1}% (low {:.1}%) dials by hand/arm/torso {:.0}/{:.0}/{:.0}% in frame {:.0}%/{:.0}% dials hidden {:.0}%",
                    today.hands * 100.0, today.arms * 100.0, today.torso * 100.0, today.low * 100.0, today.by[0] * 100.0, today.by[1] * 100.0, today.by[2] * 100.0, today.in_frame[0] * 100.0, today.in_frame[1] * 100.0, today.dials * 100.0);
                if fov != 46.0 {
                    continue;
                }
                if today.in_frame.iter().all(|&f| f < 0.4) || (degrees == 0.0 && today.in_frame.iter().any(|&f| f < 0.4)) { faults.push(format!("{body}: hands out of the view: {:?}", today.in_frame)); }
                if today.arms > 0.14 { faults.push(format!("{body} {degrees}: arms cover {:.0}% of the view", today.arms * 100.0)); }
                if today.torso > 0.002 || today.low > 0.05 { faults.push(format!("{body} {degrees}: torso {:.1}% above the lowest tenth, {:.1}% in it", today.torso * 100.0, today.low * 100.0)); }
                if today.dials > if degrees == 0.0 { 0.05 } else { 0.10 } { faults.push(format!("{body} {degrees}: {:.0}% of the dials hidden", today.dials * 100.0)); }
            }
            eprintln!("{line}  hub {:.2} {:.2}", hub.y, hub.z);
        }
    }
    eo_data::drive_next::set("hand-over-hand", false);
    assert!(faults.is_empty(), "{} faults:\n{}", faults.len(), faults.join("\n"));
}

/// The driver's picture as the CPU sees it, at the profile's eye and 46 degrees, the wheel
/// straight: the seated body (the head as the shader hides it), the rim and the dials. With
/// `EO_VIEW_DIR` set, written there as `<body>.ppm` to hold beside the game's. The body (not the
/// arms) may not cover any of the middle 60 % of the width between the rim's top and its middle.
#[test]
fn the_chest_stays_out_from_behind_the_wheel() {
    const W: usize = 960;
    const H: usize = 540;
    let Some(lib) = library() else { return };
    let rig = lib.player_live_rig.as_ref().unwrap();
    let dir = std::env::var_os("EO_VIEW_DIR").map(std::path::PathBuf::from);
    let mut faults = Vec::new();
    for body in ["sedan", "deliveryVan"] {
        let model = lib.meta.vehicle_models[body];
        let seat = origin(&lib, model);
        let points = eo_agents::vehicle_rig::of(&lib, body).unwrap();
        let eye = points.points.eye.unwrap() - seat;
        let wheel = wg::Wheel::of(&lib, model).unwrap().in_space(seat, 1.0);
        let car = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, ..Default::default() };
        let mut person = eo_agents::occupants::seated(&lib, &car, lib.meta.player_model, 1.0).unwrap();
        let mut rows = Vec::new();
        assert!(wg::hold(&lib, &car, &mut person, &mut rows));
        let mesh = skin(&lib, rig.model, &rows);
        let tan = (46.0_f32.to_radians() / 2.0).tan();
        let look = glam::Quat::from_rotation_x(-3.0_f32.to_radians());
        let at = |p: Vec3| {
            let d = look * (p - eye);
            (d.z > 0.035).then(|| Vec3::new((1.0 - d.x / (d.z * tan * W as f32 / H as f32)) * 0.5 * W as f32, (1.0 - d.y / (d.z * tan)) * 0.5 * H as f32, d.z))
        };
        // depth and what: 0 nothing, 1 hand, 2 arm, 3 torso, 4 legs, 5 rim, 6 dial
        let mut picture = vec![(f32::MAX, 0_u8); W * H];
        let mut dot = |p: Vec3, r: f32, what: u8| {
            let Some(c) = at(p) else { return };
            let r = r / (c.z * tan) * 0.5 * H as f32;
            for y in (c.y - r).max(0.0) as usize..=(c.y + r).clamp(0.0, H as f32 - 1.0) as usize {
                for x in (c.x - r).max(0.0) as usize..=(c.x + r).clamp(0.0, W as f32 - 1.0) as usize {
                    if (x as f32 + 0.5 - c.x).hypot(y as f32 + 0.5 - c.y) <= r && c.z < picture[y * W + x].0 {
                        picture[y * W + x] = (c.z, what);
                    }
                }
            }
        };
        let up = (Vec3::Y - wheel.axis * wheel.axis.y).normalize();
        let left = up.cross(wheel.axis);
        for k in 0..720 {
            let a = k as f32 / 720.0 * std::f32::consts::TAU;
            dot(wheel.hub + (up * a.cos() + left * a.sin()) * wheel.grips[0].radius, wheel.grips[0].tube, 5);
        }
        for &d in points.points.dials.values() {
            dot(d - seat, 0.05, 6);
        }
        let kind = |j: usize| -> u8 {
            let under = |from: usize, to: usize| (from..=to).contains(&j);
            if under(joint("Bip01 L Hand"), joint("Bip01 L Hand") + 15) || under(joint("Bip01 R Hand"), joint("Bip01 R Hand") + 15) { 1 }
            else if [joint("Bip01 L UpperArm"), joint("Bip01 L Forearm"), joint("Bip01 R UpperArm"), joint("Bip01 R Forearm")].contains(&j) { 2 }
            else if TORSO.iter().any(|n| joint(n) == j) || under(4, 8) { 3 } else { 4 }
        };
        for t in mesh.chunks_exact(3) {
            // the shader gathers neck and head round the lens below it
            let hidden = t.iter().any(|v| (4..=8).contains(&v.1) && (v.0.x - eye.x).hypot(v.0.z - eye.z) < 0.3 && v.0.y - eye.y > -0.17);
            let (Some(a), Some(b), Some(c)) = (at(t[0].0), at(t[1].0), at(t[2].0)) else { continue };
            let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            if hidden || area.abs() < 1e-6 {
                continue;
            }
            let what = kind(t[0].1);
            let edge = |p: Vec3, q: Vec3, x: f32, y: f32| ((q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x)) / area;
            for y in a.y.min(b.y).min(c.y).max(0.0) as usize..=a.y.max(b.y).max(c.y).clamp(0.0, H as f32 - 1.0) as usize {
                for x in a.x.min(b.x).min(c.x).max(0.0) as usize..=a.x.max(b.x).max(c.x).clamp(0.0, W as f32 - 1.0) as usize {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let (wc, wa, wb) = (edge(a, b, px, py), edge(b, c, px, py), edge(c, a, px, py));
                    let depth = wa * a.z + wb * b.z + wc * c.z;
                    if wa >= 0.0 && wb >= 0.0 && wc >= 0.0 && depth < picture[y * W + x].0 {
                        picture[y * W + x] = (depth, what);
                    }
                }
            }
        }
        if let Some(dir) = &dir {
            let colours: [[u8; 3]; 7] = [[20, 22, 26], [224, 160, 130], [150, 96, 60], [200, 40, 40], [60, 70, 110], [120, 120, 128], [235, 235, 235]];
            let mut out = format!("P6\n{W} {H}\n255\n").into_bytes();
            out.extend(picture.iter().flat_map(|p| colours[usize::from(p.1)]));
            std::fs::write(dir.join(format!("{body}.ppm")), out).unwrap();
        }
        let top = at(wheel.hub + up * wheel.grips[0].radius).map_or(0.0, |p| p.y).clamp(0.0, H as f32) as usize;
        let middle = at(wheel.hub).map_or(H as f32, |p| p.y).clamp(0.0, H as f32) as usize;
        let behind = (top..middle).flat_map(|y| (W / 5..W * 4 / 5).map(move |x| y * W + x)).filter(|&i| picture[i].1 == 3).count();
        eprintln!("{body}: rim top at {:.0} %, middle at {:.0} % of the height; chest pixels behind the wheel {behind}", top as f32 * 100.0 / H as f32, middle as f32 * 100.0 / H as f32);
        if behind > 0 {
            faults.push(format!("{body}: the chest covers {behind} pixels behind the wheel"));
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// The driver's seat drawn up to the wheel (seat_slide.rs), checked round the posed driver: the back
/// on the seat back, the legs clear of the wheel, the head before its restraint, and the knees
/// clear of everything ahead of them.
#[test]
fn the_slid_seat_fits_the_driver_it_holds() {
    let Some(lib) = library() else { return };
    let rig = lib.player_live_rig.as_ref().unwrap();
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut faults = Vec::new();
    for body in ["sedan", "sedanLuxe", "sedanSport", "wagon", "deliveryVan", "patrolSedan", "pickup", "compactSUV"] {
        let Some(&model) = lib.meta.vehicle_models.get(body).filter(|m| lib.meta.driver_cabins.contains_key(m)) else {
            eprintln!("{body}: skipped, the library has no driver cabin for it");
            continue;
        };
        let file = repo.join("public").join(lib.meta.vehicle_lods[body][0].url.trim_start_matches('/'));
        let shape = eo_agents::vehicle_rig::Model::read(&std::fs::read(file).unwrap()).unwrap();
        let slide = Vec3::from(lib.meta.seat_slides.get(&model).copied().unwrap_or_default());
        // a seat that is part of a bigger mesh is left where it is, and its back and restraint
        // cannot be told from the rest: the knees and the rim are still held
        let own_seat = shape.prims.iter().any(|p| eo_agents::seat_slide::of_seat(&shape, p.node));
        let anchor = Vec3::from(lib.meta.driver_cabins[&model].seat);
        let origin = origin(&lib, model);
        let wheel = wg::Wheel::of(&lib, model).unwrap().in_space(origin, 1.0);
        let car = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, ..Default::default() };
        let mut person = eo_agents::occupants::seated(&lib, &car, lib.meta.player_model, 1.0).unwrap();
        let mut rows = Vec::new();
        wg::KNEE_SEARCH_US.store(0, std::sync::atomic::Ordering::Relaxed);
        assert!(wg::hold(&lib, &car, &mut person, &mut rows));
        let search_us = wg::KNEE_SEARCH_US.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("{body}: knee search {search_us} us, own seat {own_seat}");
        let mesh = skin(&lib, rig.model, &rows);
        let joints = |names: &[&str]| -> Vec<Vec3> {
            let set: Vec<usize> = names.iter().map(|n| joint(n)).collect();
            mesh.iter().filter(|v| set.contains(&v.1)).map(|v| v.0 + origin).collect()
        };
        // the seat's own vertices and everything else, as drawn
        let (mut seat, mut other) = (Vec::new(), Vec::new());
        for p in &shape.prims {
            if eo_agents::seat_slide::of_seat(&shape, p.node) {
                seat.extend(p.positions.iter().map(|v| *v + slide));
            } else {
                other.extend(p.positions.iter().map(|&v| (v, shape.nodes[p.node].name.as_str())));
            }
        }
        let near = |v: &Vec3| (v.x - anchor.x).abs() < 0.1;
        let band = |v: &Vec3, lo: f32, hi: f32| (lo..hi).contains(&(v.y - origin.y));
        let back_of_seat = seat.iter().filter(|v| near(v) && band(v, 0.28, 0.38) && v.z < origin.z).map(|v| v.z).fold(f32::MIN, f32::max);
        let back_of_body = joints(&["Bip01 Spine1", "Bip01 Spine2", "Bip01 L Clavicle", "Bip01 R Clavicle"]).iter()
            .filter(|v| near(v) && band(v, 0.28, 0.38)).map(|v| v.z).fold(f32::MAX, f32::min);
        let gap = back_of_body - back_of_seat;
        // a seat node with no back behind the driver (seat_slide.rs leaves such a seat where it is)
        let own_seat = own_seat && back_of_seat > f32::MIN;
        if !own_seat {
            eprintln!("{body}: no seat back of its own to read; back and restraint not checked");
        }
        let legs = joints(&["Bip01 L Thigh", "Bip01 R Thigh", "Bip01 L Calf", "Bip01 R Calf"]);
        let thigh = legs.iter().map(|v| {
            let p = *v - origin;
            wheel.from_rim(0, p) - wheel.grips[0].tube
        }).fold(f32::MAX, f32::min);
        let knees: Vec<Vec3> = legs.iter().copied().filter(|v| v.z - origin.z > 0.3 && v.y - origin.y > 0.0).collect();
        let (lo, hi) = knees.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &k| (lo.min(k), hi.max(k)));
        let rear = |set: &mut dyn Iterator<Item = &Vec3>| set.filter(|v| near(v) && band(v, 0.3, 0.6) && v.z < origin.z).map(|v| v.z).collect::<Vec<_>>();
        let seat_rear = rear(&mut seat.iter()).into_iter().fold(f32::MAX, f32::min);
        let behind = rear(&mut other.iter().map(|(v, _)| v)).into_iter().fold(-9.0, f32::max);
        other.retain(|(v, _)| v.cmpge(lo - 0.1).all() && v.cmple(hi + 0.1).all());
        let (dash, ahead) = knees.iter().flat_map(|k| other.iter().filter(|(v, _)| v.z > k.z - 0.02 && v.y > anchor.y - 0.05).map(|(v, n)| (v.distance(*k), *n)))
            .fold((0.1, "nothing within 10 cm"), |a, b| if b.0 < a.0 { b } else { a });
        let head = joints(&["Bip01 Head", "Bip01 Neck"]);
        let restraint = seat.iter().filter(|v| near(v) && band(v, 0.55, 0.8)).map(|v| v.z).fold(f32::MIN, f32::max);
        let skull = head.iter().filter(|v| band(v, 0.55, 0.8)).map(|v| v.z).fold(f32::MAX, f32::min);
        eprintln!("{body}: seat slid {slide:.3} m, back to seat back {gap:.3}, legs from rim {thigh:.3}, knees from dash {dash:.3}, head before restraint {:.3}; nearest the knees: {ahead}, seat moved {slide:.3}", skull - restraint);
        // the shoes on the floor, and the seat's own back clear of what stands behind it
        if let Some(floor) = eo_agents::seat_slide::floor(&shape, slide) {
            let sole = joints(&["Bip01 L Foot", "Bip01 R Foot", "Bip01 L Toe0", "Bip01 R Toe0"]).iter().map(|v| v.y).fold(f32::MAX, f32::min) - floor;
            eprintln!("{body}: shoes {sole:.3} over the floor, {:.3} free behind the seat", seat_rear - behind);
            if !(-0.03..=0.04).contains(&sole) { faults.push(format!("{body}: the shoes {:.1} cm over the floor", sole * 100.0)); }
            // known: the van's bulkhead stands 5 cm behind its seat, which slides 15 cm back
            if own_seat && body != "deliveryVan" && seat_rear - behind < 0.05 { faults.push(format!("{body}: {:.1} cm free behind the seat", (seat_rear - behind) * 100.0)); }
        }
        if own_seat && !(-0.03..=0.03).contains(&gap) { faults.push(format!("{body}: {:.0} cm between back and seat back", gap * 100.0)); }
        if thigh < 0.03 { faults.push(format!("{body}: a leg {:.1} cm from the rim", thigh * 100.0)); }
        if dash < 0.02 { faults.push(format!("{body}: a knee {:.1} cm from the dash", dash * 100.0)); }
        if own_seat && skull - restraint < -0.005 { faults.push(format!("{body}: the head {:.1} cm into its restraint", (restraint - skull) * 100.0)); }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// Not a check: writes the posed hands and the wheel of each car to `EO_HANDS_DUMP` for a
/// drawn preview on the CPU (body space; per corner: place, normal, colour, bind place, joint).
#[test]
#[ignore = "writes files for the preview"]
fn dump_hands_for_a_preview() {
    let (Some(lib), Some(dir)) = (library(), std::env::var_os("EO_HANDS_DUMP")) else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rig = lib.player_live_rig.as_ref().unwrap();
    eo_data::drive_next::set("hand-over-hand", true);
    let colour = |v: &eo_agents::AgentVertex| -> Vec3 {
        let layer = lib.materials.get((v.tag & 0xffff) as usize).map_or(-1, |m| m.layer);
        let Some(atlas) = usize::try_from(layer).ok().and_then(|l| lib.atlases.get(l)) else { return Vec3::splat(0.05) };
        let res = atlas.res as usize;
        let at = |u: u16| (usize::from(u) * res / 65535).min(res - 1);
        let i = (at(v.uv[1]) * res + at(v.uv[0])) * 4;
        let base = atlas.maps[0].get(i..i + 3).map_or(Vec3::splat(0.3), |c| Vec3::new(f32::from(c[0]), f32::from(c[1]), f32::from(c[2])) / 255.0);
        // the hands' marks, as agents_draw.wgsl `ag_dg_hand` reads them (linear tints, near enough in sRGB)
        if v.uv[0] >= 64 << 8 || !(128 << 8..192 << 8).contains(&v.uv[1]) {
            return base;
        }
        let at = [0, 1].map(|c| (f32::from(v.uv[c] % 1024) / 256.0 - 1.0).clamp(0.0, 2.0) * 0.5);
        let tint = |k: [f32; 3], a: f32| Vec3::ONE.lerp(Vec3::from(k), a).powf(1.0 / 2.2);
        if atlas.maps[2][i + 1] < 115 {
            base * tint([0.62, 0.47, 0.45], at[1])
        } else {
            base * tint([0.85, 0.68, 0.66], at[0]) * tint([1.1, 1.05, 1.02], at[1])
        }
    };
    for car_name in ["sedan", "deliveryVan"] {
        let model = lib.meta.vehicle_models[car_name];
        let seat = origin(lib, model);
        let wheel = wg::Wheel::of(lib, model).unwrap();
        let mesh = &lib.meshes[lib.models[model as usize].meshes[0] as usize];
        let range = mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize;
        let car_vertices: Vec<&eo_agents::AgentVertex> = lib.indices[range].iter()
            .map(|&i| &lib.vertices[(i64::from(i) + i64::from(mesh.base_vertex)) as usize])
            .collect();
        for (pose_name, degrees) in [("straight", 0.0_f32), ("left45", 45.0), ("right45", -45.0), ("leftlock", 215.0), ("rightlock", -215.0)] {
            let steer = (degrees.to_radians() / wg::lock_rad() * wg::ROAD_LOCK_RAD).clamp(-0.34, 0.34);
            let mut motion = wg::Motion::default();
            motion.settle(steer);
            let car = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, steer, ..Default::default() };
            let mut person = eo_agents::occupants::seated(lib, &car, lib.meta.player_model, 1.0).unwrap();
            let mut rows = Vec::new();
            assert!(wg::hold_moving(lib, &car, &mut person, &mut rows, &motion));
            let mut out: Vec<f32> = Vec::new();
            let person_mesh = &lib.meshes[lib.models[rig.model as usize].meshes[0] as usize];
            let range = person_mesh.first_index as usize..(person_mesh.first_index + person_mesh.index_count) as usize;
            let arms = joint("Bip01 L UpperArm")..joint("Bip01 R Hand") + 16;
            for tri in lib.indices[range].chunks_exact(3) {
                let vs = [0, 1, 2].map(|k| &lib.vertices[(i64::from(tri[k]) + i64::from(person_mesh.base_vertex)) as usize]);
                let main = |v: &eo_agents::AgentVertex| usize::from(v.joints[(0..4).max_by_key(|&k| v.weights[k]).unwrap()]);
                if !vs.iter().any(|v| arms.contains(&main(v))) {
                    continue;
                }
                for v in vs {
                    let p = Vec3::from(v.pos).extend(1.0);
                    let n = Vec3::new(f32::from(v.normal[0]), f32::from(v.normal[1]), f32::from(v.normal[2])).extend(0.0);
                    let (mut at, mut normal) = (Vec3::ZERO, Vec3::ZERO);
                    for (j, w) in v.joints.iter().zip(v.weights) {
                        let r = |k: usize| Vec4::from(rows[usize::from(*j) * 3 + k]);
                        at += Vec3::new(r(0).dot(p), r(1).dot(p), r(2).dot(p)) * (f32::from(w) / 255.0);
                        normal += Vec3::new(r(0).dot(n), r(1).dot(n), r(2).dot(n)) * (f32::from(w) / 255.0);
                    }
                    let c = colour(v);
                    out.extend_from_slice(&(at + seat).to_array());
                    out.extend_from_slice(&normal.normalize_or_zero().to_array());
                    out.extend_from_slice(&c.to_array());
                    out.extend_from_slice(&v.pos);
                    out.push(main(v) as f32);
                }
            }
            // the car as it is, its wheel turned as the shader turns it (joint -1; the wheel -2)
            let turn = glam::Quat::from_axis_angle(wheel.axis, wg::wheel_turn(steer));
            for tri in car_vertices.chunks_exact(3) {
                for v in tri {
                    let turned = (v.tag >> 16) & 255 == eo_agents::cockpit::PART_STEERING_WHEEL;
                    let mut p = Vec3::from(v.pos);
                    let mut n = eo_agents::vehicles::unpack_normal_fine(v.normal);
                    if turned {
                        p = wheel.hub + turn * (p - wheel.hub);
                        n = turn * n;
                    }
                    out.extend_from_slice(&p.to_array());
                    out.extend_from_slice(&n.to_array());
                    out.extend_from_slice(&[0.05, 0.05, 0.055]);
                    out.extend_from_slice(&v.pos);
                    out.push(if turned { -2.0 } else { -1.0 });
                }
            }
            let bytes: Vec<u8> = out.iter().flat_map(|f| f.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{car_name}-{pose_name}.bin")), bytes).unwrap();
        }
    }
    eo_data::drive_next::set("hand-over-hand", false);
}
