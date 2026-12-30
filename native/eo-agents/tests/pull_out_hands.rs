//! (`--car-pull-out`) The pull-out on the drawn skeletons: the player's baked pose as the game
//! draws it each frame, arms solved to the handle and to the drawn driver.

use eo_agents::library::{CookOptions, Library};
use eo_agents::npc_live_motion::pull_out::{self as po, DoorSpec, PullOut, Resist};
use eo_agents::{GpuAgent, occupants::Posture};
use glam::{Quat, Vec3};

fn library() -> Option<Library> {
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let lib = eo_agents::game_people::library(&repo, CookOptions { fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true, sf_city_bus: true, ..Default::default() }).unwrap();
    // the newest sedan (fleet-v5, 430 k triangles), not the old one
    let sedan = lib.model("sedan").unwrap() as usize;
    let tris = lib.meshes[lib.models[sedan].meshes[0] as usize].index_count / 3;
    assert!(tris > 300_000, "sedan cooked from the old file: {tris} triangles");
    Some(lib)
}

#[test]
fn pull_out_drawn_hands_are_on_what_they_hold() {
    let Some(lib) = library() else { return };
    // The marks as takeover.rs reads them off the cooked body.
    let spec = |body: &str| {
        let model = lib.model(body).unwrap();
        let cabin = &lib.meta.driver_cabins[&model];
        let [x, y, z, _] = lib.models[model as usize].driver_door;
        let (seat, lo, hi) = (Vec3::from_array(cabin.seat), Vec3::from_array(cabin.min), Vec3::from_array(cabin.max));
        let side = if x < 0.0 { -1.0 } else { 1.0 };
        let edge = if side > 0.0 { hi.x } else { lo.x };
        let handle = cabin.handle.map_or(Vec3::new(edge, seat.y + 0.43, seat.z), Vec3::from_array);
        DoorSpec { side, hinge: Vec3::new(x, y, z), handle, seat, roof_y: hi.y, half_width: hi.x.max(-lo.x), open_rad: 1.10 }
    };
    // A single-portrait installation shares a model between independent poses.
    let driver_model = lib.meta.people_models.iter().copied()
        .find(|&m| m != lib.meta.player_model).unwrap_or(lib.meta.player_model);
    let mut faults = Vec::new();
    for (body, resist) in [("sedan", Resist::GiveUp), ("sedan", Resist::HoldOn), ("sedan", Resist::FightBack), ("deliveryVan", Resist::GiveUp), ("deliveryVan", Resist::HoldOn)] {
        let car = spec(body);
        println!("{body}: {car:?}");
        let take = PullOut::new(car, resist);
        let (mut held, mut off, mut worst) = (0, 0, 0.0f32);
        let (mut bent, mut jump, mut before) = (0.0f32, 0.0f32, Vec3::ZERO);
        let mut aside = 0.0f32;
        // where the held one's neck and the player's own head go while it is a struggle
        let mut fight = [(Vec3::MAX, Vec3::MIN); 2];
        let mut t = 0.0;
        while t < take.end_s() {
            let scene = take.at(t);
            let [me, them] = take.roots(&scene);
            let person = |model, at: Vec3, yaw: f32, pose: f32| {
                let mut p = GpuAgent { model, pos: at.to_array(), rot: Quat::from_rotation_y(yaw).to_array(), scale: 1.0, ..Default::default() };
                assert!(Posture::car_entry(pose, car.seat.y).apply(&lib, &mut p));
                p
            };
            let mut player = person(lib.meta.player_model, me, scene.player.yaw, scene.player_entry);
            let driver = GpuAgent { model: driver_model, pos: them.to_array(), rot: scene.driver_turn().to_array(), scale: 1.0, ..Default::default() };
            let mut rows = Vec::new();
            for (hand, miss) in po::hands(&lib, &mut player, Some((driver, Posture::car_entry(scene.driver_entry, car.seat.y))), &mut rows).into_iter().enumerate() {
                let Some(miss) = miss else { continue };
                held += 1;
                worst = worst.max(miss);
                if miss > 0.03 {
                    off += 1;
                    if off <= 40 {
                        faults.push(format!("{body} {resist:?} hand {hand} at {t:.2} s: {:.0} cm, aim {:?}", miss * 100.0, scene.player.aim[hand]));
                    }
                }
            }
            // the eye's way with the bent head: as far as the body bends, and never a jump
            let reach = po::reached();
            let lean = reach.map_or(Vec3::ZERO, |r| r.lean(Vec3::new(0.0, 0.08, 0.13)));
            if scene.stage == po::Stage::Struggle && let Some(r) = reach {
                for (span, at) in fight.iter_mut().zip([r.at, lean]) {
                    *span = (span.0.min(at), span.1.max(at));
                }
            }
            if let Some(r) = reach.filter(|r| r.share >= 1.0) {
                // what one looks at is ahead and near: the handle, then the one in the seat
                aside = aside.max(r.at.x.atan2(r.at.z).abs());
                assert!(r.at.z > 0.0 && r.at.length() < 2.2, "{body} at {t:.2} s: looks at {}", r.at);
            }
            bent = bent.max(lean.length());
            jump = jump.max(lean.distance(before));
            before = lean;
            t += 1.0 / 60.0;
        }
        println!("{body} {resist:?}: {off} of {held} holding frames over 3 cm, worst {:.1} cm", worst * 100.0);
        assert!(held > 30, "{body} {resist:?}: the hands held almost nothing");
        println!("{body} {resist:?}: the reach carries the head {:.0} cm, {:.1} cm a frame at most", bent * 100.0, jump * 100.0);
        assert!(bent > 0.05 && jump < 0.10, "{body} {resist:?}: the head goes {bent:.2} m, {jump:.3} m in one frame");
        if matches!(resist, Resist::HoldOn | Resist::FightBack) {
            let [them, me] = fight.map(|(lo, hi)| (hi - lo).length());
            println!("{body} {resist:?}: a heave moves the driver {:.0} cm and the player's head {:.0} cm", them * 100.0, me * 100.0);
            assert!(them > 0.10 && me > 0.05, "{body} {resist:?}: they stand frozen, {them:.2} m and {me:.2} m");
        }
        println!("{body} {resist:?}: what is held stands up to {:.0} degrees aside", aside.to_degrees());
        assert!(po::reached().is_none(), "nothing is reached for at the end");
    }
    assert!(faults.is_empty(), "{faults:#?}");
}

/// The van's file cuts its dial marks out of mesh and has no screen material: it gets the lit dial
/// faces and the map screen every newer car has.
#[test]
fn the_vans_dash_has_lit_dials_and_a_screen() {
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let opts = CookOptions { fleet_v4: true, studio_cars: true, fleet_v5: true, vehicle_materials: Some(Default::default()), car_materials: true, ..Default::default() };
    let lib = eo_agents::game_people::library(&repo, opts).unwrap();
    if lib.model("deliveryVan").is_none() || lib.model("sedan").is_none() {
        return; // their files are not fetched
    }
    let faces = |body: &str| {
        let model = &lib.models[lib.model(body).unwrap() as usize];
        let mesh = &lib.meshes[model.meshes[0] as usize];
        let (first, count) = (mesh.first_index as usize, mesh.index_count as usize);
        let mut kinds = std::collections::BTreeMap::<u32, f32>::new();
        for t in lib.indices[first..first + count].chunks_exact(3) {
            let v = [0, 1, 2].map(|k| &lib.vertices[(i64::from(t[k]) + i64::from(mesh.base_vertex)) as usize]);
            let kind = (lib.materials[(v[0].tag & 0xffff) as usize].rough_flatten.abs() as u32 >> 7) & 15;
            let [a, b, c] = v.map(|v| Vec3::from(v.pos));
            *kinds.entry(kind).or_default() += (b - a).cross(c - a).length() * 0.5e4;
        }
        kinds
    };
    for body in ["sedan", "deliveryVan"] {
        let kinds = faces(body);
        let rows = lib.meta.vehicle_cockpits[&lib.model(body).unwrap()];
        println!("{body}: dials {:?} cm2, screen {:?} cm2, screen row {:?}", kinds.get(&13), kinds.get(&12), rows[7]);
        assert!(kinds.get(&13).is_some_and(|a| *a > 60.0), "{body}: no lit dials, {kinds:?}");
        assert!(kinds.get(&12).is_some_and(|a| *a > 120.0), "{body}: no lit screen, {kinds:?}");
        assert!(rows[7][2] > 0.08 && rows[7][3] > 0.035, "{body}: {:?}", rows[7]);
    }
}
