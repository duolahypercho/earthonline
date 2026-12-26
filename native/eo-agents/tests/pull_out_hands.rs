//! (`--car-pull-out`) The pull-out on the drawn skeletons: the player's baked pose as the game
//! draws it each frame, arms solved to the handle and to the drawn driver.

use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_agents::npc_live_motion::pull_out::{self as po, DoorSpec, PullOut, Resist};
use eo_agents::{GpuAgent, occupants::Posture};
use glam::{Quat, Vec3};

fn library() -> Option<Library> {
    let source = PeopleSource::from_env();
    if matches!(source, PeopleSource::Off) { return None; }
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut lib = Library::load_opts(&repo, Some(&repo.join("native/cache")), &source,
        CookOptions { vehicle_poses: true, ..Default::default() }).unwrap();
    assert!(lib.install_player_live_rig().unwrap());
    Some(lib)
}

#[test]
fn pull_out_drawn_hands_are_on_what_they_hold() {
    let Some(lib) = library() else { return };
    let car = DoorSpec {
        side: 1.0,
        hinge: Vec3::new(0.920, 0.843, 0.988),
        handle: Vec3::new(0.918, 0.888, 0.060),
        seat: Vec3::new(0.37, 0.46, 0.04),
        roof_y: 1.45,
        half_width: 0.92,
        open_rad: 1.10,
    };
    let driver_model = *lib.meta.people_models.iter().find(|&&m| m != lib.meta.player_model).unwrap();
    let mut faults = Vec::new();
    for resist in [Resist::GiveUp, Resist::HoldOn] {
        let take = PullOut::new(car, resist);
        let (mut held, mut off, mut worst) = (0, 0, 0.0f32);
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
            let driver = GpuAgent { model: driver_model, pos: them.to_array(), rot: Quat::from_rotation_y(scene.driver.yaw).to_array(), scale: 1.0, ..Default::default() };
            let mut rows = Vec::new();
            for (hand, miss) in po::hands(&lib, &mut player, Some((driver, Posture::car_entry(scene.driver_entry, car.seat.y))), &mut rows).into_iter().enumerate() {
                let Some(miss) = miss else { continue };
                held += 1;
                worst = worst.max(miss);
                if miss > 0.03 {
                    off += 1;
                    if off <= 40 {
                        faults.push(format!("{resist:?} hand {hand} at {t:.2} s: {:.0} cm, aim {:?}", miss * 100.0, scene.player.aim[hand]));
                    }
                }
            }
            t += 1.0 / 60.0;
        }
        println!("{resist:?}: {off} of {held} holding frames over 3 cm, worst {:.1} cm", worst * 100.0);
        assert!(held > 30, "{resist:?}: the hands held almost nothing");
    }
    assert!(faults.is_empty(), "{faults:#?}");
}
