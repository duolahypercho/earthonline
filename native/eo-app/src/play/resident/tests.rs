//! Exercise the real library boundary with independent builds in a private directory.
use super::*;
use std::process::Command;

struct Builds(std::path::PathBuf);

const RESIDENT: &str = "eo-app/src/play/resident";
const MOTION: &str = "eo-player/src/momentum";
const VIEW: &str = "eo-render/src/view_detail";

impl Builds {
    fn new(case: &str) -> anyhow::Result<Self> {
        let dir = std::env::temp_dir().join(format!("eo-resident-{case}-{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let builds = Self(dir);
        let native = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        // Preserve kernel.rs's relative imports and keep edits out of the worktree.
        for (folder, files) in [
            (RESIDENT, &["kernel.rs", "abi.rs", "camera.rs", "gameplay.rs", "world.rs", "world_abi.rs"][..]),
            (MOTION, &["abi.rs", "physics.rs"][..]),
            (VIEW, &["abi.rs", "predict.rs"][..]),
        ] {
            let target = builds.0.join(folder);
            std::fs::create_dir_all(&target)?;
            for file in files {
                std::fs::copy(native.join(folder).join(file), target.join(file))?;
            }
        }
        Ok(builds)
    }

    fn edit(&self, folder: &str, file: &str, edits: &[(&str, &str)]) -> anyhow::Result<()> {
        let path = self.0.join(folder).join(file);
        let mut source = fs::read_to_string(&path)?;
        for &(from, to) in edits {
            anyhow::ensure!(source.matches(from).count() == 1, "expected one {from:?} in {file}");
            source = source.replace(from, to);
        }
        fs::write(path, source)?;
        Ok(())
    }

    fn compile(&self, name: &str) -> anyhow::Result<std::path::PathBuf> {
        let path = self.0.join(format!("{name}.dylib"));
        let output = Command::new("rustc")
            .current_dir(self.0.join(RESIDENT))
            .args([
                "--edition=2024",
                "--crate-type=cdylib",
                "kernel.rs",
                "-o",
            ])
            .arg(&path)
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(path)
    }

    fn host(&self, name: &str) -> anyhow::Result<Host> {
        Ok(Host {
            dir: self.0.clone(),
            live: Generation::open(&self.compile(name)?, Snapshot::default())?,
            generation: name.to_owned(),
            swaps: 0,
            side: None,
            calls: [0; 4],
            resources: Value::Null,
        })
    }
}

impl Drop for Builds {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// The test harness does not call main. Give each worker that exercises
// a live hook its own real module, game state and private directory.
#[cfg(eo_resident_host)]
pub(super) fn thread_host() -> Host {
    thread_local! {
        static BUILDS: Builds = Builds::new(&format!("worker-{:?}", std::thread::current().id()))
            .expect("create private resident test directory");
    }
    let host = BUILDS.with(|builds| builds.host(&"0".repeat(64)))
        .expect("load resident gameplay for the test thread");
    eo_player::momentum::install_integrator(motion);
    eo_render::view_detail::install_predictor(view);
    host
}

#[test]
fn new_integrators_continue_the_live_turn_stride_and_tile_route() -> anyhow::Result<()> {
    let builds = Builds::new("motion")?;
    let (old, next, wrong) = ("1".repeat(64), "2".repeat(64), "3".repeat(64));
    let mut host = builds.host(&old)?;
    let saved = host.live.frame(0.01, true, 1. / 60.);

    // Advance a walker through collision feedback. The next step starts
    // with the speed and position reached in the previous library.
    let mut walk = MotionInput {
        dt: 1. / 64.,
        desired_or_moved: [0., 4.],
        ..Default::default()
    };
    let start = host.live.motion(&walk);
    assert!(start.displacement[1] > 0.);
    walk.position = start.displacement;
    walk.motion = host.live.motion(&MotionInput {
        settle: true,
        motion: start.motion,
        desired_or_moved: start.displacement,
        ..walk
    }).motion;
    assert!(walk.motion.has_last);
    assert_eq!(walk.motion.last, walk.position);

    let mut view = ViewInput {
        t: 1., fov_y_deg: 60., aspect: 1., predict_s: 0.25,
        ..Default::default()
    };
    view.state = host.live.view(&view).state;
    view.t = 1.05;
    view.yaw = 0.05;
    view.state = host.live.view(&view).state;
    assert!(view.state.yaw_rate > 0.);
    view.t = 1.1;
    view.yaw = 0.12;

    let mut route = WorldInput {
        dt: 0.5, tile_m: 10., radius_m: 20.,
        ..Default::default()
    };
    route.state = host.live.world(&route).state;
    route.focus[0] = 1.;
    route.state = host.live.world(&route).state;
    route.focus[0] = 2.;
    assert!(route.state.has_heading);

    let mut water = WaterInput {
        enabled: true, mode: WALK, dt: 1. / 16.,
        ..Default::default()
    };
    water.state = host.live.water(&water).state;
    water.position[2] = 0.125;

    let old_walk = host.live.motion(&walk);
    let old_view = host.live.view(&view);
    let old_route = host.live.world(&route);
    let old_water = host.live.water(&water);

    // Give each private type a new owning field and use it in the calculation.
    // Retaining even one of the old hooks would leave its old behavior visible.
    builds.edit(MOTION, "physics.rs", &[
        ("struct Integrator {", "struct Integrator { gain: Box<f64>,"),
        ("let mut body = Integrator {", "let mut body = Integrator { gain: Box::new(2.),"),
        ("c::ACCEL_MPS2", "*self.gain * c::ACCEL_MPS2"),
    ])?;
    builds.edit(VIEW, "predict.rs", &[
        ("struct Turn {", "struct Turn { smoothing: Box<f32>,"),
        ("last: (state.initialized", "smoothing: Box::new(2.), last: (state.initialized"),
        ("-dt / RATE_TAU_S", "-dt / (*self.smoothing * RATE_TAU_S)"),
    ])?;
    builds.edit(RESIDENT, "world.rs", &[
        ("struct Predictor {", "struct Predictor { horizon: Box<f64>,"),
        ("let mut predictor = Predictor {", "let mut predictor = Predictor { horizon: Box::new(1.),"),
        ("2.0 / input.dt", "*self.horizon / input.dt"),
        ("0.95 * pulse", "0.475 * pulse"),
    ])?;
    builds.compile(&next)?;
    let request = |id: u64, generation: &str| json!({"pid": std::process::id(), "id": id, "generation": generation});
    host.replace(&request(1, &next))?;
    assert_eq!(host.live.snapshot()?, saved);

    let step = host.live.motion(&walk);
    let v = walk.motion.velocity[1];
    assert_eq!(step.motion.velocity[1] - v, 2. * (old_walk.motion.velocity[1] - v));
    assert!(step.displacement[1] > old_walk.displacement[1]);
    let turn = host.live.view(&view);
    assert!(turn.state.yaw_rate > view.state.yaw_rate && turn.right < old_view.right);
    let path = host.live.world(&route);
    assert!(path.valid && path.has_turn);
    assert_eq!(path.state, old_route.state);
    assert_eq!(path.travel[0], 0.5 * old_route.travel[0]);
    let wake = host.live.water(&water);
    assert!(wake.state.stride > 0. && wake.count == 2);
    assert_eq!(wake.state, old_water.state);
    assert_eq!(wake.impulses[0].vel_s[3], 0.5 * old_water.impulses[0].vel_s[3]);

    // A stale ABI under a correctly named export must leave every hook intact.
    builds.edit(RESIDENT, "kernel.rs", &[("version: VERSION,", "version: VERSION - 1,")])?;
    builds.compile(&wrong)?;
    let error = host.replace(&request(2, &wrong)).unwrap_err();
    assert!(error.to_string().contains("resident ABI"));
    assert_eq!(host.generation, next);
    assert_eq!(host.swaps, 1);
    assert_eq!(host.live.snapshot()?, saved);
    assert_eq!(host.live.motion(&walk), step);
    assert_eq!(host.live.view(&view), turn);
    assert_eq!(host.live.world(&route), path);
    assert_eq!(host.live.water(&water), wake);
    Ok(())
}

#[test]
fn changing_the_private_layout_keeps_progress_and_a_bad_restore_keeps_the_previous_code()
-> anyhow::Result<()> {
    let builds = Builds::new("gameplay")?;
    let (old, boxed, lost) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
    let mut host = builds.host(&old)?;
    host.live.frame(0.01, true, 0.02);
    let saved = host.live.snapshot()?;
    assert_eq!(
        saved,
        Snapshot {
            frames: 1,
            play_frames: 1,
            short_frames: 1
        }
    );

    // Allocate the new field in the new image. A raw copy of the old object
    // would have no box here, and using its old frame hook would add only one.
    let gameplay = builds.0.join(RESIDENT).join("gameplay.rs");
    let changed = std::fs::read_to_string(&gameplay)?
        .replace(
            "pub struct Gameplay {",
            "pub struct Gameplay { stride: Box<u64>,",
        )
        .replace(
            "frames: saved.frames",
            "stride: Box::new(2), frames: saved.frames",
        )
        .replace("self.frames += 1;", "self.frames += *self.stride;");
    std::fs::write(&gameplay, &changed)?;
    std::fs::write(
        builds.0.join(RESIDENT).join("camera.rs"),
        r#"
        use super::abi::*;
        pub fn fly(_: &FlyInput) -> FlyOutput { FlyOutput { yaw: 0.5, ..Default::default() } }
        pub fn focus(_: &FocusInput) -> f64 { 7.0 }
    "#,
    )?;
    builds.compile(&boxed)?;
    let fly = FlyInput::default();
    let focus = FocusInput {
        shoulders: [0., 0., 3.],
        forward: [0., 0., 1.],
        ..Default::default()
    };
    let previous = (host.live.fly(&fly), host.live.focus(&focus));
    let request = |id: u64, generation: &str| json!({"pid": std::process::id(), "id": id, "generation": generation});

    // Force failure after constructing the next instance, during publication.
    let published = builds.0.join("current.json");
    fs::create_dir(&published)?;
    assert!(host.replace(&request(1, &boxed)).is_err());
    fs::remove_dir(&published)?;
    assert_eq!(host.generation, old);
    assert_eq!(host.live.snapshot()?, saved);
    assert_eq!((host.live.fly(&fly), host.live.focus(&focus)), previous);

    let receipt = host.replace(&request(2, &boxed))?;
    assert_eq!(receipt["previous"], old);
    assert_eq!(host.live.snapshot()?, saved);
    assert_eq!(host.live.fly(&fly).yaw, 0.5);
    assert_eq!(host.live.focus(&focus), 7.0);
    let after = host.live.frame(0.03, true, 0.02);
    assert_eq!(
        after,
        Snapshot {
            frames: 3,
            play_frames: 2,
            short_frames: 1
        }
    );

    std::fs::write(
        &gameplay,
        changed.replace("frames: saved.frames", "frames: 0"),
    )?;
    let broken = builds.compile(&lost)?;
    drop(Library::open(&broken)?);
    assert!(host.replace(&request(3, &lost)).is_err());
    builds.edit(RESIDENT, "kernel.rs", &[("eo_resident_v2", "eo_resident_v1")])?;
    let missing = Library::open(&builds.compile("missing-export")?)
        .err()
        .unwrap();
    assert!(missing.to_string().contains("eo_resident_v2"));
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(&published)?)?,
        receipt
    );
    assert_eq!(host.generation, boxed);
    assert_eq!(host.swaps, 1);
    assert_eq!(host.live.snapshot()?, after);
    assert_eq!(
        host.live.frame(0.04, false, 0.02),
        Snapshot { frames: 5, ..after }
    );
    Ok(())
}
