//! The render thread owns the library and its instance as a single generation.
//! No work posted to workers or the GPU can borrow a generation. Only wire
//! values leave these calls, including when the game is paused.
use super::{abi::*, loader::Library};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    ffi::c_void,
    fs,
    path::{Path, PathBuf},
    ptr::NonNull,
    time::Instant,
};

struct Generation {
    library: Library,
    instance: NonNull<c_void>,
}

impl Generation {
    fn open(path: &Path, saved: Snapshot) -> Result<Self> {
        let library = Library::open(path)?;
        // SAFETY: the module receives a live record for the duration of create.
        let instance = NonNull::new(unsafe { (library.api().create)(&saved) })
            .context("the new gameplay module rejected the current state")?;
        let candidate = Self { library, instance };
        ensure!(
            candidate.snapshot()? == saved,
            "gameplay migration lost state"
        );
        candidate.validate()?;
        Ok(candidate)
    }

    fn snapshot(&self) -> Result<Snapshot> {
        let mut saved = Snapshot::default();
        // SAFETY: instance belongs to this library and the render thread owns it.
        ensure!(
            unsafe { (self.library.api().save)(self.instance.as_ptr(), &mut saved) },
            "gameplay snapshot failed"
        );
        Ok(saved)
    }

    fn frame(&mut self, dt: f64, active: bool, step: f64) -> Snapshot {
        // SAFETY: the module owns the instance and has exclusive access this call.
        unsafe { (self.library.api().frame)(self.instance.as_ptr(), dt, active, step) }
    }

    fn fly(&self, input: &FlyInput) -> FlyOutput {
        // SAFETY: the module only reads input during this call.
        unsafe { (self.library.api().fly)(input) }
    }

    fn focus(&self, input: &FocusInput) -> f64 {
        // SAFETY: the module only reads input during this call.
        unsafe { (self.library.api().focus)(input) }
    }

    // SAFETY for these four calls: the advertised table was checked before
    // publication. Inputs are borrowed for the call and results are values.
    fn view(&self, input: &ViewInput) -> ViewOutput {
        unsafe { (self.library.api().view)(input) }
    }
    fn motion(&self, input: &MotionInput) -> MotionOutput {
        unsafe { (self.library.api().motion)(input) }
    }
    fn world(&self, input: &WorldInput) -> WorldOutput {
        unsafe { (self.library.api().world)(input) }
    }
    fn water(&self, input: &WaterInput) -> WaterOutput {
        unsafe { (self.library.api().water)(input) }
    }

    /// Exercise the new code with independent histories before it can affect
    /// the streamers, collision response or GPU uploads.
    fn validate(&self) -> Result<()> {
        let mut probe = Trace::default();
        for i in 0..4 {
            let (view, motion, world, water) = probe.step(self, i);
            ensure!([view.left, view.right, view.up, view.down, view.half_h,
                view.state.yaw_rate, view.state.pitch_rate].into_iter().all(f32::is_finite),
                "invalid renderer prediction");
            ensure!(motion.displacement.into_iter().chain(motion.motion.velocity)
                .chain(motion.motion.acceleration).all(f64::is_finite), "invalid motion");
            ensure!(world.travel.into_iter().chain(world.turn).chain(water.focus).all(f64::is_finite)
                && water.count as usize <= water.impulses.len()
                && water.impulses.iter().all(|p| p.pos_r.iter().chain(&p.vel_s).all(|v| v.is_finite())),
                "invalid world output");
        }
        Ok(())
    }
}

/// A deterministic camera turn and walk, including the feedback step after
/// collision. A replay owns fresh copies of every history it advances.
#[derive(Default)]
struct Trace {
    view: ViewState,
    motion: Motion,
    position: [f64; 2],
    world: WorldSnapshot,
    water: WaterState,
}

impl Trace {
    fn step(&mut self, code: &Generation, i: u32) -> (ViewOutput, MotionOutput, WorldOutput, WaterOutput) {
        let dt = eo_player::tuning::FIXED_STEP_S;
        let view = code.view(&ViewInput {
            state: self.view, t: i as f64 * dt, yaw: i as f32 * 0.003, pitch: 0.05,
            fov_y_deg: 52., aspect: 16. / 9., margin_deg: 35., predict_s: 0.3,
        });
        self.view = view.state;
        let step = code.motion(&MotionInput {
            motion: self.motion, position: self.position, dt,
            desired_or_moved: [0., if i % 240 < 120 { 4. } else { -4. }],
            ..Default::default()
        });
        for (p, d) in self.position.iter_mut().zip(step.displacement) { *p += d; }
        let settled = code.motion(&MotionInput {
            motion: step.motion, desired_or_moved: step.displacement, position: self.position,
            dt, settle: true, ..Default::default()
        });
        self.motion = settled.motion;
        let world = code.world(&WorldInput {
            state: self.world, focus: self.position, dt, tile_m: eo_street::STREET_TILE_M,
            radius_m: crate::agents::SIM_RADIUS_M,
        });
        self.world = world.state;
        let water = code.water(&WaterInput {
            state: self.water, position: [self.position[0], 0., self.position[1]],
            player_xz: self.position, forward: [0.,0.,1.], enabled: true, dt,
            ..Default::default()
        });
        self.water = water.state;
        (view, settled, world, water)
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        // SAFETY: exactly once, before dropping the library that allocated it.
        unsafe { (self.library.api().destroy)(self.instance.as_ptr()) }
    }
}

struct Host {
    dir: PathBuf,
    generation: String,
    live: Generation,
    side: Option<(String, Generation)>,
    calls: [u64; 4],
    resources: Value,
    swaps: u64,
}

thread_local! {
    static HOST: RefCell<Option<Host>> = const { RefCell::new(None) };
}

fn with<T>(f: impl FnOnce(&mut Host) -> T) -> T {
    HOST.with_borrow_mut(|slot| {
        #[cfg(all(test, eo_resident_host))]
        slot.get_or_insert_with(tests::thread_host);
        f(slot
            .as_mut()
            .expect("resident gameplay is owned by the play thread"))
    })
}

fn artifact(dir: &Path, generation: &str) -> Result<PathBuf> {
    ensure!(
        generation.len() == 64 && generation.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid resident generation"
    );
    let path = dir.join(format!("{generation}.dylib"));
    ensure!(
        fs::symlink_metadata(&path)?.is_file(),
        "expected a resident library"
    );
    Ok(path)
}

fn write(dir: &Path, file: &str, data: &Value) -> Result<()> {
    let tmp = dir.join(format!("{file}.tmp"));
    fs::write(&tmp, serde_json::to_vec(data)?)?;
    fs::rename(tmp, dir.join(file))?;
    Ok(())
}

pub(crate) fn start() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("EO_LIVE_DIR").context("missing EO_LIVE_DIR")?)
        .join("hot/resident");
    let generation = std::env::var("EO_RESIDENT_MODULE")?;
    let live = Generation::open(&artifact(&dir, &generation)?, Snapshot::default())?;
    let pid = std::process::id();
    // The supervisor has retired the last process before this one can start.
    for stale in ["active.json", "request.json", "applied.json"] {
        if let Err(e) = fs::remove_file(dir.join(stale)) {
            if e.kind() != std::io::ErrorKind::NotFound { return Err(e.into()); }
        }
    }
    write(
        &dir,
        "current.json",
        &json!({"pid": pid, "generation": generation, "id": 0}),
    )?;
    eprintln!("resident gameplay: started {generation}");
    HOST.with_borrow_mut(|slot| {
        *slot = Some(Host {
            dir,
            generation,
            live,
            side: None,
            calls: [0; 4],
            resources: Value::Null,
            swaps: 0,
        })
    });
    #[cfg(eo_resident_host)]
    {
        eo_player::momentum::install_integrator(motion);
        eo_render::view_detail::install_predictor(view);
    }
    Ok(())
}

pub(crate) fn frame(_: Snapshot, dt: f64, active: bool, step: f64) -> Snapshot {
    with(|host| host.live.frame(dt, active, step))
}

pub(crate) fn fly(input: &FlyInput) -> FlyOutput {
    with(|host| host.live.fly(input))
}

pub(crate) fn focus(input: &FocusInput) -> f64 {
    with(|host| host.live.focus(input))
}

fn view(input: &ViewInput) -> ViewOutput {
    with(|host| host.code(0).view(input))
}

fn motion(input: &MotionInput) -> MotionOutput {
    with(|host| host.code(1).motion(input))
}

pub(crate) fn world(input: &WorldInput) -> WorldOutput {
    with(|host| host.code(2).world(input))
}

pub(crate) fn water(input: &WaterInput) -> WaterOutput {
    with(|host| host.code(3).water(input))
}

/// Select a private instance for timed scene calls. Dropping it cannot
/// change the live module's state or leave a pointer in another crate.
pub(crate) fn select(name: Option<&str>) -> Result<()> {
    with(|host| {
        if host.side.as_ref().map(|(n, _)| n.as_str()) != name {
            host.side = match name {
                None => None,
                Some(name) => Some((name.to_owned(),
                    Generation::open(&artifact(&host.dir, name)?, host.live.snapshot()?)?)),
            };
        }
        Ok(())
    })
}

pub(crate) fn status() -> Value {
    HOST.with_borrow(|slot| {
        slot.as_ref().map_or(Value::Null, |host| {
            json!({
                "generation": host.generation, "swaps": host.swaps, "abi": VERSION,
                "calls": host.counts(), "resources": host.resources
            })
        })
    })
}

impl Host {
    fn code(&mut self, index: usize) -> &Generation {
        if let Some((_, code)) = &self.side { return code; }
        self.calls[index] += 1;
        &self.live
    }

    fn counts(&self) -> Value {
        let [view, motion, world, water] = self.calls;
        json!({"view": view, "motion": motion, "world": world, "water": water})
    }

    fn replace(&mut self, request: &Value) -> Result<Value> {
        ensure!(self.side.is_none(), "cannot replace an A/B side");
        let now = Instant::now();
        let pid = std::process::id();
        ensure!(request["pid"] == pid, "stale resident request");
        let id = request["id"].as_u64().context("missing resident swap ID")?;
        let name = request["generation"]
            .as_str()
            .context("missing resident generation")?;
        let saved = self.live.snapshot()?;
        let next = Generation::open(&artifact(&self.dir, name)?, saved)?;
        let receipt = json!({"pid": pid, "id": id, "ok": true, "generation": name,
            "previous": self.generation, "frames": saved.frames, "play_frames": saved.play_frames,
            "abi": VERSION, "resources": self.resources, "previous_calls": self.counts(),
            "short_frames": saved.short_frames, "swaps": self.swaps + 1, "reused_pipelines": true,
            "migration_us": now.elapsed().as_micros() as u64});
        // No other caller can enter this thread-local while the pair changes.
        // Failure to publish the durable commit leaves the previous pair intact.
        let previous = std::mem::replace(&mut self.live, next);
        if let Err(err) = write(&self.dir, "current.json", &receipt) {
            self.live = previous;
            return Err(err);
        }
        self.generation = name.to_owned();
        self.calls = [0; 4];
        self.resources = Value::Null;
        self.swaps += 1;
        drop(previous);
        Ok(receipt)
    }

    fn poll(&mut self, resources: impl FnOnce() -> Value) -> Result<bool> {
        let active = self.dir.join("active.json");
        if let Err(e) = fs::rename(self.dir.join("request.json"), &active) {
            if e.kind() == std::io::ErrorKind::NotFound {
                if self.resources.is_null() { self.resources = resources(); }
                return Ok(false);
            }
            return Err(e.into());
        }
        self.resources = resources();
        let result = self.answer(&active);
        fs::remove_file(active)?;
        result.map(|_| true)
    }

    fn answer(&mut self, active: &Path) -> Result<()> {
        let request: Value = serde_json::from_slice(&fs::read(active)?)?;
        let receipt = self.replace(&request).unwrap_or_else(|e| {
            json!({
                "id": request["id"], "pid": std::process::id(), "generation": request["generation"],
                "ok": false, "error": format!("{e:#}")
            })
        });
        eprintln!("resident gameplay: {receipt}");
        write(&self.dir, "applied.json", &receipt)
    }
}

/// Called after present, outside all module calls and before starting an A/B job.
pub(crate) fn poll(resources: impl FnOnce() -> Value) -> bool {
    with(|host| {
        host.poll(resources).unwrap_or_else(|e| {
            eprintln!("resident gameplay: {e:#}");
            false
        })
    })
}

// Timed GPU segments do not run every player path. Exercise all CPU hooks
// on independent instances, from identical state, outside the GPU timings.
pub(crate) fn replay(sides: [Option<&Path>; 2]) -> Result<Value> {
    let mut names = [None, None];
    for (name, dir) in names.iter_mut().zip(sides) {
        if let Some(dir) = dir {
            let plan: Value = serde_json::from_slice(&fs::read(dir.join("swap.json"))?)?;
            *name = plan["resident"].as_str().map(str::to_owned);
        }
    }
    if names == [None, None] {
        return Ok(Value::Null);
    }
    with(|host| {
        let saved = host.live.snapshot()?;
        let mut samples = [Vec::new(), Vec::new()];
        let mut generations = Vec::new();
        for name in &names {
            let name = name.as_ref().unwrap_or(&host.generation);
            generations.push((name, artifact(&host.dir, name)?));
        }
        const N: u32 = 8192;
        for i in [0, 1, 1, 0] {
            let mut run = Generation::open(&generations[i].1, saved)?;
            let mut input = FlyInput {
                axes: [1., 0., 0.],
                speed: 2.,
                pitch_limit: 1.4,
                yaw_delta: 0.001,
                dt: 1. / 60.,
                ..Default::default()
            };
            let focus = FocusInput {
                shoulders: [0., 0., 3.],
                forward: [0., 0., 1.],
                ..Default::default()
            };
            let mut trace = Trace::default();
            let t = Instant::now();
            for i in 0..N {
                std::hint::black_box(trace.step(&run, i));
                std::hint::black_box(run.frame(input.dt, true, eo_player::tuning::FIXED_STEP_S));
                let pose = run.fly(&input);
                input.eye = pose.eye;
                input.yaw = pose.yaw;
                std::hint::black_box(run.focus(&focus));
            }
            samples[i].push(t.elapsed().as_secs_f64() * 1e9 / f64::from(N));
        }
        Ok(
            json!({"hooks": ["frame", "fly", "focus", "view", "motion", "world", "water"], "iterations": N, "order": "ABBA",
            "base": generations[0].0, "new": generations[1].0, "ns_per_iteration": samples}),
        )
    })
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
