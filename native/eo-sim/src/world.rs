//! The world: the resident network, the regions, one shared clock, a
//! persistent worker pool that steps regions in parallel, and an off-thread
//! runner that keeps the whole simulation off the render thread.
//!
//! FIXED STEP. `World::step` advances the shared clock by one fixed step
//! (`FIXED_STEP_S`, the JS `PHYSICS_FIXED_STEP_SECONDS`) and steps every
//! region with it. `World::advance(frame_dt)` accumulates frame time and runs
//! as many fixed steps as are due (capped), exactly like the JS simulation
//! clock - but each step here costs tens of microseconds, not milliseconds.
//!
//! DETERMINISM. A region's result depends only on the network, the clock, its
//! seed and its focus inputs: regions share nothing mutable, every random draw
//! comes from the region's own sequences or from keyed hashes, so the result
//! is the same on one thread or twenty-four (`tests/determinism.rs`).
//!
//! THREADS. `WorkerPool` is a fixed set of OS threads parked on a condvar;
//! a step hands them the region slice and they pull regions off an atomic
//! cursor (the calling thread works too). No per-step allocation, no thread
//! creation per step.
//!
//! OFF THE RENDER THREAD. `AsyncSim` moves the world onto its own thread. The
//! render thread posts the frame's focus inputs and elapsed time, and picks up
//! the newest published agent buffers through a triple buffer: its cost per
//! frame is two short mutex sections and a pointer swap, whatever the
//! population.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::consts::FIXED_STEP_S;
use crate::network::Network;
use crate::corridor::Corridors;
use crate::fauna::{BirdInstance, FaunaEvent, Pigeons};
use crate::output::{AgentBuffer, CorridorInstance, SimCommand};
use crate::region::{Focus, Region};
use crate::vehicles::{TrafficObservation, TrafficObstacle};

#[derive(Clone, Copy)]
struct Task {
    regions: *mut Region,
    len: usize,
    net: *const Network,
    time: f64,
    dt: f64,
    cpu_ns: *const AtomicUsize,
}
// SAFETY: a Task is only dereferenced between `run` publishing it and `run`
// returning; `run` holds the exclusive borrow of the regions and the shared
// borrow of the network for that whole interval, and each region index is
// claimed by exactly one thread through the atomic cursor.
unsafe impl Send for Task {}

struct PoolState {
    generation: u64,
    task: Option<Task>,
    busy: usize,
    shutdown: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    start: Condvar,
    done: Condvar,
    cursor: AtomicUsize,
}

pub struct WorkerPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

fn work(shared: &PoolShared, task: Task) {
    loop {
        let i = shared.cursor.fetch_add(1, Ordering::Relaxed);
        if i >= task.len {
            break;
        }
        let t0 = Instant::now();
        // SAFETY: see `Task`.
        unsafe {
            let region = &mut *task.regions.add(i);
            region.step(&*task.net, task.time, task.dt);
            (*task.cpu_ns).fetch_add(t0.elapsed().as_nanos() as usize, Ordering::Relaxed);
        }
    }
}

impl WorkerPool {
    /// `threads` helpers besides the calling thread.
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState { generation: 0, task: None, busy: 0, shutdown: false }),
            start: Condvar::new(),
            done: Condvar::new(),
            cursor: AtomicUsize::new(0),
        });
        let workers = (0..threads)
            .map(|k| {
                let shared = shared.clone();
                std::thread::Builder::new()
                    .name(format!("eo-sim-{k}"))
                    .spawn(move || {
                        let mut seen = 0u64;
                        loop {
                            let task = {
                                let mut st = shared.state.lock().unwrap();
                                while st.generation == seen && !st.shutdown {
                                    st = shared.start.wait(st).unwrap();
                                }
                                if st.shutdown {
                                    return;
                                }
                                seen = st.generation;
                                st.task
                            };
                            if let Some(task) = task {
                                work(&shared, task);
                            }
                            let mut st = shared.state.lock().unwrap();
                            st.busy -= 1;
                            if st.busy == 0 {
                                shared.done.notify_all();
                            }
                        }
                    })
                    .expect("spawn simulation worker")
            })
            .collect();
        WorkerPool { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len()
    }

    /// Step every region once, in parallel. Returns the summed CPU time of the region steps, ns.
    pub fn run(&self, regions: &mut [Region], net: &Network, time: f64, dt: f64) -> u64 {
        let cpu = AtomicUsize::new(0);
        let task = Task { regions: regions.as_mut_ptr(), len: regions.len(), net, time, dt, cpu_ns: &cpu };
        self.shared.cursor.store(0, Ordering::Relaxed);
        {
            let mut st = self.shared.state.lock().unwrap();
            st.task = Some(task);
            st.busy = self.workers.len();
            st.generation += 1;
            self.shared.start.notify_all();
        }
        work(&self.shared, task);
        let mut st = self.shared.state.lock().unwrap();
        while st.busy > 0 {
            st = self.shared.done.wait(st).unwrap();
        }
        st.task = None;
        cpu.load(Ordering::Relaxed) as u64
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            self.shared.start.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StepTiming {
    /// Wall time of the last step, ns.
    pub wall_ns: u64,
    /// CPU time summed over every thread that stepped a region, ns.
    pub cpu_ns: u64,
}

pub struct World {
    pub net: Network,
    pub regions: Vec<Region>,
    pub time: f64,
    pub steps: u64,
    accumulator: f64,
    pool: Option<WorkerPool>,
    pub last: StepTiming,
    /// The corridor layer (the long roads' through traffic), stepped on this
    /// clock by `advance` after the regions, with the first region's focus
    /// for its hand-over. It keeps every posted second (the regions drop what
    /// `MAX_STEPS_PER_ADVANCE` cannot catch up), so its state is a function of
    /// the time posted and not of how the posts were batched: a still replays.
    pub corridors: Option<Corridors>,
    /// The corridor layer's fixed steps due, in thousandths of a step (whole numbers, so a sum of posts never rounds differently).
    corridor_due: i64,
    /// Fixed steps the corridor layer has run.
    pub corridor_steps: u64,
    /// (`--pigeons`) the rock-pigeon flocks (`fauna`), stepped on this clock
    /// by `advance` after the corridor layer, on their own count as it is
    /// (every posted second kept, so a still replays). None: no layer, and
    /// nothing else changes.
    pub fauna: Option<Pigeons>,
    /// The pigeon layer's fixed steps due, in thousandths of a step.
    fauna_due: i64,
    /// Fixed steps the pigeon layer has run.
    pub fauna_steps: u64,
}

/// The most fixed steps the corridor layer catches up in one `advance` (10 s;
/// a longer stall drops the rest). INFERRED: well past a shot's warm-up
/// (120 frames) and a loading hitch, and about 60 ms of the simulation
/// thread at the layer's cost of about 0.1 ms a step.
pub const CORRIDOR_CATCH_UP_STEPS: i64 = 600;
const CORRIDOR_STEP_PARTS: i64 = 1000;

/// The most fixed steps one `advance` runs (the JS clock's catch-up cap).
pub const MAX_STEPS_PER_ADVANCE: u32 = 8;

impl World {
    pub fn new(net: Network) -> Self {
        World { net, regions: vec![], time: 0.0, steps: 0, accumulator: 0.0, pool: None, last: StepTiming::default(), corridors: None, corridor_due: 0, corridor_steps: 0, fauna: None, fauna_due: 0, fauna_steps: 0 }
    }

    /// Use `helpers` worker threads besides the stepping thread (0: step inline).
    pub fn set_threads(&mut self, helpers: usize) {
        self.pool = if helpers > 0 { Some(WorkerPool::new(helpers)) } else { None };
    }

    pub fn threads(&self) -> usize {
        1 + self.pool.as_ref().map_or(0, |p| p.threads())
    }

    /// One fixed step of every region (the corridor layer steps in `advance`, on its own count).
    pub fn step(&mut self) {
        let dt = FIXED_STEP_S;
        self.time += dt;
        self.steps += 1;
        let t0 = Instant::now();
        let cpu = match (&self.pool, self.regions.len()) {
            (Some(pool), n) if n > 1 => pool.run(&mut self.regions, &self.net, self.time, dt),
            _ => {
                for r in self.regions.iter_mut() {
                    r.step(&self.net, self.time, dt);
                }
                t0.elapsed().as_nanos() as u64
            }
        };
        self.last = StepTiming { wall_ns: t0.elapsed().as_nanos() as u64, cpu_ns: cpu };
    }

    /// The corridor layer's due fixed steps (`frame_dt` more posted). Returns how many ran.
    fn advance_corridors(&mut self, frame_dt: f64) -> u32 {
        let Some(c) = &mut self.corridors else { return 0 };
        self.corridor_due += (frame_dt.max(0.0) / FIXED_STEP_S * CORRIDOR_STEP_PARTS as f64).round() as i64;
        let focus = self.regions.first().map(|r| [r.focus.x, r.focus.z]);
        let t1 = Instant::now();
        let mut n = 0;
        while self.corridor_due >= CORRIDOR_STEP_PARTS && n < CORRIDOR_CATCH_UP_STEPS {
            self.corridor_due -= CORRIDOR_STEP_PARTS;
            c.step(FIXED_STEP_S, focus);
            n += 1;
        }
        if n == CORRIDOR_CATCH_UP_STEPS {
            self.corridor_due = self.corridor_due.min(CORRIDOR_STEP_PARTS - 1);
        }
        self.corridor_steps += n as u64;
        if n > 0 {
            let ns = t1.elapsed().as_nanos() as u64;
            self.last.cpu_ns += ns;
            self.last.wall_ns += ns;
        }
        n as u32
    }

    /// (`--pigeons`) The pigeon layer's due fixed steps (`frame_dt` more
    /// posted), with the first region's focus standing in for a player the
    /// caller has not given and the regions' walkers as the people the birds
    /// step aside from. Returns how many ran.
    fn advance_fauna(&mut self, frame_dt: f64) -> u32 {
        let Some(p) = &mut self.fauna else { return 0 };
        self.fauna_due += (frame_dt.max(0.0) / FIXED_STEP_S * CORRIDOR_STEP_PARTS as f64).round() as i64;
        if self.fauna_due < CORRIDOR_STEP_PARTS {
            return 0;
        }
        let t1 = Instant::now();
        let focus = self.regions.first().map(|r| [r.focus.x, r.focus.z]);
        p.begin(focus, self.regions.iter().flat_map(|r| r.out.walkers.iter().map(move |a| [r.out.origin[0] + a.pos[0] as f64, r.out.origin[1] + a.pos[2] as f64])));
        let mut n = 0;
        while self.fauna_due >= CORRIDOR_STEP_PARTS && n < CORRIDOR_CATCH_UP_STEPS {
            self.fauna_due -= CORRIDOR_STEP_PARTS;
            p.step(FIXED_STEP_S);
            n += 1;
        }
        if n == CORRIDOR_CATCH_UP_STEPS {
            self.fauna_due = self.fauna_due.min(CORRIDOR_STEP_PARTS - 1);
        }
        p.write_output();
        self.fauna_steps += n as u64;
        let ns = t1.elapsed().as_nanos() as u64;
        p.last_ns = ns;
        self.last.cpu_ns += ns;
        self.last.wall_ns += ns;
        n as u32
    }

    /// Run the fixed steps a frame of `frame_dt` seconds makes due. Returns how
    /// many ran (the regions', the corridor layer's and the pigeon layer's).
    pub fn advance(&mut self, frame_dt: f64) -> u32 {
        self.advance_counted(frame_dt).0
    }

    /// Return the exact time discarded by the existing region catch-up cap.
    /// The independently stepped corridor and fauna clocks keep their own time.
    fn advance_counted(&mut self, frame_dt: f64) -> (u32, f64) {
        self.accumulator += frame_dt.max(0.0);
        let mut n = 0;
        while self.accumulator >= FIXED_STEP_S && n < MAX_STEPS_PER_ADVANCE {
            self.accumulator -= FIXED_STEP_S;
            self.step();
            n += 1;
        }
        let dropped = if n == MAX_STEPS_PER_ADVANCE {
            let excess = (self.accumulator - FIXED_STEP_S).max(0.0);
            self.accumulator = self.accumulator.min(FIXED_STEP_S);
            excess
        } else {
            0.0
        };
        (n + self.advance_corridors(frame_dt) + self.advance_fauna(frame_dt), dropped)
    }

    pub fn set_focus(&mut self, region: usize, focus: Focus) {
        if let Some(r) = self.regions.get_mut(region) {
            r.focus = focus;
        }
    }
}

// ---------------------------------------------------------------- off-thread runner

/// The frame the render thread reads.
#[derive(Default, Clone)]
pub struct Frame {
    pub time: f64,
    pub steps: u64,
    pub regions: Vec<AgentBuffer>,
    /// The corridor layer's vehicles and walkers (empty without one).
    pub corridor: Vec<CorridorInstance>,
    /// The corridor layer's fixed steps and its own clock, s.
    pub corridor_steps: u64,
    pub corridor_time: f64,
    /// The last fixed step's timing on the simulation thread.
    pub timing: StepTiming,
    /// (`--pigeons`) the birds in range (empty without the layer).
    pub fauna: Vec<BirdInstance>,
    /// (`--pigeons`) the flushes of the last few seconds, each with its fauna
    /// step: play those newer than the last one played.
    pub fauna_events: Vec<FaunaEvent>,
}

impl Frame {
    fn copy_from(&mut self, world: &World) {
        self.time = world.time;
        self.steps = world.steps;
        self.timing = world.last;
        self.regions.resize_with(world.regions.len(), AgentBuffer::default);
        for (dst, r) in self.regions.iter_mut().zip(&world.regions) {
            dst.former_drivers.clone_from(&r.out.former_drivers);
            dst.origin = r.out.origin;
            dst.time = r.out.time;
            dst.step = r.out.step;
            dst.vehicles.clear();
            dst.vehicles.extend_from_slice(&r.out.vehicles);
            dst.walkers.clear();
            dst.walkers.extend_from_slice(&r.out.walkers);
            // (`--npc-life`) the residents' side channels; empty without it.
            dst.npc_rich.clear();
            dst.npc_rich.extend_from_slice(&r.out.npc_rich);
            dst.vehicle_rich.clear();
            dst.vehicle_rich.extend_from_slice(&r.out.vehicle_rich);
            if !r.out.npc_dialogue.is_empty() || !dst.npc_dialogue.is_empty() {
                dst.npc_dialogue.clone_from(&r.out.npc_dialogue);
            }
        }
        self.corridor.clear();
        self.corridor_steps = world.corridor_steps;
        self.corridor_time = 0.0;
        if let Some(c) = &world.corridors {
            self.corridor.extend_from_slice(&c.out);
            self.corridor_time = c.time();
        }
        self.fauna.clear();
        self.fauna_events.clear();
        if let Some(p) = &world.fauna {
            self.fauna.extend_from_slice(&p.out);
            self.fauna_events.extend_from_slice(&p.events);
        }
    }
}

/// Wall-clock work on the simulation thread, in milliseconds. The peak
/// survives a slow batch even if several complete before the next status.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct PhaseTime {
    pub last_ms: f64,
    pub max_ms: f64,
    pub total_ms: f64,
}

impl PhaseTime {
    pub fn record(&mut self, elapsed: std::time::Duration) {
        self.last_ms = elapsed.as_secs_f64() * 1000.0;
        self.max_ms = self.max_ms.max(self.last_ms);
        self.total_ms += self.last_ms;
    }
}

/// Totals since diagnostics were enabled, through the last completed batch.
/// Posted time is the mailbox's coalesced frame dt, after any render-side cap.
/// The carry is the fixed-step remainder, not lost time.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct AdvanceDiagnostics {
    pub batches: u64,
    pub fixed_steps: u64,
    pub cap_hits: u64,
    pub posted_s: f64,
    pub delivered_s: f64,
    pub dropped_s: f64,
    pub initial_carry_s: f64,
    pub carry_s: f64,
    pub last_posted_s: f64,
    pub max_posted_s: f64,
    pub hook: PhaseTime,
    pub advance: PhaseTime,
    pub copy: PhaseTime,
}

impl AdvanceDiagnostics {
    fn record(&mut self, posted: f64, steps: u64, dropped: f64, carry: f64) {
        self.batches += 1;
        self.fixed_steps += steps;
        self.cap_hits += u64::from(steps == u64::from(MAX_STEPS_PER_ADVANCE));
        self.posted_s += posted;
        self.delivered_s += steps as f64 * FIXED_STEP_S;
        self.dropped_s += dropped;
        self.carry_s = carry;
        self.last_posted_s = posted;
        self.max_posted_s = self.max_posted_s.max(posted);
    }
}

struct Mailbox {
    /// Frame time posted by the render thread and not yet simulated.
    pending_dt: f64,
    // Set by offline captures only. Acknowledge after frame publication.
    capture_ack: Option<std::sync::mpsc::Sender<()>>,
    foci: Vec<Option<Focus>>,
    traffic_obstacle: Option<(Option<TrafficObstacle>, Option<TrafficObstacle>)>,
    traffic_observations: Option<Vec<TrafficObservation>>,
    /// Region index and local action. Through traffic has a separate identity space.
    pending_commands: Vec<(usize, SimCommand)>,
    taken_corridor: Vec<u32>,
    middle: Frame,
    fresh: bool,
    shutdown: bool,
}

struct AsyncShared {
    mail: Mutex<Mailbox>,
    wake: Condvar,
}

/// The world on its own thread, with a triple-buffered frame for the render thread.
pub struct AsyncSim {
    shared: Arc<AsyncShared>,
    front: Frame,
    sync_capture: bool,
    thread: Option<JoinHandle<World>>,
}

impl AsyncSim {
    pub fn start(world: World) -> Self {
        Self::start_with(world, |_| {})
    }

    /// `start`, with `hook` run on the simulation thread after the
    /// foci are applied and before each advance (eo-app streams the network
    /// around the foci there, off the render thread).
    pub fn start_with(world: World, mut hook: impl FnMut(&mut World) + Send + 'static) -> Self {
        Self::start_with_diagnostics(world, || false, move |world, _| hook(world))
    }

    /// Opt-in timing lives only on the simulation thread. The hook reads the
    /// preceding completed batches without enlarging the published frame.
    pub fn start_with_diagnostics(
        mut world: World,
        enabled: impl Fn() -> bool + Send + 'static,
        mut hook: impl FnMut(&mut World, Option<&AdvanceDiagnostics>) + Send + 'static,
    ) -> Self {
        let regions = world.regions.len();
        let mut first = Frame::default();
        first.copy_from(&world);
        let shared = Arc::new(AsyncShared {
            mail: Mutex::new(Mailbox {
                pending_dt: 0.0,
                capture_ack: None,
                foci: vec![None; regions],
                traffic_obstacle: None,
                traffic_observations: None,
                pending_commands: Vec::new(),
                taken_corridor: Vec::new(),
                middle: first.clone(),
                fresh: false,
                shutdown: false,
            }),
            wake: Condvar::new(),
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("eo-sim-main".into())
            .spawn(move || {
                let mut back = Frame::default();
                let mut diagnostics = None::<AdvanceDiagnostics>;
                let mut foci: Vec<Option<Focus>> = vec![None; regions];
                loop {
                    let (dt, obstacle, observations, commands, taken_corridor, capture_ack) = {
                        let mut m = s.mail.lock().unwrap();
                        while m.pending_dt <= 0.0 && m.pending_commands.is_empty() && m.taken_corridor.is_empty() && !m.shutdown {
                            m = s.wake.wait(m).unwrap();
                        }
                        if m.shutdown {
                            return world;
                        }
                        foci.clone_from_slice(&m.foci);
                        for f in m.foci.iter_mut() {
                            *f = None;
                        }
                        (
                            std::mem::take(&mut m.pending_dt),
                            m.traffic_obstacle.take(),
                            m.traffic_observations.take(),
                            std::mem::take(&mut m.pending_commands),
                            std::mem::take(&mut m.taken_corridor),
                            m.capture_ack.take(),
                        )
                    };
                    for (i, f) in foci.iter().enumerate() {
                        if let Some(f) = f {
                            world.set_focus(i, *f);
                        }
                    }
                    if let (Some((vehicle, person)), Some(region)) = (obstacle, world.regions.first_mut()) {
                        region.traffic_obstacle = vehicle;
                        region.on_foot_player = person;
                    }
                    if let (Some(observations), Some(region)) = (observations, world.regions.first_mut()) {
                        region.traffic_observations = observations;
                    }
                    if enabled() {
                        diagnostics.get_or_insert_with(|| AdvanceDiagnostics {
                            initial_carry_s: world.accumulator,
                            carry_s: world.accumulator,
                            ..Default::default()
                        });
                    } else {
                        diagnostics = None;
                    }
                    let started = diagnostics.as_ref().map(|_| Instant::now());
                    hook(&mut world, diagnostics.as_ref()); // agents
                    if let (Some(stats), Some(started)) = (&mut diagnostics, started) {
                        stats.hook.record(started.elapsed());
                    }
                    let had_commands = !commands.is_empty() || !taken_corridor.is_empty();
                    if let Some(corridors) = &mut world.corridors {
                        for id in taken_corridor {
                            corridors.take_vehicle(id);
                        }
                    }
                    for &(index, cmd) in &commands {
                        if let Some(region) = world.regions.get_mut(index) {
                            region.apply_command(&world.net, cmd, world.time);
                        }
                    }
                    let before = world.steps;
                    let started = diagnostics.as_ref().map(|_| Instant::now());
                    let (ran, dropped) = world.advance_counted(dt);
                    if let (Some(stats), Some(started)) = (&mut diagnostics, started) {
                        stats.advance.record(started.elapsed());
                        stats.record(dt.max(0.0), world.steps - before, dropped, world.accumulator);
                        stats.copy.last_ms = 0.0;
                    }
                    if ran == 0 && had_commands {
                        // no step this time: the output shows the action now.
                        let t = world.time;
                        for (index, _) in commands {
                            if let Some(region) = world.regions.get_mut(index) {
                                region.write_output(&world.net, t);
                            }
                        }
                    }
                    if ran > 0 || had_commands {
                        let started = diagnostics.as_ref().map(|_| Instant::now());
                        back.copy_from(&world);
                        if let (Some(stats), Some(started)) = (&mut diagnostics, started) {
                            stats.copy.record(started.elapsed());
                        }
                        let mut m = s.mail.lock().unwrap();
                        std::mem::swap(&mut m.middle, &mut back);
                        m.fresh = true;
                    }
                    if let Some(ack) = capture_ack {
                        let _ = ack.send(());
                    }
                }
            })
            .expect("spawn simulation thread");
        AsyncSim { shared, front: first, sync_capture: false, thread: Some(thread) }
    }

    /// Offline captures submit frames faster than wall time. Make those
    /// posts wait for publication so separate frames cannot accumulate into
    /// a single post and hit the real-time catch-up limit.
    pub fn set_sync_capture(&mut self, enabled: bool) {
        self.sync_capture = enabled;
    }

    /// (`--npc-interact`) Queue a player's action (a car taken, a walker bumped, a horn)
    /// for the simulation thread, applied before its next step.
    pub fn push_command(&self, cmd: SimCommand) {
        let mut m = self.shared.mail.lock().unwrap();
        let region = match cmd {
            SimCommand::DriverLanded { key, .. } if key >> 63 == 0 => (key >> 32) as usize,
            _ => 0,
        };
        m.pending_commands.push((region, cmd));
        self.shared.wake.notify_one();
    }

    pub fn take_occupied(&self, key: u64, player_pos: [f64; 3], player_yaw: f64) {
        let mut m = self.shared.mail.lock().unwrap();
        let region = if key >> 63 != 0 {
            m.taken_corridor.push(key as u32);
            0
        } else {
            (key >> 32) as usize
        };
        m.pending_commands.push((region, SimCommand::TakeOccupied {key, player_pos, player_yaw}));
        self.shared.wake.notify_one();
    }

    /// Take the exact vehicle identified by the feed's region/id or through-traffic key.
    pub fn take_traffic_vehicle(&self, key: u64, player_pos: [f64; 3], player_yaw: f64) {
        let mut m = self.shared.mail.lock().unwrap();
        let vehicle_id = key as u32;
        if key & (1 << 63) != 0 {
            m.taken_corridor.push(vehicle_id);
        } else {
            m.pending_commands.push(((key >> 32) as usize, SimCommand::StealVehicle {
                vehicle_id, player_pos, player_yaw,
            }));
        }
        self.shared.wake.notify_one();
    }

    /// Render thread, once per frame: hand over the frame's time and focus inputs.
    pub fn post(&self, frame_dt: f64, foci: &[(usize, Focus)]) {
        self.post_frame(frame_dt, foci, None);
    }

    pub fn post_with_obstacle(&self, frame_dt: f64, foci: &[(usize, Focus)], obstacle: Option<TrafficObstacle>) {
        self.post_local(frame_dt, foci, obstacle, None);
    }

    pub fn post_local(&self, frame_dt: f64, foci: &[(usize, Focus)], vehicle: Option<TrafficObstacle>, person: Option<TrafficObstacle>) {
        self.post_frame(frame_dt, foci, Some((vehicle,person)));
    }

    /// Stream live physical-chassis observations (e.g. `ContactTraffic` vehicles
    /// and displaced parked cars) into the local region before subsequent steps.
    pub fn set_traffic_observations(&self, observations: Vec<TrafficObservation>) {
        let mut m = self.shared.mail.lock().unwrap();
        m.traffic_observations = Some(observations);
    }

    fn post_frame(&self, frame_dt: f64, foci: &[(usize, Focus)], obstacle: Option<(Option<TrafficObstacle>,Option<TrafficObstacle>)>) {
        let mut m = self.shared.mail.lock().unwrap();
        m.pending_dt += frame_dt;
        if obstacle.is_some() {
            m.traffic_obstacle = obstacle;
        }
        for &(i, f) in foci {
            if let Some(slot) = m.foci.get_mut(i) {
                *slot = Some(f);
            }
        }
        if self.sync_capture && frame_dt > 0.0 {
            let (tx, rx) = std::sync::mpsc::channel();
            m.capture_ack = Some(tx);
            self.shared.wake.notify_one();
            drop(m);
            rx.recv().expect("simulation stopped before capture frame was published");
        } else {
            self.shared.wake.notify_one();
        }
    }

    /// Render thread: the newest published frame (swapped in if the simulation has finished one).
    pub fn latest(&mut self) -> &Frame {
        let mut m = self.shared.mail.lock().unwrap();
        if m.fresh {
            std::mem::swap(&mut m.middle, &mut self.front);
            m.fresh = false;
        }
        drop(m);
        &self.front
    }

    /// Stop the thread and take the world back.
    pub fn stop(mut self) -> World {
        self.signal_shutdown();
        self.thread.take().unwrap().join().expect("simulation thread")
    }

    fn signal_shutdown(&self) {
        let mut m = self.shared.mail.lock().unwrap();
        m.shutdown = true;
        self.shared.wake.notify_one();
    }
}

impl Drop for AsyncSim {
    fn drop(&mut self) {
        if let Some(t) = self.thread.take() {
            self.signal_shutdown();
            let _ = t.join();
        }
    }
}

#[cfg(test)]
#[test]
fn phase_diagnostics_account_for_discarded_time_without_changing_the_clock() {
    use crate::{SignalTiming, Standards};
    use std::sync::atomic::AtomicBool;

    let paths = eo_data::DataPaths::discover().unwrap();
    let timing = SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap();
    let world = World::new(Network::new(timing));
    let enabled = Arc::new(AtomicBool::new(true));
    let recording = Arc::clone(&enabled);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut sim = AsyncSim::start_with_diagnostics(
        world,
        move || recording.load(Ordering::Relaxed),
        move |_, stats| tx.send(stats.copied()).unwrap(),
    );
    sim.set_sync_capture(true);
    sim.post(1.0, &[]);
    assert_eq!(rx.recv().unwrap().unwrap().batches, 0);
    assert_eq!(sim.latest().steps, u64::from(MAX_STEPS_PER_ADVANCE));
    sim.post(0.5 * FIXED_STEP_S, &[]);
    let first = rx.recv().unwrap().unwrap();
    assert_eq!(first.cap_hits, 1);
    assert_eq!(first.fixed_steps, u64::from(MAX_STEPS_PER_ADVANCE));
    assert_eq!(first.carry_s, FIXED_STEP_S);
    assert!((first.dropped_s - (1.0 - 9.0 * FIXED_STEP_S)).abs() < 1e-12);
    assert!((first.delivered_s + first.dropped_s + first.carry_s - first.posted_s).abs() < 1e-12);
    sim.post(FIXED_STEP_S, &[]);
    let next = rx.recv().unwrap().unwrap();
    assert_eq!(next.batches, 2);
    assert_eq!(next.fixed_steps, 9);
    assert_eq!(next.dropped_s, first.dropped_s);
    assert_eq!(next.max_posted_s, 1.0);
    assert!((next.delivered_s + next.dropped_s + next.carry_s - next.posted_s).abs() < 1e-12);
    enabled.store(false, Ordering::Relaxed);
    sim.post(FIXED_STEP_S, &[]);
    assert!(rx.recv().unwrap().is_none());
    enabled.store(true, Ordering::Relaxed);
    sim.post(FIXED_STEP_S, &[]);
    let resumed = rx.recv().unwrap().unwrap();
    assert_eq!(resumed.batches, 0);
    assert!((resumed.initial_carry_s - 0.5 * FIXED_STEP_S).abs() < 1e-12);
    assert_eq!(resumed.carry_s, resumed.initial_carry_s);
    assert_eq!(sim.stop().steps, 12);
}
