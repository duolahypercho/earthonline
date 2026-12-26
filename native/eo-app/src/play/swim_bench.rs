//! The scripted swims of `--play --bench` (`--segments swim_cove,swim_kelp,
//! swim_surf,swim_channel`): the production plan's swimming checks
//! (Docs/SF-OCEAN-PRODUCTION-PLAN.md, "Swimming, sound and scale") at player
//! speed, the same inputs every run, the camera the player's.
//!
//! - `swim_cove`: Aquatic Park. Walk in from the beach, swim out, dive, swim
//!   along the bed, turn, rise to the surface, float, swim back and walk out.
//! - `swim_kelp`: Mile Rocks (the `kelp` dive site). Hover, swim over the reef
//!   a metre above the bed, turn, rise, float at the surface, dive again.
//! - `swim_surf`: Ocean Beach (the `pacific` site's beach). Walk in, swim out
//!   through the surf, float facing out and facing the beach, swim back in.
//! - `swim_reef`: Mile Rocks (the `reef` site). Down to the bed and along it
//!   a hand's breadth over it among the outcrops and back (rock clearance).
//! - `swim_channel`: the Golden Gate (the `channel` site), at the surface.
//!   Float (the current's drift), swim across the strait, swim against the
//!   current, dive, look up, rise and float.
//!
//! Each step is one fixed step of the player (lockstep collision streaming,
//! so the route is the same every run), the world clock held during the
//! settle and run at 1/60 s a frame from the route's start (the water's
//! waves and the tide the same every run). The log (`<out>/<route>.swim.json`)
//! has every step: the mode, the feet and the eye, the water read; with
//! `--capture` every `--capture-every`-th frame (6) is written to
//! `<out>/<route>/NNNNN.png` with the eye's height over the drawn sea.

use super::swim_water::SwimWaterFeed;
use super::{GpuState, PlayOpts, StepInput, percentile, player_view, summary, to_camera};
use crate::{Args, World};
use anyhow::{Context, Result, anyhow};
use eo_player::{CollisionWorld, Mode, Player};
use glam::{DVec3, Vec2};
use serde_json::json;
use std::time::Instant;

pub(super) const ROUTES: [&str; 5] = ["swim_cove", "swim_kelp", "swim_surf", "swim_channel", "swim_reef"];

#[derive(Clone, Copy)]
enum Aim {
    /// Keep the yaw.
    Keep,
    /// Turn to this yaw (radians; forward = (sin yaw, cos yaw)).
    Yaw(f64),
    /// Face this point (x, z).
    Toward([f64; 2]),
    /// Face against the tidal current's drift on the body (else keep).
    AgainstCurrent,
}

#[derive(Clone, Copy, PartialEq)]
enum Until {
    Time,
    Swimming,
    OnFoot,
    Surface,
    /// Feet within this of the bed.
    NearBed(f64),
}

#[derive(Clone, Copy)]
struct Leg {
    label: &'static str,
    aim: Aim,
    /// Degrees, positive looks down (the walk pitch).
    pitch_deg: f64,
    forward: f64,
    sprint: bool,
    /// +1 rise (Space), -1 descend (C).
    vertical: i8,
    /// Hold the feet this far over the bed (rise or descend to it).
    bed: Option<f64>,
    until: Until,
    /// Seconds: the leg's length (`Until::Time`) or its limit.
    seconds: f64,
}

impl Leg {
    const fn new(label: &'static str, aim: Aim, until: Until, seconds: f64) -> Self {
        Self { label, aim, pitch_deg: 0.0, forward: 0.0, sprint: false, vertical: 0, bed: None, until, seconds }
    }
    const fn pitch(mut self, deg: f64) -> Self {
        self.pitch_deg = deg;
        self
    }
    const fn swim(mut self, forward: f64) -> Self {
        self.forward = forward;
        self
    }
    const fn sprint(mut self) -> Self {
        self.sprint = true;
        self
    }
    const fn rise(mut self) -> Self {
        self.vertical = 1;
        self
    }
    const fn bed(mut self, h: f64) -> Self {
        self.bed = Some(h);
        self
    }
}

struct Route {
    start: DVec3,
    yaw: f64,
    pitch_deg: f64,
    legs: Vec<Leg>,
}

/// The first water (shore field) marching from `from` along `dir` (1 m steps).
fn waterline(world: &World, from: Vec2, dir: Vec2, max_m: usize) -> Option<Vec2> {
    let field = &world.water.as_ref()?.field;
    (0..max_m).map(|i| from + dir * i as f32).find(|p| field.signed_exact(p.x as f64, p.y as f64) > 0.0)
}

fn route(name: &str, world: &World) -> Result<Route> {
    let sampler = world.marine_floor.as_ref().context("swim routes need the coastal habitats (--underwater-habitats or --dive-site)")?;
    let sea = eo_water::tide::sea_y();
    Ok(match name {
        "swim_cove" => {
            // the cove's beach: the dive sites' shore-normal transect (dive_sites.rs), first water going north
            let from = Vec2::from(eo_data::groundscale::plan32([-365.0, -3070.0]));
            let s = waterline(world, from, Vec2::NEG_Y, 400).context("swim_cove: no waterline on the cove's transect")?;
            let s = [s.x as f64, s.y as f64];
            let north = std::f64::consts::PI; // forward (0, -1)
            Route {
                start: DVec3::new(s[0], f64::NAN, s[1] + 14.0),
                yaw: north,
                pitch_deg: 8.0,
                legs: vec![
                    Leg::new("walk in", Aim::Toward([s[0], s[1] - 80.0]), Until::Swimming, 40.0).pitch(8.0).swim(1.0),
                    Leg::new("swim out", Aim::Keep, Until::Time, 6.0).pitch(4.0).swim(1.0),
                    Leg::new("dive", Aim::Keep, Until::NearBed(0.8), 15.0).pitch(40.0).swim(1.0),
                    Leg::new("along the bed", Aim::Keep, Until::Time, 20.0).pitch(12.0).swim(1.0).bed(0.6),
                    Leg::new("turn", Aim::Yaw(0.0), Until::Time, 4.0).pitch(10.0).swim(0.4).bed(0.6),
                    Leg::new("ascent", Aim::Keep, Until::Surface, 20.0).pitch(-25.0).swim(0.5).rise(),
                    Leg::new("float", Aim::Keep, Until::Time, 6.0).pitch(-4.0),
                    Leg::new("swim in", Aim::Toward([s[0], s[1] + 6.0]), Until::OnFoot, 90.0).pitch(5.0).swim(1.0),
                    Leg::new("walk out", Aim::Toward([s[0], s[1] + 30.0]), Until::Time, 6.0).pitch(5.0).swim(1.0),
                ],
            }
        }
        "swim_kelp" => {
            let (feet, yaw) = crate::ocean_habitat::start(sampler, "kelp")?;
            Route {
                start: feet,
                yaw,
                pitch_deg: -12.0,
                legs: vec![
                    Leg::new("hover", Aim::Keep, Until::Time, 4.0).pitch(-12.0),
                    Leg::new("over the reef", Aim::Keep, Until::Time, 18.0).pitch(6.0).swim(1.0).bed(1.0),
                    Leg::new("turn along the reef", Aim::Yaw(yaw - 2.0), Until::Time, 12.0).pitch(6.0).swim(1.0).bed(1.0),
                    Leg::new("ascent", Aim::Keep, Until::Surface, 25.0).pitch(-30.0).swim(0.4).rise(),
                    Leg::new("float", Aim::Keep, Until::Time, 12.0).pitch(-3.0),
                    Leg::new("dive", Aim::Keep, Until::Time, 5.0).pitch(45.0).swim(1.0),
                ],
            }
        }
        "swim_surf" => {
            // Ocean Beach: from the pacific site east to the beach's waterline (the last water)
            let (site, _) = crate::ocean_habitat::reference_start("pacific")?;
            let site = Vec2::new(site.x as f32, site.z as f32);
            let field = &world.water.as_ref().context("swim_surf needs the shoreline")?.field;
            let beach = (0..1500).map(|i| site + Vec2::X * i as f32).find(|p| field.signed_exact(p.x as f64, p.y as f64) <= 0.0).context("swim_surf: no beach east of the pacific site")?;
            let b = [beach.x as f64, beach.y as f64];
            let west = -std::f64::consts::FRAC_PI_2;
            Route {
                start: DVec3::new(b[0] + 10.0, f64::NAN, b[1]),
                yaw: west,
                pitch_deg: 6.0,
                legs: vec![
                    // (the bed holds 0.17 m of water for about 180 m west of the shore field's waterline: run it)
                    Leg::new("run in", Aim::Toward([b[0] - 400.0, b[1]]), Until::Swimming, 120.0).pitch(6.0).swim(1.0).sprint(),
                    Leg::new("swim out", Aim::Toward([b[0] - 600.0, b[1]]), Until::Time, 60.0).pitch(3.0).swim(1.0).sprint(),
                    Leg::new("float facing out", Aim::Yaw(west), Until::Time, 12.0).pitch(0.0),
                    Leg::new("float facing the beach", Aim::Yaw(-west), Until::Time, 12.0).pitch(2.0),
                    Leg::new("swim in", Aim::Toward([b[0] + 10.0, b[1]]), Until::OnFoot, 60.0).pitch(3.0).swim(1.0).sprint(),
                    Leg::new("walk out", Aim::Toward([b[0] + 40.0, b[1]]), Until::Time, 5.0).pitch(5.0).swim(1.0),
                ],
            }
        }
        "swim_reef" => {
            // Mile Rocks' reef start: down to a hand's breadth over the bed and along it among the outcrops
            let (feet, yaw) = crate::ocean_habitat::start(sampler, "reef")?;
            Route {
                start: feet,
                yaw,
                pitch_deg: 20.0,
                legs: vec![
                    Leg::new("down to the bed", Aim::Keep, Until::NearBed(0.5), 15.0).pitch(40.0).swim(0.6),
                    Leg::new("among the outcrops", Aim::Keep, Until::Time, 30.0).pitch(8.0).swim(1.0).bed(0.35),
                    Leg::new("turn and back", Aim::Yaw(yaw + 2.6), Until::Time, 20.0).pitch(8.0).swim(1.0).bed(0.35),
                ],
            }
        }
        "swim_channel" => {
            let (site, _) = crate::ocean_habitat::reference_start("channel")?;
            // across the strait: the flood's axis turned a quarter (toward the city's shore)
            let f = eo_water::current::flood_dir();
            let across = [-f[1], f[0]];
            let across = if across[1] > 0.0 { across } else { [-across[0], -across[1]] };
            let yaw = across[0].atan2(across[1]);
            Route {
                start: DVec3::new(site.x, sea - eo_player::swim::DRAFT_M, site.z),
                yaw,
                pitch_deg: 0.0,
                legs: vec![
                    Leg::new("drift", Aim::Yaw(yaw), Until::Time, 15.0).pitch(0.0),
                    Leg::new("swim across", Aim::Yaw(yaw), Until::Time, 30.0).pitch(2.0).swim(1.0),
                    Leg::new("swim against the current", Aim::AgainstCurrent, Until::Time, 20.0).pitch(2.0).swim(1.0),
                    Leg::new("dive", Aim::Keep, Until::Time, 8.0).pitch(50.0).swim(1.0),
                    Leg::new("look up", Aim::Keep, Until::Time, 3.0).pitch(-70.0),
                    Leg::new("ascent", Aim::Keep, Until::Surface, 20.0).pitch(-30.0).swim(0.3).rise(),
                    Leg::new("float", Aim::Keep, Until::Time, 5.0).pitch(0.0),
                ],
            }
        }
        other => anyhow::bail!("unknown swim route {other}"),
    })
}

/// (`--no-render`) The sea the water would draw for the run's hour and weather
/// (eo-render water.rs `set_sea`: the same plan inputs), on the CPU: the
/// swimmer's sea without a renderer, so the physics' switches run alike.
pub(super) fn cpu_sea(args: &Args, world: &World) -> Option<std::sync::Arc<eo_player::harbour::Sea>> {
    use eo_water::waves;
    let wx = eo_render::sky::weather_of(&args.look.sky, args.look.sky.world_time_s);
    let (h, w, sev) = waves::unquantise(waves::quantise(args.time_of_day, wx.wind, wx.severity));
    let on = eo_water::switches::on();
    let day = eo_look::sun::day_of_year().round();
    let plan = waves::Plan::new(&waves::sea_state_on(day, h, w, sev, on & eo_water::switches::EXPOSURE != 0, on & eo_water::switches::STREAK_CAPS != 0));
    let water = world.water.clone()?;
    Some(eo_player::harbour::Sea::new(std::sync::Arc::new(eo_water::sea::SeaField::new(&plan)), water as std::sync::Arc<dyn eo_player::harbour::ShoreLookup>))
}

/// At the surface: floating (with a `--swim-*` switch), else at the clamp under the still sea.
fn at_surface(p: &Player, cw: &CollisionWorld) -> bool {
    if p.swim_options.stateful() {
        return p.swim.floating;
    }
    let f = p.character.feet();
    cw.ground.water_column(f.x, f.z).is_some_and(|(_, s)| f.y >= s - eo_player::swim::DRAFT_M - 0.02)
}

fn wrap(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}

struct Pilot {
    legs: Vec<Leg>,
    leg: usize,
    t: f64,
}

impl Pilot {
    fn done(&self) -> bool {
        self.leg >= self.legs.len()
    }

    /// This step's input; the yaw and pitch turned toward the leg's (90 and 60 degrees a second at most).
    fn input(&mut self, p: &mut Player, cw: &CollisionWorld, dt: f64) -> StepInput {
        while let Some(leg) = self.legs.get(self.leg) {
            let swimming = p.is_swimming(cw);
            let feet = p.character.feet();
            let near_bed = |h: f64| cw.ground.water_column(feet.x, feet.z).is_some_and(|(f, _)| feet.y - f <= h);
            let met = match leg.until {
                Until::Time => false,
                Until::Swimming => swimming,
                Until::OnFoot => !swimming && p.mode == Mode::OnFoot,
                Until::Surface => swimming && at_surface(p, cw),
                Until::NearBed(h) => near_bed(h),
            };
            if met || self.t >= leg.seconds {
                if !met && leg.until != Until::Time {
                    eprintln!("swim bench: leg '{}' ran out at {:.1} s without its end", leg.label, self.t);
                }
                self.leg += 1;
                self.t = 0.0;
                continue;
            }
            break;
        }
        let Some(leg) = self.legs.get(self.leg).copied() else { return StepInput::default() };
        self.t += dt;
        let feet = p.character.feet();
        let want = match leg.aim {
            Aim::Keep => p.yaw,
            Aim::Yaw(y) => y,
            Aim::Toward(q) => (q[0] - feet.x).atan2(q[1] - feet.z),
            Aim::AgainstCurrent => {
                let d = p.swim_reading.drift;
                if d[0].hypot(d[1]) > 0.02 { (-d[0]).atan2(-d[1]) } else { p.yaw }
            }
        };
        let turn = wrap(want - p.yaw).clamp(-90f64.to_radians() * dt, 90f64.to_radians() * dt);
        p.yaw = wrap(p.yaw + turn);
        let pitch = leg.pitch_deg.to_radians().clamp(eo_player::camera::WALK_PITCH_MIN, eo_player::camera::WALK_PITCH_MAX);
        p.pitch += (pitch - p.pitch).clamp(-60f64.to_radians() * dt, 60f64.to_radians() * dt);
        let mut vertical = leg.vertical;
        if let Some(h) = leg.bed
            && let Some((floor, _)) = cw.ground.water_column(feet.x, feet.z)
        {
            let over = feet.y - floor;
            vertical = if over > h + 0.2 { -1 } else if over < h - 0.2 { 1 } else { 0 };
        }
        StepInput { move_y: leg.forward, sprint: leg.sprint, jump: vertical > 0, crouch: vertical < 0, ..Default::default() }
    }
}

// Time every rendered swim frame, including long routes. Resolve complete
// chunks in submission order before reusing the queries. Map once at the end.
struct SwimTimer {
    queries: [eo_render::wgpu::QuerySet; 2],
    resolved: eo_render::wgpu::Buffer,
    written: usize,
}

impl SwimTimer {
    const COUNT: u32 = eo_render::QUERIES_PER_FRAME;
    // The shared resolve stride and reader use the busiest timestamp set.
    const CHUNK: usize = crate::bench::shots::TIMESTAMP_BATCH_FRAMES;

    fn new(ctx: &eo_render::GpuContext, frames: usize) -> Option<Self> {
        use eo_render::wgpu;
        if !ctx.timestamps || frames == 0 { return None; }
        let queries = std::array::from_fn(|_| ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("swim-frame-times"), ty: wgpu::QueryType::Timestamp,
            count: Self::CHUNK as u32 * Self::COUNT,
        }));
        let resolved = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolved-swim-times"),
            size: frames.div_ceil(Self::CHUNK) as u64 * crate::bench::ts_chunk_stride(Self::COUNT),
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Some(Self { queries, resolved, written: 0 })
    }

    fn slot(&self, frame: usize) -> (&eo_render::wgpu::QuerySet, u32) {
        (&self.queries[(frame / Self::CHUNK) % 2], (frame % Self::CHUNK) as u32 * Self::COUNT)
    }

    // Metal may still be writing the last end-of-pass timestamp when the
    // resolve is encoded in the same submission. As in the main bench, the
    // pacer has finished frame i - 2. Only resolve complete sets through it.
    fn resolve_completed(&mut self, enc: &mut eo_render::wgpu::CommandEncoder, completed: usize) {
        while self.written < completed {
            let n = (completed - self.written).min(Self::CHUNK);
            let offset = (self.written / Self::CHUNK) as u64 * crate::bench::ts_chunk_stride(Self::COUNT);
            enc.resolve_query_set(self.slot(self.written).0, 0..n as u32 * Self::COUNT, &self.resolved, offset);
            self.written += n;
        }
    }

    fn resolve_ready(&mut self, enc: &mut eo_render::wgpu::CommandEncoder, frame: usize) {
        let complete = frame.saturating_sub(1) / Self::CHUNK;
        self.resolve_completed(enc, complete * Self::CHUNK);
    }

    // The caller has waited for all submitted frames, including the last
    // partial set and any full set still awaiting its second frame of delay.
    fn read(&mut self, ctx: &eo_render::GpuContext, frames: usize) -> Result<Vec<u64>> {
        if self.written < frames {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            self.resolve_completed(&mut enc, frames);
            eo_render::pace::submit(&ctx.queue, [enc.finish()]);
        }
        crate::bench::read_resolved(ctx, &self.resolved, frames.div_ceil(Self::CHUNK), Self::COUNT, crate::bench::ts_chunk_stride(Self::COUNT))
    }
}

// Match the standard benchmark's conservative CPU + GPU definition. Never
// silently drop a missing GPU sample or align it with another frame.
fn frame_times(cpu: &[f64], stamps: &[u64], period_ns: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut gpu = Vec::with_capacity(cpu.len());
    let mut total = Vec::with_capacity(cpu.len());
    for (i, &ms) in cpu.iter().enumerate() {
        let offset = i * SwimTimer::COUNT as usize;
        let q = stamps.get(offset..offset + 10)?;
        if q[0] == 0 || q[9] <= q[0] { return None; }
        let gpu_ms = (q[9] - q[0]) as f64 * period_ns * 1e-6;
        gpu.push(gpu_ms);
        total.push(ms + gpu_ms);
    }
    Some((gpu, total))
}

#[cfg(test)]
#[test]
fn swim_frame_times_pair_every_gpu_frame_with_its_own_cpu_time() {
    let count = SwimTimer::CHUNK + 1;
    let mut timestamps = vec![0; count * SwimTimer::COUNT as usize];
    for frame in timestamps.chunks_mut(SwimTimer::COUNT as usize) {
        frame[0] = 1;
        frame[9] = 3_000_001;
    }
    let mut cpu = vec![1.; count];
    cpu[count - 1] = 7.;
    let (_, total) = frame_times(&cpu, &timestamps, 1.).unwrap();
    assert_eq!(total[0], 4.);
    assert_eq!(total[count - 1], crate::bench::FRAME_BUDGET_MS);
    timestamps[SwimTimer::COUNT as usize] = 0;
    assert!(frame_times(&cpu, &timestamps, 1.).is_none());
}

#[cfg(test)]
#[test]
fn swim_timer_reads_every_end_timestamp_across_set_reuse() {
    use eo_render::{GpuContext, GpuOptions, wgpu};
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let frames = SwimTimer::CHUNK * 3 + 1;
    let mut timer = SwimTimer::new(&ctx, frames).expect("a GPU adapter with timestamps is required");
    let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("swim-timer-test"),
        size: wgpu::Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = color.create_view(&Default::default());
    let mut submitted: Vec<wgpu::SubmissionIndex> = vec![];
    for i in 0..frames {
        if i >= 2 {
            ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(submitted[i - 2].clone()), timeout: None }).unwrap();
        }
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let (query_set, first) = timer.slot(i);
        drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view, depth_slice: None, resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set, beginning_of_pass_write_index: Some(first), end_of_pass_write_index: Some(first + 9),
            }),
            ..Default::default()
        }));
        timer.resolve_ready(&mut enc, i);
        submitted.push(ctx.queue.submit([enc.finish()]));
    }
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let stamps = timer.read(&ctx, frames).unwrap();
    let (gpu, _) = frame_times(&vec![0.; frames], &stamps, ctx.queue.get_timestamp_period().into()).expect("lost a GPU frame");
    assert_eq!(gpu.len(), frames);
    let starts = stamps.chunks_exact(SwimTimer::COUNT as usize).take(frames).map(|q| q[0]).collect::<Vec<_>>();
    assert!(starts.windows(2).all(|pair| pair[0] < pair[1]), "stale query after reuse");
}

/// Run one scripted swim and return its report and verdict.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    name: &str,
    args: &Args,
    opts: &PlayOpts,
    world: &World,
    gpu_state: &mut Option<GpuState>,
    agents_rt: &mut Option<crate::agents::AgentRuntime>,
    props_rt: &mut Option<crate::props::PropsRuntime>,
    visual: &mut crate::agents::PlayerVisual,
    capture_dir: &std::path::Path,
) -> Result<(serde_json::Value, bool)> {
    let aspect = args.width as f32 / args.height as f32;
    let dt = eo_player::tuning::FIXED_STEP_S;
    // the tide and the sun on the game's fixed date (the shots' day): the same every run
    eo_look::sun::set_day_of_year(eo_look::sun::DAY_OF_YEAR);
    eo_water::tide::set_clock(eo_look::sun::DAY_OF_YEAR, args.time_of_day);
    let r = route(name, world)?;
    let (mut cw, _door) = super::collision_world(world, opts.collision_threads, args.landmark_access)?;
    cw.lockstep = true; // every tile a step touches is there before it: the same route every run
    let mut start = r.start;
    cw.load_blocking(start, eo_player::world::LOAD_RADIUS_M);
    if start.y.is_nan() {
        start.y = cw.arrival_y(start.x, start.z);
    }
    let mut player = Player::new(start, r.yaw);
    player.pitch = r.pitch_deg.to_radians();
    player.spawn_config = opts.vehicle;
    player.swim_options = opts.swim;
    let frames = opts.frames.unwrap_or(30_000);
    let mut pilot = Pilot { legs: r.legs.clone(), leg: 0, t: 0.0 };
    let mut feed = SwimWaterFeed::new(opts.swim, world);
    // the drawn sea at the eye (the log's measure; with --capture only, so a timing run builds no extra sea)
    let mut probe = args.capture.then(|| SwimWaterFeed::new(eo_player::swim::SwimOptions { waves: true, ..Default::default() }, world));
    let mut probe_player = Player::new(start, 0.0);
    let mut cpu_probe: Option<std::sync::Arc<eo_player::harbour::Sea>> = None;
    let first = to_camera(&player_view(&mut player, &cw, world, false, dt, aspect as f64), aspect, args.far);
    let world_t0 = args.look.sky.world_time_s;
    let mut rock_probe: Option<super::swim_water::HabitatRocks> = None;
    let setup = Instant::now();
    if let Some((_, renderer, ..)) = gpu_state.as_mut() {
        renderer.look.sky.set_clock(world_t0, 0.0); // held while the route settles
        renderer.look.set_time_of_day(args.time_of_day);
    }
    if let Some((ctx, renderer, _c, _view, _targets, models)) = gpu_state.as_mut() {
        let g = super::Gpu { ctx, renderer };
        super::settle(&g, world, models, &first, 600.0)?;
        if let Some(p) = props_rt.as_mut() {
            let t = Instant::now();
            while !p.settled() && t.elapsed().as_secs_f64() < 600.0 {
                p.pump(ctx, renderer, &mut models.uploads, first.eye, None, 0.0);
                models.pump(ctx, renderer, world, &first)?;
                ctx.queue.submit([]);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        if let Some(rt) = agents_rt.as_mut() {
            rt.restart_sim(world, [first.eye.x as f64, first.eye.z as f64, 0.0], args.agent_density);
            rt.wait_ready(ctx, renderer, [first.eye.x as f64, first.eye.z as f64, 0.0], 300.0);
        }
        // the swimmer's sea built before the first step, and the drawn stones (`--swim-rocks`; the log's clearance)
        feed.attach_rocks(renderer, world);
        rock_probe = super::swim_water::HabitatRocks::new(renderer, world);
        let boats = || props_rt.as_ref().and_then(|p| p.boat_sea());
        feed.wait_ready(&mut player, renderer, boats, 120.0);
        if let Some(pf) = probe.as_mut() {
            pf.wait_ready(&mut probe_player, renderer, || None, 120.0);
        }
        renderer.look.sky.set_clock(world_t0, dt); // the clock runs from the route's start
    } else {
        // Mirror the rendered route's settle phase. Build the static plan
        // and initial grid pair once, and account for this cost separately.
        if opts.swim.current || opts.swim.rigid_bodies {
            player.tide_mps = super::swim_water::tide(args.time_of_day);
        }
        if opts.swim.waves || opts.swim.surge || opts.swim.rigid_bodies {
            let wx = eo_render::sky::weather_of(&args.look.sky, world_t0);
            player.swim_storm = super::swim_surge::storm_for(wx.wind);
            if let Some(sea) = cpu_sea(args, world) {
                let _ = sea.sample(start.x, start.z, world_t0);
                player.set_swim_water(sea, world_t0);
            }
            player.swim_surge = (opts.swim.surge || opts.swim.rigid_bodies).then(|| super::swim_surge::SurfPush::new(world)).flatten().map(|s| std::sync::Arc::new(s) as std::sync::Arc<dyn eo_player::swim::Surge>);
        }
    }
    let settle_ms = setup.elapsed().as_secs_f64() * 1e3;
    let mut rock_tiles: std::collections::HashMap<(i32, i32), Vec<eo_player::swim::Rock>> = Default::default();
    // the smallest scaled distance (1 on the surface, under 1 inside) of a point to the drawn stones near it
    let mut rock_r = |p: DVec3| -> Option<f64> {
        use eo_player::swim::RockField;
        let f: &super::swim_water::HabitatRocks = rock_probe.as_ref()?;
        let t = f.tile_m();
        let (cx, cz) = ((p.x / t).floor() as i32, (p.z / t).floor() as i32);
        let mut best = f64::INFINITY;
        for z in cz - 1..=cz + 1 {
            for x in cx - 1..=cx + 1 {
                for r in rock_tiles.entry((x, z)).or_insert_with(|| f.tile(x, z)).iter() {
                    if 2.0 * r.half.max_element() >= eo_player::swim::ROCK_MIN_M {
                        best = best.min(r.radius_of(p));
                    }
                }
            }
        }
        Some(best)
    };
    let route_dir = capture_dir.join(name);
    if args.capture {
        std::fs::create_dir_all(&route_dir)?;
    }
    let mut subs: Vec<eo_render::wgpu::SubmissionIndex> = vec![];
    let mut pacer = eo_render::pace::WaitPacer::new(args.perf.submit_pacing);
    let mut player_ms = vec![];
    let mut timer = gpu_state.as_ref().and_then(|g| SwimTimer::new(&g.0, frames));
    let mut local_steps = 0usize;
    let mut frame_cpu_ms = vec![];
    let mut log = vec![];
    let mut legs_at = vec![];
    let mut last_leg = usize::MAX;
    let mut last_eye: Option<DVec3> = None;
    let mut last_swimming = None;
    let mut toggles = 0usize;
    let mut eye_jump_max = 0.0f64;
    for i in 0..frames {
        if pilot.done() {
            break;
        }
        let mut charged_ms = 0.0;
        if let Some((ctx, ..)) = gpu_state.as_ref()
            && i >= 2
        {
            let (res, w) = pacer.around(&ctx.device, &ctx.queue, || ctx.device.poll(eo_render::wgpu::PollType::Wait { submission_index: Some(subs[i - 2].clone()), timeout: None }));
            res.map_err(|e| anyhow!("{e}"))?;
            charged_ms = w.charged_ms;
        }
        let t0 = Instant::now();
        let prior = player.position(&cw);
        cw.ensure_step_tiles(prior);
        if let Some((_, renderer, ..)) = gpu_state.as_ref() {
            let boats = props_rt.as_ref().and_then(|p| p.boat_sea());
            feed.feed(&mut player, renderer, boats);
        }
        let input = pilot.input(&mut player, &cw, dt);
        if pilot.leg != last_leg {
            last_leg = pilot.leg;
            if let Some(l) = pilot.legs.get(pilot.leg) {
                legs_at.push(json!({ "frame": i, "leg": l.label }));
            }
        }
        player.advance(&mut cw, &input, dt);
        if cw.water_motion.as_ref().is_some_and(|w| w.window.is_some()) { local_steps += 1; }
        let pos = player.position(&cw);
        cw.pump(pos);
        let view = player_view(&mut player, &cw, world, false, dt, aspect as f64);
        player_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let swimming = player.is_swimming(&cw);
        if last_swimming.is_some_and(|w| w != swimming) {
            toggles += 1;
        }
        last_swimming = Some(swimming);
        if let Some(e) = last_eye {
            eye_jump_max = eye_jump_max.max(view.eye.distance(e));
        }
        last_eye = Some(view.eye);
        let mut cam = to_camera(&view, aspect, args.far);
        crate::ocean_habitat::swim_lens(&mut cam, swimming && player.swim_options.waves);
        crate::ocean_habitat::dive_lens(world, &mut cam);
        // the drawn sea at the eye (the probe's sea, the water's clock)
        let mut eye_over_water = None;
        if let (Some(pf), Some((_, renderer, ..))) = (probe.as_mut(), gpu_state.as_ref()) {
            pf.feed(&mut probe_player, renderer, None);
            if let Some(w) = &probe_player.swim_water {
                let clock = renderer.water_clock();
                let h = w.sea.sample(view.eye.x, view.eye.z, clock).height;
                // and the beaches' drawn surf there (eo-water beach_surf, the water's analytic surf)
                let surf = world.water.as_ref().and_then(|wd| eo_water::beach_surf::at(&wd.field, view.eye.x, view.eye.z, clock, super::swim_surge::storm(renderer), f64::from(eo_render::water::BAY_SWELL))).map_or(0.0, |(p, _)| p.height);
                eye_over_water = Some(view.eye.y - (eo_water::tide::sea_y() + h + surf));
            }
        } else if args.capture && gpu_state.is_none() {
            // (--no-render) the CPU sea of the run's hour at the route's clock (a clear day: no storm)
            if cpu_probe.is_none() {
                cpu_probe = cpu_sea(args, world);
            }
            if let Some(sea) = &cpu_probe {
                let clock = world_t0 + i as f64 * dt;
                let h = sea.sample(view.eye.x, view.eye.z, clock).height;
                let surf = world.water.as_ref().and_then(|wd| eo_water::beach_surf::at(&wd.field, view.eye.x, view.eye.z, clock, 0.0, f64::from(eo_render::water::BAY_SWELL))).map_or(0.0, |(p, _)| p.height);
                eye_over_water = Some(view.eye.y - (eo_water::tide::sea_y() + h + surf));
            }
        }
        let feet = player.character.feet();
        let rd = player.swim_reading;
        let (eye_rock, body_rock) = if swimming { (rock_r(view.eye), rock_r(feet + DVec3::Y * eo_player::swim::BODY_MID_M)) } else { (None, None) };
        log.push(json!({
            "i": i, "leg": pilot.leg,
            "mode": match player.mode { Mode::OnFoot if swimming => "swim", Mode::OnFoot => "walk", Mode::Driving(_) => "drive", Mode::Boating(_) => "boat", Mode::Cycling(_) => "bicycle" },
            "floating": player.swim.floating,
            "feet": [feet.x, feet.y, feet.z],
            "eye": [view.eye.x, view.eye.y, view.eye.z],
            "fwd": [view.forward.x, view.forward.y, view.forward.z],
            "roll": view.roll, "fov": view.fov_deg, "body": view.body_visible,
            "floor": cw.ground.water_column(feet.x, feet.z).map(|c| c.0),
            "wave": rd.wave_m, "level": rd.level_y, "drift": rd.drift, "surge": rd.surge,
            "eye_over_water": eye_over_water,
            "tide": player.tide_mps, "still": eo_water::tide::sea_y(),
            "stroke": player.swim.stroke.to_array(), "phase": player.swim.phase, "effort": player.swim.effort,
            "step_ms": player_ms.last().copied(),
            "surf": rd.surf_m,
            "eye_rock_r": eye_rock.filter(|r| r.is_finite()),
            "body_rock_r": body_rock.filter(|r| r.is_finite()),
        }));
        if let Some((ctx, renderer, color, tv, targets, models)) = gpu_state.as_mut() {
            models.set_camera(cam.eye);
            models.pump(ctx, renderer, world, &cam)?;
            if let (Some(p), Some(rt)) = (props_rt.as_mut(), agents_rt.as_mut()) {
                p.pump(ctx, renderer, &mut models.uploads, cam.eye, Some(rt.sim_time), dt);
                p.set_occupied_stalls(rt.occupied_stalls());
                rt.parked = p.parked_agents(rt.lib.as_deref(), cam.eye).to_vec();
            }
            if let Some(rt) = agents_rt.as_mut() {
                rt.set_player_with_car_access(visual, &player, &cw, view.body_visible, dt, None);
                let d = cam.forward();
                rt.pump(ctx, renderer, [pos.x, pos.z, f64::from(d.x.atan2(d.z))], dt);
            }
            if let Some(water) = renderer.water.get() {
                water.set_transport(cw.water_motion.as_ref().and_then(|m| m.window.as_deref()), cam.eye);
            }
            renderer.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            let (attach, resolve) = match &targets.msaa {
                Some(m) => (m, Some(&*tv)),
                None => (&*tv, None),
            };
            let queries = timer.as_ref().map(|t| t.slot(i));
            renderer.encode(&mut enc, attach, resolve, &targets.depth, queries);
            if let Some(t) = &mut timer {
                t.resolve_ready(&mut enc, i);
            }
            subs.push(eo_render::pace::submit(&ctx.queue, [enc.finish()]));
            frame_cpu_ms.push(t0.elapsed().as_secs_f64() * 1e3 + charged_ms);
            if args.capture && i % opts.capture_every.unwrap_or(6) == 0 {
                let rgba = crate::bench::read_color(ctx, color)?;
                crate::bench::write_png(&route_dir.join(format!("{i:05}.png")), color.width(), color.height(), &rgba)?;
            }
        } else {
            frame_cpu_ms.push(t0.elapsed().as_secs_f64() * 1e3 + charged_ms);
        }
    }
    if let Some((ctx, ..)) = gpu_state.as_ref() {
        ctx.device.poll(eo_render::wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    }
    let steps = log.len();
    let finished = pilot.done();
    let mut swim_steps = 0usize;
    let mut float_steps = 0usize;
    for row in &log {
        swim_steps += usize::from(row["mode"] == "swim");
        float_steps += usize::from(row["floating"] == true);
    }
    // feet more than 5 cm under the bed (the walk's floor check, the swimmer's too)
    let under_bed = log.iter().filter(|r| r["floor"].as_f64().is_some_and(|f| r["feet"][1].as_f64().unwrap_or(0.0) < f - 0.05)).count();
    let eye_in_rock = log.iter().filter(|r| r["eye_rock_r"].as_f64().is_some_and(|v| v < 1.0)).count();
    let body_in_rock = log.iter().filter(|r| r["body_rock_r"].as_f64().is_some_and(|v| v < 1.0)).count();
    let eye_water: Vec<f64> = log.iter().filter(|r| r["mode"] == "swim").filter_map(|r| r["eye_over_water"].as_f64()).collect();
    let under = eye_water.iter().filter(|h| **h < 0.0).count();
    println!(
        "\n[{name}] {steps} steps ({:.1} s), route {}; swimming {swim_steps} steps, floating {float_steps}; swim/walk changes {toggles}; largest eye move in a frame {eye_jump_max:.3} m\n  PLAYER STEP ms: median {:.3}  p95 {:.3}  max {:.3}   frame CPU ms: median {:.3}  p95 {:.3}  max {:.3}; setup {settle_ms:.0} ms",
        steps as f64 * dt,
        if finished { "finished" } else { "NOT finished (frame limit)" },
        percentile(&player_ms, 50.0), percentile(&player_ms, 95.0), percentile(&player_ms, 100.0),
        percentile(&frame_cpu_ms, 50.0), percentile(&frame_cpu_ms, 95.0), percentile(&frame_cpu_ms, 100.0),
    );
    println!("  drawn stones: the eye inside one {eye_in_rock} steps, the body's middle {body_in_rock}");
    if !eye_water.is_empty() {
        println!("  eye over the drawn sea while swimming (m): min {:.3} median {:.3}; {under} steps under it", percentile(&eye_water, 0.0), percentile(&eye_water, 50.0));
    }
    use eo_water::transport as tr;
    let flags = tr::enabled();
    let transport = json!({
        "depth": flags & tr::DEPTH != 0, "wave_action": flags & tr::ACTION != 0,
        "wind_history": flags & tr::WIND != 0, "coastal_waves": flags & tr::COAST != 0,
        "drift": flags & tr::DRIFT != 0, "wake_feedback": flags & tr::WAKES != 0,
        "sediment": flags & tr::SEDIMENT != 0, "local_window_steps": local_steps,
    });
    let timings = if let (Some(t), Some((ctx, ..))) = (&mut timer, gpu_state.as_ref()) {
        let stamps = t.read(ctx, steps)?;
        frame_times(&frame_cpu_ms, &stamps, ctx.queue.get_timestamp_period().into())
    } else { None };
    let limit = args.budget_ms.unwrap_or(crate::bench::FRAME_BUDGET_MS);
    let mut budget_ok = !opts.render;
    let mut budget = serde_json::Value::Null;
    if let Some((gpu, total)) = timings {
        let warmup = args.warmup.min(steps.saturating_sub(1));
        let measured = &total[warmup..];
        let misses = measured.iter().filter(|&&ms| ms >= limit).count();
        budget_ok = !measured.is_empty() && misses == 0;
        budget = json!({
            "budget_ms": limit, "warmup_frames": warmup, "frames_at_or_above_budget": misses,
            "frame_total_ms": summary(measured), "gpu_ms": summary(&gpu[warmup..]),
            "frame_cpu_ms": summary(&frame_cpu_ms[warmup..]), "all_frames_ms": summary(&total),
            "max_verdict": if budget_ok { "PASS" } else { "FAIL" }
        });
        println!("  SWIM FRAME CPU + GPU {budget}");
        for (i, row) in log.iter_mut().enumerate() {
            row["gpu_ms"] = json!(gpu[i]);
            row["frame_total_ms"] = json!(total[i]);
        }
    } else if opts.render {
        println!("  SWIM FRAME missing GPU timestamps, budget unverified");
    }
    let out_log = capture_dir.join(format!("{name}.swim.json"));
    std::fs::create_dir_all(capture_dir)?;
    std::fs::write(&out_log, serde_json::to_vec(&json!({ "route": name, "switches": opts.swim, "legs": legs_at, "steps": log }))?)?;
    println!("  log {}", out_log.display());
    let report = json!({
        "name": name,
        "transport": transport,
        "setup_ms": settle_ms,
        "budget": budget,
        "frames": steps,
        "rendered": opts.render,
        "finished": finished,
        "switches": opts.swim,
        "swim_steps": swim_steps,
        "float_steps": float_steps,
        "swim_walk_changes": toggles,
        "eye_jump_max_m": eye_jump_max,
        "eye_under_drawn_sea_steps": under,
        "frames_feet_under_ground": under_bed,
        "eye_in_stone_steps": eye_in_rock,
        "body_in_stone_steps": body_in_rock,
        "stone_colliders": player.swim_rocks.as_ref().map_or(0, |r| r.colliders()),
        "player_step_ms": summary(&player_ms),
        "frame_cpu_ms": summary(&frame_cpu_ms),
        "legs": legs_at,
        "log": out_log,
    });
    Ok((report, finished && under_bed == 0 && (!args.perf.check_max || budget_ok)))
}
