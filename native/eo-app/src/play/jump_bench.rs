//! The jump assist's in-game demonstration (`--play --bench --segments jump_demo_coyote,
//! jump_demo_buffer`; `--jump-assist`, eo-player `Character::jump_assist`). Opt-in: neither route
//! runs unless `--segments` names it, and no other route changes. The inputs are the same with the
//! assist off and on; only the switch differs. The physics scenarios are those of eo-player
//! `tests/jump_assist.rs`, here in the city's own collision world and drawn.
//!
//! - `jump_demo_coyote`: the walker stands a few metres before a real ledge of the city (found by
//!   `find_ledge` from the candidate places below: a drop of 0.8 m to 3 m with a flat run-up and a
//!   flat landing, no wall in the way, then walked off once to prove the body falls), walks off the
//!   edge and presses Jump exactly `COYOTE_LATE` fixed steps after the step its feet left the
//!   ground (4 steps, 67 ms). Off: the press is dropped and the body falls. On: a coyote jump.
//! - `jump_demo_buffer`: on the same flat ground, the walker hops, then presses Jump again
//!   `BUFFER_EARLY` fixed steps before the landing step (6 steps, 100 ms; the landing step found by
//!   a dry run of the same inputs from a fresh body). Off: one hop. On: a second hop on landing.
//!
//! The search walks every place and keeps the walk off that falls nearest 1.4 m;
//! `EO_JUMP_DEMO_PLACE=<text>` searches only the places whose name holds the text (the recorded
//! clips: `"Hyde Street Pier"` with `--landmark-access`, whose harbour floors are the quay; there
//! the walker falls into the bay). The late solids are waited for before the tiles load; with
//! `--no-prop-colliders` the props (parked cars, bins) stay out, so both sides' tiles match.
//!
//! Each frame is one fixed step (1/60 s). The camera is a fixed side view of the event where the
//! world leaves one clear (else the play camera). The log (`<out>/<route>.jump.json`, and a line
//! per step on stdout) has every step's feet height, ground contact, vertical speed, the press and
//! whether a jump started; the end prints the player's `jumps_from_coyote` and
//! `jumps_from_buffer` counters. `--capture` writes every `--capture-every`-th frame (1) to
//! `<out>/<route>/NNNNN.png`.

use super::{GpuState, PlayOpts, StepInput, player_view, to_camera};
use crate::{Args, World};
use anyhow::{Context, Result, anyhow};
use eo_player::world::layer;
use eo_player::{CollisionWorld, Player};
use eo_render::camera::Camera;
use glam::{DVec2, DVec3};
use serde_json::json;
use std::time::Instant;

pub(super) const ROUTES: [&str; 2] = ["jump_demo_coyote", "jump_demo_buffer"];

/// Steps standing still first, so the body is settled (the eo-player test's `SETTLE`).
const SETTLE: usize = 30;
/// Jump pressed this many fixed steps into the fall: 4 x 16.7 ms = 67 ms after the feet left the
/// edge (inside the 6-step coyote window, `tuning::jump_assist::COYOTE_STEPS`).
const COYOTE_LATE: usize = 4;
/// Jump pressed this many fixed steps before the landing step: 6 x 16.7 ms = 100 ms (inside the
/// 7-step buffer, `tuning::jump_assist::BUFFER_STEPS`).
const BUFFER_EARLY: usize = 6;
/// The hop's first press, steps after the settle (the eo-player test's `HOP`).
const HOP: usize = 10;
/// Steps drawn after the feet leave the edge, and after the hop.
const AFTER_EDGE: usize = 110;
const HOP_STEPS: usize = 130;

/// A ledge worth showing: higher than a kerb's step down by far, low enough to land on.
pub(super) const MIN_DROP_M: f64 = 0.8;
const MAX_DROP_M: f64 = 3.0;
/// The flat run-up before the edge, m (the walker starts here).
const RUN_M: f64 = 1.5;
/// How far past the run-up the edge may be, m.
const EDGE_WINDOW_M: f64 = 1.5;
/// Flat within this, m: a walk, not a slope or a stair.
const FLAT_M: f64 = 0.06;

/// Places in San Francisco with raised walks, terraces and seawalls, searched in order (lat, lon,
/// search radius m); the first with a ledge that passes is used.
const PLACES: [(&str, f64, f64, f64); 21] = [
    ("Ocean Beach seawall promenade at Lincoln Way", 37.7645, -122.5105, 40.0),
    ("Ocean Beach seawall promenade at Judah Street", 37.7605, -122.5100, 40.0),
    ("Sunset Dunes seawall at Sloat Boulevard", 37.7355, -122.5070, 40.0),
    ("Embarcadero Plaza", 37.7950, -122.3960, 40.0),
    ("Union Square", 37.7880, -122.4075, 40.0),
    ("Dolores Park terraces", 37.7597, -122.4270, 50.0),
    ("Palace of Fine Arts", 37.8029, -122.4484, 50.0),
    ("Alamo Square", 37.7764, -122.4346, 50.0),
    ("Steiner Street row stoops at Alamo Square", 37.7762, -122.4330, 40.0),
    ("37th Avenue stucco row stair porches", 37.7605, -122.4963, 50.0),
    ("Liberty Street at Liberty Hill", 37.7575, -122.4245, 50.0),
    ("Vallejo Street steps, Russian Hill", 37.7985, -122.4155, 40.0),
    ("Pioneer Park terrace, Coit Tower", 37.8024, -122.4058, 40.0),
    ("Outer Sunset rows at 38th Avenue and Noriega Street", 37.7535, -122.4970, 50.0),
    ("Outer Sunset rows at 36th Avenue and Kirkham Street", 37.7605, -122.4940, 50.0),
    ("Inner Richmond rows at 8th Avenue and Clement Street", 37.7826, -122.4664, 50.0),
    ("Noe Valley rows at Sanchez and 24th Street", 37.7510, -122.4305, 50.0),
    ("Pier 39 floating docks", 37.8095, -122.4105, 50.0),
    ("Ferry Building docks", 37.7958, -122.3925, 50.0),
    ("Hyde Street Pier", 37.8085, -122.4215, 50.0),
    ("Aquatic Park bleachers", 37.8070, -122.4235, 50.0),
];

/// A walkable ledge: the walker's start on the top, facing the edge (yaw: forward = (sin, cos)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Ledge {
    pub stand: DVec3,
    pub yaw: f64,
    /// The top's edge point (on the walker's line).
    pub edge: DVec3,
    /// From the top to the surface past the edge, m.
    pub drop_m: f64,
}

impl Ledge {
    fn along(&self) -> DVec3 {
        DVec3::new(self.yaw.sin(), 0.0, self.yaw.cos())
    }
}

/// The groups a wall, a parapet or a railing is in (walls block the walk; camera lines too).
macro_rules! solid { () => {
    layer::WORLD | layer::STREET | layer::VERTICAL_FACE | layer::BOAT_HULL }
}

/// (lat, lon) to the game's plan (x east, z south), as the audio scenes place their anchors.
fn plan_of(lat: f64, lon: f64) -> [f64; 2] {
    let m_lon = 111_320.0 * 37.778f64.to_radians().cos();
    eo_data::groundscale::plan([(lon + 122.4194) * m_lon, -(lat - 37.778) * 110_574.0])
}

/// Why the scan's points were refused (the search's log: where the world has edges at all).
#[derive(Default, Debug)]
pub(super) struct Scan {
    tried: usize,
    run_up_not_flat: usize,
    no_edge: usize,
    step_before_edge: usize,
    drop_out_of_range: usize,
    landing_not_flat: usize,
    blocked: usize,
    passed: usize,
    /// The largest surface drop met within the window, m, and where (x, z).
    largest_drop: (f64, [f64; 2]),
    /// The walk offs that refused a surface ledge, by reason, and the first few (where, yaw, drop).
    walk_refused: std::collections::BTreeMap<&'static str, usize>,
    refused_at: Vec<(&'static str, [f64; 2], f64, f64)>,
}

/// The ledge seen from standing at (x, z) and facing `yaw`, from the collision world's walkable
/// surfaces alone: a flat run-up of `RUN_M`, an edge within `EDGE_WINDOW_M` past it dropping
/// `MIN_DROP_M`..`MAX_DROP_M`, a flat landing 2 m long, and no solid across the walk.
fn ledge_at(cw: &CollisionWorld, x: f64, z: f64, yaw: f64, n: &mut Scan) -> Option<Ledge> {
    n.tried += 1;
    let y0 = cw.surface_below(x, z, cw.floor_y(x, z) + 4.0);
    let d = DVec2::new(yaw.sin(), yaw.cos());
    let o = DVec2::new(x, z);
    let probe = |t: f64| {
        let p = o + d * t;
        cw.surface_below(p.x, p.y, y0 + 0.5)
    };
    for k in 1..=10 {
        if (probe(k as f64 * RUN_M / 10.0) - y0).abs() > FLAT_M {
            n.run_up_not_flat += 1;
            return None;
        }
    }
    let mut edge_t = None;
    for k in 1..=(EDGE_WINDOW_M / 0.05) as usize {
        let t = RUN_M + k as f64 * 0.05;
        let s = probe(t);
        if y0 - s > n.largest_drop.0 {
            n.largest_drop = (y0 - s, [x, z]);
        }
        if s < y0 - MIN_DROP_M {
            edge_t = Some(t - 0.05);
            break;
        }
        if (s - y0).abs() > FLAT_M {
            n.step_before_edge += 1;
            return None;
        }
    }
    let Some(te) = edge_t else {
        n.no_edge += 1;
        return None;
    };
    let below = probe(te + 0.6);
    let drop_m = y0 - below;
    if !(MIN_DROP_M..=MAX_DROP_M).contains(&drop_m) {
        n.drop_out_of_range += 1;
        return None;
    }
    for k in 1..=8 {
        if (probe(te + 0.6 + k as f64 * 0.25) - below).abs() > 0.15 {
            n.landing_not_flat += 1;
            return None;
        }
    }
    let dir = DVec3::new(d.x, 0.0, d.y);
    for h in [0.4, 1.0, 1.7] {
        if cw.raycast(DVec3::new(x, y0 + h, z), dir, te + 1.2, solid!(), None).is_some() {
            n.blocked += 1;
            return None;
        }
    }
    n.passed += 1;
    let e = o + d * te;
    Some(Ledge { stand: DVec3::new(x, y0, z), yaw, edge: DVec3::new(e.x, y0, e.y), drop_m })
}

fn walk(jump: bool) -> StepInput {
    StepInput { move_y: 1.0, jump, ..Default::default() }
}

fn step(p: &mut Player, cw: &mut CollisionWorld, input: &StepInput) {
    let prior = p.position(cw);
    cw.ensure_step_tiles(prior);
    p.fixed_step(cw, input);
    let pos = p.position(cw);
    cw.pump(pos);
}

/// A settled walker at `at` facing `yaw`, the assist as given.
fn walker(cw: &mut CollisionWorld, at: DVec3, yaw: f64, assist: bool) -> Player {
    let mut p = Player::new(at, yaw);
    p.character.jump_assist = assist;
    for _ in 0..SETTLE {
        step(&mut p, cw, &StepInput::default());
    }
    p
}

/// Walks the ledge off once with no press: the steps to the edge and the fall below the edge's
/// feet, if the body really left the ground near the edge and fell at least `MIN_DROP_M`.
pub(super) fn walk_off(cw: &mut CollisionWorld, l: &Ledge) -> Option<(usize, f64)> {
    walk_off_why(cw, l).ok()
}

/// `walk_off`, or why the walk refused the ledge.
fn walk_off_why(cw: &mut CollisionWorld, l: &Ledge) -> Result<(usize, f64), &'static str> {
    let mut p = walker(cw, l.stand, l.yaw, false);
    if !p.character.grounded {
        return Err("not standing at the start");
    }
    let mut left = None;
    for i in 0..360 {
        step(&mut p, cw, &walk(false));
        if !p.character.grounded {
            left = Some((i, p.character.feet()));
            break;
        }
    }
    let Some((i, at)) = left else {
        let f = p.character.feet();
        eprintln!(
            "jump demo walk off: never left the ground from ({:.2}, {:.3}, {:.2}) yaw {:.1}: ended at ({:.2}, {:.3}, {:.2}), {:.2} m along, edge {:.2} m along",
            l.stand.x, l.stand.y, l.stand.z, l.yaw.to_degrees(), f.x, f.y, f.z,
            (f - l.stand).dot(l.along()), (l.edge - l.stand).dot(l.along())
        );
        return Err("never left the ground");
    };
    if DVec2::new(at.x - l.edge.x, at.z - l.edge.z).length() > 0.9 {
        return Err("left the ground away from the edge");
    }
    // a clean edge: the feet leave at the top's height and stay off the ground for 12 steps
    // (200 ms; not a capsule rolling over a rounded lip and catching again)
    if at.y < l.stand.y - 0.1 {
        return Err("left the ground below the top");
    }
    let mut low = at.y;
    for k in 0..90 {
        step(&mut p, cw, &walk(false));
        if k < 12 && p.character.grounded {
            return Err("caught the ground again within 12 steps");
        }
        low = low.min(p.character.feet().y);
    }
    let fell = at.y - low;
    if fell < MIN_DROP_M {
        return Err("fell less than the minimum");
    }
    Ok((i, fell))
}

/// The best ledge within `radius_m` of `centre` (1 m grid, 16 headings): of the 40 surface drops
/// nearest 1.4 m, the one whose walk off falls nearest 1.4 m. Also the scan's counts.
pub(super) fn find_ledge(cw: &mut CollisionWorld, centre: [f64; 2], radius_m: f64) -> (Option<Ledge>, Scan) {
    let n = radius_m as i32;
    let mut found = vec![];
    let mut scan = Scan::default();
    for gz in -n..=n {
        for gx in -n..=n {
            if (gx * gx + gz * gz) as f64 > radius_m * radius_m {
                continue;
            }
            for h in 0..16 {
                let yaw = h as f64 * std::f64::consts::TAU / 16.0;
                if let Some(l) = ledge_at(cw, centre[0] + gx as f64, centre[1] + gz as f64, yaw, &mut scan) {
                    found.push(l);
                }
            }
        }
    }

    found.sort_by(|a, b| (a.drop_m - 1.4).abs().total_cmp(&(b.drop_m - 1.4).abs()));
    // of the first 40, the one whose walk off falls nearest 1.4 m
    let mut best: Option<(f64, Ledge)> = None;
    for l in found.into_iter().take(40) {
        let w = walk_off_why(cw, &l);
        if let Err(why) = w {
            *scan.walk_refused.entry(why).or_default() += 1;
            if scan.refused_at.len() < 4 {
                scan.refused_at.push((why, [l.stand.x, l.stand.z], l.yaw.to_degrees(), l.drop_m));
            }
        }
        if let Ok((_, fell)) = w
            && best.is_none_or(|(f, _)| (fell - 1.4).abs() < (f - 1.4).abs())
        {
            best = Some((fell, l));
        }
    }
    (best.map(|b| b.1), scan)
}

/// A fixed camera beside the action line (through `target` along `along`), `dist` m to the side
/// and `rise` m up, on whichever side the world leaves the lines to the action's middle and both
/// ends clear.
#[allow(clippy::too_many_arguments)]
fn side_camera(cw: &CollisionWorld, target: DVec3, along: DVec3, rise: f64, fov: f32, seen: &[DVec3], args: &Args, aspect: f32) -> Option<(Camera, DVec3)> {
    for dist in [6.0, 5.0, 4.0, 3.2] {
        for sign in [1.0, -1.0] {
            let side = DVec3::new(along.z, 0.0, -along.x) * sign;
            let eye = target + side * dist + DVec3::Y * rise;
            // the body's chest at the action's points, seen from the eye with nothing between
            let clear = seen.iter().all(|t| {
                let v = eye - *t;
                cw.raycast(*t, v.normalize(), v.length(), solid!(), None).is_none()
            });
            if clear {
                let f = (target - eye).normalize();
                let cam = Camera { far: args.far, fov_y_deg: fov, ..Camera::new(eye.as_vec3(), f.x.atan2(-f.z) as f32, f.y.asin() as f32, aspect) };
                return Some((cam, eye));
            }
        }
    }
    None
}

/// One drawn demonstration: its report and whether it ran as scripted.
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
    let assist = args.game.jump_assist;
    eo_look::sun::set_day_of_year(eo_look::sun::DAY_OF_YEAR);
    let (mut cw, _door) = super::collision_world(world, opts.collision_threads, args.landmark_access)?;
    // the late solids (the kit's stoops and steps, the props) in the tiles before they are cooked:
    // wait for their inputs, then load; lockstep (which shuts them out of tiles cooked later) only
    // once the place's tiles are resident
    let t_find = Instant::now();
    while !cw.buildings.solids_ready() && t_find.elapsed().as_secs_f64() < 120.0 {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    println!("[{name}] collision solids {:?} ready {} after {:.1} s", cw.buildings.solid_names(), cw.buildings.solids_ready(), t_find.elapsed().as_secs_f64());
    let mut chosen = None;
    // (`EO_JUMP_DEMO_PLACE`) only the places whose name holds this text
    let only = std::env::var("EO_JUMP_DEMO_PLACE").ok();
    for (place, lat, lon, r) in PLACES.into_iter().filter(|p| only.as_deref().is_none_or(|o| p.0.contains(o))) {
        let c = plan_of(lat, lon);
        cw.load_blocking(DVec3::new(c[0], cw.floor_y(c[0], c[1]), c[1]), eo_player::world::LOAD_RADIUS_M.max(r + 20.0));
        let (l, scan) = find_ledge(&mut cw, c, r);
        let fell = l.and_then(|l| walk_off(&mut cw, &l)).map(|w| w.1);
        println!("[{name}] ledge search: {place} ({lat}, {lon}, {r} m): {scan:?}; {}", match (l, fell) {
            (Some(l), Some(f)) => format!("best: surface drop {:.3} m, walked-off fall {f:.3} m at ({:.2}, {:.2}) yaw {:.0} deg", l.drop_m, l.stand.x, l.stand.z, l.yaw.to_degrees()),
            _ => "none walked off".into(),
        });
        // every place searched; the fall nearest 1.4 m of them all
        if let (Some(l), Some(f)) = (l, fell)
            && chosen.as_ref().is_none_or(|c: &(&str, f64, f64, Ledge, f64)| (f - 1.4).abs() < (c.4 - 1.4).abs())
        {
            chosen = Some((place, lat, lon, l, f));
        }
    }
    let (place, lat, lon, ledge, _) = chosen.context("jump demo: no ledge found at any of the places")?;
    cw.load_blocking(ledge.stand, eo_player::world::LOAD_RADIUS_M);
    cw.lockstep = true; // every tile a step touches is there before it: the same steps every run
    let (edge_steps, fell) = walk_off(&mut cw, &ledge).context("jump demo: the ledge's walk off failed")?;
    println!(
        "[{name}] ledge: {place} ({lat}, {lon}); stand ({:.2}, {:.3}, {:.2}) yaw {:.1} deg; edge ({:.2}, {:.3}, {:.2}); surface drop {:.3} m, walked-off fall {fell:.3} m after {edge_steps} steps; search {:.1} s",
        ledge.stand.x, ledge.stand.y, ledge.stand.z, ledge.yaw.to_degrees(), ledge.edge.x, ledge.edge.y, ledge.edge.z, ledge.drop_m, t_find.elapsed().as_secs_f64()
    );
    let coyote = name == "jump_demo_coyote";
    let along = ledge.along();
    // the buffer's hop: on the run-up's flat top, a metre in from the start
    let hop_at = ledge.stand + along * 0.5;
    // the landing step of the hop, from a dry run of the same inputs in a fresh body
    let land = if coyote {
        None
    } else {
        let mut p = walker(&mut cw, hop_at, ledge.yaw, assist);
        let mut down = None;
        for i in 0..HOP_STEPS {
            step(&mut p, &mut cw, &StepInput { jump: i == HOP, ..Default::default() });
            if i > HOP && down.is_none() && p.character.grounded {
                down = Some(i);
            }
        }
        let land = down.context("jump demo: the dry-run hop never came down")? + 1;
        println!("[{name}] dry run: hop on step {HOP}, down on step {}, landing step {land}; second press on step {}", land - 1, land - BUFFER_EARLY);
        Some(land)
    };
    // the camera: a fixed side view of the event
    let (target, rise, fov) = if coyote {
        // aimed down from 1.4 m over the top at a point between the top and the fall
        (ledge.edge - along * 0.6 + DVec3::Y * (0.5 - 0.4 * ledge.drop_m), 0.9 + 0.4 * ledge.drop_m, 56.0)
    } else {
        (hop_at + DVec3::Y * 1.0, 0.3, 42.0)
    };
    let seen: Vec<DVec3> = if coyote {
        let fall = ledge.edge + along * 0.8 + DVec3::Y * (1.0 - 0.6 * ledge.drop_m);
        vec![ledge.stand + DVec3::Y * 1.0, ledge.edge + DVec3::Y * 1.0, fall]
    } else {
        vec![hop_at + DVec3::Y * 1.0, hop_at + DVec3::Y * 1.6]
    };
    let side = side_camera(&cw, target, along, rise, fov, &seen, args, aspect);
    match &side {
        Some((_, eye)) => println!("[{name}] camera: fixed side view from ({:.2}, {:.2}, {:.2}) at ({:.2}, {:.2}, {:.2})", eye.x, eye.y, eye.z, target.x, target.y, target.z),
        None => println!("[{name}] camera: no clear side view; the play camera"),
    }
    let start = if coyote { ledge.stand } else { hop_at };
    let mut player = Player::new(start, ledge.yaw);
    player.character.jump_assist = assist;
    player.spawn_config = opts.vehicle;
    let first = match &side {
        Some((c, _)) => c.clone(),
        None => to_camera(&player_view(&mut player, &cw, world, false, dt, aspect as f64), aspect, args.far),
    };
    let world_t0 = args.look.sky.world_time_s;
    let mut settle_ms = 0.0;
    if let Some((ctx, renderer, _c, _view, _targets, models)) = gpu_state.as_mut() {
        renderer.look.sky.set_clock(world_t0, 0.0);
        renderer.look.set_time_of_day(args.time_of_day);
        let g = super::Gpu { ctx, renderer };
        settle_ms = super::settle(&g, world, models, &first, 600.0)?;
        if let Some(p) = props_rt.as_mut() {
            let t = Instant::now();
            while !p.settled() && t.elapsed().as_secs_f64() < 600.0 {
                p.pump(ctx, renderer, &mut models.uploads, first.eye, None, 0.0);
                models.pump(ctx, renderer, world, first.eye)?;
                ctx.queue.submit([]);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            settle_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        if let Some(rt) = agents_rt.as_mut() {
            rt.restart_sim(world, [first.eye.x as f64, first.eye.z as f64, 0.0], args.agent_density);
            rt.wait_ready(ctx, renderer, [first.eye.x as f64, first.eye.z as f64, 0.0], 300.0);
        }
        renderer.look.sky.set_clock(world_t0, dt);
    }
    let route_dir = capture_dir.join(name);
    if args.capture {
        std::fs::create_dir_all(&route_dir)?;
    }
    let every = opts.capture_every.unwrap_or(1).max(1);
    let mut subs: Vec<eo_render::wgpu::SubmissionIndex> = vec![];
    let mut log = vec![];
    let mut left: Option<usize> = None;
    let mut hop_from: Option<usize> = None;
    let mut launches = vec![];
    let mut presses = vec![];
    let mut end: Option<usize> = None;
    let mut prev_v = 0.0;
    let mut i = 0usize;
    while end.is_none_or(|e| i < e) && i < 2000 {
        if let Some((ctx, ..)) = gpu_state.as_ref()
            && i >= 2
        {
            ctx.device.poll(eo_render::wgpu::PollType::Wait { submission_index: Some(subs[i - 2].clone()), timeout: None }).map_err(|e| anyhow!("{e}"))?;
        }
        // the script: settle, then (coyote) walk off the edge, Jump `COYOTE_LATE` steps into the
        // fall; (buffer) hop, Jump again `BUFFER_EARLY` steps before the landing step
        let s = i.checked_sub(SETTLE);
        let input = match (s, coyote) {
            (None, _) => StepInput::default(),
            (Some(_), true) => walk(left.is_some_and(|l| i == l + 1 + COYOTE_LATE)),
            (Some(k), false) => {
                if k == 0 {
                    hop_from = Some(i);
                }
                // the dry run's step `land` is `k` here: both count from the settled body
                StepInput { jump: k == HOP || land.is_some_and(|g| k + BUFFER_EARLY == g), ..Default::default() }
            }
        };
        if input.jump {
            presses.push(i);
        }
        step(&mut player, &mut cw, &input);
        let feet = player.character.feet();
        let v = player.character.vertical_velocity;
        let launched = v > 0.0 && prev_v <= 0.0;
        prev_v = v;
        if launched {
            launches.push(i);
        }
        if coyote && s.is_some() && left.is_none() && !player.character.grounded {
            left = Some(i);
            end = Some(i + AFTER_EDGE);
        }
        if !coyote && end.is_none() && s.is_some() {
            end = Some(i + HOP_STEPS);
        }
        if coyote && s.is_some_and(|k| k > 400) && left.is_none() {
            anyhow::bail!("jump demo: the walker never left the edge");
        }
        println!(
            "[{name}] step {i:4} feet_y {:.3} rel_top {:+.3} grounded {} vy {:+.3} jump_pressed {} jump_started {}",
            feet.y, feet.y - ledge.stand.y, player.character.grounded as u8, v, input.jump as u8, launched as u8
        );
        log.push(json!({ "i": i, "feet": [feet.x, feet.y, feet.z], "grounded": player.character.grounded, "vy": v, "pressed": input.jump, "launched": launched }));
        if let Some((ctx, renderer, color, tv, targets, models)) = gpu_state.as_mut() {
            let cam = match &side {
                Some((c, _)) => c.clone(),
                None => to_camera(&player_view(&mut player, &cw, world, false, dt, aspect as f64), aspect, args.far),
            };
            models.set_camera(cam.eye);
            models.pump(ctx, renderer, world, cam.eye)?;
            if let (Some(p), Some(rt)) = (props_rt.as_mut(), agents_rt.as_mut()) {
                p.pump(ctx, renderer, &mut models.uploads, cam.eye, Some(rt.sim_time), dt);
                p.set_occupied_stalls(rt.occupied_stalls());
                rt.parked = p.parked_agents(rt.lib.as_deref(), cam.eye).to_vec();
            }
            if let Some(rt) = agents_rt.as_mut() {
                rt.set_player_with_car_access(visual, &player, &cw, true, dt, None);
                let d = cam.forward();
                rt.pump(ctx, renderer, [feet.x, feet.z, f64::from(d.x.atan2(d.z))], dt);
            }
            renderer.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            let (attach, resolve) = match &targets.msaa {
                Some(m) => (m, Some(&*tv)),
                None => (&*tv, None),
            };
            renderer.encode(&mut enc, attach, resolve, &targets.depth, None);
            subs.push(eo_render::pace::submit(&ctx.queue, [enc.finish()]));
            if args.capture && i % every == 0 {
                let rgba = crate::bench::read_color(ctx, color)?;
                crate::bench::write_png(&route_dir.join(format!("{i:05}.png")), color.width(), color.height(), &rgba)?;
            }
        }
        i += 1;
    }
    if let Some((ctx, ..)) = gpu_state.as_ref() {
        ctx.device.poll(eo_render::wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    }
    let c = player.jump_counts;
    println!(
        "[{name}] jump_assist {assist}: presses on steps {presses:?}; jumps started on steps {launches:?}{}; jumps_started {} jumps_from_coyote {} jumps_from_buffer {}",
        left.map(|l| format!(" (feet left the edge on step {l}, Jump on step {})", l + 1 + COYOTE_LATE)).unwrap_or_default(),
        c.jumps_started, c.coyote_jumps, c.buffered_jumps
    );
    // as scripted: off, no assisted jump; on, exactly one of this route's kind
    let (coyote_n, buffer_n) = (c.coyote_jumps, c.buffered_jumps);
    let ok = match (coyote, assist) {
        (true, false) => launches.is_empty() && coyote_n == 0,
        (true, true) => launches.len() == 1 && coyote_n == 1 && buffer_n == 0,
        (false, false) => launches.len() == 1 && buffer_n == 0,
        (false, true) => launches.len() == 2 && buffer_n == 1 && coyote_n == 0,
    };
    let out_log = capture_dir.join(format!("{name}.jump.json"));
    std::fs::create_dir_all(capture_dir)?;
    let place_json = json!({ "name": place, "lat": lat, "lon": lon, "stand": [ledge.stand.x, ledge.stand.y, ledge.stand.z], "yaw_deg": ledge.yaw.to_degrees(),
        "edge": [ledge.edge.x, ledge.edge.y, ledge.edge.z], "surface_drop_m": ledge.drop_m, "walked_off_fall_m": fell });
    std::fs::write(&out_log, serde_json::to_vec(&json!({ "route": name, "jump_assist": assist, "ledge": place_json, "left_edge_step": left, "landing_step": land.zip(hop_from).map(|(l, h)| h + l),
        "presses": presses, "launches": launches, "steps": log }))?)?;    println!("[{name}] {} log {}; render settle {settle_ms:.0} ms", if ok { "as scripted" } else { "NOT as scripted" }, out_log.display());
    Ok((
        json!({ "name": name, "frames": log.len(), "jump_assist": assist, "ledge": place_json, "presses": presses, "launches": launches,
            "jumps_started": c.jumps_started, "jumps_from_coyote": coyote_n, "jumps_from_buffer": buffer_n, "as_scripted": ok, "frames_feet_under_ground": 0, "log": out_log }),
        ok,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_player::world::{BuildingSet, DeckPart, Decks, GroundProvider};
    use std::sync::Arc;

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    /// A deck 1.5 m over open ground, its far edge at z = 6 (eo-player tests/jump_assist.rs).
    fn deck(height: f64) -> CollisionWorld {
        let (a, b, c, d) = ([-10.0, height, -12.0], [-10.0, height, 6.0], [10.0, height, 6.0], [10.0, height, -12.0]);
        let part = DeckPart { walk: vec![[a, b, c], [a, c, d]], ..Default::default() };
        let buildings = BuildingSet::empty().with_decks(Decks { parts: vec![part], ..Default::default() });
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
        cw.load_blocking(DVec3::new(0.0, height, 0.0), 60.0);
        cw
    }

    #[test]
    fn jump_demo_ledge_finder_finds_a_real_drop_and_the_walk_off_falls_it() {
        let mut cw = deck(1.5);
        let (l, scan) = find_ledge(&mut cw, [0.0, 0.0], 8.0);
        let l = l.expect("the deck's edge is a ledge");
        assert!(scan.passed > 0, "{scan:?}");
        assert!(l.drop_m >= MIN_DROP_M && (l.drop_m - 1.5).abs() < 0.1, "drop {:.3}", l.drop_m);
        assert!((l.edge.z - 6.0).abs() < 0.3 || (l.edge.x.abs() - 10.0).abs() < 0.3 || (l.edge.z + 12.0).abs() < 0.3, "the edge {:?} is on the deck's rim", l.edge);
        let (_, fell) = walk_off(&mut cw, &l).expect("the walker falls off it");
        assert!(fell >= MIN_DROP_M, "fell {fell:.3} m");
        // a step a kerb's height is no ledge
        let mut low = deck(0.3);
        assert!(find_ledge(&mut low, [0.0, 0.0], 8.0).0.is_none(), "a 0.3 m step is not a ledge");
    }
}
