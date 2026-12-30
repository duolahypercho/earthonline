//! (`--pigeons`) The rock-pigeon layer (`eo_sim::fauna`): flocks only where
//! the habitat scores and never in woodland, none on the ground at night,
//! fewer in the rain, walking away at 6 m and flushing at 4.5 m, perching
//! above the ground and coming back, the same birds from the same seed, the
//! same birds however the time is posted, the regions untouched with the
//! layer on, and the step's cost with a full 200 birds in range.
//!
//! The habitats here are synthetic grids (eo-app builds the city's); the
//! layer reads nothing else.

use std::sync::Arc;
use std::time::Instant;

use eo_sim::fauna::*;
use eo_sim::{Network, World};

const CELL: f64 = 32.0;
const W: usize = 48;
const GROUND_Y: f64 = 5.0;

/// A square of `n` x `n` cells from (i0, j0), each with a disc of ground of
/// radius `spot_r` at its centre and, with `perch`, an eave that high 10 m
/// east of it.
#[derive(Clone, Copy)]
struct Area {
    i0: usize,
    j0: usize,
    n: usize,
    score: u8,
    kind: u8,
    spot_r: f64,
    perch: Option<f64>,
}

fn habitat(areas: &[Area]) -> Arc<Habitat> {
    let mut score = vec![0u8; W * W];
    let mut kinds = vec![0u8; W * W];
    let (mut spots, mut perches) = (vec![], vec![]);
    for a in areas {
        for j in a.j0..a.j0 + a.n {
            for i in a.i0..a.i0 + a.n {
                let c = j * W + i;
                score[c] = a.score;
                kinds[c] = a.kind;
                let centre = [(i as f64 + 0.5) * CELL, (j as f64 + 0.5) * CELL];
                if a.spot_r > 0.0 {
                    spots.push((c as u32, GroundSpot::disc(centre, a.spot_r, GROUND_Y, a.kind)));
                }
                if let Some(h) = a.perch {
                    perches.push((c as u32, Perch { pos: [(centre[0] + 10.0) as f32, (GROUND_Y + h) as f32, centre[1] as f32], yaw: std::f32::consts::FRAC_PI_2, half_len: 2.0, kind: PERCH_EAVE }));
                }
            }
        }
    }
    Arc::new(Habitat::pack([0.0, 0.0], CELL, W, W, score, kinds, spots, perches))
}

fn centre_of(i: f64, j: f64) -> [f64; 2] {
    [i * CELL, j * CELL]
}

/// A quiet lawn (no perches), a busy plaza with eaves 12 m up, and woodland
/// that would score and has ground (the layer must still keep out of it).
fn city() -> Arc<Habitat> {
    habitat(&[
        Area { i0: 10, j0: 10, n: 4, score: 255, kind: KIND_LAWN, spot_r: 8.0, perch: None },
        Area { i0: 20, j0: 20, n: 4, score: 255, kind: KIND_PLAZA, spot_r: 8.0, perch: Some(12.0) },
        Area { i0: 10, j0: 20, n: 4, score: 230, kind: KIND_WOOD | KIND_LAWN, spot_r: 8.0, perch: None },
    ])
}

/// Step the layer as the world does: inputs read, `frames` fixed steps, output written.
fn run(p: &mut Pigeons, seconds: f64, mut each: impl FnMut(&Pigeons)) {
    let steps = (seconds * 60.0).round() as usize;
    for _ in 0..steps {
        p.begin(None, std::iter::empty());
        p.step(1.0 / 60.0);
        p.write_output();
        each(p);
    }
}

/// The flocks a layer of `seed` puts down with the player at `at` (one step).
fn sites(hab: &Arc<Habitat>, seed: u32, at: [f64; 2]) -> Vec<(u32, [f64; 2], usize)> {
    let mut p = Pigeons::new(hab.clone(), seed);
    p.handle().set_player(Some([at[0], GROUND_Y, at[1]]));
    run(&mut p, 1.0 / 60.0, |_| {});
    p.flock_sites()
}

/// The first seed from `from` whose layer sites a flock in cell `cell`.
fn seed_with_site(hab: &Arc<Habitat>, cell: usize, from: u32) -> u32 {
    let at = hab.cell_centre(cell);
    (from..from + 64).find(|&s| sites(hab, s, [at[0] + 200.0, at[1]]).iter().any(|f| f.0 as usize == cell)).expect("a seed that sites the flock")
}

fn on_ground(p: &Pigeons) -> Vec<BirdInstance> {
    p.out.iter().copied().filter(|b| b.on_ground()).collect()
}

fn flushes(p: &Pigeons) -> Vec<(u64, u32)> {
    p.events.iter().map(|e| match *e {
        FaunaEvent::Flush { step, birds, .. } => (step, birds),
    }).collect()
}

#[test]
fn flocks_stand_only_in_scored_cells_and_never_in_woodland() {
    let hab = city();
    let mut p = Pigeons::new(hab.clone(), 7);
    let h = p.handle();
    // the player walks a loop through all three areas over three minutes
    let (mut seen, mut checked) = (0usize, 0usize);
    let steps = 180 * 60;
    for s in 0..steps {
        let a = s as f64 / steps as f64 * std::f64::consts::TAU;
        let c = centre_of(17.0, 17.0);
        h.set_player(Some([c[0] + 260.0 * a.cos(), GROUND_Y, c[1] + 260.0 * a.sin()]));
        p.begin(None, std::iter::empty());
        p.step(1.0 / 60.0);
        if s % 30 == 0 {
            p.write_output();
            for b in on_ground(&p) {
                let cell = hab.cell_at(b.pos[0] as f64, b.pos[2] as f64).expect("on the grid");
                assert!(hab.score[cell] > 0, "a bird on unscored ground at ({}, {})", b.pos[0], b.pos[2]);
                assert_eq!(hab.kinds[cell] & KIND_WOOD, 0, "a bird in woodland at ({}, {})", b.pos[0], b.pos[2]);
                seen += 1;
            }
            checked += 1;
        }
        assert!(p.birds() <= MAX_BIRDS, "{} birds in range", p.birds());
    }
    for (id, site, _) in p.flock_sites() {
        assert_eq!(hab.kinds[id as usize] & KIND_WOOD, 0, "a flock sited in woodland at {site:?}");
    }
    eprintln!("{seen} ground birds over {checked} looks, {} flocks in range at the end", p.flocks());
    assert!(seen > 100, "the scored areas hold birds ({seen})");
}

#[test]
fn no_birds_on_the_ground_at_night_and_they_leave_at_dusk() {
    let hab = city();
    for hour in [23.0, 2.5] {
        let mut p = Pigeons::new(hab.clone(), 11);
        let h = p.handle();
        h.set_hour(hour);
        h.set_player(Some([centre_of(16.0, 16.0)[0], GROUND_Y, centre_of(16.0, 16.0)[1]]));
        let mut drawn = 0;
        run(&mut p, 20.0, |p| {
            assert!(on_ground(p).is_empty(), "a bird on the ground at {hour} h");
            drawn = drawn.max(p.out.len());
        });
        assert!(p.birds() > 0, "the flocks exist at night ({hour} h)");
        // the plaza's birds roost on its eaves
        assert!(p.out.iter().any(|b| b.flags & FLAG_ROOSTING != 0 && b.state == BirdState::Perched as u8), "roosting birds at {hour} h");
    }
    // 18:00 with birds down, then the clock runs to 21:30: they have all gone up by then
    let mut p = Pigeons::new(hab.clone(), 11);
    let h = p.handle();
    let c = centre_of(16.0, 16.0);
    h.set_player(Some([c[0], GROUND_Y, c[1]]));
    h.set_hour(18.0);
    run(&mut p, 10.0, |_| {});
    let at_six = on_ground(&p).len();
    assert!(at_six > 10, "birds down at 18:00 ({at_six})");
    for k in 0..=210 {
        h.set_hour(18.0 + k as f64 / 60.0);
        run(&mut p, 1.0, |_| {});
    }
    assert!(on_ground(&p).is_empty(), "{} birds still on the ground at 21:30", on_ground(&p).len());
}

#[test]
fn fewer_birds_on_the_ground_in_the_rain() {
    let hab = city();
    let count = |rain: f64| {
        let mut p = Pigeons::new(hab.clone(), 5);
        let h = p.handle();
        let c = centre_of(16.0, 16.0);
        h.set_player(Some([c[0], GROUND_Y, c[1]]));
        h.set_rain(rain);
        run(&mut p, 120.0, |_| {});
        (on_ground(&p).len(), p.birds())
    };
    let (dry, n_dry) = count(0.0);
    let (wet, n_wet) = count(6.0);
    eprintln!("on the ground: {dry} of {n_dry} dry, {wet} of {n_wet} in 6 mm/h");
    assert_eq!(n_dry, n_wet, "the same flocks");
    assert!(wet > 0, "some stay down in the rain");
    assert!((wet as f64) < 0.5 * dry as f64, "rain sends most up ({wet} of {dry})");
}

/// A spot from which the nearest bird on the ground is `d` metres away,
/// coming in from the lawn's east.
fn approach(p: &Pigeons, from: [f64; 2], to: [f64; 2], d: f64) -> [f64; 2] {
    let ground = on_ground(p);
    let nearest = |q: [f64; 2]| ground.iter().map(|b| (b.pos[0] as f64 - q[0]).hypot(b.pos[2] as f64 - q[1])).fold(f64::INFINITY, f64::min);
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        let q = [from[0] + (to[0] - from[0]) * m, from[1] + (to[1] - from[1]) * m];
        if nearest(q) > d {
            lo = m;
        } else {
            hi = m;
        }
    }
    [from[0] + (to[0] - from[0]) * lo, from[1] + (to[1] - from[1]) * lo]
}

#[test]
fn a_quiet_flock_walks_away_at_6_m_and_flushes_at_4_5_m() {
    let hab = habitat(&[Area { i0: 20, j0: 20, n: 1, score: 255, kind: KIND_LAWN, spot_r: 8.0, perch: None }]);
    let site = centre_of(20.5, 20.5);
    let mut p = Pigeons::new(hab.clone(), seed_with_site(&hab, 20 * W + 20, 3));
    let h = p.handle();
    h.set_player(Some([site[0] + 200.0, GROUND_Y, site[1]]));
    run(&mut p, 8.0, |_| {});
    let n = on_ground(&p).len();
    assert!(n >= 10, "a full flock on the lawn ({n})");
    // 6 m from the nearest bird: they walk away, none flies
    let q = approach(&p, [site[0] + 40.0, site[1]], site, 6.0);
    h.set_player(Some([q[0], GROUND_Y, q[1]]));
    let mut wary = 0;
    run(&mut p, 10.0, |p| {
        assert!(flushes(p).is_empty(), "a flush with the player 6 m off");
        assert_eq!(on_ground(p).len(), n, "a bird left the ground with the player 6 m off");
        wary = wary.max(p.out.iter().filter(|b| b.state == BirdState::Wary as u8).count());
    });
    assert!(wary > 0, "the nearest birds walk away");
    // 4.4 m from the nearest: the flock goes up
    let q = approach(&p, [site[0] + 40.0, site[1]], site, 4.4);
    h.set_player(Some([q[0], GROUND_Y, q[1]]));
    run(&mut p, 1.0 / 60.0, |_| {});
    let f = flushes(&p);
    assert_eq!(f.len(), 1, "one flush");
    assert!(f[0].1 as usize >= n / 2, "the flock flushes together ({} of {n})", f[0].1);
    run(&mut p, 1.0, |_| {});
    let up = p.out.iter().filter(|b| b.wings_open()).count();
    assert!(up >= n / 2, "{up} of {n} birds in the air a second later");
    assert!(p.out.iter().filter(|b| b.wings_open()).all(|b| b.pos[1].is_finite()), "birds in the air carry their height");
}

#[test]
fn flushed_birds_perch_above_the_ground_then_come_back() {
    let hab = habitat(&[Area { i0: 20, j0: 20, n: 1, score: 255, kind: KIND_PLAZA, spot_r: 8.0, perch: Some(12.0) }]);
    let site = centre_of(20.5, 20.5);
    let mut p = Pigeons::new(hab.clone(), seed_with_site(&hab, 20 * W + 20, 9));
    let h = p.handle();
    h.set_player(Some([site[0] + 200.0, GROUND_Y, site[1]]));
    run(&mut p, 8.0, |_| {});
    let n = on_ground(&p).len();
    assert!(n >= 10);
    // busy (a plaza): they let the player closer; 2.4 m sends them up
    let q = approach(&p, [site[0] - 40.0, site[1]], site, 3.2);
    h.set_player(Some([q[0], GROUND_Y, q[1]]));
    run(&mut p, 2.0, |p| assert!(flushes(p).is_empty(), "a plaza flock flushed at 3.2 m"));
    let q = approach(&p, [site[0] - 40.0, site[1]], site, 2.4);
    h.set_player(Some([q[0], GROUND_Y, q[1]]));
    let mut perched = 0;
    let mut flushed = false;
    let mut clips = std::collections::BTreeSet::new();
    run(&mut p, 15.0, |p| {
        flushed |= !flushes(p).is_empty();
        for b in &p.out {
            clips.insert(b.clip);
            if b.state == BirdState::Perched as u8 {
                assert!(b.pos[1] as f64 > b.ground_y as f64 + 3.0, "a perched bird {:.1} m up", b.pos[1] - b.ground_y);
            }
        }
        perched = perched.max(p.out.iter().filter(|b| b.state == BirdState::Perched as u8).count());
    });
    assert!(flushed, "the flock flushed at 2.4 m");
    assert!(flushes(&p).is_empty(), "flushes are kept {EVENT_KEEP_S} s");
    assert!(perched >= n / 2, "{perched} of {n} on the eaves");
    for c in [BirdClip::TakeOff, BirdClip::Fly, BirdClip::Land, BirdClip::Idle] {
        assert!(clips.contains(&(c as u8)), "clip {c:?} played");
    }
    // the player stays: they wait on the eaves
    run(&mut p, 100.0, |_| {});
    assert!(on_ground(&p).len() < n / 4, "they wait while the player stands at their ground");
    // the player leaves: they come back down
    h.set_player(Some([site[0] + 150.0, GROUND_Y, site[1]]));
    let mut returning = 0;
    run(&mut p, 100.0, |p| returning = returning.max(p.out.iter().filter(|b| b.flags & FLAG_RETURNING != 0).count()));
    assert!(returning > 0, "return flights");
    assert_eq!(on_ground(&p).len(), n, "all back on the ground");
    assert!(p.out.iter().all(|b| b.state == BirdState::Ground as u8), "none left on a perch");
}

#[test]
fn the_same_seed_gives_the_same_birds() {
    let hab = city();
    let go = |seed: u32| {
        let mut p = Pigeons::new(hab.clone(), seed);
        let h = p.handle();
        let mut prints = vec![];
        for k in 0..60 {
            let c = centre_of(22.0 - k as f64 * 0.05, 22.0);
            h.set_player(Some([c[0], GROUND_Y, c[1]]));
            run(&mut p, 1.0, |_| {});
            prints.push(p.fingerprint());
        }
        (prints, p.birds())
    };
    let (a, na) = go(42);
    let (b, nb) = go(42);
    let (c, _) = go(43);
    assert!(na > 0);
    assert_eq!(na, nb);
    assert_eq!(a, b, "one seed, two runs");
    assert_ne!(a, c, "another seed, other birds");
}

fn timing() -> eo_sim::SignalTiming {
    let paths = eo_data::DataPaths::discover().unwrap();
    eo_sim::SignalTiming::from_standards(&eo_sim::Standards::load(&paths).unwrap()).unwrap()
}

/// The layer keeps every posted second (as the corridor layer): a world fed
/// 2 s a frame at a time and one fed it in two lumps hold the same birds and
/// flushes (the player stands in the plaza flock, so the 2 s hold a flush,
/// take-offs and flight).
#[test]
fn the_pigeon_layer_replays_however_the_time_is_posted() {
    let hab = city();
    // stand in the first plaza flock's ground
    let plaza = sites(&hab, 4, centre_of(22.0, 22.0)).into_iter().find(|f| hab.kinds[f.0 as usize] & KIND_PLAZA != 0).expect("a plaza flock");
    let c = hab.spots_of(plaza.0 as usize)[0].centre();
    let world = || {
        let mut w = World::new(Network::new(timing()));
        let p = Pigeons::new(hab.clone(), 4);
        let h = p.handle();
        h.set_player(Some([c[0], GROUND_Y, c[1] + 1.0]));
        w.fauna = Some(p);
        w
    };
    let (mut a, mut b) = (world(), world());
    for _ in 0..120 {
        a.advance(1.0 / 60.0);
    }
    b.advance(1.5);
    b.advance(0.5);
    assert_eq!(a.fauna_steps, 120);
    assert_eq!(b.fauna_steps, 120);
    let (pa, pb) = (a.fauna.as_ref().unwrap(), b.fauna.as_ref().unwrap());
    assert!(!pa.out.is_empty());
    assert!(!pa.events.is_empty(), "the 2 s hold a flush");
    assert!(pa.out.iter().any(|b| b.wings_open()), "and birds in flight");
    assert_eq!(pa.out.len(), pb.out.len());
    for (x, y) in pa.out.iter().zip(&pb.out) {
        assert_eq!(x.bits(), y.bits());
    }
    assert_eq!(pa.events, pb.events);
    assert_eq!(pa.fingerprint(), pb.fingerprint());
}

/// With the layer on, the regions step exactly as with it off (it draws
/// nothing from their sequences); with it off (`fauna == None`) nothing is
/// stepped and the frame carries no birds.
#[test]
fn the_regions_run_the_same_with_the_layer_on() {
    use eo_sim::native;
    use eo_sim::region::{Focus, Region, RegionConfig};
    use std::hash::{Hash, Hasher};
    let paths = eo_data::DataPaths::discover().unwrap();
    let src = native::load(&paths).unwrap();
    let soma = eo_data::groundscale::plan([800.0, 400.0]);
    let make = |pigeons: bool| {
        let mut net = Network::new(src.timing.clone());
        net.add(src.build(&native::tiles_around(soma[0], soma[1], 500.0)));
        let mut w = World::new(net);
        w.regions.push(Region::new(&w.net, 0, RegionConfig::game_default(eo_sim::vehicle_catalogue::RENDERED_SEED), Focus { x: soma[0], z: soma[1], yaw: 0.0 }));
        if pigeons {
            // a scored grid round the focus: flocks among the region's walkers
            let mut score = vec![0u8; 64 * 64];
            let mut spots = vec![];
            let origin = [soma[0] - 1024.0, soma[1] - 1024.0];
            for j in 24..40 {
                for i in 24..40 {
                    let c = j * 64 + i;
                    score[c] = 255;
                    spots.push((c as u32, GroundSpot::disc([origin[0] + (i as f64 + 0.5) * CELL, origin[1] + (j as f64 + 0.5) * CELL], 6.0, 20.0, KIND_FOOD)));
                }
            }
            let hab = Arc::new(Habitat::pack(origin, CELL, 64, 64, score, vec![KIND_FOOD; 64 * 64], spots, vec![]));
            w.fauna = Some(Pigeons::new(hab, 1));
        }
        w
    };
    let (mut off, mut on) = (make(false), make(true));
    let print = |w: &World| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for r in &w.regions {
            r.out.origin.map(f64::to_bits).hash(&mut h);
            for a in r.out.vehicles.iter().chain(&r.out.walkers) {
                a.pos.map(f32::to_bits).hash(&mut h);
                (a.heading.to_bits(), a.speed.to_bits(), a.anim.to_bits(), a.kind, a.flags, a.id).hash(&mut h);
            }
        }
        h.finish()
    };
    for s in 1..=900 {
        off.advance(1.0 / 60.0);
        on.advance(1.0 / 60.0);
        if s % 150 == 0 {
            assert_eq!(print(&off), print(&on), "the regions differ at step {s} with the pigeons on");
        }
    }
    assert!(off.fauna.is_none());
    assert_eq!(off.fauna_steps, 0);
    let p = on.fauna.as_ref().unwrap();
    assert!(p.birds() > 0, "the layer had birds among the walkers");
    eprintln!("regions identical over 900 steps with {} birds in {} flocks", p.birds(), p.flocks());
}

/// The step's cost with the budget's 200 birds in range, the player walking
/// through the flocks (flushes, flights, perches, returns), release build.
#[test]
fn two_hundred_birds_step_in_well_under_a_tenth_of_a_millisecond() {
    let hab = habitat(&[Area { i0: 8, j0: 8, n: 30, score: 255, kind: KIND_PLAZA, spot_r: 7.0, perch: Some(14.0) }]);
    let mut p = Pigeons::new(hab, 21);
    let h = p.handle();
    // warm up: materialise, then walk east along the row of the nearest flock
    h.set_player(Some([centre_of(10.0, 22.0)[0], GROUND_Y, centre_of(10.0, 22.0)[1]]));
    run(&mut p, 2.0, |_| {});
    let row = p.flock_sites().iter().min_by(|x, y| (x.1[0] - 320.0).hypot(x.1[1] - 704.0).total_cmp(&(y.1[0] - 320.0).hypot(y.1[1] - 704.0))).unwrap().1[1];
    let a = [centre_of(8.5, 0.0)[0], row];
    assert!(p.birds() >= 180, "{} birds in range", p.birds());
    let steps = 60 * 120;
    let mut ns = vec![];
    let mut flown = 0usize;
    for s in 0..steps {
        let x = a[0] + 600.0 * s as f64 / steps as f64;
        h.set_player(Some([x, GROUND_Y, a[1] + 3.0 * (s as f64 * 0.01).sin()]));
        let t = Instant::now();
        p.begin(None, std::iter::empty());
        p.step(1.0 / 60.0);
        p.write_output();
        ns.push(t.elapsed().as_nanos() as u64);
        flown = flown.max(p.out.iter().filter(|b| b.wings_open()).count());
        assert!(p.birds() <= MAX_BIRDS);
    }
    ns.sort_unstable();
    let mean = ns.iter().sum::<u64>() as f64 / ns.len() as f64 / 1e3;
    let p50 = ns[ns.len() / 2] as f64 / 1e3;
    let p99 = ns[ns.len() * 99 / 100] as f64 / 1e3;
    eprintln!("pigeons: {} birds in range, at most {flown} in the air at once; step mean {mean:.1} us, median {p50:.1} us, p99 {p99:.1} us", p.birds());
    assert!(flown > 20, "the walk flushed flocks");
    assert!(mean < 100.0, "step mean {mean:.1} us");
}

#[test]
fn crows_spawn_only_in_crow_habitat_roost_in_trees_and_fly_patrols() {
    // Crow habitat: a park lawn with tall tree homes (`PERCH_TREE`) at (10, 10).
    let mut score = vec![0u8; W * W];
    let mut kinds = vec![0u8; W * W];
    let (mut spots, mut perches) = (vec![], vec![]);
    for j in 10..14 {
        for i in 10..14 {
            let c = j * W + i;
            score[c] = 255;
            kinds[c] = KIND_LAWN;
            let ctr = [(i as f64 + 0.5) * CELL, (j as f64 + 0.5) * CELL];
            spots.push((c as u32, GroundSpot::disc(ctr, 8.0, GROUND_Y, KIND_LAWN)));
            perches.push((c as u32, Perch { pos: [(ctr[0] + 12.0) as f32, (GROUND_Y + 14.0) as f32, ctr[1] as f32], yaw: 0.0, half_len: 2.0, kind: PERCH_TREE }));
            perches.push((c as u32, Perch { pos: [(ctr[0] - 12.0) as f32, (GROUND_Y + 18.0) as f32, ctr[1] as f32], yaw: 1.5, half_len: 2.0, kind: PERCH_TREE }));
        }
    }
    let crow_hab = Arc::new(Habitat::pack([0.0, 0.0], CELL, W, W, score, kinds, spots, perches));
    // Pigeon-only plaza far away at (28, 28): crows must NOT spawn there.
    let pigeon_hab = habitat(&[Area { i0: 28, j0: 28, n: 4, score: 255, kind: KIND_PLAZA, spot_r: 8.0, perch: Some(12.0) }]);

    // 1. Crows-only at the pigeon plaza: zero crows spawn outside crow habitat.
    let mut at_plaza = Pigeons::new_with_species(None, Some(crow_hab.clone()), 7);
    let plaza_c = centre_of(30.0, 30.0);
    at_plaza.handle().set_player(Some([plaza_c[0], GROUND_Y, plaza_c[1]]));
    run(&mut at_plaza, 1.0, |_| {});
    assert_eq!(at_plaza.birds(), 0, "crows must not spawn outside crow habitat");

    // 2. Crows-only at the park lawn: family groups, canopy sentinels, and natural daytime patrol flights.
    let mut p = Pigeons::new_with_species(None, Some(crow_hab.clone()), 7);
    let h = p.handle();
    let park_c = centre_of(12.0, 12.0);
    // Keep player 160 m away so no flush is triggered, watching natural daytime flights.
    h.set_player(Some([park_c[0] + 160.0, GROUND_Y, park_c[1]]));
    h.set_hour(12.0);
    let mut saw_ground = false;
    let mut saw_tree_sentinel = false;
    let mut saw_patrol_flight = false;
    run(&mut p, 90.0, |p| {
        assert!(p.out.iter().all(|b| b.is_crow()), "all birds must carry FLAG_CROW");
        assert!(p.out.iter().all(|b| b.id >= CROW_ID_BASE && b.flock >= CROW_FLOCK_OFFSET));
        assert!(flushes(p).is_empty(), "no flushes while player is 160 m away");
        saw_ground |= p.out.iter().any(|b| b.on_ground());
        saw_tree_sentinel |= p.out.iter().any(|b| b.state == BirdState::Perched as u8 && b.pos[1] as f64 > GROUND_Y + 10.0);
        saw_patrol_flight |= p.out.iter().any(|b| b.wings_open());
    });
    assert!(p.birds() > 0);
    for (_, _, count) in p.flock_sites() {
        assert!((CROW_FLOCK_MIN..=CROW_FLOCK_MAX).contains(&count), "crow family size {count}");
    }
    assert!(saw_ground, "crows forage on open park turf by day");
    assert!(saw_tree_sentinel, "crows perch as sentinels high in their home trees by day");
    assert!(saw_patrol_flight, "crows naturally fly between lawns and home trees during the day");

    // 3. Nighttime: zero crows on the ground; all roost high in their home trees.
    let mut night = Pigeons::new_with_species(None, Some(crow_hab.clone()), 7);
    let hn = night.handle();
    hn.set_hour(23.0);
    hn.set_player(Some([park_c[0] + 160.0, GROUND_Y, park_c[1]]));
    run(&mut night, 10.0, |p| {
        assert!(on_ground(p).is_empty(), "no crows on the ground at night");
    });
    assert!(night.out.iter().all(|b| b.state == BirdState::Perched as u8 && b.flags & FLAG_ROOSTING != 0 && b.pos[1] as f64 > GROUND_Y + 10.0), "all crows roost high in trees at night");

    // 4. Separate pigeon and crow habitats: each species spawns ONLY in its own habitat.
    let mut split = Pigeons::new_with_species(Some(pigeon_hab.clone()), Some(crow_hab.clone()), 7);
    split.handle().set_player(Some([plaza_c[0], GROUND_Y, plaza_c[1]]));
    run(&mut split, 2.0, |_| {});
    assert!(split.out.iter().any(|b| !b.is_crow()), "pigeons spawn in pigeon plaza");
    assert!(split.out.iter().all(|b| !b.is_crow()), "no crows spawn in pigeon-only plaza");

    // 5. Overlapping habitats: both species coexist with disjoint ids & flock ids, within MAX_BIRDS.
    let mut both = Pigeons::new_with_species(Some(crow_hab.clone()), Some(crow_hab.clone()), 7);
    both.handle().set_player(Some([park_c[0] + 160.0, GROUND_Y, park_c[1]]));
    run(&mut both, 2.0, |_| {});
    let n_crows = both.out.iter().filter(|b| b.is_crow()).count();
    let n_pigeons = both.out.iter().filter(|b| !b.is_crow()).count();
    assert!(n_crows > 0 && n_pigeons > 0, "both species active ({n_crows} crows, {n_pigeons} pigeons)");
    assert!(both.birds() <= MAX_BIRDS);
}

/// (a clip's `flock`) A flock asked for at a point stands there and goes up
/// when the clip's scare reaches it.
#[test]
fn a_staged_flock_stands_where_asked_and_goes_up() {
    let mut p = Pigeons::new(city(), 7);
    let at = centre_of(30.0, 30.0);
    let near = [at[0], GROUND_Y, at[1]];
    let h = p.handle();
    h.set_staged(Some((near, 24)));
    let mine = |p: &Pigeons| p.out.iter().copied().filter(|b| b.flock == eo_sim::fauna::STAGED_FLOCK).collect::<Vec<_>>();
    let run_at = |p: &mut Pigeons, seconds: f64| {
        for _ in 0..(seconds * 60.0) as usize {
            p.begin(Some(at), std::iter::empty());
            p.step(1.0 / 60.0);
            p.write_output();
        }
    };
    run_at(&mut p, 0.5);
    let birds = mine(&p);
    assert_eq!(birds.len(), 24);
    assert!(birds.iter().all(|b| b.on_ground() && (b.pos[0] as f64 - at[0]).hypot(b.pos[2] as f64 - at[1]) < 4.0));
    h.set_player(Some([at[0] + 1.0, GROUND_Y, at[1]]));
    run_at(&mut p, 1.0);
    let up = mine(&p).iter().filter(|b| !b.on_ground()).count();
    assert!(up >= 18, "{up} of 24 in the air a second after the scare");
    h.set_staged(None);
    run_at(&mut p, 0.1);
    assert!(mine(&p).is_empty());
}
