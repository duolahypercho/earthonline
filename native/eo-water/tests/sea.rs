//! The sea surface the physics floats bodies on (eo-water `sea`): at its grid
//! points it is the drawn sea's sum (the transform eo-render's
//! `fft_matches_the_cpu_sum` holds the GPU to), between them it reads as the
//! drawn sea reads its own grid, the shore's hold stills it, and a grid is
//! cheap enough to build several times a second.

use eo_water::sea::{self, SeaField, Shore};
use eo_water::waves::{self, Plan};

const OPEN: Shore = Shore { signed_m: 1000.0, beach: 0.0 };

fn states() -> Vec<(&'static str, waves::SeaState)> {
    vec![
        ("calm morning", waves::sea_state(7.5, [0.0, 0.0], 0.0)),
        ("afternoon westerly", waves::sea_state(16.0, [0.0, 0.0], 0.0)),
        ("storm", waves::sea_state(15.0, [11.5, 4.2], 4.0)),
    ]
}

fn drawn_sum(plan: &Plan, sp: &eo_water::spectrum::Spectrum, x: f64, z: f64, t: f64) -> f64 {
    let o = eo_water::surf_strip::ocean_share(x);
    (0..sea::HULL_CASCADES).map(|c| (plan.amp_bay[c] + (plan.amp_pac[c] - plan.amp_bay[c]) * o) * sp.cascade_height_at(c, x, z, t)).sum()
}

#[test]
fn the_grid_is_the_drawn_sum() {
    for (name, st) in states() {
        let plan = Plan::new(&st);
        let sp = waves::build(&plan, &waves::gaussians());
        let field = SeaField::from_spectrum(&plan, &sp, sea::Places::with(&plan, None, None));
        let t = 123.4;
        let g = field.grid(t);
        // On the grid points of every cascade (the bay, then past the Gate): exact.
        let mut worst = 0f64;
        for (i, x0) in [-2000.0f64, -12000.0].into_iter().enumerate() {
            for k in 0..12 {
                let c = k % 3;
                let step = waves::SIZES[c] / sea::GRIDS[c] as f64;
                let (x, z) = ((x0 / step).round() * step + (k * 7) as f64 * step, (-4200.0 / step).round() * step + (k * 3 + i) as f64 * step);
                // a point on all three grids at once is rare; compare the one cascade's own field there
                let o = eo_water::surf_strip::ocean_share(x);
                let share = plan.amp_bay[c] + (plan.amp_pac[c] - plan.amp_bay[c]) * o;
                let want = share * sp.cascade_height_at(c, x, z, t);
                let mut only = plan.clone();
                for q in 0..waves::CASCADES {
                    if q != c {
                        only.amp_bay[q] = 0.0;
                        only.amp_pac[q] = 0.0;
                    }
                }
                let got = SeaField::from_spectrum(&only, &sp, sea::Places::with(&only, None, None)).grid(t).sample_field_point(x, z, OPEN).height;
                worst = worst.max((got - want).abs());
            }
        }
        println!("{name}: modes per cascade {:?}, worst |grid - drawn sum| on grid points {worst:.2e} m", field.modes());
        // (the twin keeps k and omega in f32, as the GPU: the sum's phase k.x at 2 km off the origin
        // carries their rounding, the transform the exact lattice; 0.1 mm)
        assert!(worst < 1e-4, "{name}: the grid is not the drawn sum ({worst} m)");
        // Between grid points: what the GPU draws there is its bilinear read of its 256 grids
        // (water.wgsl `w_casc_uv`); the CPU's read of its own grids keeps to it.
        let n = eo_water::spectrum::N as f64;
        let drawn = |x: f64, z: f64| -> f64 {
            let o = eo_water::surf_strip::ocean_share(x);
            (0..sea::HULL_CASCADES)
                .map(|c| {
                    let step = waves::SIZES[c] / n;
                    let (u, v) = (x / step, z / step);
                    let (fu, fv) = (u.floor(), v.floor());
                    let (tu, tv) = (u - fu, v - fv);
                    let h = |i: f64, j: f64| sp.cascade_height_at(c, i * step, j * step, t);
                    let b = (h(fu, fv) * (1.0 - tu) + h(fu + 1.0, fv) * tu) * (1.0 - tv) + (h(fu, fv + 1.0) * (1.0 - tu) + h(fu + 1.0, fv + 1.0) * tu) * tv;
                    (plan.amp_bay[c] + (plan.amp_pac[c] - plan.amp_bay[c]) * o) * b
                })
                .sum()
        };
        let (mut e2, mut h2, mut s2) = (0f64, 0f64, 0f64);
        for k in 0..120 {
            let (x, z) = (-2000.0 + k as f64 * 13.37, -4200.0 + (k % 17) as f64 * 5.71);
            let (got, want) = (g.sample_field_point(x, z, OPEN).height, drawn(x, z));
            e2 += (got - want).powi(2);
            h2 += want * want;
            s2 += (want - drawn_sum(&plan, &sp, x, z, t)).powi(2);
        }
        println!("{name}: between grid points, rms |CPU read - GPU read| {:.5} m of a {:.4} m rms sea (the GPU's own read off the exact sum: {:.4} m)", (e2 / 120.0).sqrt(), (h2 / 120.0).sqrt(), (s2 / 120.0).sqrt());
        assert!(e2.sqrt() <= 0.02 * h2.sqrt() + 1e-6, "{name}: the grid's read strays from the drawn sea's");
    }
}

#[test]
fn no_wave_no_motion() {
    let plan = Plan::new(&waves::sea_state(16.0, [0.0, 0.0], 0.0));
    let sp = waves::build(&plan, &waves::gaussians());
    // without the basin chop (`--no-basin-chop`): within 50 m of the shore the drawn sea has no waves
    let g = SeaField::from_spectrum(&plan, &sp, sea::Places::with(&plan, None, None).basin(false)).grid(50.0);
    for d in [-5.0, 0.0, 20.0, 49.0] {
        assert_eq!(g.sample(-2000.0, -4200.0, Shore { signed_m: d, beach: 0.0 }), sea::Sample::default(), "{d} m off the shore");
    }
    assert!(g.sample(-2000.0, -4200.0, OPEN).height.abs() > 0.0);
    // with it: none on the land or at the wall's line; off a beach as without it
    let b = SeaField::from_spectrum(&plan, &sp, sea::Places::with(&plan, None, None).basin(true)).grid(50.0);
    for d in [-5.0, 0.0] {
        assert_eq!(b.sample(-2000.0, -4200.0, Shore { signed_m: d, beach: 0.0 }), sea::Sample::default(), "{d} m off a wall");
    }
    for d in [0.0, 20.0, 49.0, 120.0] {
        let beach = Shore { signed_m: d, beach: 1.0 };
        assert_eq!(b.sample(-2000.0, -4200.0, beach), g.sample(-2000.0, -4200.0, beach), "{d} m off a beach");
    }
}

#[test]
fn the_short_chop_runs_up_to_a_wall() {
    // With the basin chop, off a wall (not a beach) the drawn sea carries the place's chop under
    // 7 m (cascades 2 and 3) and none of the longer sea inside the open sea's 50 m hand-off.
    let plan = Plan::new(&waves::sea_state(16.0, [0.0, 0.0], 0.0));
    let sp = waves::build(&plan, &waves::gaussians());
    let basin = SeaField::from_spectrum(&plan, &sp, sea::Places::with(&plan, None, None).basin(true)).grid(50.0);
    let mut chop = plan.clone();
    for c in 0..sea::BASIN_CASCADE {
        chop.amp_bay[c] = 0.0;
        chop.amp_pac[c] = 0.0;
    }
    let only = SeaField::from_spectrum(&chop, &sp, sea::Places::with(&chop, None, None)).grid(50.0);
    let (mut h2, mut n) = (0.0, 0.0);
    for k in 0..40 {
        let (x, z) = (-2000.0 + k as f64 * 7.3, -4200.0 + (k % 9) as f64 * 3.1);
        for d in [sea::BASIN_WALL_M, 20.0, 49.0] {
            let got = basin.sample_field_point(x, z, Shore { signed_m: d, beach: 0.0 });
            assert_eq!(got, only.sample_field_point(x, z, OPEN), "{d} m off a wall");
            h2 += got.height * got.height;
            n += 1.0;
        }
        // half way up the wall's band: half of it
        let half = basin.sample_field_point(x, z, Shore { signed_m: sea::BASIN_WALL_M / 2.0, beach: 0.0 }).height;
        assert!((half - 0.5 * only.sample_field_point(x, z, OPEN).height).abs() < 1e-12);
        // past 220 m every cascade, as before
        assert_eq!(basin.sample_field_point(x, z, OPEN), SeaField::from_spectrum(&plan, &sp, sea::Places::with(&plan, None, None)).grid(50.0).sample_field_point(x, z, OPEN));
    }
    println!("off a wall, the basin's chop: {:.3} m rms (Hs {:.3} m)", (h2 / n).sqrt(), 4.0 * (h2 / n).sqrt());
    assert!(h2 > 0.0);
    // the switch's name and the gains: every cascade on the ramp without it
    let s = Shore { signed_m: 30.0, beach: 0.25 };
    assert_eq!(sea::shore_gains(s, false), [sea::shore_gain(s); waves::CASCADES]);
    let on = sea::shore_gains(s, true);
    assert_eq!(&on[..sea::BASIN_CASCADE], &[sea::shore_gain(s); sea::BASIN_CASCADE][..]);
    assert!(on[sea::BASIN_CASCADE..].iter().all(|&g| (g - 0.75).abs() < 1e-12), "{on:?}");
    assert_eq!(sea::BASIN_CHOP_SWITCH, "--no-basin-chop");
}

#[test]
fn preparing_wave_columns_preserves_samples_after_a_camera_move() {
    let plan = Plan::new(&waves::sea_state(16.0, [0.0, 0.0], 0.0));
    let field = SeaField::new(&plan);
    let previous = field.grid(7.2);
    let prepared = field.grid(7.8);
    let direct = field.grid(7.8);
    for x in [-900.5, -809., 0.25] { previous.sample(x, 0., OPEN); }
    prepared.warm_from(&previous);
    for x in [-900.5, -809., 0.25, 49., 1405.] {
        for inverse in [sea::Inverse::FirstOrder, sea::Inverse::Steps(3)] {
            let read = |grid: &sea::SeaGrid| grid.sample_with(x, -7., OPEN, inverse);
            assert_eq!(read(&prepared), read(&direct));
        }
    }
}

#[test]
fn the_same_sea_on_every_run() {
    let plan = Plan::new(&waves::sea_state(16.0, [0.0, 0.0], 0.0));
    let (a, b) = (SeaField::new(&plan).grid(77.7), SeaField::new(&plan).grid(77.7));
    for k in 0..50 {
        let (x, z) = (k as f64 * 31.0 - 900.0, -4000.0 - k as f64 * 7.0);
        assert_eq!(a.sample(x, z, OPEN), b.sample(x, z, OPEN));
    }
}

#[test]
fn a_grid_is_cheap_enough_to_build_several_times_a_second() {
    let plan = Plan::new(&waves::sea_state(16.0, [0.0, 0.0], 0.0));
    let field = SeaField::new(&plan);
    let t0 = std::time::Instant::now();
    let mut acc = 0.0;
    for k in 0..5 {
        let g = field.grid(k as f64 * 0.1);
        for i in 0..2000 {
            acc += g.sample(-2000.0 + i as f64 * 3.1, -4200.0 + (i % 7) as f64, OPEN).height;
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
    println!("a grid and 2000 samples: {ms:.2} ms ({acc:.1})");
    assert!(ms < 40.0, "{ms} ms a grid");
}

/// The drawn surface's height over (x, z) found by brute force: every field
/// point q on a 2 cm lattice within the largest displacement of (x, z), the
/// one whose displaced position lands nearest, then refined (Newton on the
/// bilinear field, central differences) until it lands within a micrometre.
/// Where the surface folds over itself several points land there: the highest
/// (the one a look down meets) is the drawn surface.
fn brute_force(g: &sea::SeaGrid, shore: Shore, x: f64, z: f64, reach: f64) -> (f64, usize) {
    let at = |qx: f64, qz: f64| g.sample_field_point(qx, qz, shore);
    let miss = |qx: f64, qz: f64| {
        let s = at(qx, qz);
        (qx + s.shift[0] - x, qz + s.shift[1] - z)
    };
    let step = 0.02;
    let n = (reach / step).ceil() as i64;
    // the lattice's local minima of the miss under 2 cm: one per sheet of the surface over (x, z)
    let mut starts = vec![];
    let mut best = (f64::MAX, x, z);
    let r = |i: i64, j: i64| {
        let (qx, qz) = (x + i as f64 * step, z + j as f64 * step);
        let (a, b) = miss(qx, qz);
        (a.hypot(b), qx, qz)
    };
    for j in -n..=n {
        for i in -n..=n {
            let m = r(i, j);
            if m.0 < best.0 {
                best = m;
            }
            if m.0 < 0.02 && [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().all(|&(di, dj)| r(i + di, j + dj).0 >= m.0) {
                starts.push((m.1, m.2));
            }
        }
    }
    if starts.is_empty() {
        starts.push((best.1, best.2));
    }
    let mut sheets: Vec<(f64, f64, f64)> = vec![];
    for (mut qx, mut qz) in starts {
        for _ in 0..60 {
            let (ex, ez) = miss(qx, qz);
            if ex.hypot(ez) < 1e-9 {
                break;
            }
            let d = 1e-4;
            let (ax, az) = miss(qx + d, qz);
            let (bx, bz) = miss(qx - d, qz);
            let (cx, cz) = miss(qx, qz + d);
            let (dx, dz) = miss(qx, qz - d);
            let (j11, j21, j12, j22) = ((ax - bx) / (2.0 * d), (az - bz) / (2.0 * d), (cx - dx) / (2.0 * d), (cz - dz) / (2.0 * d));
            let det = j11 * j22 - j12 * j21;
            if det.abs() < 1e-9 {
                break;
            }
            let (sx, sz) = ((j22 * ex - j12 * ez) / det, (-j21 * ex + j11 * ez) / det);
            let k = (0.05 / sx.hypot(sz)).min(1.0); // no step past 5 cm (a bilinear field is piecewise)
            qx -= sx * k;
            qz -= sz * k;
        }
        let (ex, ez) = miss(qx, qz);
        if ex.hypot(ez) < 1e-6 && !sheets.iter().any(|s| (s.1 - qx).hypot(s.2 - qz) < 1e-3) {
            sheets.push((at(qx, qz).height, qx, qz));
        }
    }
    let top = sheets.iter().fold(f64::MIN, |m, s| m.max(s.0));
    (top, sheets.len())
}

#[test]
fn the_exact_height_is_the_drawn_surface() {
    // The steepest sea the city draws: the storm on the open Pacific (the bay's storm below it).
    let plan = Plan::new(&waves::sea_state(15.0, [11.5, 4.2], 4.0));
    let field = SeaField::from_spectrum(&plan, &waves::build(&plan, &waves::gaussians()), sea::Places::with(&plan, None, None));
    let mut report = vec![];
    for (place, x0, z0) in [("storm, open Pacific", -14_000.0, -3_000.0), ("storm, the bay", 3_400.0, -2_300.0)] {
        let g = field.grid(321.0);
        // the largest displacement over the patch: the brute force's search reach
        let mut reach = 0f64;
        for k in 0..2000 {
            let s = g.sample_field_point(x0 + (k % 50) as f64 * 6.1, z0 + (k / 50) as f64 * 7.3, OPEN);
            reach = reach.max(s.shift[0].hypot(s.shift[1]));
        }
        let reach = reach + 0.1;
        let mut err: Vec<Vec<f64>> = vec![vec![]; 8]; // first order, then 1..=6 steps, then the residual of 4
        let (mut rms, mut folds, mut pts) = (0f64, 0usize, 0usize);
        for k in 0..60 {
            let (x, z) = (x0 + (k * 37 % 97) as f64 * 3.13, z0 + (k * 53 % 89) as f64 * 2.71);
            let (truth, sheets) = brute_force(&g, OPEN, x, z, reach);
            folds += usize::from(sheets > 1);
            pts += 1;
            rms += truth * truth;
            err[0].push((g.sample_with(x, z, OPEN, sea::Inverse::FirstOrder).height - truth).abs());
            for n in 1..=6 {
                err[n].push((g.sample_with(x, z, OPEN, sea::Inverse::Steps(n)).height - truth).abs());
            }
            let s = g.sample_with(x, z, OPEN, sea::Inverse::Steps(sea::INVERSE_STEPS));
            let q = (x - s.shift[0], z - s.shift[1]);
            let land = g.sample_field_point(q.0, q.1, OPEN);
            err[7].push((q.0 + land.shift[0] - x).hypot(q.1 + land.shift[1] - z));
        }
        let stat = |v: &Vec<f64>| {
            let mut s = v.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ((s.iter().map(|e| e * e).sum::<f64>() / s.len() as f64).sqrt(), s[s.len() * 95 / 100], s[s.len() - 1])
        };
        println!("{place}: sea rms {:.3} m, largest displacement {:.2} m, {folds} of {pts} points over a fold", (rms / pts as f64).sqrt(), reach - 0.1);
        let names = ["first order", "1 step", "2 steps", "3 steps", "4 steps", "5 steps", "6 steps", "4 steps: landing miss"];
        for (n, e) in names.iter().zip(&err) {
            let (r, p95, mx) = stat(e);
            let what = if n.ends_with("miss") { "horizontal" } else { "height error" };
            println!("  {n:22} {what} rms {:.2} mm, p95 {:.2} mm, max {:.2} mm", r * 1e3, p95 * 1e3, mx * 1e3);
        }
        report.push((place, stat(&err[0]), stat(&err[sea::INVERSE_STEPS])));
    }
    for (place, first, exact) in report {
        // the exact reading is far closer to the drawn surface than the first-order one
        assert!(exact.0 < 0.25 * first.0, "{place}: {} steps leave rms {} m against the first order's {} m", sea::INVERSE_STEPS, exact.0, first.0);
        assert!(exact.0 < 0.01, "{place}: {} steps leave rms {} m", sea::INVERSE_STEPS, exact.0);
    }
}

#[test]
fn the_switch_keeps_the_first_order_reading() {
    assert_eq!(sea::inverse_for(["eo-app"]), sea::Inverse::Steps(sea::INVERSE_STEPS));
    assert_eq!(sea::inverse_for(["eo-app", "--no-sea-exact-height"]), sea::Inverse::FirstOrder);
    // with no displacement every reading is the field's own
    let plan = Plan::new(&waves::sea_state(16.0, [0.0, 0.0], 0.0));
    let g = SeaField::new(&plan).grid(50.0);
    let still = Shore { signed_m: -10.0, beach: 0.0 };
    for how in [sea::Inverse::FirstOrder, sea::Inverse::Steps(4)] {
        assert_eq!(g.sample_with(-2000.0, -4200.0, still, how), sea::Sample::default());
    }
}

#[test]
fn the_exact_height_costs_a_few_reads_more() {
    // the cost per boat (eo-player `float_pose_with`: six points, each read on two grids)
    for (name, st) in [("afternoon westerly", waves::sea_state(16.0, [0.0, 0.0], 0.0)), ("storm", waves::sea_state(15.0, [11.5, 4.2], 4.0))] {
        let plan = Plan::new(&st);
        let field = SeaField::from_spectrum(&plan, &waves::build(&plan, &waves::gaussians()), sea::Places::with(&plan, None, None));
        let g = field.grid(50.0);
        let mut ns = vec![];
        for how in [sea::Inverse::FirstOrder, sea::Inverse::Steps(sea::INVERSE_STEPS)] {
            let n = 120_000;
            let t0 = std::time::Instant::now();
            let mut acc = 0.0;
            for i in 0..n {
                acc += g.sample_with(-2000.0 + (i % 997) as f64 * 1.37, -4200.0 + (i / 997) as f64 * 0.91, OPEN, how).height;
            }
            ns.push(t0.elapsed().as_secs_f64() * 1e9 / n as f64);
            assert!(acc.is_finite());
        }
        println!("{name}: a point read {:.0} ns first order, {:.0} ns exact ({:.1} x); a boat (6 points x 2 grids) {:.1} us against {:.1} us", ns[0], ns[1], ns[1] / ns[0], 12.0 * ns[1] / 1e3, 12.0 * ns[0] / 1e3);
    }
}
