//! The water's lamps as the game has them for one eye, drawn on the CPU:
//! `--ignored --nocapture pose_of`, with `WATER_DRAW` the folder to write to.
use crate::hlod_lights::{FarLamp, far_lamps};
use crate::water_columns::*;

const EYE: [f32; 3] = [2682.1, 9.41, -1408.2];
const AT: [f32; 3] = [3300.0, 18.4, -1900.0];
const FOV: f32 = 24.31;

/// The city's street lamps, the landmarks' own lights and the far shore's.
pub(super) fn scene_lamps() -> Vec<FarLamp> {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_street::city::StreetCity::load().unwrap();
    let grid = eo_data::ElevationGrid::load(&paths).unwrap();
    let segs: Vec<eo_sky::lights::SegmentIn> = city.segments.iter().map(|g| eo_sky::lights::SegmentIn { highway: g.highway.as_str(), width: g.width, sidewalk_left: g.sidewalk_left.or(g.sidewalk_w).unwrap_or(0.0), sidewalk_right: g.sidewalk_right.or(g.sidewalk_w).unwrap_or(0.0), points: &g.points }).collect();
    let mut lamps = eo_sky::lights::place_street_lamps(&segs, |x, z| grid.ground(x, z));
    let streets = lamps.len();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let height = |x: f64, z: f64| grid.sample(x, z);
    let set = eo_landmarks::LandmarkSet::build(&paths.repo_root, &height, &ca).unwrap();
    let mut marks = set.lights.clone();
    marks.extend(eo_landmarks::lights::bay_led_points(eo_landmarks::LandmarksJs::get()));
    lamps.extend(crate::landmarks::sky_lamps(&marks));
    let mut out = far_lamps(&lamps);
    let mean = out[..streets].iter().map(|l| f64::from(l.candela)).sum::<f64>() / streets as f64;
    let marked = out.len();
    for l in &mut out[streets..marked] {
        l.pad = ALL_ROUND;
    }
    let t = eo_farshore::load_or_bake(&paths.repo_root, Some(&paths.repo_root.join("native/cache"))).unwrap().expect("no far terrain");
    let far = crate::far_shore_lights::generate(&t, eo_data::groundscale::scale(), eo_data::groundscale::height_scale());
    out.extend(far.into_iter().map(|l| FarLamp { candela: (f64::from(l.candela) * mean) as f32, ..l }));
    eprintln!("pose: {streets} street lamps (mean {mean:.0}), {} of landmarks, {} in all", marked - streets, out.len());
    out
}

/// The pixel's ray: bearing (x east, z south) and depression (rad).
pub(super) fn ray(px: f32, py: f32) -> ([f32; 2], f32) {
    let f = [AT[0] - EYE[0], AT[1] - EYE[1], AT[2] - EYE[2]];
    let n = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    let f = f.map(|c| c / n);
    let h = f[0].hypot(f[2]);
    let right = [-f[2] / h, 0.0, f[0] / h];
    let up = [-f[0] * f[1] / h, h, -f[2] * f[1] / h];
    let k = 2.0 * (FOV.to_radians() / 2.0).tan() / 536.0;
    let (a, b) = ((px - 640.0) * k, (268.0 - py) * k);
    let d: [f32; 3] = std::array::from_fn(|i| f[i] + right[i] * a + up[i] * b);
    let len = d[0].hypot(d[2]);
    ([d[0] / len, d[2] / len], (-d[1]).atan2(len))
}

#[test]
#[ignore = "loads the city"]
fn pose_of_the_bridge_names_what_each_bar_is() {
    let lamps = scene_lamps();
    let sea = eo_landmarks::LandmarksJs::get().sea_level_y as f32;
    let he = EYE[1] - sea;
    let lists = build(&lamps, EYE, sea, None);
    let step = std::f32::consts::TAU / WEDGES as f32;
    for bx in [23.0f32, 70.0, 125.0, 177.0, 220.0, 270.0] {
        for py in [360.0f32, 450.0] {
            let (dir, dep) = ray(bx, py);
            let x = he / dep.tan();
            let w = (dir[1].atan2(dir[0]).rem_euclid(std::f32::consts::TAU) / step) as usize % WEDGES;
            let n = lists.records[w].pos[1] as usize;
            eprintln!("bar x {bx} row {py}: {x:.0} m out, bearing {:.1} deg, {n} records", dir[1].atan2(dir[0]).to_degrees());
            for k in 0..n {
                let l = lists.records[WEDGES + w * SLOTS + k];
                let to = [l.pos[0] - EYE[0], l.pos[2] - EYE[2]];
                let d = to[0].hypot(to[1]);
                let off = (dir[0] * to[1] - dir[1] * to[0]).atan2(dir[0] * to[0] + dir[1] * to[1]);
                if l.pad < 0.0 || off.abs() < 0.02 {
                    eprintln!("   {} d {d:.0} m, {:.1} m up, off {:.2} deg, cd {:.0}, pad {:.3}, at ({:.0}, {:.0})", if l.pad < 0.0 { "sum " } else { "lamp" }, l.pos[1] - sea, off.to_degrees(), l.candela * l.color[0], l.pad, l.pos[0], l.pos[2]);
                }
            }
        }
    }
}

/// water.wgsl `w_lamp_light` at a point `x` m out on the bearing `dir`, with the
/// drawn slope `s_d`, reading the records `slots` a wedge (the game's
/// `W_SLOTS`; another stride reads other wedges' records).
fn shader_light(records: &[FarLamp], slots: usize, he: f32, dir: [f32; 2], x: f32, s_d: [f32; 2], var_u: f32, mss: f32, pix: f32) -> [f32; 3] {
    let smooth = |a: f32, b: f32, t: f32| {
        let t = ((t - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let at = |i: usize| records.get(i).copied().unwrap_or(FarLamp { pos: [0.0; 3], candela: 0.0, color: [0.0; 3], pad: 0.0 });
    let p = [dir[0] * x, dir[1] * x];
    let l = x.hypot(he);
    let v = [-p[0] / l, he / l, -p[1] / l];
    let nv = v[1].max(1e-4);
    let step = std::f32::consts::TAU / WEDGES as f32;
    let turns = dir[1].atan2(dir[0]).rem_euclid(std::f32::consts::TAU) / step;
    let wedge = turns as usize % WEDGES;
    let mut out = [0.0f32; 3];
    let mut add = |k: f32, c: [f32; 3]| (0..3).for_each(|i| out[i] += k * c[i]);
    let count = (at(wedge).pos[1] as usize).min(slots);
    for k in 0..count {
        let r = at(WEDGES + wedge * slots + k);
        if r.pad < 0.0 {
            continue;
        }
        let to = [r.pos[0] - EYE[0], r.pos[2] - EYE[2]];
        let off = (p[0] * to[1] - p[1] * to[0]).atan2(p[0] * to[0] + p[1] * to[1]).abs();
        if !(off < r.pad) {
            continue;
        }
        let to_l = [to[0] - p[0], r.pos[1] + 0.55, to[1] - p[1]];
        let ly = to_l[1] / (to_l[0] * to_l[0] + to_l[1] * to_l[1] + to_l[2] * to_l[2]).sqrt();
        let va = lamp_var(var_u, v[1] + ly, to_l[0].hypot(to_l[2]) / to[0].hypot(to[1]).max(1.0), pix);
        add(glint(v, nv, s_d, va, dir, mss, to_l, r.candela) * (1.0 - smooth(0.7 * r.pad, r.pad, off)), r.color);
    }
    let f = (turns - wedge as f32 - 0.5).clamp(-0.5, 0.5);
    let next = (wedge + if f > 0.0 { 1 } else { WEDGES - 1 }) % WEDGES;
    for (j, share) in [(wedge, 1.0 - f.abs()), (next, f.abs())] {
        let head = at(j);
        let count = (head.pos[1] as usize).min(slots);
        for k in count - (head.pos[2] as usize).min(count)..count {
            let r = at(WEDGES + j * slots + k);
            let mid = (r.pos[0] - EYE[0]).hypot(r.pos[2] - EYE[2]);
            let s_a = s_d[0] * dir[0] + s_d[1] * dir[1];
            add(share * sum_light(x, he.atan2(x), v, nv, s_a, var_u, mss, (r.pos[1] + 0.55).max(0.5), mid, -r.pad - 1.0, r.candela, step), r.color);
        }
    }
    out
}

/// The drawn waves: sines 0.3 to 12 m long; (slope, the variance not drawn).
fn waves(p: [f32; 2], foot: f32, mss: f32) -> ([f32; 2], f32) {
    let (mut s, mut drawn) = ([0.0f32; 2], 0.0f32);
    for k in 0..24u32 {
        let len = 0.3 * 1.18f32.powi(k as i32);
        let turn = 0.35 + 1.9 * ((k as f32 * 0.618_034).fract() - 0.5);
        let q = std::f32::consts::TAU / len;
        let keep = ((len / foot - 1.0) / 2.0).clamp(0.0, 1.0);
        let c = (q * (p[0] * turn.cos() + p[1] * turn.sin()) + k as f32 * 2.4).cos() * 0.018 * keep;
        s = [s[0] + c * turn.cos(), s[1] + c * turn.sin()];
        drawn += 0.5 * 0.018 * 0.018 * keep * keep;
    }
    (s, (0.5 * (mss - drawn)).max(2e-4))
}

#[test]
#[ignore = "writes pictures"]
fn pose_of_the_bridge_drawn() {
    let dir_out = std::env::var("WATER_DRAW").expect("WATER_DRAW: the folder to write to");
    let lamps = scene_lamps();
    let sea = eo_landmarks::LandmarksJs::get().sea_level_y as f32;
    let he = EYE[1] - sea;
    let lists = build(&lamps, EYE, sea, None);
    // the evening's wind, 2.4 m/s (Cox and Munk's total slope)
    let mss = 0.003 + 0.00512 * 2.4;
    let pix = 2.0 * (FOV.to_radians() / 2.0).tan() / 536.0;
    for (name, slots) in [("w32-cpu-old", 20usize), ("w32-cpu", SLOTS)] {
        let mut img = vec![[0f32; 3]; 1280 * 536];
        for y in 0..536 {
            for x in 0..1280 {
                let (dir, dep) = ray(x as f32 + 0.5, y as f32 + 0.5);
                if dep <= 0.0005 {
                    continue;
                }
                let dist = he / dep.tan();
                let (s, var_u) = waves([EYE[0] + dir[0] * dist, EYE[2] + dir[1] * dist], dist * pix / dep, mss);
                img[y * 1280 + x] = shader_light(&lists.records, slots, he, dir, dist, s, var_u, mss, pix);
            }
        }
        let mut lum: Vec<f32> = img.iter().map(|c| (c[0] + c[1] + c[2]) / 3.0).filter(|&v| v > 0.0).collect();
        lum.sort_by(f32::total_cmp);
        let white = lum.get(lum.len() * 995 / 1000).copied().unwrap_or(1.0).max(1e-20);
        let mut out = b"P6\n1280 536\n255\n".to_vec();
        for (i, c) in img.iter().enumerate() {
            let (dir, dep) = ray((i % 1280) as f32 + 0.5, (i / 1280) as f32 + 0.5);
            let _ = dir;
            let sky = if dep <= 0.0005 { [60u8, 66, 90] } else { [14, 16, 24] };
            for k in 0..3 {
                let v = if dep <= 0.0005 { 0.0 } else { (c[k] / white).min(1.0).powf(0.45) * 235.0 };
                out.push((f32::from(sky[k]) + v).min(255.0) as u8);
            }
        }
        std::fs::write(format!("{dir_out}/{name}.ppm"), out).unwrap();
    }
    // the light under the far shore (screen x 700 to 1280) by the lists against every lamp on its own
    let (mut a, mut b) = (0.0f64, 0.0f64);
    for j in 0..24 {
        let y = 290.0 + 10.0 * j as f32;
        for i in 0..24 {
            let x = 700.0 + 24.0 * i as f32 + 0.37 * j as f32;
            let (dir, dep) = ray(x, y);
            let dist = he / dep.tan();
            let p = [dir[0] * dist, dir[1] * dist];
            let l = dist.hypot(he);
            let v = [-p[0] / l, he / l, -p[1] / l];
            let (var_u, nv) = (0.5 * mss, v[1].max(1e-4));
            // the pixel's ground area
            let area = f64::from(dist * he / dep.sin().powi(2));
            a += shader_light(&lists.records, SLOTS, he, dir, dist, [0.0; 2], var_u, mss, 0.0).iter().map(|&c| f64::from(c)).sum::<f64>() * area;
            for o in &lamps {
                let to_l = [o.pos[0] - EYE[0] - p[0], o.pos[1] - sea, o.pos[2] - EYE[2] - p[1]];
                let h = o.pos[1] - sea;
                if h < 0.5 {
                    continue;
                }
                let d = (o.pos[0] - EYE[0]).hypot(o.pos[2] - EYE[2]);
                let cos = (he + h) / d.hypot(he + h);
                let lantern = 0.1 + 0.9 * ((cos - 0.03) / 0.31).clamp(0.0, 1.0).powi(2) * (3.0 - 2.0 * ((cos - 0.03) / 0.31).clamp(0.0, 1.0));
                let whole = o.pad == ALL_ROUND || o.pad == crate::far_shore_lights::MARK;
                let high = ((h - 12.0) / 8.0).clamp(0.0, 1.0);
                let toward = if whole { 1.0 } else { lantern + (1.0 - lantern) * high * high * (3.0 - 2.0 * high) };
                let g = glint(v, nv, [0.0; 2], [var_u; 2], dir, mss, to_l, o.candela * toward);
                b += o.color.iter().map(|&c| f64::from(g * c)).sum::<f64>() * area;
            }
        }
    }
    eprintln!("pose: under the far shore, lists / every lamp = {:.3}", a / b);
    for y in [286.0f32, 290.0, 296.0, 305.0, 320.0, 345.0, 400.0, 520.0] {
        let (mut a, mut b, mut kept) = (0.0f32, 0.0f32, 0.0f32);
        let mut dist = 0.0;
        for i in 0..40 {
            let (dir, dep) = ray(900.0 + 0.7 * i as f32, y);
            dist = he / dep.tan();
            let p = [dir[0] * dist, dir[1] * dist];
            let l = dist.hypot(he);
            let v = [-p[0] / l, he / l, -p[1] / l];
            let (var_u, nv) = (0.5 * mss, v[1].max(1e-4));
            a += shader_light(&lists.records, SLOTS, he, dir, dist, [0.0; 2], var_u, mss, 0.0)[0];
            for o in &lamps {
                let h = o.pos[1] - sea;
                if h < 0.5 { continue; }
                let to_l = [o.pos[0] - EYE[0] - p[0], h, o.pos[2] - EYE[2] - p[1]];
                let d = (o.pos[0] - EYE[0]).hypot(o.pos[2] - EYE[2]);
                let cos = (he + h) / d.hypot(he + h);
                let t = ((cos - 0.03) / 0.31).clamp(0.0, 1.0);
                let lantern = 0.1 + 0.9 * t * t * (3.0 - 2.0 * t);
                let q = ((h - 12.0) / 8.0).clamp(0.0, 1.0);
                let whole = o.pad == ALL_ROUND || o.pad == crate::far_shore_lights::MARK;
                let toward = if whole { 1.0 } else { lantern + (1.0 - lantern) * q * q * (3.0 - 2.0 * q) };
                b += glint(v, nv, [0.0; 2], [var_u; 2], dir, mss, to_l, o.candela * toward) * o.color[0];
            }
        }
        eprintln!("pose: row {y} ({dist:.0} m): lists {:.3e} every lamp {:.3e}, ratio {:.2}", a / 40.0, b / 40.0, a / b);
    }
}
