//! Without a device: the switch, the text with and without it, the plane's boxes, and the drawn
//! street of the real city against wall feet measured in saved frames.
use super::*;
use crate::ambient_bake::{PlaneMap, f16_bits, f16_value};
use crate::look::{self, ShaderFeatures, with_shader_features};

#[test]
fn drawn_ground_is_off_until_named() {
    let [on, off] = SWITCHES.map(str::to_owned);
    assert!(accepts(&on) && accepts(&off));
    assert!(!launched_in(&["--play".into()]));
    assert!(launched_in(&[off.clone(), on.clone()]) && !launched_in(&[on, off]));
}

#[test]
fn drawn_ground_readers_take_the_ground_here_and_the_volume_keeps_the_survey() {
    let src = "let g = amb_plane(world.xz + n.xz * 0.45).z;\nlet pl = amb_plane(p.xz);\nlet h = p.y - pl.z;\nfn amb_plane(xz: vec2f) -> vec4f {\n";
    assert!(matches!(readers(src.into()), std::borrow::Cow::Borrowed(s) if s == src), "off, the text itself");
    with_on(true, || {
        let out = readers(src.into());
        assert_eq!(out, src.replace("amb_plane(world.xz + n.xz * 0.45).z", "amb_ground_here(world.xz + n.xz * 0.45)"));
        assert_eq!(readers("max(amb_plane(f(a.xz)).z, 0.0)".into()), "max(amb_ground_here(f(a.xz)), 0.0)");
    });
}

/// Off, ambient.wgsl and the city's texts are what they were. On, `amb_plane` reads the same
/// texel centres in the upper half, and every `.z` reader of the city and the props reads the
/// lower one.
#[test]
fn drawn_ground_texts_compose_and_validate() {
    let amb = || crate::ambient::wgsl(crate::ambient::ShaderLevels::Full);
    let off = amb();
    assert!(!off.contains("amb_ground_here"));
    let on = with_on(true, amb);
    assert!(on.contains("/ vec2<f32>(n, n * 2.0);") && on.contains("fn amb_ground_here("));
    let old = "let uv = clamp(t, vec2<f32>(0.5), vec2<f32>(n - 0.5)) / n;";
    assert!(off.contains(old) && on.starts_with(off.split_once(old).unwrap().0), "all before amb_plane is the same");
    // in texels of the taller texture the upper half's samples are where they were
    let n = 2304.0f32;
    for t in [0.5f32, 17.25, 1000.0, 2303.5] {
        assert_eq!((t / (n * 2.0)) * (n * 2.0), (t / n) * n);
    }
    let play = ShaderFeatures { rt_gi: true, rt_reflect: true, rt_shadows: true, structures: true, tunnels: true, weather_fx: true, ..ShaderFeatures::ALL };
    with_shader_features(play, || {
        let sources = || [("city", look::city_shader_source()), ("props", crate::props::prop_draw_source())];
        let off = sources();
        with_on(true, || {
            for ((name, on), (_, off)) in sources().into_iter().zip(off) {
                assert_ne!(on, off, "{name}");
                assert!(on.contains("amb_ground_here(") && !on.match_indices("amb_plane(").any(|(at, _)| {
                    let line = on[at..].lines().next().unwrap_or("");
                    line.contains(").z") && !line.starts_with("amb_plane(xz: vec2")
                }), "{name}: a reader of the survey is left");
                crate::cache_visibility_test::validate(&on);
            }
        });
    });
}

#[test]
fn drawn_ground_boxes_land_on_the_tile_and_hold_the_difference() {
    let map = PlaneMap { min: [-10752.0, -8192.0], w: 2304, h: 2304 };
    let survey = vec![10.0f32; map.w * map.h];
    let mut heights = [f32::NAN; CELLS * CELLS];
    heights[CELLS + 2] = 10.515;
    let ([x, z], [w, h], bytes) = crate::ambient::drawn_box(map, &survey, (14, -8), &heights, true).unwrap();
    assert_eq!([x, z, w, h], [(14 * 128 + 10752) / 8, (8192 - 8 * 128) / 8, 16, 16]);
    let at = |i: usize, c: usize| f16_value(u16::from_le_bytes([bytes[8 * i + 2 * c], bytes[8 * i + 2 * c + 1]]));
    assert_eq!((at(0, 0), at(0, 1)), (10.0, 0.0), "no paving: the survey");
    assert!((at(CELLS + 2, 0) + at(CELLS + 2, 1) - 10.515).abs() < 0.001, "to a millimetre");
    let zeros = crate::ambient::drawn_box(map, &survey, (14, -8), &heights, false).unwrap().2;
    assert_eq!(at(CELLS + 2, 0), 10.0);
    assert!(zeros.chunks(8).all(|t| t[2..4] == [0, 0]), "the toggle at 0 writes no difference");
    assert!(crate::ambient::drawn_box(map, &survey, (1000, 0), &heights, true).is_none());
}

#[test]
fn drawn_ground_takes_the_highest_paving_and_fills_from_next_door() {
    // paving west of x = 40, a kerb higher west of x = 16, a deck 30 m up
    let paved = |x: f64, _z: f64| if x < 16.0 { vec![0.5, 0.65, 30.0] } else if x < 40.0 { vec![0.5, 30.0] } else { vec![] };
    let got = heights((0, 0), |_, _| 0.0, paved, |_, _| -0.25);
    assert_eq!((got[0], got[2], got[4]), (0.65, 0.5, 0.5), "the highest ground, the deck at 30 m left out");
    assert_eq!(got[6], 0.5, "two cells past the paving: the nearest's");
    assert_eq!(got[7], -0.25, "farther: the open ground");
    // on a slope the filled cells keep their own survey under them
    let slope = heights((0, 0), |x, _| 0.1 * x, |x, z| if x < 40.0 { vec![0.1 * x + 0.5] } else { let _ = z; vec![] }, |x, _| 0.1 * x);
    assert!((slope[6] - (0.1 * 52.0 + 0.5)).abs() < 1e-4, "{}", slope[6]);
}

/// Wall feet in saved frames: x, z and the drawn pavement's height there (read from the depth).
const FEET: [(&str, f64, f64, f64); 30] = [
    ("market", 1807.88, -971.70, 7.198), ("market", 1810.91, -973.22, 7.198), ("market", 1822.82, -968.90, 7.198),
    ("market", 1823.36, -969.65, 7.198), ("market", 1817.75, -975.29, 7.198), ("market", 1816.25, -978.57, 7.198),
    ("market", 1817.05, -979.02, 7.198), ("market", 1825.20, -971.57, 7.198), ("market", 1820.06, -982.02, 7.198),
    ("market", 1822.50, -979.31, 7.198), ("market", 1827.75, -974.04, 7.198), ("market", 1827.81, -974.03, 7.198),
    ("castro", -1337.30, 2298.18, 66.689), ("castro", -1331.70, 2284.39, 64.604), ("castro", -1331.10, 2284.35, 64.603),
    ("castro", -1330.47, 2305.21, 67.896), ("castro", -1330.37, 2306.91, 68.164),
    ("sunset", -6527.05, 2685.75, 58.696), ("sunset", -6527.00, 2685.86, 58.695), ("sunset", -6526.98, 2685.78, 58.693),
    ("sunset", -6526.94, 2685.79, 58.695), ("sunset", -6527.50, 2680.83, 58.729), ("sunset", -6527.43, 2681.06, 58.726),
    ("sunset", -6527.41, 2681.06, 58.726), ("sunset", -6527.30, 2666.14, 58.966), ("sunset", -6522.17, 2658.52, 59.120),
    ("sunset", -6520.42, 2677.30, 58.890), ("sunset", -6520.02, 2685.67, 58.727), ("sunset", -6520.02, 2686.01, 58.721),
    ("sunset", -6526.99, 2685.80, 58.694),
];

/// The survey's plane misses the drawn pavement by about half a metre at these walls; with the
/// streets' cells it lies on it.
#[test]
fn drawn_ground_plane_meets_the_pavement_at_wall_feet() {
    let paths = eo_data::DataPaths::discover().expect("the city's data");
    let city = eo_data::City::load(&paths).unwrap();
    let elevation = std::sync::Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
    let options = eo_street::StreetOptions::load().unwrap();
    let streets = eo_street::StreetCity::load().unwrap();
    let plan = eo_street::plan::build_plan(&streets, &options);
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let lift = options.open_ground_lift;
    let world = eo_street::StreetWorld::from_plan(options, streets, plan, eo_street::Terrain { grid: elevation.clone(), carpet_lift: lift }, eo_street::BuildingIndex::new(rings));
    let survey = |x: f64, z: f64| elevation.ground(x, z).max(eo_data::SEA_LEVEL_Y);
    let mut tiles = std::collections::HashMap::new();
    let cell = crate::ambient_bake::PLANE_CELL_M;
    // a cell's two values as the texture holds them (cells are world aligned: the plane starts on 256 m)
    let mut texel = |i: i64, j: i64| {
        let n = CELLS as i64;
        let key = (i.div_euclid(n) as i32, j.div_euclid(n) as i32);
        let got = tiles.entry(key).or_insert_with(|| heights(key, survey, |x, z| world.paved_heights(x, z), |x, z| world.open_ground_at(x, z)));
        let ground = f16_value(f16_bits(survey((i as f64 + 0.5) * cell, (j as f64 + 0.5) * cell) as f32));
        let h = got[(j.rem_euclid(n) * n + i.rem_euclid(n)) as usize];
        (ground, if h.is_finite() { f16_value(f16_bits(h - ground)) } else { 0.0 })
    };
    let (mut wrong, mut report) = (vec![], vec![]);
    for place in ["market", "castro", "sunset"] {
        let (mut before, mut after) = (vec![], vec![]);
        for &(_, x, z, y) in FEET.iter().filter(|f| f.0 == place) {
            let (tx, tz) = (x / cell - 0.5, z / cell - 0.5);
            let (i, j) = (tx.floor() as i64, tz.floor() as i64);
            let (fx, fz) = (tx - i as f64, tz - j as f64);
            let (mut old, mut over) = (0.0, 0.0);
            for (di, dj, w) in [(0, 0, (1.0 - fx) * (1.0 - fz)), (1, 0, fx * (1.0 - fz)), (0, 1, (1.0 - fx) * fz), (1, 1, fx * fz)] {
                let (ground, more) = texel(i + di, j + dj);
                old += w * f64::from(ground);
                over += w * f64::from(more);
            }
            before.push((y - old).abs());
            after.push((y - old - over).abs());
        }
        let shares = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            (v[v.len() / 2], v[(v.len() * 95 / 100).min(v.len() - 1)])
        };
        let (b, a) = (shares(&mut before), shares(&mut after));
        println!("{place}: {} wall feet, |pavement - ground here| median / 95 %: survey {:.3} / {:.3} m, drawn {:.3} / {:.3} m", before.len(), b.0, b.1, a.0, a.1);
        // (a stepped street keeps what 8 m cells cannot hold)
        report.push(format!("{place}: survey {:.3} / {:.3} m, drawn {:.3} / {:.3} m", b.0, b.1, a.0, a.1));
        if !(b.0 > 0.3 && a.0 < if place == "castro" { 0.6 } else { 0.2 }) {
            wrong.push(format!("{place}: survey {:.3} / {:.3} m, drawn {:.3} / {:.3} m (median / 95 %)", b.0, b.1, a.0, a.1));
        }
    }
    // (the numbers go to the file cargo_agent keeps when this is set; else they show on failure)
    let _ = std::fs::write(std::env::temp_dir().join("eo-drawn-ground-feet.txt"), report.join("\n"));
    assert!(wrong.is_empty(), "{wrong:?} of {report:?}");
}
