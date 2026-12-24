//! `--one-foot-dirt` and `--runs-from-sills` without a graphics card: both texts in every class of
//! the city, and the shader's own functions run on the CPU (wgsl_cpu.rs) against the photographs
//! and against the word a tile's worker writes.

use super::*;
use crate::look::{self, ShaderFeatures};
use crate::sill_runs;
use crate::wgsl_cpu::{Shader, V};
use wgpu::naga;

/// Every class's text with the two switches as given.
fn city(f: ShaderFeatures, foot: bool, runs: bool) -> Vec<(String, String)> {
    use crate::pbr_pipeline as p;
    FORCED.with(|s| s.set(Some(foot)));
    sill_runs::FORCED.with(|s| s.set(Some(runs)));
    crate::indoor_finish::FORCED.with(|s| s.set(Some(true))); // as in play: a room's walls take no foot of dirt
    let built = p::with_mask(p::BIT_AGE_MODEL | p::BIT_DECALS_BY_CAUSE | p::BIT_TRIM_SHEETS, || {
        look::with_shader_features(f, || {
            let mut all: Vec<(String, String)> = [look::CITY_GENERAL, look::CITY_STREET, look::CITY_LANDMARK, look::CITY_SPECIAL, look::CITY_GLASS]
                .into_iter()
                .map(|class| (format!("class {class}"), look::city_shader_source_class(class)))
                .collect();
            all.push(("blend".into(), look::city_shader_source_blend()));
            all.push(("probe".into(), look::city_shader_source_probe()));
            all.push(("far".into(), look::city_shader_source_far()));
            all
        })
    });
    FORCED.with(|s| s.set(None));
    sill_runs::FORCED.with(|s| s.set(None));
    crate::indoor_finish::FORCED.with(|s| s.set(None));
    built
}

/// The features whose text the two switches change.
fn play() -> ShaderFeatures {
    ShaderFeatures {
        interior_volumes: true,
        procedural_aa: true,
        facade_weather: true,
        facade_patina: true,
        street: look::STREETSCAPE_LOOK,
        aaa_buildings: look::AAA_ALL,
        ..ShaderFeatures::ALL
    }
}

fn plain() -> ShaderFeatures {
    ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE }
}

fn module(name: &str, src: &str) -> naga::Module {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    m
}

#[test]
fn one_foot_dirt_follows_the_last_switch() {
    assert!(!requested(std::iter::empty::<&str>()));
    assert!(requested(["--no-one-foot-dirt", "--one-foot-dirt"].into_iter()));
    assert!(!requested(["--one-foot-dirt", "--no-one-foot-dirt"].into_iter()));
}

#[test]
fn the_city_builds_with_one_foot_dirt_and_runs_from_sills() {
    // the runs at the rhythm of the storeys, one text of each of the four places
    const STOREY_RUNS: [&str; 4] = ["if (drip_r > 0.18 && drip_band > 0.02) {", "sill_drop * wall_mask", "let sp_u = 3.25;", "exp(-below_s / 0.88)"];
    // the condition of each effect that has to give way: the decals' plinth, the rising grime, the salt,
    // the facade's splash zone, the street's seam
    const GIVE_WAY: [&str; 5] = [
        "dc_ly < 1.65",
        "cls != FA_AGE_ROOF && cc0_wall_hit && upright > 0.5 && !fa_gl_indoor",
        "(cls == FA_AGE_RENDER || cls == FA_AGE_MASONRY) && d.coastal > 0.5",
        "ly < 3.0 && ly > -0.10",
        "!fc_on && !sgn_on && abs(n.y) < 0.45 && frame.copy_step.z < 0.5",
    ];
    for (f, foot, runs) in [(play(), false, false), (play(), true, false), (play(), false, true), (play(), true, true), (plain(), true, true)] {
        let built = city(f, foot, runs);
        let general = &built[0].1;
        let has = |s: &str| general.matches(s).count();
        let case = format!("foot {foot}, runs {runs}, patina {}", f.facade_patina);
        for (name, src) in &built {
            for own in ["foot_own", "foot_at", "foot_here", "foot_measured", "foot_over", "foot_of(", "foot_loss", "foot_dirt"] {
                assert!(foot || !src.contains(own), "{case}, {name}: {own} without the switch");
            }
            module(&format!("{case}, {name}"), src);
        }
        assert!(!built[7].1.contains("foot_dirt("), "{case}: the far city keeps its own");
        if foot {
            assert_eq!((has("fn foot_dirt("), has("foot_dirt(&color"), has("foot_own = kit_object")), (1, 1, 1), "{case}");
            // what it stands in for gives way, each wherever today's text has it, and a room's walls take none
            let today = city(f, false, runs).swap_remove(0).1;
            for effect in GIVE_WAY {
                let (was, gives) = (today.matches(&format!("{effect}) {{")).count(), has(&format!("{effect} && !foot_own) {{")));
                assert_eq!((gives, has(&format!("{effect}) {{"))), (was, 0), "{case}: {effect}");
                assert!(was == 1 || !f.facade_patina, "{case}: {effect} stands {was} times in today's text");
            }
            assert_eq!(has("wall_mask * foot_here;"), 2, "{case}: the age model's splash and moss");
            assert_eq!(has("w.flags = w.flags & ~24u;"), 1, "{case}: the weathering graph's soot and soil");
            assert_eq!(has("foot_at.y = select(foot_at.y, 0.0, ivf_indoors);"), 1, "{case}");
        }
        for text in STOREY_RUNS {
            if f.facade_patina || runs {
                assert_eq!(has(text), usize::from(!runs), "{case}: {text}");
            }
        }
        // the runs under the recorded sills stay
        assert!(has("fn fw_apply(") == 1, "{case}");
    }
}

/// With both switches the walls that carry no pavement line (Blender buildings and their skirts,
/// landmarks, kerbs, the street's own walls) lose their contact shades and keep a third of the silt;
/// either switch alone leaves all of that as it was. The far city (the eighth text) keeps its own, as
/// it does for the line itself.
#[test]
fn the_other_feet_follow_the_drawn_ground_only_with_both_switches() {
    const SHADES: [&str; 5] = [
        "let contact_s = 1.0 - smoothstep(0.0, 0.45, h_w);",
        "let foot_tight = ",
        "let foot_ao = ",
        "let crevice_b = ",
        "s.ao = s.ao * (1.0 - 0.46 * tight_ao - 0.18 * splash);",
    ];
    let texts = |foot: bool, ground: bool| crate::drawn_ground::with_on(ground, || city(play(), foot, false));
    for (foot, ground) in [(false, false), (true, false), (false, true), (true, true)] {
        let built = texts(foot, ground);
        let both = foot && ground;
        for (name, src) in &built {
            assert!(both && *name != built[7].0 || !src.contains("FOOT_GROUND_K"), "foot {foot}, ground {ground}, {name}");
            module(&format!("foot {foot}, ground {ground}, {name}"), src);
        }
        for shade in SHADES {
            let has: usize = built[..7].iter().map(|(_, src)| src.matches(shade).count()).sum();
            assert_eq!(has == 0, both, "foot {foot}, ground {ground}: {shade} stands {has} times");
        }
        if both {
            let uses: usize = built[0].1.matches("FOOT_GROUND_K").count();
            assert!(uses >= 6, "{uses}");
        }
    }
}

/// The finishes that were measured, by the numbers the material table gives them.
#[test]
fn only_measured_finishes_take_the_one_foot_of_dirt() {
    let (name, src) = city(plain(), true, false).swap_remove(0);
    let s = Shader::new(module(&name, &src));
    let mut took: Vec<String> = crate::facade::detail_finishes()
        .into_iter()
        .map(|(name, _)| name)
        .filter(|name| s.call("foot_measured", vec![V::U(crate::facade::material_flags(name, false, false))]) == Some(V::B(true)))
        .collect();
    took.sort();
    let kept = ["limestone-ashlar", "painted-steel", "painted-steel-light", "painted-steel-mid"];
    let all: Vec<String> = crate::facade::detail_finishes().into_iter().map(|(name, _)| name).collect();
    assert!(kept.iter().all(|k| all.iter().any(|n| n == k)), "{all:?}");
    assert_eq!(took, all.into_iter().filter(|n| !kept.contains(&n.as_str())).collect::<Vec<_>>());
    for other in ["glazed-tile", "corrugated-metal", "clay-barrel-tile"] {
        assert_eq!(s.call("foot_measured", vec![V::U(crate::facade::material_flags(other, false, false))]), Some(V::B(false)), "{other}");
    }
}

/// The word a tile's worker writes, read by the shader's own `foot_over`, on fronts that look
/// every way, on a slope, over boxes of a row house and of a block.
#[test]
fn the_shader_reads_the_pavement_line_the_worker_wrote() {
    let (name, src) = city(plain(), true, false).swap_remove(0);
    let s = Shader::new(module(&name, &src));
    let floor = 40.14f32;
    let mut worst = 0.0f64;
    for step in 0..24 {
        let turn = f64::from(step) * 0.2618 + 0.013;
        let (n, t) = ([turn.cos(), turn.sin()], [-turn.sin(), turn.cos()]);
        for (half_width, half_depth) in [(3.7, 7.2), (14.0, 22.0)] {
            let centre = [-6660.6, 4000.5];
            let corner = |a: f64, b: f64| [centre[0] + t[0] * a + n[0] * b, centre[1] + t[1] * a + n[1] * b];
            let ring = [corner(-half_width, -half_depth), corner(half_width, -half_depth), corner(half_width, half_depth), corner(-half_width, half_depth)];
            let bound = |k: usize, f: fn(f64, f64) -> f64, from: f64| ring.iter().map(|p| p[k]).fold(from, f) as f32;
            let (min, max) = ([bound(0, f64::min, f64::MAX), 39.0, bound(1, f64::min, f64::MAX)], [bound(0, f64::max, f64::MIN), 48.0, bound(1, f64::max, f64::MIN)]);
            let slope = 0.11 * (turn * 3.0).sin();
            let line = PavementLine { at: ring[3], y: f64::from(floor) - 0.31, slope, n, worst: 0.01 };
            let word = line.word(min, max, floor);
            assert_ne!(word, 0, "a line at turn {turn:.2}");
            let read = |p: [f64; 2], y: f64| {
                let v = |a: [f32; 3]| V::vec(&a);
                let r = s.call("foot_over", vec![V::U(word), v(min), v(max), V::F(floor), v([p[0] as f32, y as f32, p[1] as f32])]).unwrap().floats();
                [f64::from(r[0]), f64::from(r[1])]
            };
            for along in [-1.0, -0.4, 0.3, 1.0] {
                let p = corner(along * half_width, half_depth);
                let [h, counts] = read(p, line.height(p[0], p[1]) + 0.1);
                worst = worst.max((h - 0.1).abs());
                assert_eq!(counts, 1.0, "the front's own wall counts");
                // the walls well behind the front stand on other ground
                assert_eq!(read(corner(along * half_width, half_depth - 6.5), 40.0)[1], 0.0);
            }
        }
    }
    println!("the shader's pavement line lies within {:.1} mm of the worker's", worst * 1e3);
    assert!(worst < 0.012, "{worst}");
    assert_eq!(s.call("foot_over", vec![V::U(0), V::vec(&[0.0; 3]), V::vec(&[1.0; 3]), V::F(0.0), V::vec(&[0.0; 3])]).unwrap().floats(), [0.0, 0.0], "no line, no dirt");
}

/// What the film leaves of a pale stucco's light, over the walls of a street, against the medians
/// of the five photographed stucco walls with visible dirt (read to 0.15 at best).
#[test]
fn the_foot_of_dirt_is_the_photographed_one() {
    const PHOTOGRAPHED: [(f32, f32); 6] = [(0.015, 0.63), (0.05, 0.82), (0.10, 0.86), (0.20, 0.91), (0.30, 0.94), (0.40, 0.96)];
    let (name, src) = city(plain(), true, false).swap_remove(0);
    let s = Shader::new(module(&name, &src));
    let start = s.mark();
    // the light left of `paint` at `h`, on the building of this seed and wear
    let left = |paint: [f32; 3], h: f32, seed: f32, wear: f32, along: f32| {
        s.store(&s.global("foot_at"), V::vec(&[h, 1.0]));
        let mut d = s.zeros("FaD");
        let V::L(l) = &mut d else { unreachable!() };
        l[s.member("FaD", "seed")] = V::F(seed);
        l[s.member("FaD", "wear")] = V::F(wear);
        let (color, rough) = (s.alloc(V::vec(&paint)), s.alloc(V::F(0.8)));
        s.call("foot_dirt", vec![color.clone(), rough, V::F(along), d, V::F(1.0), V::F(0.002)]);
        let luma = |c: &[f32]| c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
        let out = luma(&s.load(&color).floats()) / luma(&paint);
        s.forget(start);
        out
    };
    let mean = |paint: [f32; 3], h: f32| {
        let n = 400;
        (0..n).map(|k| left(paint, h, k as f32, 0.54 + 0.24 * ((k * 37 % n) as f32 / n as f32), k as f32 * 1.37)).sum::<f32>() / n as f32
    };
    for (h, photo) in PHOTOGRAPHED {
        let drawn = mean([0.52, 0.49, 0.44], h);
        println!("{:>4.1} cm: photographed {photo:.2}, drawn {drawn:.2}", h * 100.0);
        assert!((drawn - photo).abs() < 0.08, "at {h} m: {drawn} for {photo}");
    }
    // brick and concrete: with the clean quarter of the walls counted in, the middle half of the
    // photographed ones holds it (FINDINGS: 25th to 75th percentile of six walls each)
    const BRICK: [(f32, f32, f32); 4] = [(0.015, 0.64, 1.11), (0.05, 0.79, 1.13), (0.10, 0.83, 1.00), (0.20, 0.85, 1.07)];
    const CONCRETE: [(f32, f32, f32); 4] = [(0.015, 0.65, 1.05), (0.05, 0.64, 1.11), (0.10, 0.71, 1.01), (0.20, 0.79, 0.98)];
    for (name, paint, rows) in [("brick", [0.27, 0.14, 0.09], BRICK), ("concrete", [0.36, 0.35, 0.32], CONCRETE)] {
        for (h, lo, hi) in rows {
            let drawn = 0.25 + 0.75 * mean(paint, h);
            println!("{name} {:>4.1} cm: photographed {lo:.2} to {hi:.2}, drawn {drawn:.2}", h * 100.0);
            assert!((lo..=hi).contains(&drawn), "{name} at {h} m: {drawn}");
        }
    }
    // one wall in four is clean, the halfway height goes from 4 to 17 cm, and dust shows light on
    // a dark paint (1.45 on the photographed dark red wall)
    assert_eq!(left([0.5; 3], 0.0, 3.0, 0.50, 1.0), 1.0);
    let halves: Vec<f32> = (0..200).map(|k| s.call("foot_of", vec![V::F(k as f32), V::F(0.7)]).unwrap().floats()[1]).collect();
    let (lo, hi) = halves.iter().fold((1.0f32, 0.0f32), |a, h| (a.0.min(*h), a.1.max(*h)));
    assert!((0.04..0.045).contains(&lo) && (0.165..=0.17).contains(&hi), "{lo} to {hi}");
    let dark = mean([0.09, 0.03, 0.025], 0.015);
    println!("on dark red: {dark:.2}");
    assert!((1.25..=1.75).contains(&dark), "{dark}");
}

/// The camera's cull selects a kit building's near rung with its own indices, whatever its
/// `far_first_index` holds.
#[test]
fn no_cull_draws_a_kit_building_from_its_pavement_line() {
    let s = Shader::new(module("the city's cull", &crate::city_cull_source(false, false)));
    let start = s.mark();
    for level in 0..3u32 {
        let mut group = s.zeros("Group");
        let V::L(g) = &mut group else { unreachable!() };
        g[s.member("Group", "level")] = V::U(level);
        s.store(&s.global("groups"), V::L(vec![group]));
        for role in 4..7u32 {
            let select = |word: u32| {
                let mut o = s.zeros("Object");
                let V::L(m) = &mut o else { unreachable!() };
                for (field, v) in [("kind", 5), ("lod_role", role), ("first_index", 1200), ("index_count", 90), ("far_first_index", word)] {
                    m[s.member("Object", field)] = V::U(v);
                }
                s.call("lod_select", vec![V::U(0), o]).unwrap()
            };
            let plain = select(0);
            assert_eq!(plain, V::L(vec![V::U(u32::from(level == role - 4)), V::U(1200), V::U(90)]));
            for word in [1, 2, 0x8000_0000, 0xffff_ffff] {
                assert_eq!(select(word), plain, "role {role}, level {level}, word {word:#x}");
            }
        }
        s.forget(start);
    }
}

#[test]
fn a_step_and_a_steep_street_have_no_line() {
    use eo_street::grounding::FrontEdge;
    let front = FrontEdge { start: [10.0, 20.0], u: [0.0, -1.0], n: [1.0, 0.0], length: 7.6 };
    let at = |heights: &dyn Fn(f64) -> f64| {
        let probes: Vec<([f64; 2], f64)> = (0..9).map(|k| f64::from(k) * 0.95).map(|s| ([10.35, 20.0 - s], heights(s))).collect();
        PavementLine::through(&front, &probes).unwrap()
    };
    let even = at(&|s| 40.0 + 0.05 * s);
    assert!(even.even() && (even.height(10.0, 15.0) - 40.25).abs() < 1e-9, "{even:?}");
    // one probe on a planter's edge does not tilt it, but the front is not even
    let odd = at(&|s| 40.0 + 0.05 * s + if (s - 3.8).abs() < 0.1 { 0.4 } else { 0.0 });
    assert!((odd.slope.abs() - 0.05).abs() < 1e-9 && !odd.even(), "{odd:?}");
    assert!(!at(&|s| 40.0 + 0.16 * (s / 2.0).floor()).even(), "a stair");
    assert!(!at(&|s| 40.0 + 0.15 * s).even(), "a street of 15 %");
    let (min, max) = ([-5.0, 39.0, 12.4], [10.0, 48.0, 20.0]);
    assert_eq!(at(&|s| 40.0 + 0.15 * s).word(min, max, 40.0), 0);
    assert_ne!(even.word(min, max, 40.0), 0);
    assert_eq!(even.word(min, max, 43.0), 0, "a pavement 3 m under the floor is no foot of this wall");
}
