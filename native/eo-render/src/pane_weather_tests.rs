use super::*;
use crate::look::{self, ShaderFeatures};
use crate::wgsl_cpu::{Shader, V};
use eo_sky::weather::{Kind, preset};
use wgpu::naga;

#[test]
fn the_switch_is_opt_in_and_the_last_one_wins() {
    let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    assert!(!a(&[]) && a(&["--pane-weather"]) && !a(&["--pane-weather", "--no-pane-weather"]) && a(&["--no-pane-weather", "--pane-weather"]));
}

/// Rain on a wall, l/(m2 h), by how hard it falls, how the wall faces the wind, and how high it stands.
#[test]
fn a_wall_that_faces_the_wind_takes_the_rain() {
    let of = |k: Kind, n: [f64; 2], h: f64| {
        let w = preset(k);
        wall_rain(w.rain_mm_h, w.wind, n, h)
    };
    let (into, away) = ([-1.0, 0.0], [1.0, 0.0]);
    let rain = of(Kind::Rain, into, 5.0);
    assert!((1.0..1.4).contains(&rain), "a steady rain on the windward wall: {rain}");
    assert!(of(Kind::Rain, away, 5.0) < 0.1 * rain, "the lee wall stays nearly dry");
    assert!((1.7..2.0).contains(&(of(Kind::Rain, into, 60.0) / rain)), "a tower's upper floors take more");
    assert_eq!(of(Kind::Rain, into, 1.0), rain, "no less than at 5 m near the ground");
    assert!(of(Kind::Drizzle, into, 5.0) < 0.1 && of(Kind::Storm, into, 5.0) > 6.0 * rain);
}

/// Which rooms fog their glass, K under the room's dew point, on a wet winter day (10 deg C) and a clear one.
#[test]
fn a_kitchen_fogs_single_glass_and_a_living_room_does_not() {
    let rain = eo_sky::weather::outdoor_air(&preset(Kind::Rain));
    let clear = eo_sky::weather::outdoor_air(&preset(Kind::Clear));
    let [single, double, office] = R_GLASS;
    let mid = |air, room, glass| margin_k(air, room, glass, R_IN[0]);
    // (its third number is the moisture's spread, not a humidity)
    let home = [IN_HOME[0], IN_HOME[1], 0.0];
    let kitchen = [IN_HOME[0], 5.5, 0.0];
    let cafe = |rh: f64| [IN_FOOD[0], 0.0, rh];
    assert!(mid(rain, home, single) < -1.0, "a living room at the survey's mean stays clear");
    assert!(mid(rain, kitchen, single) > 2.0 && mid(rain, kitchen, double) < 0.0, "double glazing keeps a kitchen's clear");
    assert!(margin_k(rain, kitchen, R_SPACER, R_IN[1]) > 0.0, "all but its corners");
    assert!(mid(rain, cafe(IN_FOOD[2]), single) > 2.0 && mid(rain, cafe(IN_FOOD[1]), single) < 0.0, "a full cafe fogs, a quiet one does not");
    assert!(margin_k(rain, IN_OFFICE, R_SPACER.min(office), R_IN[1]) < 0.0, "an office never does");
    assert!(mid(clear, home, single) < mid(rain, home, single), "less when it is mild and dry");
    // the published figures the formula rests on
    assert!((dew_c(6.1094)).abs() < 1e-9 && (1.0 / (R_IN[0] + single + R_OUT) - 5.7).abs() < 0.1 && (1.0 / (R_IN[0] + double + R_OUT) - 2.7).abs() < 0.05);
}

/// The sitting drops stay under the size at which one runs off, and hold a little under a tenth of a millimetre of water.
#[test]
fn the_drops_that_sit_are_small_enough_to_stay() {
    for b in [BEAD_A, BEAD_B] {
        assert!(b[2] * 2000.0 < 5.5 && b[2] * 2.0 < b[0], "{b:?}");
        assert!((0.08..0.16).contains(&covered(b)));
    }
    assert!((0.07..0.13).contains(&film_mm()), "{} mm", film_mm());
}

/// The functions of pane_weather.wgsl that read no scene, run on the processor.
fn drops() -> Shader {
    let text = crate::wgsl!("pane_weather.wgsl");
    let item = |head: &str| {
        let from = text.find(head).unwrap_or_else(|| panic!("no {head}"));
        &text[from..from + text[from..].find("\n}").unwrap() + 2]
    };
    let mut src = with(true, wgsl).lines().filter(|l| l.starts_with("const PW_")).collect::<Vec<_>>().join("\n");
    src += "\nfn st_noise(p: vec2<f32>) -> f32 { return 0.5; }\n";
    for head in [
        "struct PwPane {", "struct PwRun {", "fn pw_hash(", "fn pw_wall_rain(", "fn pw_cap(", "fn pw_beads(", "fn pw_runs(", "fn pw_left(",
        "fn pw_dew(", "fn pw_margin(", "fn pw_condensed(", "fn pw_bend(",
    ] {
        src += item(head);
        src += if head.starts_with("struct") { ";\n" } else { "\n" };
    }
    Shader::new(naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))))
}

fn f(x: &[f32]) -> Vec<V> {
    x.iter().map(|x| V::F(*x)).collect()
}

#[test]
fn the_shader_has_the_same_rain_and_dew_point() {
    let s = drops();
    for (rate, into, h) in [(0.5, 2.0, 5.0), (6.0, 4.4, 5.0), (22.0, 11.5, 60.0)] {
        let was = wall_rain(rate, [into, 0.0], [-1.0, 0.0], h);
        let is = f64::from(s.call("pw_wall_rain", f(&[rate as f32, into as f32, h as f32])).unwrap().f());
        assert!((is / was - 1.0).abs() < 1e-3, "{rate} mm/h: {is} against {was}");
    }
    let air = eo_sky::weather::outdoor_air(&preset(Kind::Rain));
    for room in [IN_HOME, [IN_FOOD[0], 0.0, IN_FOOD[2]], IN_OFFICE] {
        // (a home's third number is its spread, not a humidity)
        let room = if room == IN_HOME { [room[0], room[1], 0.0] } else { room };
        for glass in R_GLASS {
            let was = margin_k(air, room, glass, R_IN[0]);
            let args = vec![V::vec(&air.map(|x| x as f32)), V::vec(&room.map(|x| x as f32)), V::F(glass as f32), V::F(R_IN[0] as f32)];
            let is = f64::from(s.call("pw_margin", args).unwrap().f());
            assert!((is - was).abs() < 0.01, "{room:?} behind {glass}: {is} against {was}");
        }
    }
}

/// Up close the drops cover what their mean says they do past where they show one by one, so the
/// glass keeps its look as the eye walks off; with no water there are none.
#[test]
fn the_drops_cover_what_their_mean_says() {
    let s = drops();
    for bead in [BEAD_A, BEAD_B] {
        let cover = |level: f32, falling: f32| {
            const N: usize = 60;
            let step = 31.0 * bead[0] as f32 / N as f32;
            let mut sum = 0.0;
            for i in 0..N * N {
                let mut args = vec![V::vec(&[(i % N) as f32 * step, (i / N) as f32 * step])];
                args.extend(f(&[bead[0] as f32, bead[1] as f32, bead[2] as f32, bead[3] as f32, 0.37, level, falling, 1000.0, 1e-4]));
                let w = s.call("pw_beads", args).unwrap().floats();
                assert!(w.iter().all(|x| x.is_finite()) && (0.0..=1.0).contains(&w[2]) && w[0].hypot(w[1]) < 2.0);
                sum += w[2];
            }
            f64::from(sum) / (N * N) as f64
        };
        let (dry_out, falling) = (cover(1.0, 0.0), cover(1.0, 1.0));
        assert!((dry_out / covered(bead) - 1.0).abs() < 0.15, "{dry_out} against {}", covered(bead));
        assert!((falling / (0.6 * covered(bead)) - 1.0).abs() < 0.2, "{falling} while it rains");
        assert_eq!(cover(0.0, 1.0), 0.0);
    }
}

/// A running drop only goes down, and its wet trail is above it.
#[test]
fn a_running_drop_goes_down_and_trails_above() {
    let s = drops();
    let run = |x: f32, y: f32, t: f32| {
        let mut args = vec![V::vec(&[x, y])];
        args.extend(f(&[1.5, 0.4, 1.0, t, TRAIL_S as f32, 1e-4]));
        let V::L(o) = s.call("pw_runs", args).unwrap() else { panic!("no struct") };
        o[1].f()
    };
    // the lowest place wiped in the first column, over the four seconds it is on its way (of 16.5)
    let foot = |t: f32| {
        (0..100).find(|j| (0..23).any(|i| run(i as f32 * 0.002, *j as f32 * 0.005, t) > 0.5)).unwrap_or_else(|| panic!("no drop at {t} s"))
    };
    let way: Vec<_> = [0.0, 1.0, 2.0, 3.0].map(foot).to_vec();
    assert!(way.windows(2).all(|w| w[1] <= w[0]) && way[3] + 10 < way[0], "{way:?} (of 5 mm)");
}

/// After the rain the top dries first and the bottom edge last.
#[test]
fn the_bottom_edge_dries_last() {
    let s = drops();
    let left = |up: f32, wet: f32| s.call("pw_left", f(&[up, 1.5, wet])).unwrap().f();
    for up in [0.005, 0.1, 0.75, 1.45] {
        assert!(left(up, 1.0) > 0.99 && left(up, 0.12) == 0.0, "all wet, then all dry");
    }
    assert!(left(1.45, 0.6) < 0.05 && left(0.75, 0.6) > 0.5, "the top first");
    assert!(left(0.75, 0.25) < 0.01 && left(0.005, 0.25) > 0.9, "the bottom edge last");
}

/// Fog starts at the foot and the corners; heavy fog runs clear tracks but covers the rest.
#[test]
fn fog_starts_in_the_bottom_corners() {
    let s = drops();
    let air = eo_sky::weather::outdoor_air(&preset(Kind::Rain)).map(|x| x as f32);
    let fog = |x: f32, y: f32, supply: f32, glass: f64| {
        let pane = V::L(vec![V::vec(&[x, y]), V::vec(&[0.9, 1.5]), V::F(1.5 - y), V::F(0.4), V::F(0.4), V::F(1.35)]);
        let args = vec![pane, V::vec(&air), V::vec(&[21.8, supply, 0.0]), V::F(glass as f32), V::F(0.0), V::F(0.01)];
        s.call("pw_condensed", args).unwrap().f()
    };
    let [single, double, _] = R_GLASS;
    assert!(fog(0.45, 0.9, 1.3, single) == 0.0 && fog(0.45, 0.9, 1.3, double) == 0.0, "a living room's glass is clear");
    let (corner, middle, top) = (fog(0.02, 0.02, 3.0, single), fog(0.45, 0.75, 3.0, single), fog(0.45, 1.45, 3.0, single));
    assert!(corner > 1.5 * middle && corner > top, "corner {corner}, middle {middle}, top {top}");
    assert!(fog(0.02, 0.02, 5.5, double) > 0.2 && fog(0.45, 0.9, 5.5, double) < 0.05, "a double pane's cold edge");
    assert!((fog(0.45, 0.75, 8.0, single) - FOG_COVER as f32).abs() < 1e-3, "and never past the cover measured");
}

/// A drop is a small lens, from both sides: past its upper half the look goes down, and glass under
/// even water bends nothing.
#[test]
fn a_drop_turns_the_view_over() {
    let s = drops();
    let n = V::vec(&[0.0, 0.0, 1.0]);
    let bend = |view: [f32; 3], up: f32| s.call("pw_bend", vec![V::vec(&view), n.clone(), V::vec(&[-1.0, 0.0, 0.0]), V::vec(&[0.0, up])]).unwrap().floats();
    for z in [-1.0, 1.0] {
        assert!(bend([0.0, 0.0, z], 0.0).iter().zip([0.0, 0.0, z]).all(|(a, b)| (a - b).abs() < 1e-5));
        let (above, below) = (bend([0.0, 0.0, z], 0.5), bend([0.0, 0.0, z], -0.5));
        assert!(above[1] < -0.1 && below[1] > 0.1 && above[2] * z > 0.9, "{above:?} {below:?}");
    }
}

/// With the switch every city shader that draws glass validates, with the play look's rooms, traced
/// glass and real windows and without them; nothing past the near city carries it; and without it no
/// shader holds a word of it.
#[test]
fn the_city_validates_with_it_and_holds_none_of_it_without() {
    let plain = ShaderFeatures { hybrid_rooms: false, window_sunlight: false, window_glass: false, pane_grid: false, interior_volumes: false, ..ShaderFeatures::ALL };
    let play = ShaderFeatures {
        hybrid_rooms: true, window_sunlight: true, window_glass: true, pane_grid: true, interior_volumes: true,
        glass_rt: true, rt_reflect: true, unified_reflect: true, aaa_buildings: look::AAA_ALL, ..ShaderFeatures::ALL
    };
    let near = || {
        let mut near = vec![
            ("city", look::city_shader_source()),
            ("general", look::city_shader_source_class(look::CITY_GENERAL)),
            ("glass", look::city_shader_source_class(look::CITY_GLASS)),
            ("landmark", look::city_shader_source_class(look::CITY_LANDMARK)),
            ("blend", look::city_shader_source_blend()),
        ];
        if look::shader_features().glass_rt {
            near.push(("blend rt", look::city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2))));
        }
        near
    };
    for (look_name, features) in [("plain", plain), ("play", play)] {
        look::with_shader_features(features, || {
            for (name, src) in with(false, near) {
                assert!(!src.contains("pw_kit") && !src.contains("PW_") && !src.contains("wg_wash"), "{look_name} {name}: off");
            }
            let real_windows: &[bool] = if features.glass_rt { &[false, true] } else { &[false] };
            for (name, src) in with(true, near) {
                assert!(src.contains("fn pw_finish(") && !src.contains("sf:PANE_WEATHER"), "{look_name} {name}: on");
                assert_eq!(src.contains("rt_blocked(p, from_sky"), name == "blend rt", "{look_name} {name}: the ray only where the scene is bound");
                for real in real_windows {
                    let src = if *real { src.replacen("const RM_REAL_WIN: bool = false;", "const RM_REAL_WIN: bool = true;", 1) } else { src.clone() };
                    let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{look_name} {name}: {}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{look_name} {name}: {}", e.emit_to_string(&src)));
                }
            }
            for (name, src) in with(true, || [("far", look::city_shader_source_far()), ("props", look::props_city_base_source())]) {
                assert!(!src.contains("fn pw_") && !src.contains("pw_kit("), "{look_name} {name}: none past the near city");
            }
        });
    }
}

/// The outdoor air goes to the shader only where some room would fog.
#[test]
fn the_outdoor_air_is_sent_when_something_can_fog() {
    let [t, e] = outdoor_air(&preset(Kind::Rain));
    assert!((8.0..12.0).contains(&t) && (9.0..12.0).contains(&e), "{t} {e}");
    let mut hot = preset(Kind::Clear);
    assert!(outdoor_air(&hot)[1] > 0.0, "a bathroom's glass fogs on a mild clear day");
    hot.kind = Kind::Snow;
    assert!(outdoor_air(&hot)[0].abs() < 1e-3);
}
