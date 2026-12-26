//! Every window switch at once, and each alone, in the shaders that draw glass: each has its own
//! tests, but they meet in the same few places of draw.wgsl and rooms.wgsl.

use crate::look::{self, ShaderFeatures};
use wgpu::naga;

/// The shader constants of each window switch, with `--real-windows` under them all.
const SWITCHES: [(&str, &[&str]); 6] = [
    ("open windows", &["WO_ON", "WO_OPEN"]),
    ("insect screens", &["WO_ON", "WO_SCREENS"]),
    ("window joinery", &["JN_ON"]),
    ("tower glass", &["TW_GRID", "TW_THROUGH"]),
    ("facade sun", &["TW_GRID", "TW_THROUGH", "FSUN_ON"]),
    ("reflected city", &["FB_MEASURED"]),
];
const REAL: [&str; 2] = ["RM_WIN_DAYLIGHT", "RM_REAL_WIN"];

fn validate(name: &str, src: &str) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
}

/// `src` with those constants set, and what a switch adds beside its constant.
fn with(src: &str, consts: &[&str]) -> String {
    let mut s = src.to_string();
    let mut swap = |off: &str, on: &str| {
        assert!(s.contains(off) || s.contains(on), "in the shader and off by default: {off}");
        s = s.replacen(off, on, 1);
    };
    for c in consts {
        if *c == "FSUN_ON" {
            swap(&crate::facade_sun::text(false), &look::sf_select(&crate::facade_sun::text(true)));
        } else {
            swap(&format!("const {c}: bool = false;"), &format!("const {c}: bool = true;"));
        }
        if *c == "JN_ON" {
            swap(&crate::window_joinery::corner_wgsl(false), &crate::window_joinery::corner_wgsl(true));
        }
    }
    s
}

fn each_shader(f: ShaderFeatures, name: &str, source: fn() -> String) {
    let base = look::with_shader_features(f, source);
    let mut all = REAL.to_vec();
    for (switch, consts) in SWITCHES {
        validate(&format!("{name}, {switch}"), &look::with_shader_features(f, || with(&base, &[&REAL[..], consts].concat())));
        all.extend(consts.iter().copied());
    }
    validate(&format!("{name}, every switch"), &look::with_shader_features(f, || with(&base, &all)));
    // (`--pane-weather`) the rain comes in as text, not as a constant
    let wet = crate::pane_weather::with(true, || look::with_shader_features(f, source));
    validate(&format!("{name}, every switch in the rain"), &look::with_shader_features(f, || with(&wet, &all)));
    // (`--room-people`, `--window-habits`) so do the people behind the glass and their lamps
    let lived_in = |people, habits| {
        crate::room_people::with(people, || crate::window_habits::with(habits, || crate::pane_weather::with(true, || look::with_shader_features(f, source))))
    };
    for (people, habits) in [(true, false), (false, true), (true, true)] {
        let src = lived_in(people, habits);
        validate(&format!("{name}, every switch with people {people} and habits {habits}"), &look::with_shader_features(f, || with(&src, &all)));
    }
    // wherever there are rooms, and nowhere else (the far city has none)
    assert_eq!(lived_in(true, true) != wet, base.contains("fn rm_hybrid_room("), "{name}: they are in the shader");
}

/// As play draws them, with the traced panes.
fn play() -> ShaderFeatures {
    ShaderFeatures {
        hybrid_rooms: true,
        window_sunlight: true,
        window_glass: true,
        glass_rt: true,
        rt_reflect: true,
        unified_reflect: true,
        interior_volumes: true,
        interior_pbr: true,
        uv0_maps: true,
        aaa_buildings: look::AAA_ALL,
        ..ShaderFeatures::ALL
    }
}

fn blend_rt() -> String {
    look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2))
}

fn far() -> String {
    format!(
        "{}\n{}{}",
        look::city_shader_source_far(),
        crate::hlod::far_constants_wgsl(&crate::hlod::HlodOptions::default()),
        crate::hlod::draw_wgsl()
    )
}

#[test]
fn window_suite_validates_in_the_glass() {
    each_shader(play(), "glass", || look::city_shader_source_class(look::CITY_GLASS));
}

#[test]
fn window_suite_validates_in_the_traced_glass() {
    each_shader(play(), "traced glass", blend_rt);
}

#[test]
fn window_suite_validates_in_the_blended_glass() {
    each_shader(play(), "blended glass", look::city_shader_source_blend);
}

#[test]
fn window_suite_validates_in_the_whole_city() {
    each_shader(play(), "city", look::city_shader_source);
}

#[test]
fn window_suite_validates_in_the_far_city() {
    each_shader(play(), "far city", far);
}

#[test]
fn window_suite_validates_without_the_other_features() {
    each_shader(ShaderFeatures::NONE, "plain city", look::city_shader_source);
}
