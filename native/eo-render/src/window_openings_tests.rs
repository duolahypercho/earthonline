//! The shares against the surveys they come from, and the shader's own geometry run on the CPU
//! (wgsl_cpu.rs). No graphics card.
use super::*;
use crate::look::{self, ShaderFeatures};
use crate::wgsl_cpu::{Shader, V};
use wgpu::naga;

const SEPTEMBER: f64 = 258.0;
const JANUARY: f64 = 15.0;
const FW: f32 = 0.002;

/// The geometry by itself: everything over the pane's own part.
fn geometry() -> Shader {
    let text = include_str!("window_openings.wgsl");
    let part = &text[..text.find("// ---- the pane under this pixel ----").unwrap()];
    Shader::new(naga::front::wgsl::parse_str(part).unwrap_or_else(|e| panic!("{}", e.emit_to_string(part))))
}

fn close(a: f32, b: f32, by: f32) {
    assert!((a - b).abs() <= by, "{a} is not {b}");
}

/// (metres with no glass, with two sheets, of rail) up a window seen along `slope`.
fn slide(s: &Shader, height: f32, meet: f32, d: f32, slope: f32, inner: bool) -> [f32; 3] {
    let n = (height / FW) as usize;
    let mut sum = [0.0; 3];
    for i in 0..n {
        let at = (i as f32 + 0.5) * FW;
        let v = s.call("wo_slide", vec![V::F(at), V::F(meet), V::F(d), V::F(slope), V::B(inner), V::F(FW)]).unwrap().floats();
        assert!(v.iter().all(|x| (0.0..=1.0).contains(x)) && v.iter().sum::<f32>() < 1.001, "{v:?} at {at}");
        (0..3).for_each(|k| sum[k] += v[k] * FW);
    }
    sum
}

#[test]
fn the_switches_are_opt_in_and_the_last_one_wins() {
    let a = |s: &[&str], w| asked(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>(), w);
    assert!(!a(&["--play", "--real-windows"], OPEN_SWITCHES) && a(&["--open-windows"], OPEN_SWITCHES));
    assert!(!a(&["--open-windows", "--no-open-windows"], OPEN_SWITCHES) && !a(&["--open-windows"], SCREEN_SWITCHES));
    assert!(a(&["--no-insect-screens", "--insect-screens"], SCREEN_SWITCHES));
    assert!(!on() && wgsl_constants().contains("const WO_ON: bool = false;"), "off by default");
}

#[test]
fn a_usual_day_is_the_normals_and_the_south_has_its_winter_in_july() {
    close(outdoor_c(None, SEPTEMBER, 15.0) as f32, 21.2, 0.1);
    close(outdoor_c(None, SEPTEMBER, 6.0) as f32, 13.1, 0.1);
    close(outdoor_c(None, JANUARY, 6.0) as f32, 8.1, 0.1);
    for day in 0..365 {
        let (a, b) = (outdoor_c(None, f64::from(day), 23.99), outdoor_c(None, f64::from(day) + 1.0, 0.0));
        assert!((a - b).abs() < 0.15, "midnight of day {day} jumps from {a} to {b}");
    }
    let (sydney, berlin) = (Some([-33.9, 151.2]), Some([52.5, 13.4]));
    assert!(outdoor_c(sydney, 200.0, 15.0) < outdoor_c(sydney, 20.0, 15.0) - 8.0);
    assert!(outdoor_c(berlin, 200.0, 15.0) > outdoor_c(berlin, 20.0, 15.0) + 15.0);
}

/// Johnson and Long 2005 (J Expo Anal Environ Epidemiol 15:329) saw one or more open windows on 20 %
/// of 2,200 visits to homes in Durham, North Carolina, over all seasons (a year of about 15 C).
#[test]
fn a_street_shows_about_as_many_open_homes_as_were_counted() {
    let of_four = 1.0 - (1.0 - homes_open(15.0)).powi(4);
    assert!((0.13..0.27).contains(&of_four), "{of_four} of homes with four windows to the street");
    assert!(homes_open(21.0) > 2.0 * homes_open(15.0) && homes_open(5.0) < 0.02 && homes_open(40.0) <= 0.4);
    let r = rows(None, SEPTEMBER, 15.0);
    assert!(r[0][0] > rows(None, JANUARY, 15.0)[0][0] && r[0][0] > rows(None, SEPTEMBER, 5.0)[0][0]);
    assert!(offices_open(18.0, 12.0) > 5.0 * offices_open(18.0, 23.0));
    assert!(screened(None) < screened(Some([29.8, -95.4])), "Houston has more screens than San Francisco");
    assert_eq!((opens_inward(None), opens_inward(Some([51.5, -0.1])), opens_inward(Some([40.7, -74.0]))), (0.0, 0.0, 0.0));
    assert!(opens_inward(Some([52.5, 13.4])) > 0.9);
}

/// Raised by `d`, the lower sash leaves `d` open, stands two sheets deep over the upper one for as
/// far, and nothing of it is lost.
#[test]
fn a_raised_sash_opens_as_much_as_it_overlaps() {
    let s = geometry();
    let (rail, foot) = (s.named("WO_RAIL_M").f(), s.named("WO_BOTTOM_RAIL_M").f());
    assert_eq!(slide(&s, 1.6, 0.86, 0.0, 0.0, true)[0], 0.0);
    let [air, twin, bar] = slide(&s, 1.6, 0.86, 0.4, 0.0, true);
    close(air, 0.4, 0.004);
    close(twin, 0.4 - rail, 0.006);
    close(bar, foot + rail, 0.006);
    // from the street below, the ray climbs as it goes in: less of the opening is free, and the
    // underside of the rail shows
    let [low, _, under] = slide(&s, 1.6, 0.86, 0.4, 1.0, true);
    assert!(low < air - 0.05 && under > bar + 0.02, "{low} {under}");
    // a far window keeps the mean of its parts
    let whole = s.call("wo_slide", vec![V::F(0.8), V::F(0.86), V::F(0.4), V::F(0.0), V::B(false), V::F(1.6)]).unwrap().floats();
    close(whole[0], 0.25, 1e-3);
}

/// A leaf that leans in at its head lets a climbing ray over it, and one that looks down never.
#[test]
fn a_tilted_leaf_opens_at_its_head() {
    let s = geometry();
    let at = |y: f32, x: f32, angle: f32, turn: f32, slope: [f32; 2]| {
        let args = vec![V::F(y), V::F(x), V::vec(&[1.2, 0.8]), V::F(angle), V::F(turn), V::vec(&slope), V::F(FW)];
        s.call("wo_hinge", args).unwrap().floats()
    };
    at(0.6, 0.4, 0.0, 1.0, [0.3, 0.2]).iter().for_each(|x| close(*x, 0.0, 1e-3)); // shut
    assert_eq!(at(1.18, 0.4, 0.12, 1.0, [1.5, 0.0])[0], 1.0, "over the head");
    close(at(1.18, 0.4, 0.12, 1.0, [-1.0, 0.0])[0], 0.0, 1e-3); // from above
    assert_eq!(at(1.0, 0.79, 0.12, 1.0, [0.0, 1.5])[0], 1.0, "past the side");
    // swung out from the other end, the same leaf stands before the plane
    assert_eq!(at(1.18, 0.4, 0.12, -1.0, [-1.5, 0.0])[0], 1.0);
    assert_eq!(at(1.18, 0.4, 0.4, 1.0, [9.0, 0.0])[0], 1.0, "a ray that never meets it");
}

/// US 6,880,612 B2, table 2, head-on; aslant a woven screen closes.
#[test]
fn a_screen_passes_less_aslant_and_two_sheets_mirror_more() {
    let s = geometry();
    let pass = |t: f32, x: f32, y: f32| s.call("wo_mesh_pass", vec![V::F(t), V::vec(&[x, y])]).unwrap().f();
    for t in [0.625, 0.652, 0.741, 0.779] {
        close(pass(t, 0.0, 0.0), t, 1e-5);
        assert!(pass(t, 1.0, 0.0) < t && pass(t, 2.0, 0.0) < pass(t, 1.0, 0.0) && pass(t, 30.0, 0.0) == 0.0);
    }
    // the mirror behind the screen keeps the square of that: well under half
    assert!(pass(0.625, 0.3, 0.3).powi(2) < 0.4);
    let two = s.call("wo_two_sheets", vec![V::F(0.08), V::F(0.96)]).unwrap().floats();
    assert!(two[0] > 0.14 && two[0] < 0.16 && two[1] < 0.96, "{two:?}");
    let gone = 1.0 - two[0] - (1.0 - two[0]) * two[1];
    assert!(gone > 0.0, "two sheets make no light");
}

/// A window opens as its shape and use allow; a door's or a shop's size does not.
#[test]
fn every_kind_has_the_shape_it_needs() {
    let s = geometry();
    let named = |n: &str| s.named(n).u();
    let kind = |w: f32, h: f32, office: bool, inward: bool, draw: f32| {
        s.call("wo_kind", vec![V::vec(&[w, h]), V::B(office), V::B(inward), V::F(draw)]).unwrap().u()
    };
    assert_eq!(kind(0.9, 1.75, false, false, 0.3), named("WO_SASH"));
    assert_eq!(kind(1.75, 1.0, false, false, 0.3), named("WO_SLIDER"));
    assert_eq!(kind(2.125, 1.875, false, false, 0.3), named("WO_SASH"), "a bay's pair of sashes");
    let columns = |w: f32| s.call("wo_columns", vec![V::U(named("WO_SASH")), V::F(w)]).unwrap().f();
    assert_eq!([0.9, 1.4, 1.875, 2.625].map(columns), [1.0, 1.0, 2.0, 3.0]);
    assert_eq!(kind(0.75, 1.0, false, false, 0.7), named("WO_AWNING"));
    assert_eq!(kind(0.75, 1.0, false, false, 0.3), named("WO_CASEMENT"));
    assert_eq!(kind(1.25, 1.125, true, false, 0.3), named("WO_HOPPER"));
    assert_eq!(kind(1.0, 1.5, false, true, 0.3), named("WO_HOPPER"), "a tilt-and-turn window, tilted");
    assert_eq!(kind(1.0, 1.5, false, true, 0.9), named("WO_TURN"));
    for (w, h, office) in [(0.3, 1.8, false), (1.0, 3.25, false), (2.125, 2.875, false), (1.5, 1.75, true), (3.5, 1.5, false)] {
        assert_eq!(kind(w, h, office, false, 0.3), named("WO_FIXED"), "{w} x {h}");
    }
}

/// The city's glass shaders are valid with the switches in, and hold only their constants without.
#[test]
fn the_glass_shaders_are_valid_with_open_windows() {
    let f = ShaderFeatures {
        hybrid_rooms: true,
        window_sunlight: true,
        window_glass: true,
        glass_rt: true,
        rt_reflect: true,
        unified_reflect: true,
        aaa_buildings: look::AAA_ALL,
        ..ShaderFeatures::ALL
    };
    look::with_shader_features(f, || {
        for (name, src) in [
            ("city glass", look::city_shader_source_class(look::CITY_GLASS)),
            ("blend rt", look::city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2))),
            ("far", look::city_shader_source_far()),
        ] {
            let mut on = src;
            for c in ["WO_ON", "WO_OPEN", "WO_SCREENS", "RM_WIN_DAYLIGHT", "RM_REAL_WIN"] {
                let off = format!("const {c}: bool = false;");
                assert!(on.contains(&off), "{name}: {c} is off by default");
                on = on.replacen(&off, &format!("const {c}: bool = true;"), 1);
            }
            assert!(on.contains(&format!("const WO_ROW: u32 = {}u;", look::LX_LEN - ROWS)));
            let m = naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&on)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&on)));
        }
    });
}
