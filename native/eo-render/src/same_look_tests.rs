//! What a surface shows must not depend on how its shader was compiled: the same shader is built with
//! its settings read from a uniform and, later, with them built in (`--settled-uniforms`).
use crate::look::{city_shader_source, city_shader_source_blend, city_shader_source_blend_rt, city_shader_source_class, with_shader_features, ShaderFeatures, CITY_GENERAL};
use crate::rooms::{wgsl_constants, RoomFixes, STEADY_SWITCHES};
use wgpu::naga;

const OFF: &str = "const RM_STEADY: bool = false;";
const ON: &str = "const RM_STEADY: bool = true;";

fn validate(name: &str, src: &str) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
}

/// `rm_draw` of rooms.wgsl, whose constants this reads from the text.
fn draw(a: i32, b: i32) -> f32 {
    let mut h = (a as u32).wrapping_mul(0x9E3779B9) ^ (b as u32).wrapping_mul(0x85EBCA6B);
    h = (h ^ (h >> 16)).wrapping_mul(0x7FEB352D);
    h = (h ^ (h >> 15)).wrapping_mul(0x846CA68B);
    h ^= h >> 16;
    (h >> 8) as f32 / 16_777_216.0
}

fn room_draw(seed: f32, salt: f32) -> f32 {
    draw((seed * 4096.0).round() as i32, (salt * 64.0).round() as i32)
}

/// (`--steady-rooms`) off unless asked for, the last of the two wins; the shader's constant follows.
#[test]
fn steady_rooms_are_opt_in() {
    let on = std::env::args().filter(|a| STEADY_SWITCHES.contains(&a.as_str())).last().is_some_and(|a| a == STEADY_SWITCHES[0]);
    assert_eq!(RoomFixes::from_args().steady, on);
    assert!(wgsl_constants().contains(if on { ON } else { OFF }));
}

/// Every window draw takes whole numbers, and the shares stay what they were: each of eight rooms
/// for one window in eight, each threshold met by its share, and no draw tied to another.
#[test]
fn steady_room_draws_are_even_and_free_of_each_other() {
    let text = crate::wgsl!("rooms.wgsl");
    for part in ["0x9E3779B9u", "0x85EBCA6Bu", "0x7FEB352Du", "0x846CA68Bu", "return i32(round(draw * 4096.0));", "return rm_draw(rm_step(seed), i32(round(salt * 64.0)));"] {
        assert_eq!(text.matches(part).count(), 1, "{part}");
    }
    let seeds: Vec<f32> = (0..20_000).map(|i| draw(i % 141 * 7919 + i / 141, i % 53)).collect();
    let n = seeds.len() as f32;
    // A draw knows 4,096 seeds, so chance alone ties two of them by about 1/64.
    const LINK: f32 = 4.5 / 64.0;
    let column = |salt: f32| seeds.iter().map(|&s| room_draw(s, salt)).collect::<Vec<f32>>();
    let link = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - 0.5) * (y - 0.5)).sum::<f32>() / n * 12.0;
    let mut last = seeds.clone();
    for salt in 1..=125 {
        let c = column(salt as f32);
        assert!(c.iter().all(|v| (0.0..1.0).contains(v)));
        for room in 0..8 {
            let share = c.iter().filter(|&&v| (v * 8.0) as i32 == room).count() as f32 / n;
            assert!((share - 0.125).abs() < 0.022, "salt {salt}: room {room} for {share} of the windows");
        }
        for t in [0.12, 0.45, 0.7, 0.93] {
            let share = c.iter().filter(|&&v| v < t).count() as f32 / n;
            assert!((share - t).abs() < 0.03, "salt {salt}: {share} below {t}");
        }
        assert!(link(&c, &last).abs() < LINK, "salt {salt} follows the one before: {}", link(&c, &last));
        assert!(link(&c, &seeds).abs() < LINK, "salt {salt} follows the seed: {}", link(&c, &seeds));
        assert!(link(&c[1..], &c[..c.len() - 1]).abs() < LINK, "salt {salt}: neighbours are alike");
        last = c;
    }
}

/// The city's and the glass's shaders are the same text but for the constant, and valid with it on.
#[test]
fn steady_rooms_validate() {
    let f = ShaderFeatures { hybrid_rooms: true, window_sunlight: true, glass_rt: true, rt_reflect: true, unified_reflect: true, ..ShaderFeatures::ALL };
    with_shader_features(f, || {
        for (name, src) in [
            ("city", city_shader_source()),
            ("city general", city_shader_source_class(CITY_GENERAL)),
            ("blend", city_shader_source_blend()),
            ("blend rt", city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2))),
        ] {
            assert_eq!(src.matches(OFF).count(), 1, "{name}");
            validate(name, &src.replacen(OFF, ON, 1));
        }
    });
}

/// The clear coat's sky takes no branch: Apple's compiler lost values kept since the shader's start
/// in the pixels that took it, black specks on every car. The branch-free form is the same sum.
#[test]
fn the_clear_coat_looks_up_its_sky_without_a_branch() {
    let light = crate::wgsl!("look_light.wgsl");
    assert_eq!(light.matches("coat_sky = lk_sky_sample_flat(rc);").count(), 1);
    assert_eq!(light.matches("coat_sky = lk_sky_sample(").count(), 0);
    let common = crate::wgsl!("look_common.wgsl");
    let body = |name: &str| {
        let at = common.find(&format!("fn {name}(d: vec3<f32>) -> vec3<f32> {{")).unwrap();
        &common[at..at + common[at..].find("\n}\n").unwrap()]
    };
    assert!(!body("lk_sky_sample_flat").contains("if "));
    for name in ["lk_sky_sample", "lk_sky_sample_flat"] {
        assert!(body(name).contains("lk_smooth(0.0, 0.0157074, -d.y)"), "{name}");
    }
}
