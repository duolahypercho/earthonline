//! `--indoor-lamp-table`: a ray hit finds the indoor lamp a frame's lamp stands for in a table.
//!
//! Inside the market a hit is lit by the frame's lamps, then by the indoor lamps the frame does not hold.
//! `rt_mark_practical` (rt_scene.wgsl) tells which those are: it compares each of the frame's indoor lamps
//! with the indoor list, field by field, from the start. With 37 lamps that is some 650 comparisons a hit.
//!
//! The table has 256 places of a byte each: a lamp's number plus one, at the place its x and z hash to or the
//! next free one, in the list's order. A look-up starts at that place and makes the same comparison as before
//! until it meets an empty one. A lamp with the same position is in that run, and lamps that stand at one spot
//! are met in the list's order, so each frame lamp marks the same indoor lamp: the picture stays the same.
//!
//! It lies in the fourth word of each lamp's direction, which was padding, so no shader binds anything more.
//! `RtInteriorParams::y_active` w tells the shader that the table is there (lab toggle `lamp_table`).
use std::sync::OnceLock;

use super::{MAX_INTERIOR_LIGHTS, RtInteriorLight};

pub const SWITCHES: [&str; 2] = ["--indoor-lamp-table", "--no-indoor-lamp-table"];

const PLACES: usize = 256;
const _: () = assert!(MAX_INTERIOR_LIGHTS * 4 == PLACES && MAX_INTERIOR_LIGHTS < 0x7f);

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| if accepts(arg.as_ref()) { arg.as_ref() == SWITCHES[0] } else { on })
}

#[cfg(test)]
thread_local!(static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

/// Runs `body` with the switch as given, on this thread.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let before = FORCED.replace(Some(on));
    let out = body();
    FORCED.set(before);
    out
}

/// Whether the shaders hold the look-up: decided at the start.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// Whether this frame's hits use the table. The lab can only turn off what the launch asked for.
pub(super) fn on() -> bool {
    wanted() && crate::lab::toggle_bool("lamp_table", true)
}

pub fn status() -> serde_json::Value {
    serde_json::json!({ "in_shaders": wanted(), "on": on() })
}

fn place(x: f32, z: f32) -> usize {
    // -0 and 0 are the same position
    let bits = |v: f32| if v == 0. { 0 } else { v.to_bits() };
    ((bits(x).wrapping_mul(0x9e37_79b1) ^ bits(z).wrapping_mul(0x85eb_ca77)) >> 24) as usize
}

/// The first `count` lamps' table, in the padding of the whole list.
pub(super) fn fill(lights: &mut [RtInteriorLight; MAX_INTERIOR_LIGHTS], count: usize) {
    let mut table = [0u8; PLACES];
    for (j, l) in lights[..count].iter().enumerate() {
        let mut at = place(l.pos_range[0], l.pos_range[2]);
        while table[at] != 0 {
            at = (at + 1) % PLACES;
        }
        table[at] = j as u8 + 1;
    }
    for (l, four) in lights.iter_mut().zip(table.as_chunks::<4>().0) {
        // the highest byte is at most 64: never the bits of a NaN
        l.dir_pad[3] = f32::from_bits(u32::from_le_bytes(*four));
    }
}

const PADDING: &str = "    dir_pad: vec4<f32>,\n};";
const TABLE: &str = "    dir_pad: vec3<f32>,\n    table: u32,\n};";
const NAME: &str = "fn rt_mark_practical(";
const LOOP: &str = "    for (var j = 0u; j < count; j++) {\n";
const LOOK_UP: &str = r"    var at = rt_practical_place(li.pos);
    for (var n = 0u; n < 256u; n++) {
        let number = (rt_int.lights[at >> 2u].table >> ((at & 3u) * 8u)) & 0xffu;
        if (number == 0u) { return; }
        at = (at + 1u) & 0xffu;
        let j = number - 1u;
";
const PLACE: &str = r"
fn rt_practical_place(p: vec3f) -> u32 {
    let b = select(bitcast<vec3u>(p), vec3u(0u), p == vec3f(0.));
    return ((b.x * 0x9e3779b1u) ^ (b.z * 0x85ebca77u)) >> 24u;
}
";

/// The scene's selected text with the look-up beside the loop: the text itself without the switch,
/// or where no indoor lamp is matched.
pub(super) fn shader(source: String) -> String {
    if !wanted() {
        return source;
    }
    let Some(at) = source.find(NAME) else { return source };
    let end = source[at..].find("\n}\n").map_or(source.len(), |n| at + n + 3);
    let old = &source[at..end];
    if old.matches(LOOP).count() != 1 || source.matches(PADDING).count() != 1 {
        // a change of the text must show as a build error
        return source + "\nINVALID_INDOOR_LAMP_TABLE_HOOK\n";
    }
    let table = old.replacen(NAME, "fn rt_mark_practical_at(", 1).replacen(LOOP, LOOK_UP, 1);
    let both = old.replacen(LOOP, &format!("    if (rt_int.params.y_active.w != 0.) {{ rt_mark_practical_at(li, count, seen); return; }}\n{LOOP}"), 1);
    format!("{}{table}{both}{PLACE}{}", &source[..at], &source[end..]).replacen(PADDING, TABLE, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};

    fn lamp(x: f32, y: f32, z: f32, range: f32) -> RtInteriorLight {
        RtInteriorLight {
            pos_range: [x, y, z, range],
            color_intensity: [1., 0.9, 0.8, 10.],
            size_cone_kind: [0.3, -0.6, 0.2, 4.],
            dir_pad: [0., -1., 0., 0.],
        }
    }

    fn same(a: &RtInteriorLight, b: &RtInteriorLight) -> bool {
        a.pos_range == b.pos_range && a.size_cone_kind[..3] == b.size_cone_kind[..3] && a.dir_pad[..3] == b.dir_pad[..3] && a.color_intensity[..3] == b.color_intensity[..3]
    }

    /// `rt_mark_practical_at`: the lamp marked for `l`, and how many places were read.
    fn look_up(lights: &[RtInteriorLight; MAX_INTERIOR_LIGHTS], l: &RtInteriorLight, seen: u64) -> (Option<usize>, usize) {
        let mut at = place(l.pos_range[0], l.pos_range[2]);
        for n in 0..PLACES {
            let number = lights[at >> 2].dir_pad[3].to_bits() >> ((at & 3) * 8) & 0xff;
            if number == 0 {
                return (None, n + 1);
            }
            at = (at + 1) & 0xff;
            let j = number as usize - 1;
            if seen >> j & 1 == 0 && same(&lights[j], l) {
                return (Some(j), n + 1);
            }
        }
        (None, PLACES)
    }

    #[test]
    fn indoor_lamp_table_is_off_until_named() {
        for (line, want) in [
            (vec![], false),
            (vec!["--interior-pbr"], false),
            (vec!["--indoor-lamp-table"], true),
            (vec!["--indoor-lamp-table", "--no-indoor-lamp-table"], false),
            (vec!["--no-indoor-lamp-table", "--indoor-lamp-table"], true),
        ] {
            assert_eq!(requested(line.iter()), want, "{line:?}");
        }
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--indoor-lamp"));
    }

    #[test]
    fn indoor_lamp_table_marks_the_lamp_the_list_marks() {
        // Rows of a hall, lamps over one another, three at one spot that differ in range alone, twins, both zeros.
        let mut lights = [lamp(0., 0., 0., 0.); MAX_INTERIOR_LIGHTS];
        for (i, l) in lights.iter_mut().enumerate() {
            *l = match i {
                0..40 => lamp(1810.25 + 2.4 * (i % 8) as f32, 6.5, -980.5 + 3.1 * (i / 8) as f32, 9.),
                40..48 => lamp(1810.25 + 2.4 * (i - 40) as f32, 3.5, -980.5, 9.),
                48..51 => lamp(1815., 6.5, -970., 5. + i as f32),
                51..55 => lamp(1816., 6.5, -971., 7.),
                55 => lamp(0., 6.5, -971., 7.),
                56 => lamp(-0., 6.5, -971., 8.),
                _ => lamp(-3. * i as f32, 1., 0.5 * i as f32, 4.),
            };
        }
        for count in [0, 1, 37, 56, MAX_INTERIOR_LIGHTS] {
            let mut filled = lights;
            fill(&mut filled, count);
            let (mut asked, mut read) = (0, 0);
            let mut ask = |l: &RtInteriorLight, seen: u64| {
                let want = (0..count).find(|&j| seen >> j & 1 == 0 && same(&lights[j], l));
                let (got, places) = look_up(&filled, l, seen);
                assert_eq!(got, want, "{count} lamps, {l:?}, seen {seen:x}");
                asked += 1;
                read += places;
                want
            };
            // A frame that holds every lamp, two of each: the second finds a twin or nothing.
            let mut seen = 0u64;
            for l in lights.iter().chain(&lights) {
                if let Some(j) = ask(l, seen) {
                    seen |= 1 << j;
                }
            }
            assert_eq!(seen.count_ones() as usize, count);
            // The other zero, and lamps the list does not hold.
            ask(&lamp(-0., 6.5, -971., 7.), 0);
            ask(&lamp(0., 6.5, -971., 8.), 0);
            for i in 0..500 {
                ask(&lamp(1800. + 0.37 * i as f32, 6.5, -990. + 0.11 * i as f32, 9.), 0);
            }
            eprintln!("{count} lamps: {:.2} places a look-up", read as f64 / asked as f64);
            assert!(read < asked * 4, "{count} lamps: {read} places for {asked} look-ups");
        }
    }

    #[test]
    fn indoor_lamp_table_changes_no_text_without_its_switch_and_validates_with_it() {
        let base = ShaderFeatures { source_lighting: true, surface_lighting: true, interior_pbr: true, supermarket: true, ..ShaderFeatures::NONE };
        for (name, f, there) in [
            ("points", base, true),
            ("emitters", ShaderFeatures { rt_interior_emitters: true, ..base }, true),
            ("no source lighting", ShaderFeatures { source_lighting: false, ..base }, false),
        ] {
            let pass = "@compute @workgroup_size(1)\nfn probe() { var s = vec3f(0.); let l = rt_eval_local_lights(vec3f(0.), vec3f(0., 1., 0.), rt_hit(vec3f(0.), vec3f(1.), 0.1, 9.), vec3f(0., 1., 0.), &s); }\n";
            let (off, on) = with_shader_features(f, || (with(false, || super::super::module_source(pass)), with(true, || super::super::module_source(pass))));
            assert!(!off.contains("rt_practical_place") && off.contains(PADDING) == f.interior_pbr, "{name}");
            assert_eq!(on.contains("rt_mark_practical_at("), there, "{name}");
            assert_eq!(on == off, !there, "{name}");
            let blend = with_shader_features(f, || with(true, || super::super::city_blend_trace_wgsl(2)));
            assert_eq!(blend.contains("rt_mark_practical_at("), there, "{name}: glass");
            crate::cache_visibility_test::validate(&on);
        }
    }
}
