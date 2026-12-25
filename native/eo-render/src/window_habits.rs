//! (`--window-habits`, off by default; `--no-window-habits`) What people do with their windows, from
//! counted and published data in place of even draws: how many rooms are lit at each hour, the
//! colours of their lamps, the blinds, curtains and shades and how far each is drawn, the
//! televisions, and the near 3D rooms' lamps in lux.
//!
//! * lit rooms: homes by the share of people at home and awake ([`crate::building_hours`]), offices
//!   by the ASHRAE 90.1 lamp schedule. The rooms draw floors and zones of offices from that share,
//!   as before; shops keep their trades' own hours (shop_lights.rs).
//! * lamp colours of homes: measured on two licensed night photographs of facades (below).
//! * coverings of homes: the U.S. Department of Energy's survey of 2,100 households.
//! * televisions: the American Time Use Survey's hours, the light of the screen itself.
//!
//! The far homes (hlod_draw.wgsl `LW_TINT`) keep their own three colour bands.

use crate::building_hours as hours;

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--window-habits", "--no-window-habits"];

/// `--covering-relief` (off by default, `--no-covering-relief`; with `--window-habits`, live in the
/// lab as `covering_relief`): a shade in a home's window is one of the kinds people have, with its
/// cells, pleats or folds, the bar at its lower edge and the gaps at its sides. It was one flat tone.
/// The light on a fold is the pane's own sky and sun on cloth that leans that way (rooms.wgsl
/// `rm_leaning`), nothing added.
pub const RELIEF: [&str; 2] = ["--covering-relief", "--no-covering-relief"];

/// Cellular 5, pleated 5, roller 4 and Roman shades 2 of the survey's 100 coverings (its Table 24),
/// added up.
const SHADES: [f32; 3] = [5.0 / 16.0, 10.0 / 16.0, 14.0 / 16.0];
/// Cell sizes as sold: 3/8, 1/2, 9/16 and 3/4 inch (selectblinds.com, "Choosing honeycomb shade cell
/// size"; 1 1/4 inch, for large windows, left out). estimate: each as often.
const CELLS_M: [f32; 4] = [0.0095, 0.0127, 0.0143, 0.0191];
/// estimates: a pleat of one inch, a Roman fold of 20 cm, a lower bar of 35 mm.
const PLEAT_M: f32 = 0.0254;
const ROMAN_M: f32 = 0.20;
const BAR_M: f32 = 0.035;
/// estimates: how far the cloth of a cell, a pleat or the bar leans (40 degrees) and a Roman fold's (12).
const LEAN: [f32; 2] = [0.698, 0.209];
/// estimates: the gap at either side of a roller hung inside its opening (9/16 inch), and of the others.
const SIDE_M: [f32; 2] = [0.0143, 0.006];

/// Lit window rooms per person at home and awake, before the rooms' own share of a home
/// (rooms.rs `LIT_ROOM_SHARE`): set so that the one counted evening holds, 0.35 of the windows at
/// 18:21 (rooms.rs has the photograph and its boxes).
const LIT_PER_AWAKE: f64 = 0.74;
/// Homes with a lamp left on in the small hours. estimate: a hall or a bathroom, one in twenty.
const LEFT_ON: f64 = 0.05;

/// Window coverings of homes (D&R International for the U.S. Department of Energy, "Residential
/// Windows and Window Coverings: A Detailed View of the Installed Base and User Behavior",
/// September 2013): windows with none, then the kinds by share of those with one (horizontal
/// blinds of vinyl, metal or wood and shutters 45; curtains and vertical blinds 28; cellular,
/// pleated, roller and Roman shades 21; sheers 4).
const BARE: f32 = 0.16;
const KINDS: [f32; 3] = [45.0 / 98.0, 73.0 / 98.0, 94.0 / 98.0];
/// (the same) Coverings standing open, half open and closed on a winter weekday, by day and in the
/// evening; most (75 to 84 %) are not touched on a given day, so a window keeps its own roll.
const OPEN_HALF_DAY: [f32; 2] = [0.25, 0.55];
const OPEN_HALF_EVENING: [f32; 2] = [0.19, 0.47];
/// (the same) Light, medium and dark toward the street.
const LIGHT_MEDIUM: [f32; 2] = [0.73, 0.92];

/// A living room's screen: 55 inches across the corner, the size sold most, and the mean luminance
/// of what it shows, cd/m2. estimate: broadcast pictures average about a third of white (the
/// IEC 62087 test clip), and living-room sets are run at about 200 cd/m2.
const SCREEN_M: [f64; 2] = [1.21, 0.68];
const SCREEN_CD: f64 = 70.0;
/// People to a set. estimate. And of the sets on after dark, those watched with the lamps off. estimate.
const VIEWERS: f64 = 1.4;
const IN_THE_DARK: f64 = 0.4;

/// Mean light on a near 3D room's surfaces with its lamps on, lux: home, shop, office, lobby
/// (hybrid_rooms.rs `KIND_*`). Homes 40 over the whole room, as the painted rooms have it
/// (rooms.wgsl `RD_HOME_LUX`, 60 a step from the lamp); shops and offices as rooms.rs `RW_LUX`;
/// entrance halls 200 (EN 12464-1 asks 100, and 200 where people sit).
const NEAR_LUX: [f32; 4] = [40.0, 750.0, 500.0, 200.0];

fn on_in(args: &[String]) -> bool {
    last_of(args, &SWITCHES)
}

fn last_of(args: &[String], pair: &[&str; 2]) -> bool {
    args.iter().rev().find(|a| pair.contains(&a.as_str())).is_some_and(|a| a == pair[0])
}

/// The relief's switch, or the resident lab's `covering_relief`; only with the coverings.
pub fn relief_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let at_start = *ON.get_or_init(|| last_of(&std::env::args().collect::<Vec<_>>(), &RELIEF));
    on() && SCOPED_RELIEF.get().unwrap_or_else(|| crate::lab::toggle_bool("covering_relief", at_start))
}

thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static SCOPED_RELIEF: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `f` with the relief set on this thread only.
#[cfg(test)]
pub(crate) fn with_relief<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = SCOPED_RELIEF.replace(Some(on));
    let out = f();
    SCOPED_RELIEF.set(was);
    out
}

/// The switch, or the resident lab's `window_habits`.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()));
    SCOPED.get().unwrap_or_else(|| crate::lab::toggle_bool("window_habits", on))
}

/// `f` with the switch set on this thread only.
#[cfg(test)]
pub(crate) fn with<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = SCOPED.replace(Some(on));
    let out = f();
    SCOPED.set(was);
    out
}

/// Homes and offices lit at `hour`, as the rooms' drive holds them (rooms.rs `drive_look`: homes
/// awake, before `LIT_ROOM_SHARE`; the office share, whose floors are 1/0.7 of it).
pub fn drive(env: &mut [f32; 4], work: &mut [f32; 4], hour: f64) {
    let dusk = env[0] as f64;
    env[1] = ((LIT_PER_AWAKE * hours::awake_at_home(hour)).max(LEFT_ON) * dusk) as f32;
    work[0] = ((hours::at(&hours::OFFICE_LAMPS, hour) - hours::OFFICE_NIGHT_LAMPS).max(0.0) * dusk) as f32;
}

/// Window rooms with a set on.
fn screens(hour: f64) -> f64 {
    hours::at(&hours::TELEVISION, hour) * crate::room_people::PER_HOME / VIEWERS / crate::room_people::WINDOW_ROOMS
}

/// window_habits.wgsl with its tables (nothing without the switch).
pub fn wgsl() -> String {
    if !on() {
        return String::new();
    }
    let v = |a: &[f32]| format!("vec{}<f32>({})", a.len(), a.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", "));
    let rows: String = (0..24)
        .map(|h| {
            let h = h as f64 + 0.5;
            format!("    {},\n", v(&[hours::at(&hours::OFFICE_LAMPS, h) as f32, hours::at(&hours::SHOP_LAMPS, h) as f32, screens(h) as f32]))
        })
        .collect();
    let relief = format!(
        "// sf:HYBRID_ROOMS&WINDOW_HABITS&COVERING_RELIEF+\n\
         const WH_SHADES_OF: vec3<f32> = {};\n\
         const WH_CELLS = array<f32, 4>({:?}, {:?}, {:?}, {:?});\n\
         const WH_PLEAT: f32 = {PLEAT_M:?};\n\
         const WH_ROMAN: f32 = {ROMAN_M:?};\n\
         const WH_BAR: f32 = {BAR_M:?};\n\
         const WH_LEAN: vec2<f32> = {};\n\
         const WH_SIDE: vec2<f32> = {};\n",
        v(&SHADES), CELLS_M[0], CELLS_M[1], CELLS_M[2], CELLS_M[3], v(&LEAN), v(&SIDE_M),
    );
    relief + &format!(
        "// sf:HYBRID_ROOMS&WINDOW_HABITS+\n// generated by window_habits.rs wgsl()\n\
         const WH_BARE: f32 = {BARE:?};\n\
         const WH_KINDS: vec3<f32> = {};\n\
         const WH_BY_DAY: vec2<f32> = {};\n\
         const WH_BY_NIGHT: vec2<f32> = {};\n\
         const WH_SHADES: vec2<f32> = {};\n\
         const WH_SCREEN: vec2<f32> = {};\n\
         const WH_SCREEN_CD: f32 = {SCREEN_CD:?};\n\
         const WH_SCREEN_LM: f32 = {:.2};\n\
         const WH_IN_THE_DARK: f32 = {IN_THE_DARK:?};\n\
         const WH_LUX: vec4<f32> = {};\n\
         const WH_LENS_CD: f32 = {:.1};\n\
         const WH_DAY_UNITS: f32 = {:.6e};\n\
         // lamps on by day in offices and in shops; rooms with a television on\n\
         const WH_HOURS = array(\n{rows});\n{}\n// sf:end\n",
        v(&KINDS),
        v(&OPEN_HALF_DAY),
        v(&OPEN_HALF_EVENING),
        v(&LIGHT_MEDIUM),
        v(&SCREEN_M.map(|m| m as f32)),
        std::f64::consts::PI * SCREEN_CD * SCREEN_M[0] * SCREEN_M[1],
        v(&NEAR_LUX),
        crate::rooms::RW_LENS_CD,
        1.0 / eo_look::phys::lux_per_unit(),
        crate::shader_src::live_wgsl!("window_habits.wgsl"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};
    use crate::{room_people, rooms};

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let on = |a: &[&str]| on_in(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!on(&[]) && !on(&["--play"]));
        assert!(on(&["--window-habits"]) && on(&["--no-window-habits", "--window-habits"]));
        assert!(!on(&["--window-habits", "--no-window-habits"]));
        let relief = |a: &[&str]| last_of(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>(), &RELIEF);
        assert!(!relief(&["--window-habits"]) && relief(&["--covering-relief"]) && !relief(&["--covering-relief", "--no-covering-relief"]));
    }

    /// (`--covering-relief`) The kinds are the survey's, the game's own passes validate with it, and
    /// without it (or without the coverings) not a letter of them changes.
    #[test]
    fn a_shade_has_its_folds_only_when_asked() {
        assert!(SHADES[0] < SHADES[1] && SHADES[1] < SHADES[2] && SHADES[2] < 1.0);
        assert!(CELLS_M.iter().zip([0.375, 0.5, 0.5625, 0.75]).all(|(m, inch)| (m - inch * 0.0254).abs() < 1e-4));
        let f = ShaderFeatures { hybrid_rooms: true, window_sunlight: true, window_glass: true, ..ShaderFeatures::ALL };
        let sources = |habits, relief| {
            with(habits, || with_relief(relief, || look::with_shader_features(f, || [look::city_shader_source(), crate::hybrid_rooms::draw_source(), blend(f)])))
        };
        let (off, on) = (sources(true, false), sources(true, true));
        for (name, src) in ["city", "near rooms", "see-through panes"].into_iter().zip(&on) {
            validate(name, src);
            assert!(!src.contains("COVERING_RELIEF"), "{name}: a block left in");
        }
        for (k, there) in [(0, true), (1, false), (2, true)] {
            assert_eq!([on[k].contains("wh_shade(wh_id"), off[k].contains("wh_shade("), off[k].contains("rm_leaning(")], [there, false, false], "{k}");
        }
        assert!(sources(false, true) == sources(false, false), "no coverings, no difference");
    }

    fn blend(f: ShaderFeatures) -> String {
        look::with_shader_features(ShaderFeatures { glass_rt: true, rt_shadows: true, ..f }, || look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2)))
    }

    /// The lit shares: the counted evening, an empty night, offices emptying after work, none by day.
    #[test]
    fn rooms_light_up_when_people_are_in_them() {
        let at = |hour: f64| with(true, || rooms::drive_look(-20.0, hour, true, true));
        let homes = |hour: f64| rooms::lit_windows_env(at(hour).0, true)[1];
        assert!((0.33..0.37).contains(&homes(18.35)), "{}", homes(18.35));
        assert!(homes(20.5) > 0.3 && homes(23.5) < 0.15 && homes(3.5) < 0.04 && homes(3.5) > 0.01);
        let office = |hour: f64| at(hour).1[0];
        assert!(office(17.5) > office(19.5) && office(19.5) > office(21.5) && office(3.5) < 0.01);
        let noon = with(true, || rooms::drive_look(35.0, 12.0, true, true));
        assert_eq!([noon.0[1], noon.1[0]], [0.0, 0.0]);
        // (the clock runs in every look once a table is read by it)
        assert_eq!(with(true, || rooms::drive_look(35.0, 12.0, true, false)).1[3], 12.0 * 3600.0);
        // off: the drive as it was
        assert!((with(false, || rooms::drive_look(-20.0, 18.35, true, true)).0[1] - 0.590).abs() < 0.005);
    }

    #[test]
    fn televisions_are_watched_in_the_evening() {
        assert!((0.10..0.15).contains(&screens(20.5)) && screens(3.5) < 0.01);
    }

    fn validate(label: &str, src: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    /// The painted and the near 3D rooms compose and validate with either switch, both and neither;
    /// with neither, none of their text is left.
    #[test]
    fn the_rooms_validate_with_people_and_habits() {
        let hybrid = ShaderFeatures { hybrid_rooms: true, window_sunlight: true, ..ShaderFeatures::ALL };
        for (glass, f) in [("plain", hybrid), ("window glass", ShaderFeatures { window_glass: true, ..hybrid })] {
            for (people, habits) in [(false, false), (true, false), (false, true), (true, true)] {
                room_people::with(people, || {
                    with(habits, || {
                        look::with_shader_features(f, || {
                            for (name, src) in [("city", look::city_shader_source()), ("near rooms", crate::hybrid_rooms::draw_source())] {
                                let label = format!("{name}, {glass}, people {people}, habits {habits}");
                                assert_eq!([src.contains("fn rp_meet("), src.contains("rp_over(") && name == "city"], [people, people && name == "city"], "{label}");
                                assert_eq!(src.contains("fn wh_cover("), habits, "{label}");
                                assert_eq!(src.contains("fn bh_r("), people || habits, "{label}");
                                assert!(!src.contains("ROOM_PEOPLE") && !src.contains("WINDOW_HABITS"), "{label}: a block left in");
                                if glass == "window glass" || people || habits {
                                    validate(&label, &src);
                                }
                            }
                        })
                    })
                });
            }
        }
        // without the hybrid rooms there is nowhere to stand
        let none = ShaderFeatures { hybrid_rooms: false, ..hybrid };
        let src = |on: bool| room_people::with(on, || with(on, || look::with_shader_features(none, look::city_shader_source)));
        assert!(src(true) == src(false), "no hybrid rooms, no difference");
    }
}
