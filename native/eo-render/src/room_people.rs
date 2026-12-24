//! (`--room-people`, off by default; `--no-room-people`) People in the rooms behind the windows:
//! at home on a chair, at the table, on the phone, cooking; in an office at a desk or talking; in a
//! shop looking round; and now and then someone walking by. Each is one of the engine's own street
//! people, drawn beforehand from every 30 degrees with normals and depth (`eo_assets::window_people`),
//! stood in the room as a card and lit by that room's sun, sky and lamps (room_people.wgsl). No
//! figure is a likeness of anyone.
//!
//! How many there are comes from [`crate::building_hours`]: by day anywhere, after dark where the
//! lamps are on. Who, where and until when are draws from the window's own seed and the clock, so
//! two looks at a window agree. A walk-in room keeps its real people; these are seen from outside
//! only, both in the painted rooms (rooms.wgsl) and in the near 3D ones (hybrid_rooms_draw.wgsl).

use crate::building_hours as hours;
use eo_assets::window_people::{self, Figure, Manifest};

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--room-people", "--no-room-people"];

/// Standing heights (m) of the people drawn: the engine's own street people's.
const STANDING_M: [f32; 2] = [1.64, 1.78]; // women, men

/// Residents per home, and rooms with a window per home. estimate: 2.4 a household (the U.S.
/// Census's American Community Survey has 2.3 to 2.5), four or five such rooms in a city flat.
pub(crate) const PER_HOME: f64 = 2.4;
pub(crate) const WINDOW_ROOMS: f64 = 4.5;
/// People in a home's room whose lamps are on. estimate: lamps stay on in rooms just left.
const IN_A_LIT_ROOM: f64 = 0.85;
/// People to a 3 m stretch of an office floor, every desk taken: 18.6 m2 each (ASHRAE 62.1's
/// 5 to 1,000 square feet) over about 8 m of depth behind the glass.
const OFFICE_CELL: f64 = 1.3;
/// People to a 4 m shop bay, 7 m deep, when the schedule is full: ASHRAE 62.1 has 15 to 1,000
/// square feet, 4.7 here, which is for sizing the air. estimate: a third of it is an ordinary day.
const SHOP_BAY: f64 = 1.6;
/// A lobby's, day and night. estimate.
const LOBBY: [f64; 2] = [0.8, 0.3];

/// The figures by what they are doing, in the order the shader holds them.
const HOME_STANDING: &[&str] = &["stand_a", "stand_b", "phone_text", "phone_call"];
const HOME_COOKING: &[&str] = &["counter"];
const HOME_SITTING: &[&str] = &["sofa_a", "sofa_b"];
const HOME_TABLE: &[&str] = &["table_a"];
const OFFICE_DESK: &[&str] = &["desk_a", "desk_b", "desk_c", "desk_d"];
const OFFICE_TALK: &[&str] = &["talk", "listen"];
const WALKING: &[&str] = &["walk_a", "walk_b"]; // a woman, a man
const GROUPS: [(&str, &[&str]); 7] = [
    ("STAND", HOME_STANDING),
    ("COOK", HOME_COOKING),
    ("SOFA", HOME_SITTING),
    ("TABLE", HOME_TABLE),
    ("DESK", OFFICE_DESK),
    ("TALK", OFFICE_TALK),
    ("WALK", WALKING),
];

fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The switch, or the resident lab's `room_people`; never on without the figures.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()));
    SCOPED.get().unwrap_or_else(|| crate::lab::toggle_bool("room_people", on)) && whole(manifest())
}

/// `f` with the switch set on this thread only.
#[cfg(test)]
pub(crate) fn with<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = SCOPED.replace(Some(on));
    let out = f();
    SCOPED.set(was);
    out
}

/// The figures (in a test without them, a stand-in laid out alike, so that the shaders are read).
fn manifest() -> &'static Manifest {
    let man = window_people::manifest();
    #[cfg(test)]
    if man.figures.is_empty() {
        return tests::stand_in();
    }
    man
}

fn figure<'a>(man: &'a Manifest, id: &str) -> Option<&'a Figure> {
    man.figures.iter().find(|f| f.id == id)
}

/// Every figure the shader names is there.
fn whole(man: &Manifest) -> bool {
    GROUPS.iter().flat_map(|(_, ids)| *ids).all(|id| figure(man, id).is_some())
}

/// The figures as extra layers of the room atlas, loaded with the switch or in the lab. The shader
/// finds them at the atlas's end; without them it draws nobody.
pub fn sheet(res: u32, mips: u32, bc7: bool) -> Option<window_people::Sheet> {
    if !(on() || crate::lab::enabled()) {
        return None;
    }
    match window_people::load_cached(Some(&eo_assets::default_cache_dir()), res, mips, bc7) {
        Ok(Some(s)) => {
            eprintln!("room people: {} figures in {} layers {} in {:.0} ms", manifest().figures.len(), s.color_layers.len(), if s.from_cache { "from the cache" } else { "cooked" }, s.ms);
            Some(s)
        }
        Ok(None) => {
            eprintln!("room people: no figures (made by scripts/assets/window-people/render.py); looked in {}", window_people::SET.looked_in());
            None
        }
        Err(e) => {
            eprintln!("room people: refused ({e:#}); nobody is drawn");
            None
        }
    }
}

/// People to expect at `hour`: in any home's window room, in an office cell, in a shop bay, and in
/// an office cell whose lamps are on after dark.
fn expected(hour: f64) -> [f64; 4] {
    let office = OFFICE_CELL * hours::OFFICE_ATTENDANCE * hours::at(&hours::OFFICE_PEOPLE, hour);
    // the few still there sit in the few parts still lit
    let lit = (hours::at(&hours::OFFICE_LAMPS, hour) - hours::OFFICE_NIGHT_LAMPS).max(0.1);
    [
        hours::awake_at_home(hour) * PER_HOME / WINDOW_ROOMS,
        office,
        SHOP_BAY * hours::at(&hours::SHOP_PEOPLE, hour),
        (office / lit).min(OFFICE_CELL),
    ]
}

fn list(v: &[f32]) -> String {
    v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", ")
}

/// room_people.wgsl with its tables, for the shaders that draw rooms (nothing without the switch).
pub fn wgsl() -> String {
    if !on() {
        return String::new();
    }
    let man = manifest();
    let (mut figs, mut groups) = (vec![], String::new());
    for (name, ids) in GROUPS {
        groups.push_str(&format!("const RP_{name}: vec2<u32> = vec2<u32>({}u, {}u);\n", figs.len(), ids.len()));
        for f in ids.iter().filter_map(|id| figure(man, id)) {
            let man_drawn = !f.avatar.contains("female");
            let k = STANDING_M[usize::from(man_drawn)] / f.stature;
            figs.push(format!("    vec4<f32>({}, {}),\n", list(&[f.first as f32, f.frame_w * k, k]), if man_drawn { "1.0" } else { "0.0" }));
        }
    }
    let walks: Vec<String> = WALKING
        .iter()
        .filter_map(|id| figure(man, id))
        .map(|f| {
            let stride = f.stride * STANDING_M[usize::from(!f.avatar.contains("female"))] / f.stature;
            format!("vec2<f32>({})", list(&[stride, stride / f.cycle_s.max(0.1)]))
        })
        .collect();
    let table = |name: &str, of: &str, row: &dyn Fn(f64) -> String| {
        // (an entry stands at the middle of its hour, as in building_hours)
        let rows: String = (0..24).map(|h| format!("    {},\n", row(h as f64 + 0.5))).collect();
        format!("const {name} = array<{of}, 24>(\n{rows});\n")
    };
    format!(
        "\n// sf:HYBRID_ROOMS&ROOM_PEOPLE+\n// generated by room_people.rs wgsl()\n\
         const RP_LAYERS: i32 = {};\n\
         const RP_ROOM_LAYERS: i32 = {};\n\
         const RP_DEPTH: f32 = {:?};\n\
         const RP_PHASES: i32 = {};\n\
         const RP_LIT_HOME: f32 = {IN_A_LIT_ROOM:?};\n\
         const RP_LOBBY: vec2<f32> = vec2<f32>({:?}, {:?});\n\
         {groups}\
         // first cell, metres across the cell, scale to life, 1 a man\n\
         const RP_FIGS = array(\n{});\n\
         // metres a cycle, metres a second\n\
         const RP_WALKS = array({});\n\
         // at home by day, in an office, in a shop, in a lit part of an office after dark\n\
         {}{}{}\n// sf:end\n",
        man.layers,
        eo_assets::interiors::HYBRID_ATLAS_LAYERS,
        man.depth_span,
        figure(man, WALKING[0]).map_or(1, |f| f.phases),
        LOBBY[0],
        LOBBY[1],
        figs.concat(),
        walks.join(", "),
        table("RP_HOURS", "vec4<f32>", &|h| format!("vec4<f32>({})", list(&expected(h).map(|v| v as f32)))),
        table("RP_SITTING", "f32", &|h| format!("{:.4}", hours::sitting_share(h))),
        crate::shader_src::live_wgsl!("room_people.wgsl"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn stand_in() -> &'static Manifest {
        static MAN: std::sync::LazyLock<Manifest> = std::sync::LazyLock::new(|| {
            let (mut first, mut figures) = (0, vec![]);
            for id in GROUPS.iter().flat_map(|(_, ids)| *ids) {
                let (views, phases) = if WALKING.contains(id) { (3, 16) } else { (12, 1) };
                let avatar = if ["stand_b", "phone_call", "sofa_b", "walk_b"].contains(id) { "male" } else { "female" };
                figures.push(format!(
                    r#"{{"id":"{id}","sits":"","first":{first},"views":{views},"phases":{phases},"frame_w":1.0,"height":1.7,"stature":1.7,"stride":1.3,"cycle_s":1.1,"avatar":"{avatar}"}}"#
                ));
                first += views * phases;
            }
            let layers = first / 8;
            let files = vec![r#"{"path":"","bytes":0,"sha256":""}"#; 2 * layers];
            let json = format!(
                r#"{{"schema":"{}","cell":[256,512],"layer":1024,"layers":{layers},"depth_span":1.2,"figures":[{}],"files":[{}]}}"#,
                window_people::SCHEMA,
                figures.join(","),
                files.join(",")
            );
            Manifest::parse(&json).unwrap()
        });
        &MAN
    }

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let on = |a: &[&str]| on_in(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!on(&[]) && !on(&["--play"]) && !on(&["--room-peoples"]));
        assert!(on(&["--room-people"]) && on(&["--no-room-people", "--room-people"]));
        assert!(!on(&["--room-people", "--no-room-people"]));
    }

    /// Every figure the shader names is in the manifest once the pictures are made, laid out as it reads them.
    #[test]
    fn the_figures_are_laid_out_as_the_shader_reads_them() {
        let man = manifest();
        assert!(whole(man) && with(true, on) && !with(false, on));
        for id in GROUPS.iter().flat_map(|(_, ids)| *ids) {
            let f = figure(man, id).unwrap();
            if WALKING.contains(id) {
                assert!(f.views == 3 && f.phases > 1 && f.stride > 0.5 && f.cycle_s > 0.5, "{id}");
                assert_eq!(f.phases, figure(man, WALKING[0]).unwrap().phases, "{id}");
            } else {
                assert_eq!([f.views, f.phases], [12, 1], "{id}: one view every 30 degrees");
            }
            assert!(f.height <= 2.0 * f.frame_w && f.height < f.stature * 1.1, "{id} fits its cell");
            assert!((1.4..2.1).contains(&f.stature), "{id}: {} m", f.stature);
        }
        assert!(figure(man, WALKING[0]).unwrap().avatar.contains("female") && !figure(man, WALKING[1]).unwrap().avatar.contains("female"));
    }

    #[test]
    fn rooms_fill_and_empty_with_their_hours() {
        let e = expected;
        assert!(e(20.5)[0] > 3.0 * e(3.5)[0] && e(20.5)[0] < 0.6);
        assert!(e(10.5)[1] > 0.5 && e(10.5)[1] < 1.0 && e(3.5)[1] == 0.0 && e(12.5)[1] < e(10.5)[1]);
        assert!(e(15.5)[2] > 1.0 && e(22.5)[2] == 0.0);
        for h in 0..48 {
            assert!(e(h as f64 / 2.0).iter().all(|v| (0.0..=SHOP_BAY).contains(v)));
        }
    }
}
