//! (`--furnished-rooms`, off by default; `--no-furnished-rooms`) The lived-in rooms behind windows
//! (eo-assets furnished_rooms.rs) in place of the first set, at twice its detail. A home's room is
//! seen at its own size, not stretched to its window; its paint is its own; and at night it is lit
//! as its own lamps lit it when it was baked, with no lamp put in besides. Read at start-up: the
//! rooms are textures, and their sizes constants of the shaders.

use eo_assets::furnished_rooms::{self as set, Room};
use eo_assets::interiors::HybridRoomAtlas;
use std::sync::{Arc, OnceLock};

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--furnished-rooms", "--no-furnished-rooms"];

/// Whether `args` ask for them (the last of the two wins).
fn asked(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// The rooms' pictures, or why they are not drawn. One answer for the shaders, the atlas and the 3D
/// rooms, given before the first of them asks: the shaders are built before the atlas is uploaded, so
/// pictures that fail to load later would leave the shaders reading the first set as furnished.
type Set<A> = Result<Arc<A>, String>;
static SET: OnceLock<Set<HybridRoomAtlas>> = OnceLock::new();

/// Loads them if they are asked for. The renderer calls it before it builds a shader; `bc7` is whether
/// its device reads block-compressed textures.
pub(crate) fn load(bc7: bool) -> &'static Set<HybridRoomAtlas> {
    SET.get_or_init(|| {
        let set = decide(asked(&std::env::args().collect::<Vec<_>>()), crate::look::shader_features().hybrid_rooms, || {
            let atlas = set::load_cached(Some(&eo_assets::default_cache_dir()), bc7).map_err(|e| format!("{e:#}"))?;
            atlas.ok_or_else(|| format!("not baked, or not in {}", set::SET.looked_in()))
        });
        if let Err(why) = &set && why != OFF {
            eprintln!("furnished rooms: {why}; the rooms stay as they were, in the shaders too");
        }
        set
    })
}

const OFF: &str = "off";

fn decide<A>(asked: bool, hybrid: bool, pictures: impl FnOnce() -> Result<A, String>) -> Set<A> {
    match (asked, hybrid) {
        (false, _) => Err(OFF.into()),
        (true, false) => Err("asked for without --hybrid-rooms, whose windows they are drawn in".into()),
        (true, true) => pictures().map(Arc::new).map_err(|why| format!("asked for, not drawn: {why}")),
    }
}

/// Their pictures for the atlas. None: the first set's.
pub(crate) fn atlas() -> Option<Arc<HybridRoomAtlas>> {
    load(true).as_ref().ok().cloned()
}

/// Asked for, and their pictures are loaded.
pub fn on() -> bool {
    load(true).is_ok()
}

/// For the status of a run or of the live game: "on", "off", or why they are not drawn though asked for.
pub fn status() -> &'static str {
    load(true).as_ref().map_or_else(|why| why.as_str(), |_| "on")
}

/// What rooms.wgsl reads them with.
pub(crate) fn wgsl() -> String {
    text(rooms_of(load(true)))
}

fn rooms_of<A>(set: &Set<A>) -> Option<&'static [Room]> {
    set.is_ok().then(|| set::manifest().rooms.as_slice())
}

/// How bright `room` is beside the others of its kind (offices, homes, lobbies, shops), as its own
/// lamps light it: a bar is a fifth of a bakery. The mean of a kind is 1.
fn bright(all: &[Room], room: &Room) -> f32 {
    let kind = |r: &Room| [8, 16, 18].iter().filter(|first| r.room >= **first).count();
    let same: Vec<f32> = all.iter().filter(|r| kind(r) == kind(room)).map(|r| r.mean).collect();
    room.mean * same.len() as f32 / same.iter().sum::<f32>()
}

/// The same for a set of rooms, or without one: a wall's pixels and levels as the first set has them.
fn text(rooms: Option<&[Room]>) -> String {
    let list = |per: &dyn Fn(&Room) -> String| match rooms {
        Some(r) => r.iter().map(per).collect::<Vec<_>>().join(", "),
        None => vec![per(&Room { room: 0, name: String::new(), size: [1.0; 3], light: [1.0; 5], mean: 1.0 }); 24].join(", "),
    };
    let wall = if rooms.is_some() { (set::RES / 2) as f32 } else { eo_assets::interiors::HYBRID_ATLAS_QUAD as f32 };
    let row = |v: &[f32]| v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(", ");
    format!(
        "const RM_FURNISHED: bool = {};\nconst RM_HYB_WALL_PX: f32 = {:?};\nconst RM_HYB_LOD: f32 = {:?};\nconst FR_SIZE = array<vec3<f32>, 24>({});\nconst FR_LIGHT = array<array<f32, 5>, 24>({});\nconst FR_MEAN = array<f32, 24>({});\nconst FR_BRIGHT = array<f32, 24>({});\n{}",
        rooms.is_some(),
        wall,
        wall.log2() - 2.5, // half a level short of the last
        list(&|r| format!("vec3<f32>({})", row(&r.size))),
        list(&|r| format!("array<f32, 5>({})", row(&r.light))),
        list(&|r| format!("{:?}", r.mean)),
        list(&|r| format!("{:?}", rooms.map_or(1.0, |all| bright(all, r)))),
        crate::shader_src::live_wgsl!("furnished_rooms.wgsl"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgsl_cpu::{Shader, V};

    #[test]
    fn they_are_off_and_the_last_switch_wins() {
        let a = |s: &[&str]| asked(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--furnished-rooms"]) && !a(&["--furnished-rooms", "--no-furnished-rooms"]) && a(&["--no-furnished-rooms", "--furnished-rooms"]));
    }

    /// The shaders and the atlas follow one answer: pictures that do not load leave both with the first
    /// set, and the status says why. Only pictures that loaded make both furnished.
    #[test]
    fn pictures_that_fail_to_load_furnish_nothing() {
        let broken = || Err::<u8, _>("furnished/08-c.png: sha256 differs".to_string());
        for (set, says) in [
            (decide(true, true, broken), "sha256 differs"),
            (decide(true, false, || Ok(1u8)), "--hybrid-rooms"),
            (decide(false, true, || -> Result<u8, String> { panic!("loaded though not asked for") }), OFF),
        ] {
            assert_eq!(text(rooms_of(&set)), text(None), "the first set's shaders");
            assert!(set.as_ref().is_err_and(|why| why.contains(says)), "{set:?}");
        }
        let set = decide(true, true, || Ok(7u8));
        assert_eq!(set.as_deref(), Ok(&7));
        assert!(text(rooms_of(&set)).contains("RM_FURNISHED: bool = true;") && text(None).contains("RM_FURNISHED: bool = false;"));
        assert!(!on() && atlas().is_none() && status() == OFF, "a test run asks for none");
    }

    /// Twenty-four rooms as the packing script lists them.
    fn rooms() -> Vec<Room> {
        let room = |i: u32| Room {
            room: i,
            name: String::new(),
            size: if (8..16).contains(&i) { [3.4, 2.85, 4.1] } else { [5.7, 2.97, 8.1] },
            light: [0.8, 0.5 + 0.05 * i as f32, 1.1, 1.8, 0.7],
            mean: 0.3 + 0.1 * i as f32,
        };
        (0..24).map(room).collect()
    }

    /// The city's shader validates with them, whoever and whatever else is in the rooms; without
    /// them it has the first set's own numbers.
    #[test]
    fn the_rooms_validate_furnished() {
        use crate::look::{self, ShaderFeatures};
        let furnished = text(Some(&rooms()));
        let hybrid = ShaderFeatures { hybrid_rooms: true, window_sunlight: true, ..ShaderFeatures::ALL };
        for (glass, f) in [("plain", ShaderFeatures { window_glass: false, ..hybrid }), ("window glass", ShaderFeatures { window_glass: true, ..hybrid })] {
            for lived_in in [false, true] {
                let off = crate::room_people::with(lived_in, || crate::window_habits::with(lived_in, || look::with_shader_features(f, look::city_shader_source)));
                assert_eq!(off.matches(&text(None)).count(), 1, "{glass}");
                assert!(off.contains("RM_FURNISHED: bool = false;") && off.contains("RM_HYB_WALL_PX: f32 = 256.0;") && off.contains("RM_HYB_LOD: f32 = 5.5;"));
                for src in [off.replace(&text(None), &furnished), off.replace(&text(None), &furnished).replace("const RM_REAL_WIN: bool = false;", "const RM_REAL_WIN: bool = true;")] {
                    assert!(src.contains("RM_HYB_WALL_PX: f32 = 512.0;") && src.contains("RM_HYB_LOD: f32 = 6.5;"));
                    crate::cache_visibility_test::validate(&src);
                }
            }
        }
    }

    fn shader() -> Shader {
        Shader::new(wgpu::naga::front::wgsl::parse_str(&text(Some(&rooms()))).unwrap_or_else(|e| panic!("{e}")))
    }

    /// A dim room is dimmer than a bright one, and a street of them as bright as before.
    #[test]
    fn a_room_is_as_bright_as_its_own_lamps() {
        let all = rooms();
        for kind in [0..8, 8..16, 16..18, 18..24] {
            let of: Vec<f32> = all[kind.clone()].iter().map(|r| bright(&all, r)).collect();
            assert!((of.iter().sum::<f32>() / of.len() as f32 - 1.0).abs() < 1e-5, "{kind:?}: {of:?}");
            assert!((of[1] / of[0] - all[kind.start + 1].mean / all[kind.start].mean).abs() < 1e-5, "{kind:?}: {of:?}");
        }
    }

    /// Paint and lamplight baked together as the script bakes them come apart again.
    #[test]
    fn a_walls_paint_and_its_lamplight_come_apart() {
        let s = shader();
        let all = rooms();
        for (room, face) in [(8usize, 3usize), (11, 1), (15, 0), (2, 4)] {
            let r = &all[room];
            for paint in [[0.1f32, 0.2, 0.05], [0.42, 0.55, 0.5], [0.8, 0.78, 0.72]] {
                for lamps in [0.05f32, 0.4, 1.0, 2.5, 8.0] {
                    let light = lamps * r.mean;
                    let held = 0.08 + 0.92 * light / (light + 0.85);
                    let shade = (lamps / r.light[face]).clamp(0.03, 2.2).powf(0.6);
                    let lit = paint.map(|p| p * shade);
                    let top = lit.iter().fold(0f32, |a, b| a.max(*b));
                    let k = if top > 0.6 { (0.6 + 0.32 * (1.0 - (-(top - 0.6) / 0.32).exp())) / top } else { 1.0 };
                    // (as 8 bits hold the light; the colours' own steps are left out)
                    let held = (held * 255.0).round() / 255.0;
                    let got = s.call("fr_wall", vec![V::vec(&lit.map(|x| x * k)), V::F(held), V::I(room as i32), V::I(face as i32)]).unwrap();
                    let (own, fell) = (got.list()[s.member("FrWall", "paint")].floats(), got.list()[s.member("FrWall", "lamps")].f());
                    assert!((fell / lamps - 1.0).abs() < 0.08, "room {room}: {lamps} came back as {fell}");
                    for (a, b) in own.iter().zip(paint) {
                        assert!((a / b - 1.0).abs() < 0.08, "room {room} face {face}, {lamps} of the mean: {paint:?} came back as {own:?}");
                    }
                }
            }
        }
    }

    /// A home's room is as large as it was built, and the window stands in its front wall.
    #[test]
    fn the_window_stands_in_the_front_wall() {
        let s = shader();
        for w in [0.5f32, 0.9, 1.6, 2.6, 3.4, 5.0] {
            for h in [0.6f32, 1.2, 1.8, 2.4, 3.2] {
                for roll in [0.0f32, 0.3, 1.0] {
                    let got = s.call("fr_home", vec![V::I(9), V::F(w), V::F(h), V::F(roll)]).unwrap();
                    let at = |n: &str| got.list()[s.member("FrRoom", n)].clone();
                    let (left, sill, size) = (at("left").f(), at("sill").f(), at("size").floats());
                    assert!(left > 0.149 && left + w < size[0] - 0.149, "{w} m wide, {roll}: {left} in {size:?}");
                    assert!((0.1..=0.75).contains(&sill) && sill + h < size[1] - 0.11, "{h} m high: {sill} in {size:?}");
                    assert!(w > 3.1 || size[0] == 3.4, "stretched to {size:?}");
                    assert!(h > 2.6 || size[1] == 2.85, "stretched to {size:?}");
                    assert_eq!(size[2], 4.1);
                }
            }
        }
    }
}
