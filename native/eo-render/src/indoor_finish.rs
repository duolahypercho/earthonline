//! `--indoor-finish`: the weather, the street's dirt, the stone trim and the joints of an outer
//! wall stay outdoors.
//!
//! The city's walls take rain streaks, splash, ground dirt, stone courses and stucco joints by
//! their kind and their height over the ground. None of it asks on which side of a wall a surface
//! is, so a room got a granite base, rain streaks and a dark joint 0.36 m over its floor. A
//! surface that faces the inside of an interior volume (interior_volumes.rs) sealed from the sky
//! takes none of them, nor the run-off and soot of the wall it stands in (facade_age.wgsl
//! `fw_apply`): no rain falls there. Nor does an untextured surface weather there as the city's
//! untagged iron does (geom_polish.wgsl `geom_indoor_pbr`): plaster, chairs and a stair's rail
//! had its rain streaks, rust and chalk. A finish that flattens its scan's relief there fills
//! the scan's pits as much (cc0.wgsl `room_relief`): a room's smooth paint is drawn from the
//! outdoor stucco's scan and kept its black pits. The volume ends just behind the walls' faces, so
//! an upright face that looks into it from inside the wall (a door leaf, a sash, a casing) counts
//! too; a sill's top and an opening's sides do not, on either side of the glass. The rule knows no
//! building and no place. The volume is looked up once a fragment (draw.wgsl `ivf_look`), and the
//! bounds test in front of it ends the look-up out in the street.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--indoor-finish", "--no-indoor-finish"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]))
}

/// The switch, or the lab's toggle `indoor_finish` in a running engine.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    crate::lab::toggle_bool("indoor_finish", on())
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indoor_finish_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-indoor-finish", "--indoor-finish"].into_iter()));
        assert!(!requested(["--indoor-finish", "--no-indoor-finish"].into_iter()));
    }

    /// A room 4 m by 5 m whose box ends 5 cm behind the walls' faces, turned as the avenue is: which
    /// faces the shader counts as the room's.
    #[test]
    fn a_face_that_looks_into_the_room_from_inside_the_wall_is_indoors() {
        use crate::interior_volumes::{IV_SEAL_SKY, InteriorVolume};
        use crate::look::{self, ShaderFeatures};
        use crate::wgsl_cpu::{Shader, V};
        use wgpu::naga;
        FORCED.with(|s| s.set(Some(true)));
        let src = look::with_shader_features(ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE }, || look::city_shader_source_class(look::CITY_GENERAL));
        FORCED.with(|s| s.set(None));
        let mut shader = Shader::new(naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        shader.stub("iv_count", V::U(1));
        shader.stub("iv_possible", V::B(true));
        let (across, back, origin) = ([0.6f64, 0.8], [-0.8f64, 0.6], [30.0f64, -12.0]);
        let volume = InteriorVolume::from_basis(origin, across, back, [4.1, 5.1], 10.0, 12.6, IV_SEAL_SKY).unwrap();
        let fields: &[f32] = bytemuck::cast_slice(std::slice::from_ref(&volume));
        shader.store(&shader.global("lx_interiors"), V::L(vec![V::L(fields.chunks(4).map(V::vec).collect())]));
        // a point of the room's frame (across, up, back) and the way the face looks there
        let indoors = |at: [f64; 3], n: [f64; 3]| {
            let turn = |a: f64, b: f64| [across[0] * a + back[0] * b, across[1] * a + back[1] * b];
            let (p, m) = (turn(at[0], at[2]), turn(n[0], n[2]));
            let args = vec![V::vec(&[(origin[0] + p[0]) as f32, (10.0 + at[1]) as f32, (origin[1] + p[1]) as f32]), V::vec(&[m[0] as f32, n[1] as f32, m[1] as f32])];
            shader.call("ivf_look", args) == Some(V::B(true))
        };
        let (into, out, side, up) = ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(indoors([2.0, 1.2, 0.05], into), "the wall's own face");
        assert!(indoors([2.0, 0.0, 2.0], up), "the floor");
        for deep in [0.05, 0.15, 0.23] {
            assert!(indoors([2.0, 1.2, -deep], into), "a door leaf {deep} m behind the box");
            assert!(!indoors([2.0, 1.2, -deep], out), "the same leaf's street face");
            assert!(!indoors([2.0, 1.2, -deep], side), "the opening's side, on whichever side of its glass");
            assert!(!indoors([2.0, 0.9, -deep], up), "the sill in front of the glass or behind it");
        }
        assert!(!indoors([2.0, 1.2, -0.40], into), "a fence or a wall beyond the house's own");
        assert!(!indoors([2.0, 3.2, -0.10], into), "the storey over the room");
        assert!(!indoors([-0.10, 1.2, -3.0], into), "the street");
    }

    /// The run-off drawn under an unmarked wall's storey lines (facade_age.wgsl `fw_apply`: every
    /// 3.25 m from 0.85 m over the street) ends in an edge, which stood 1.3 m over the floor of a
    /// room one storey up. A street wall keeps it; a room's wall keeps its own paint, whatever its
    /// height and wear.
    #[test]
    fn no_rain_runs_down_a_rooms_wall() {
        use crate::look::{self, AAA_DETAIL, ShaderFeatures};
        use crate::wgsl_cpu::{Shader, V};
        use wgpu::naga;
        FORCED.with(|s| s.set(Some(true)));
        let f = ShaderFeatures { interior_volumes: true, facade_patina: true, aaa_buildings: AAA_DETAIL, ..ShaderFeatures::NONE };
        let src = look::with_shader_features(f, || look::city_shader_source_class(look::CITY_GENERAL));
        FORCED.with(|s| s.set(None));
        let mut shader = Shader::new(naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        shader.stub("amb_on", V::B(false));
        let with = |of: &str, fields: &[(&str, V)]| {
            let mut v = shader.zeros(of);
            let V::L(l) = &mut v else { unreachable!() };
            for (name, value) in fields {
                l[shader.member(of, name)] = value.clone();
            }
            v
        };
        const PAINT: [f32; 3] = [0.62, 0.60, 0.55];
        shader.store(&shader.global("objects"), V::L(vec![with("Object", &[("max", V::vec(&[8.0, 7.2, 0.0])), ("kind", V::U(5))])]));
        shader.store(&shader.global("fa_ages"), V::L(vec![V::vec(&[3.6, 0.0, 0.0, 0.0])]));
        let material = with("Material", &[("flags", V::U(crate::facade::material_flags("interior-smooth-plaster", false, false)))]);
        // before the mark, or the first `forget` takes it along
        let is_indoors = shader.global("ivf_indoors");
        let start = shader.mark();
        // the paint's green left at `h` over the street, a mean along the wall
        let left = |indoors: bool, h: f32| {
            shader.store(&is_indoors, V::B(indoors));
            let of = |along: f32| {
                let s = shader.alloc(with("Surface", &[("albedo", V::vec(&PAINT)), ("rough", V::F(0.8)), ("ao", V::F(1.0))]));
                let (world, n, d) = (V::vec(&[along, h, 0.0]), V::vec(&[0.0, 0.0, 1.0]), V::vec(&[0.002, 0.0, 0.0]));
                shader.call("fw_apply", vec![s.clone(), material.clone(), world, n, V::U(0), V::F(-1.0), V::vec(&[0.0, 0.0]), V::F(0.0), d, V::vec(&[0.0, 0.002, 0.0])]);
                let out = shader.load(&s).list()[shader.member("Surface", "albedo")].floats()[1] / PAINT[1];
                shader.forget(start);
                out
            };
            (0..40).map(|k| of(0.13 * k as f32)).sum::<f32>() / 40.0
        };
        let (under, over) = (left(false, 4.06), left(false, 4.14));
        println!("a street wall under and over the line at 4.10 m: {under:.3} and {over:.3}");
        assert!(under < over - 0.02, "the line this keeps out of rooms: {under} and {over}");
        for h in [0.02, 0.3, 1.0, 2.9, 4.06, 4.14, 5.4, 6.9] {
            assert_eq!(left(true, h), 1.0, "{h} m up");
        }
    }

    /// An untextured, untagged surface out of doors ages as painted iron: streaks, rust, chalk
    /// (`--smooth-uv`). A room's plaster under the same call keeps its paint: its colour within
    /// 2.5 % each way, its hue, its roughness and no metal.
    #[test]
    fn a_rooms_paint_neither_streaks_nor_rusts() {
        use crate::look::{self, ShaderFeatures};
        use crate::wgsl_cpu::{Shader, V};
        use wgpu::naga;
        FORCED.with(|s| s.set(Some(true)));
        let f = ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE };
        let src = crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_SMOOTH_UV, || look::with_shader_features(f, || look::city_shader_source_class(look::CITY_GENERAL)));
        FORCED.with(|s| s.set(None));
        assert!(src.contains("gp_u = geom_indoor_pbr(") && src.contains("let gp_room = ivf_room();"));
        let mut shader = Shader::new(naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        const LIME: [f32; 3] = [0.77, 0.71, 0.56];
        let start = shader.mark();
        // the share of the paint's red and blue left at points of a wall 6 m by 3 m, and its metal
        let mut wall = |room: bool| {
            let mut seen = vec![];
            for k in 0..240 {
                let at = V::vec(&[0.25 * (k % 24) as f32 + 0.07, 0.3 * (k / 24) as f32 + 0.05, 7.0]);
                let (n, paint) = (V::vec(&[0.0, 0.0, 1.0]), V::vec(&LIME));
                let scan = shader.zeros("GeomScanDetail");
                let out = if room {
                    shader.call("geom_indoor_pbr", vec![n, paint, V::F(0.62), V::F(0.0), V::F(1.0), at, V::F(0.004), V::F(4.0), scan])
                } else {
                    shader.call("geom_untextured_pbr", vec![n.clone(), paint, V::F(0.62), V::F(0.0), V::F(1.0), n, at.clone(), at, V::F(0.004), V::F(0.0), V::F(4.0), V::B(false), scan, V::F(0.0), V::U(0), V::U(0), V::B(false)])
                }
                .expect("a surface");
                let field = |name| out.list()[shader.member("GeomUntexturedOut", name)].clone();
                let c = field("albedo").floats();
                seen.push([c[0] / LIME[0], c[2] / LIME[2], field("rough").f(), field("metal").f()]);
                shader.forget(start);
            }
            let of = |i: usize| seen.iter().map(|s| s[i]).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
            [of(0), of(1), of(2), of(3)]
        };
        let (street, room) = (wall(false), wall(true));
        println!("red, blue, roughness and metal left on plaster: street {street:.2?}, room {room:.2?}");
        assert!(street[0].0 < 0.80, "the streaks this keeps out of rooms");
        assert!(room[0].0 > 0.97 && room[0].1 < 1.03 && (room[0].0 - room[1].0).abs() < 0.002);
        assert!(room[2] == (0.62, 0.62) && room[3] == (0.0, 0.0));
    }

    /// A mistake in the shader's own text shows only when it is built, and both switches are off
    /// in a plain run: here they are on, one at a time and together, in every class of the city.
    #[test]
    fn the_city_builds_with_the_indoor_finish_and_masonry_trim() {
        use crate::look::{self, ShaderFeatures};
        use crate::pbr_pipeline as p;
        use wgpu::naga;
        let f = ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE };
        let layers = p::BIT_AGE_MODEL | p::BIT_DECALS_BY_CAUSE | p::BIT_TRIM_SHEETS;
        for (rooms, masonry) in [(false, false), (true, false), (false, true), (true, true)] {
            FORCED.with(|s| s.set(Some(rooms)));
            crate::trim_on_masonry::FORCED.with(|s| s.set(Some(masonry)));
            let built = p::with_mask(layers, || {
                look::with_shader_features(f, || {
                    let mut all: Vec<(String, String)> = [look::CITY_GENERAL, look::CITY_STREET, look::CITY_LANDMARK, look::CITY_SPECIAL, look::CITY_GLASS]
                        .into_iter()
                        .map(|class| (format!("class {class}"), look::city_shader_source_class(class)))
                        .collect();
                    all.push(("blend".into(), look::city_shader_source_blend()));
                    all.push(("probe".into(), look::city_shader_source_probe()));
                    all
                })
            });
            // the wall's joints, its age, its decals, its trim and the look-up itself
            let general = &built[0].1;
            let uses = general.matches("ivf_indoors").count();
            assert!(if rooms { uses >= 7 } else { uses == 0 }, "rooms {rooms}: {uses} uses");
            assert_eq!(general.contains("bldg_ext = bldg_ext && !ivf_indoors"), rooms, "rooms {rooms}");
            // a room's paint fills the scan's pits, over the key light too
            assert_eq!(general.contains("micro_ao = mix(1.0, micro_ao, room_relief)"), rooms, "rooms {rooms}");
            assert_eq!(general.contains("stone_trim = stone_trim && trim_wears("), masonry, "masonry {masonry}");
            // precast cladding grooves: without the switch their strength is the joints' own, set once
            assert_eq!(general.matches("var keep_panel = keep_j;").count(), 1, "masonry {masonry}");
            assert_eq!(general.matches("keep_panel = ").count(), if masonry { 2 } else { 1 }, "masonry {masonry}");
            for (name, src) in &built {
                let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}, rooms {rooms}, masonry {masonry}: {}", e.emit_to_string(src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{name}, rooms {rooms}, masonry {masonry}: {}", e.emit_to_string(src)));
            }
        }
        FORCED.with(|s| s.set(None));
        crate::trim_on_masonry::FORCED.with(|s| s.set(None));
    }
}
