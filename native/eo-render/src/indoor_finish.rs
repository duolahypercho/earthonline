//! `--indoor-finish`: the weather, the street's dirt, the stone trim and the joints of an outer
//! wall stay outdoors.
//!
//! The city's walls take rain streaks, splash, ground dirt, stone courses and stucco joints by
//! their kind and their height over the ground. None of it asks on which side of a wall a surface
//! is, so a room got a granite base, rain streaks and a dark joint 0.36 m over its floor. A
//! surface that faces the inside of an interior volume (interior_volumes.rs) sealed from the sky
//! takes none of them: no rain falls there. A finish that flattens its scan's relief there fills
//! the scan's pits as much (cc0.wgsl `room_relief`): a room's smooth paint is drawn from the
//! outdoor stucco's scan and kept its black pits. The rule knows no building and no place. The volume
//! is looked up once a fragment (draw.wgsl `ivf_look`), and the bounds test in front of it ends
//! the look-up out in the street.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--indoor-finish", "--no-indoor-finish"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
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
