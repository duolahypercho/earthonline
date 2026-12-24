//! `--hero-station-lamps` / `--no-hero-station-lamps` (off): an interior's ceiling lamps light the
//! near heroes with the strength they light the crowd with.
//!
//! Inside an interior volume the hero shaders took 0.26 of each tube lamp (a quarter on strand
//! hair) and then softly capped the sum on skin and cloth. The crowd and every surface take the
//! lamp whole, so in a station, where the lamps are all the light there is, the two nearest people
//! stood almost black beside lit ones. With the switch the factor and the cap are gone; no light
//! is added.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--hero-station-lamps", "--no-hero-station-lamps"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// What the pipelines being made take: the lab toggle `hero_station_lamps`, else the switch.
pub(crate) fn on() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_some_and(|a| a == SWITCHES[0]));
    crate::lab::toggle_bool("hero_station_lamps", asked)
}

#[cfg(test)]
mod tests {
    use super::super::{HeroPeopleFeatures, hero_shader_sources};

    /// Both forms of the hero shaders that take lamps parse and validate, and carry the asked one.
    #[test]
    fn hero_station_lamps_compile_in_and_out() {
        let _toggles = crate::lab::test_toggles();
        let features = HeroPeopleFeatures::from_bits(u32::MAX);
        for on in [false, true] {
            crate::lab::set_toggles(Some([("hero_station_lamps".to_string(), u32::from(on).to_string())].into()));
            let src = hero_shader_sources(features, false);
            crate::lab::set_toggles(None);
            for (name, text) in [("skin", &src.skin), ("eye", &src.eye), ("hair", &src.hair)] {
                assert!(text.contains(&format!("const HF_CROWD_LAMPS: bool = {on};")), "{name}");
                crate::cache_visibility_test::validate(text);
                assert!(!text.contains("0.26, sm_enc)") || text.contains("select(0.26, 1.0, HF_CROWD_LAMPS)"), "{name}");
            }
        }
    }
}
