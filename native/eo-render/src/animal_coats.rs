//! (`--animal-coats`, off by default) Fur and feathers are rough and matte
//! (agents_draw.wgsl `ag_animal_coat`): the animals' baked maps hold near-mirror
//! and part-metal texels that drew sharp highlights and reflections, their warm
//! coats are more orange than fawn and their grey feathers are strongly blue.

pub const SWITCHES: [&str; 2] = ["--animal-coats", "--no-animal-coats"];
const OFF: &str = "const SF_ANIMAL_COATS: bool = false;";
const ON: &str = "const SF_ANIMAL_COATS: bool = true;";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    let on = std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == SWITCHES[0]);
    crate::lab::toggle_bool("animal_coats", on)
}

/// `source` (the agents' draw text) with the coats' rule turned on or left.
pub(crate) fn source(source: String, on: bool) -> String {
    if on { source.replacen(OFF, ON, 1) } else { source }
}

#[cfg(test)]
mod tests {
    #[test]
    fn animal_coats_turns_one_constant_of_the_agents_draw_text() {
        let text = include_str!("agents_draw.wgsl");
        assert_eq!(text.matches(super::OFF).count(), 1);
        assert_eq!(super::source(text.into(), false), text);
        assert!(super::source(text.into(), true).contains(super::ON));
    }
}
