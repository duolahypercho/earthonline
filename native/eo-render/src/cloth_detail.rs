//! (`--cloth-detail`, off by default; lab toggle `cloth_detail`) Folds, collar,
//! hems and weave mottle on the generated people's clothes, the player's among
//! them, in the crowd pass and the live pass alike (wardrobe.wgsl
//! `cloth_relief`). Their meshes are smooth tubes: this shades what is not
//! modelled, and does not change an outline.

pub const SWITCHES: [&str; 2] = ["--cloth-detail", "--no-cloth-detail"];
const OFF: &str = "const CLOSET_DETAIL: bool = false;";
const ON: &str = "const CLOSET_DETAIL: bool = true;";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    let on = std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == SWITCHES[0]);
    crate::lab::toggle_bool("cloth_detail", on)
}

pub(crate) fn wardrobe(source: String, on: bool) -> String {
    if on { source.replacen(OFF, ON, 1) } else { source }
}

#[cfg(test)]
mod tests {
    #[test]
    fn cloth_detail_turns_one_constant_of_the_wardrobe() {
        let cloth = include_str!("wardrobe.wgsl");
        assert_eq!(cloth.matches(super::OFF).count(), 1);
        assert_eq!(super::wardrobe(cloth.into(), false), cloth);
        assert!(super::wardrobe(cloth.into(), true).contains(super::ON));
        // the live pass takes the text before this mark, the folds with it
        let (live, _) = cloth.split_once("fn skin_grain(").unwrap();
        assert!(live.contains("fn cloth_relief(") && live.contains(super::OFF));
    }
}
