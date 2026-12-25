//! `--bulb-light` (off; lab toggle `bulb_light`): a plan's lamp in true candela gives them, and all round.
//!
//! Two things took light from a bulb. Its candela were multiplied by its colour, whose largest
//! channel is 1: at 2700 K that colour is 0.52 bright, so an 800 lm bulb gave 418. And every lamp
//! went to the shaders as a tube that shines down (`INTERIOR_TUBE_Y_KIND`): a twentieth of the light
//! straight up, so no light on the ceiling over an open shade. With the switch the colour is brought
//! to a luminance of 1, and a lamp that names no direction of its own goes without one: every
//! shader's lobe is then 1 (`dot` with a zero vector, above each lobe's inner cosine). What the
//! shade keeps back is the traced shadow's to say. Nothing is added to a shader or a pass.
//!
//! Only plans with `true_lux`; lamps whose plan gives an `aim` keep it.
use crate::shop_lights::GpuShopLight;

pub const SWITCHES: [&str; 2] = ["--bulb-light", "--no-bulb-light"];
const TOGGLE: &str = "bulb_light";
const DOWN: [f64; 3] = [0.0, 0.0, -1.0];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn asked() -> bool {
    crate::facade::last_switch(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
}

pub fn on() -> bool {
    crate::lab::toggle_bool(TOGGLE, asked())
}

/// `l`, a lamp in true candela whose plan aims it along `aim` (plan x, plan y, up), as a bulb.
pub fn bulb(l: GpuShopLight, aim: [f64; 3]) -> GpuShopLight {
    let bright = l.colour[0] * 0.2126 + l.colour[1] * 0.7152 + l.colour[2] * 0.0722;
    if bright <= 0.0 {
        return l;
    }
    GpuShopLight { colour: l.colour.map(|c| c / bright), dir: if aim == DOWN { [0.0; 3] } else { l.dir }, ..l }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shop_lights::{INTERIOR_TUBE_Y_KIND, in_true_lux, interior_practical};

    #[test]
    fn a_bulb_gives_its_candela_all_round() {
        let lamp = in_true_lux(interior_practical([0.0; 3], [0.0, -1.0, 0.0], [1.0, 0.425, 0.0889], 63.7, 6.0, 0.03, INTERIOR_TUBE_Y_KIND, false));
        let luminance = |l: &GpuShopLight| (l.colour[0] * 0.2126 + l.colour[1] * 0.7152 + l.colour[2] * 0.0722) * l.candela;
        assert!((luminance(&lamp) / 63.7 - 0.523).abs() < 0.001, "what it was: {}", luminance(&lamp));
        let round = bulb(lamp, DOWN);
        assert!((luminance(&round) - 63.7).abs() < 0.01);
        assert!((round.colour[1] / round.colour[0] - 0.425).abs() < 1e-5, "the same tint");
        // the tube's lobe (sky_lights.wgsl `SHOP_INT_TUBE_Y`): 1 whichever way is asked
        let lobe = |l: &GpuShopLight, to: [f32; 3]| {
            let t = ((l.dir.iter().zip(to).map(|(a, b)| a * b).sum::<f32>() + 1.10) / 0.70).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        assert!(lobe(&lamp, [0.0, 1.0, 0.0]) < 0.06);
        for to in [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]] {
            assert_eq!(lobe(&round, to), 1.0);
        }
        assert_eq!(bulb(lamp, [0.0, 1.0, 0.0]).dir, lamp.dir, "a spot keeps its aim");
        assert_eq!(bulb(GpuShopLight { colour: [0.0; 3], ..lamp }, DOWN).dir, lamp.dir);
    }

    #[test]
    fn the_tubes_lobe_is_what_the_test_takes() {
        let s = include_str!("sky_lights.wgsl");
        assert!(s.contains("l.cos_outer = -1.10;\n        l.cos_inner = -0.40;"));
    }
}
