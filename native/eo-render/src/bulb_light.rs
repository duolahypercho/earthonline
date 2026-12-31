//! `--bulb-light` (off; lab toggle `bulb_light`): a plan's lamp in true candela gives them, and all round.
//!
//! Two things took light from a bulb. Its candela were multiplied by its colour, whose largest
//! channel is 1: at 2700 K that colour is 0.52 bright, so an 800 lm bulb gave 418. And every lamp
//! went to the shaders as a tube that shines down (`INTERIOR_TUBE_Y_KIND`): a twentieth of the light
//! straight up, so no light on the ceiling over an open shade. With the switch the colour is brought
//! to a luminance of 1, and a lamp that names no direction of its own goes without one: every
//! shader's lobe is then 1 (`dot` with a zero vector, above each lobe's inner cosine). What the
//! shade keeps back is the traced shadow's to say.
//!
//! Two more kept it in. The rays to a lamp ended 6 cm (2 cm from a lit surface) before its middle, so
//! the lamp's own globe or bulb stood in their way and it gave no light at all: they end at its glass
//! now, `out_to` metres from the middle, read from the item's own mesh. And a third of a square metre
//! was added to every distance squared, as for a market's trough: a bulb's light at 60 cm was half of
//! what it is. A bulb's record carries its glass as a size below 0 (`// sf:BULB_LIGHT`).
//!
//! Only plans with `true_lux`; lamps whose plan gives an `aim` keep it, and their old size.
use crate::shop_lights::GpuShopLight;

pub const SWITCHES: [&str; 2] = ["--bulb-light", "--no-bulb-light"];
const TOGGLE: &str = "bulb_light";
const DOWN: [f64; 3] = [0.0, 0.0, -1.0];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn asked() -> bool {
    crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
}

pub fn on() -> bool {
    crate::lab::toggle_bool(TOGGLE, asked())
}

/// The launch names it: a lamp's glass gets its lit copy (`glass_nits`) when the items are read.
pub fn launched() -> bool {
    asked()
}

/// How bright a lamp's glass is (cd/m2) that sends `candela` out all round: over a convex shape's
/// mean face, a quarter of its surface. `half` are its half sizes, as an ellipsoid's.
pub fn glass_nits(candela: f64, half: [f64; 3]) -> f64 {
    const P: f64 = 1.6075; // Knud Thomsen's surface of an ellipsoid, within 1.1 %
    let [a, b, c] = half.map(|h| h.max(0.005).powf(P));
    let surface = 4.0 * std::f64::consts::PI * ((a * b + a * c + b * c) / 3.0).powf(1.0 / P);
    4.0 * candela / surface
}

/// What a fabric lampshade lets through of the light on it. INFERRED (no measured linen shade
/// found): pale linen and parchment shades are usually put at a quarter to a third.
pub const SHADE_THROUGH: f64 = 0.3;
/// The light going to and fro inside a shade before it leaves (pale inside, open top and bottom).
/// INFERRED.
pub const SHADE_INSIDE: f64 = 1.6;

/// How bright a shade of mean radius `radius_m` round a lamp of `candela` is seen from outside
/// (cd/m2): the share let through of the illuminance on its inner face, sent on as a matte face.
pub fn shade_nits(candela: f64, radius_m: f64) -> f64 {
    let r = radius_m.max(0.05);
    SHADE_THROUGH * SHADE_INSIDE * candela / (r * r) / std::f64::consts::PI
}

/// Whether the shaders know a bulb's size: asked for, or a lab that may turn it on.
/// A diffuse cylindrical shade around a centred isotropic bulb. The band
/// covers 4π sin(atan(h/2r)) steradians. Divide transmitted flux by the
/// side area and π to get exit luminance. No unmeasured cavity gain.
pub fn fabric_nits(candela: f64, radius_m: f64, height_m: f64) -> f64 {
    let r = radius_m.max(0.05);
    let slant = r.hypot(height_m.max(0.0) * 0.5);
    SHADE_THROUGH * candela.max(0.0) / (std::f64::consts::PI * r * slant)
}

pub(crate) fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// The farthest a lamp's glass is looked for from its middle (m): a larger globe than any home's.
pub const GLASS_WITHIN_M: f32 = 0.5;

/// `l`, a lamp in true candela whose plan aims it along `aim` (plan x, plan y, up), as a bulb whose
/// glass reaches `out_to` metres from its middle.
pub fn bulb(l: GpuShopLight, aim: [f64; 3], out_to: f32) -> GpuShopLight {
    let bright = l.colour[0] * 0.2126 + l.colour[1] * 0.7152 + l.colour[2] * 0.0722;
    if bright <= 0.0 {
        return l;
    }
    let round = aim == DOWN;
    let (dir, area) = if round { ([0.0; 3], -out_to.clamp(0.02, GLASS_WITHIN_M)) } else { (l.dir, l.area) };
    GpuShopLight { colour: l.colour.map(|c| c / bright), dir, area, ..l }
}

/// Whether `l` is a record `bulb` made: no direction, its glass for its size.
pub(crate) fn is_bulb(l: &GpuShopLight) -> bool {
    l.area < 0.0 && l.dir == [0.0; 3]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shop_lights::{INTERIOR_TUBE_Y_KIND, in_true_lux, interior_practical};

    #[test]
    fn a_table_lamps_shade_is_brighter_than_the_wall_beside_it() {
        // an 800 lm bulb (63.7 cd) in a 38 cm shade: some 340 cd/m2; the wall above it reads 44
        let l = shade_nits(63.7, 0.17);
        assert!(l > 250.0 && l < 500.0, "{l}");
    }

    #[test]
    fn shade_flux_is_the_intercepted_fraction_of_bulb_flux() {
        use std::f64::consts::PI;
        let (r, h) = (0.15, 0.4);
        let area = 2.0 * PI * r * h;
        let flux = fabric_nits(70., r, h) * PI * area;
        assert!((flux / (4.0 * PI * 70.) - 0.8 * SHADE_THROUGH).abs() < 1e-12);
        assert!(fabric_nits(70., r, 2. * h) < fabric_nits(70., r, h));
        assert_eq!(fabric_nits(0., 0., 0.), 0.);
    }

    #[test]
    fn a_bulb_gives_its_candela_all_round() {
        let lamp = in_true_lux(interior_practical([0.0; 3], [0.0, -1.0, 0.0], [1.0, 0.425, 0.0889], 63.7, 6.0, 0.03, INTERIOR_TUBE_Y_KIND, false));
        let luminance = |l: &GpuShopLight| (l.colour[0] * 0.2126 + l.colour[1] * 0.7152 + l.colour[2] * 0.0722) * l.candela;
        assert!((luminance(&lamp) / 63.7 - 0.523).abs() < 0.001, "what it was: {}", luminance(&lamp));
        let round = bulb(lamp, DOWN, 0.19);
        assert_eq!((round.area, is_bulb(&round), is_bulb(&lamp)), (-0.19, true, false));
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
        let spot = bulb(lamp, [0.0, 1.0, 0.0], 0.19);
        assert_eq!((spot.dir, spot.area), (lamp.dir, lamp.area), "a spot keeps its aim");
        assert_eq!(bulb(GpuShopLight { colour: [0.0; 3], ..lamp }, DOWN, 0.19).dir, lamp.dir);
        // the traced hits' own list takes it as it is, and still no lamp that is broken
        let traced = crate::rt_scene::RtInteriorLight::from_shop_light(&round).expect("a bulb is a lamp");
        assert_eq!((traced.size_cone_kind[0], traced.dir_pad), (-0.19, [0.0; 4]));
        assert!(crate::rt_scene::RtInteriorLight::from_shop_light(&GpuShopLight { area: -0.19, ..lamp }).is_none());
        assert!(crate::rt_scene::RtInteriorLight::from_shop_light(&GpuShopLight { dir: [0.0; 3], ..lamp }).is_none());
    }

    #[test]
    fn a_lamps_glass_is_as_bright_as_its_light_over_its_face() {
        // a globe: candela over its disc
        let globe = glass_nits(63.7, [0.2; 3]);
        assert!((globe / (63.7 / (std::f64::consts::PI * 0.04)) - 1.0).abs() < 1e-6, "{globe}");
        assert!(glass_nits(63.7, [0.165, 0.055, 0.165]) > globe, "a flatter bowl has less face");
    }

    /// Every ray to a lamp ends at a bulb's glass, and the shaders without the switch know no bulb.
    #[test]
    fn a_bulbs_own_glass_does_not_stand_in_its_light() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use wgpu::naga;
        let f = ShaderFeatures {
            rt_gi: true, rt_reflect: true, surface_lighting: true, dynamic_lighting: true, source_lighting: true, restir_di: true,
            interior_volumes: true, supermarket: true, light_field: true, radiance_cache: true, phys_sky: true, house_cycles_pbr: true,
            physical_materials: true, rt_refine: true, ..ShaderFeatures::NONE
        };
        let texts = |on: bool| {
            FORCED.set(Some(on));
            let t = with_shader_features(f, || [crate::restir_di::shader_source(), crate::rt_gi::shader_source()]);
            FORCED.set(None);
            t
        };
        let (off, on) = (texts(false), texts(true));
        for (i, (off, on)) in off.iter().zip(&on).enumerate() {
            assert!(!off.contains("--bulb-light") && !off.contains("size < 0.0"), "text {i}");
            assert_eq!(on.matches("if (size < 0.0) { return max(distance_squared, size * size); }").count(), 1, "text {i}");
            assert_eq!(on.matches("- max(min(0.02, 0.05 * dist), glass)").count(), 1, "text {i}: the rays from lit surfaces");
            let module = naga::front::wgsl::parse_str(on).unwrap_or_else(|e| panic!("text {i}: {}", e.emit_to_string(on)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|e| panic!("text {i}: {e:?}"));
        }
        assert_eq!(on[0].matches("let pad = max(min(0.06, 0.05 * dist), -li.size);").count(), 1, "the rays from the picture");
    }

    #[test]
    fn the_tubes_lobe_is_what_the_test_takes() {
        let s = include_str!("sky_lights.wgsl");
        assert!(s.contains("l.cos_outer = -1.10;\n        l.cos_inner = -0.40;"));
    }
}
