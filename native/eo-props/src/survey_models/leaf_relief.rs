//! (`--leaf-relief`) The close leaves' relief and optics, a row a kind of
//! `leaf_shapes::SHAPES` in its order (eo-render props_leaf_relief.wgsl draws
//! them). A new kind of leaf is a row in each of the two tables.
//!
//! Gloss is the GGX perceptual roughness of a face. Measured range: Bousquet,
//! Lacherade, Jacquemoud and Moya (2005), "Leaf BRDF measurements and model
//! for specular and diffuse components differentiation", Remote Sens. Environ.
//! 98, 201-211: Cook-Torrance rms slopes from 0.078 (laurel, the glossiest) to
//! 0.5 (hazel, nearly diffuse) with refractive index 1.2 to 1.7 (as quoted by
//! Habel 2010, "Real-time rendering and animation of vegetation", TU Wien).
//! With GGX alpha taken as the rms slope, perceptual roughness is its square
//! root: 0.28 to 0.71. The specular colour stays the engine's dielectric white
//! (a wax layer of that index reflects no colour). WHERE a kind stands in the
//! range is INFERRED from its leaf's surface as the floras describe it (glossy
//! and leathery, thin and dull, hairy), as are the lower faces (matte: Habel
//! 2010) past the range's matte end.
//!
//! Vein, cup, wave and net are slopes (rise over run). No measurement of them
//! was found: INFERRED from the floras' descriptions (prominently veined,
//! cupped, wavy margin) and kept small.
//!
//! `marked`: the share of leaves that carry insect damage, 73.7 % of the
//! leaves of deciduous and 60.2 % of evergreen species over 14 subtropical
//! trees ("Leaf defenses of subtropical deciduous and evergreen trees to
//! varying intensities of herbivory", PeerJ 16350, 2023,
//! doi:10.7717/peerj.16350; the temperate share for these species was not
//! found, INFERRED the same). The area of a mark is in the shader (3 to 5 %
//! of the blade; woody plants lose 5 to 8 % of leaf area to insects, Kozlov
//! et al. 2015, Turcotte et al. 2014, both from search summaries). The yellow
//! and dry colours are in the shader too, from measured spectra. Palmate
//! leaves are freckled only.
//!
//! `yellow`: the share of leaves yellowing at once in late September (the
//! game's date). INFERRED: the days a leaf spends yellow (14 to 30) over its
//! life (some 200 days deciduous, 1 to 3 years evergreen). It does not follow
//! the calendar.

use super::leaf_shapes::KINDS;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// Set once during argument processing, before any shader is composed.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Needs the drawn leaves (`--leaf-shapes`).
pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed) && super::leaf_shapes::enabled()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafRelief {
    /// The steepest slope of a midrib's flank (side veins 0.6 of it).
    pub vein: f32,
    /// The blade's slope at its margin (negative: domed).
    pub cup: f32,
    /// The margin's waves: their slope, and how many along the blade (1 or more).
    pub wave: f32,
    pub waves: f32,
    /// The upper and the lower face's roughness.
    pub gloss_upper: f32,
    pub gloss_lower: f32,
    /// The lower face's hairs or scales, 0 bare to 1 felted.
    pub hair: f32,
    /// The fine vein net's slope, and its mesh over the polygon's length (0.27 m).
    pub net: f32,
    pub net_cell: f32,
    /// The shares of leaves yellowing, and marked by insects.
    pub yellow: f32,
    pub marked: f32,
}

#[allow(clippy::too_many_arguments)]
const fn leaf(vein: f32, cup: f32, wave: f32, waves: f32, gloss_upper: f32, gloss_lower: f32, hair: f32, net: f32, net_cell: f32, yellow: f32, marked: f32) -> LeafRelief {
    LeafRelief { vein, cup, wave, waves, gloss_upper, gloss_lower, hair, net, net_cell, yellow, marked }
}

/// In `leaf_shapes::SHAPES`' order.
pub const RELIEF: [LeafRelief; KINDS] = [
    //   vein  cup    wave  waves upper lower hair  net   cell   yellow marked
    leaf(0.18, 0.10, 0.08, 3., 0.36, 0.62, 0.05, 0.04, 0.014, 0.03, 0.60), // elliptic
    leaf(0.18, 0.18, 0.08, 2., 0.30, 0.65, 0.20, 0.03, 0.016, 0.03, 0.60), // broad
    leaf(0.25, 0.10, 0.06, 3., 0.48, 0.68, 0.05, 0.06, 0.012, 0.06, 0.74), // deciduous
    leaf(0.45, 0.10, 0.15, 3., 0.52, 0.70, 0.10, 0.06, 0.018, 0.06, 0.74), // lobed
    leaf(0.38, 0.10, 0.12, 3., 0.48, 0.70, 0.05, 0.05, 0.015, 0.06, 0.74), // maple
    leaf(0.20, -0.25, 0.20, 3., 0.36, 0.62, 0.10, 0.05, 0.012, 0.03, 0.60), // oak
    leaf(0.10, 0.10, 0.18, 2., 0.58, 0.66, 0.00, 0.00, 0.012, 0.06, 0.74), // fan
    leaf(0.22, 0.12, 0.05, 3., 0.45, 0.65, 0.05, 0.05, 0.012, 0.06, 0.74), // compound
    leaf(0.12, 0.12, 0.00, 1., 0.50, 0.65, 0.00, 0.04, 0.008, 0.06, 0.74), // divided
    leaf(0.15, 0.20, 0.05, 2., 0.50, 0.70, 0.90, 0.02, 0.008, 0.03, 0.60), // narrow
    leaf(0.15, 0.10, 0.05, 3., 0.46, 0.62, 0.00, 0.04, 0.008, 0.06, 0.74), // weeping
    leaf(0.15, 0.05, 0.08, 2., 0.50, 0.50, 0.00, 0.04, 0.012, 0.03, 0.60), // gum (both faces alike)
    leaf(0.08, 0.30, 0.00, 1., 0.40, 0.40, 0.00, 0.00, 0.010, 0.02, 0.20), // pine
    leaf(0.15, 0.10, 0.00, 1., 0.45, 0.60, 0.00, 0.00, 0.010, 0.02, 0.20), // needle
    leaf(0.05, 0.20, 0.00, 1., 0.58, 0.58, 0.00, 0.00, 0.010, 0.02, 0.20), // cypress
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_relief_rows_stay_in_the_measured_range() {
        // sqrt of Bousquet's rms slopes 0.078 and 0.5, to a hundredth
        let gloss = 0.28..=0.71;
        for (r, s) in RELIEF.iter().zip(super::super::leaf_shapes::SHAPES) {
            assert!(gloss.contains(&r.gloss_upper) && gloss.contains(&r.gloss_lower), "{}", s.name);
            assert!(r.gloss_lower >= r.gloss_upper, "{}: a lower face is not the glossier", s.name);
            assert!(r.waves >= 1. && r.net_cell > 0. && r.vein >= 0. && r.cup.abs() < 0.5 && r.wave < 0.5, "{}", s.name);
            // the shader balances the green leaves' colour against the yellow ones'
            assert!(r.yellow >= 0. && r.yellow < 0.25 && (0. ..=1.).contains(&r.marked), "{}", s.name);
        }
        // the evergreen waxy leaves shine; plane, maple and the thin deciduous are half dull
        assert!(RELIEF[1].gloss_upper < RELIEF[0].gloss_upper + 0.01 && RELIEF[0].gloss_upper < RELIEF[3].gloss_upper.min(RELIEF[4].gloss_upper).min(RELIEF[2].gloss_upper));
    }
}
