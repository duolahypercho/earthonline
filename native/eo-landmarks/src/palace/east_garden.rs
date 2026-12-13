//! Shrub beds seen across the lagoon. Centred in the strips between
//! sf-lots-parks water r7471537 and the sf-city paths. Crown dimensions,
//! colour groups and individual roots are inferred from the morning view.

use super::super::Palace;
use super::{along, blade, limb, offset};
use crate::geometry::{shade, srgb_hex};
use crate::vegetation::hash;
use Colour::{Bronze, Green};
use std::f64::consts::TAU;

#[derive(Clone, Copy)]
enum Colour {
    Bronze,
    Green,
}

// Plan x and z, crown radius and height, in metres. Leave breaks at
// the walking routes and where willow branches trail into the water.
const BEDS: &[(f64, f64, f64, f64, Colour)] = &[
    // Below the southwest gallery.
    (-2540.32, -2692.85, 1.03, 1.2, Green),
    (-2544.36, -2695.18, 1.1, 1.38, Bronze),
    (-2546.0, -2696.1, 1.24, 1.54, Bronze),
    (-2547.15, -2697.23, 0.87, 1.26, Bronze),
    (-2550.7, -2700.35, 0.86, 1.27, Green),
    (-2552.18, -2701.77, 1.1, 1.17, Green),
    (-2555.29, -2704.84, 1.01, 1.64, Green),
    (-2558.71, -2708.13, 1.27, 1.46, Green),
    (-2559.63, -2709.8, 1.1, 1.51, Bronze),
    (-2560.32, -2711.59, 1.06, 1.33, Bronze),
    (-2560.47, -2714.05, 1.22, 1.25, Bronze),
    // Inside the southern inlet.
    (-2513.63, -2731.31, 0.93, 1.04, Bronze),
    (-2513.02, -2732.98, 1.1, 1.01, Bronze),
    (-2512.42, -2734.85, 1.04, 1.05, Green),
    (-2511.78, -2735.4, 0.83, 0.76, Green),
    (-2511.37, -2738.31, 1.12, 1.17, Green),
    (-2510.83, -2740.69, 0.98, 1.03, Green),
    (-2510.42, -2742.85, 0.98, 0.97, Green),
    (-2509.58, -2744.88, 0.84, 1.01, Green),
    // Bronze group under the first willow.
    (-2509.7, -2745.42, 1.14, 1.33, Bronze),
    (-2509.17, -2746.79, 1.2, 1.65, Bronze),
    (-2509.28, -2747.83, 0.95, 1.51, Bronze),
    (-2508.74, -2748.43, 1.02, 1.44, Bronze),
    (-2508.44, -2749.36, 1.18, 1.36, Bronze),
    (-2508.1, -2750.53, 0.95, 1.12, Green),
    (-2507.75, -2751.94, 0.74, 0.9, Green),
    // Lower green crowns in front of the central arch.
    (-2506.66, -2755.42, 0.88, 0.86, Green),
    (-2506.2, -2757.06, 0.92, 1.07, Green),
    (-2506.29, -2758.47, 1.07, 1.02, Green),
    (-2505.68, -2759.22, 1.07, 0.82, Green),
    (-2506.22, -2760.14, 1.03, 0.87, Green),
    (-2505.49, -2760.89, 0.9, 0.69, Green),
    (-2506.14, -2762.25, 0.89, 0.74, Green),
    (-2506.06, -2763.49, 1.07, 0.94, Green),
    (-2506.26, -2764.77, 0.95, 0.88, Green),
    // Northern shoulder of the peninsula.
    (-2507.42, -2764.91, 0.97, 1.06, Bronze),
    (-2508.1, -2766.4, 1.07, 1.27, Bronze),
    (-2508.09, -2767.8, 1.12, 1.04, Bronze),
    (-2509.05, -2768.54, 0.93, 1.14, Green),
    (-2509.8, -2769.87, 1.21, 1.27, Green),
    (-2510.56, -2771.67, 1.02, 1.15, Green),
    (-2511.49, -2772.87, 1.08, 1.32, Green),
    (-2512.28, -2774.65, 0.8, 0.83, Bronze),
    (-2513.52, -2776.26, 0.79, 1.05, Bronze),
    (-2514.3, -2777.58, 0.73, 0.97, Bronze),
    (-2515.27, -2778.92, 0.76, 1.09, Bronze),
    (-2515.81, -2780.12, 0.55, 0.94, Bronze),
    // Return towards the north gallery.
    (-2520.28, -2785.59, 0.77, 0.87, Green),
    (-2521.97, -2787.44, 0.79, 0.82, Green),
    (-2525.44, -2790.91, 0.71, 0.88, Bronze),
    (-2526.19, -2791.74, 0.59, 0.72, Bronze),
    (-2532.29, -2795.81, 0.82, 1.15, Green),
    (-2534.84, -2796.15, 1.21, 1.44, Green),
    (-2536.57, -2796.45, 0.89, 1.29, Green),
    (-2538.14, -2796.41, 1.11, 1.01, Bronze),
    (-2541.82, -2796.06, 1.04, 1.03, Green),
    (-2543.5, -2795.61, 0.94, 1.47, Green),
    (-2563.66, -2815.6, 0.69, 0.85, Green),
    (-2561.43, -2818.89, 0.84, 0.93, Bronze),
    (-2560.07, -2820.47, 0.78, 1.15, Bronze),
];

pub(super) fn build(p: &mut Palace, ground: &dyn Fn(f64, f64) -> f64) {
    let wood = srgb_hex(0x68513a);
    for &(x, z, radius, h, colour) in BEDS {
        // In the detailed garden the inlet reeds continue round this bend.
        if super::super::garden() && z < -2815. && matches!(colour, Bronze) {
            continue;
        }
        let seed = (x * 100.).round() as i64;
        let draw = |i, k| hash(seed, i, k);
        let [x, z] = eo_data::groundscale::plan([x, z]);
        let root = [x, ground(x, z) - 0.09, z];
        let (inner, outer) = match colour {
            Bronze => (srgb_hex(0x633623), srgb_hex(0xa65432)),
            Green => (srgb_hex(0x293d1a), srgb_hex(0x547531)),
        };
        let turn = TAU * draw(0, 20);
        let tone = 0.8 + 0.47 * draw(0, 21);
        let shoots = if radius > 1. { 15 } else { 11 };
        // Shorter, spreading outer canes round off each clump. Light
        // penetrates between the sprays down to the bare lower stems.
        for i in 0..shoots {
            let spread = ((i as f64 + 0.5) / shoots as f64).sqrt();
            let a = turn + i as f64 * 2.4 + 0.43 * draw(i, 22);
            let rise = h * (1.01 - 0.43 * spread * spread + 0.1 * (draw(i, 23) - 0.5));
            let tip = offset(root, a, 0.70 * radius * spread, rise);
            limb(&mut p.bark, root, tip, 0.022, 0.006, wood);
            for j in 0..5 {
                let k = i * 5 + j;
                let t = 0.32 + 0.16 * j as f64 + 0.04 * draw(k, 24);
                let at = along(root, tip, t);
                let mix = 0.69 * t + 0.29 * draw(k, 25);
                let hue = std::array::from_fn(|n| inner[n] + (outer[n] - inner[n]) * mix);
                // A spray shares its base with the cane, with the youngest
                // leaves turned upwards at the growing end.
                for l in 0..7 {
                    let id = k * 7 + l;
                    let az = a + (l as f64 + draw(id, 26)) * TAU / 7.;
                    let length = radius * (0.17 + 0.13 * draw(id, 27));
                    let lift = h * (0.32 * draw(id, 28) - 0.22 + 0.12 * t);
                    let tint = shade(hue, tone * (0.64 + 0.59 * draw(id, 29)));
                    blade(&mut p.leaves, at, az, length, lift, 0.34 * length, tint);
                }
            }
        }
    }
}

#[test]
fn palace_east_garden_keeps_shrub_crowns_off_the_lagoon() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let (_, areas) = crate::plaza::load_areas(&paths.repo_root).unwrap();
    let lagoon = areas.into_iter().find(|a| a.id == crate::palace::LAGOON_ID).unwrap();
    let water = crate::InlandWater::from_areas(vec![lagoon], None, &|_, _| Some(0.), false).unwrap();
    let lake = water.by_id(crate::palace::LAGOON_ID).unwrap();
    for &(x, z, radius, ..) in BEDS {
        let [x, z] = eo_data::groundscale::plan([x, z]);
        assert!(
            !lake.contains(x, z) && lake.edge_distance(x, z) >= radius * eo_data::groundscale::scale(),
            "shrub at {x}, {z}"
        );
    }
}
