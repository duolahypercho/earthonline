//! Crowns and planted margins of the Palace of Fine Arts lagoon. Locations
//! follow USGS NAIP rgb/r005_c012.jpg (external/aerial/tiles.json) and the
//! walks in sf-city, especially ways 32774720, 32774728 and 461291658.
//! Crown widths, heights and species are inferred. The gallery's tall
//! screen, wooded island and open east lawn follow NRHP 04000659 §7 pp. 4–5.

use super::{Kind, Plant, VegGround};
use crate::props::lidar_trees::{MODEL_CROWN_R_M, model_height_m};
use eo_landmarks::vegetation::{BankForm, TIP_NONE, TREE_LEAF_TINT, field, hash, tree_model};
use eo_landmarks::waterfront::point_in_ring;
use std::f64::consts::TAU;

pub(super) use eo_landmarks::palace::LAGOON_ID as LAGOON;

// Approximate root x,z in the surveyed frame, crown radius and height in metres, species.
// The narrow cypress models stand in for the gallery redwoods.
const TREES: &[(f64, f64, f32, f32, u8)] = &[
    (-2573.7, -2839.0, 3.2, 13., 6),
    (-2576.4, -2826.2, 4.6, 17., 6),
    (-2587.6, -2806.5, 4.8, 18., 6),
    (-2590., -2797.9, 5.4, 19., 6),
    (-2592.9, -2787.7, 4.2, 16., 6),
    (-2595., -2771., 3.7, 14., 6),
    (-2590.5, -2733.2, 5.1, 19., 6),
    (-2587.2, -2724., 5.8, 21., 6),
    (-2582.7, -2714.3, 4.4, 18., 6),
    (-2574.1, -2703.8, 4.6, 19., 6),
    (-2559.8, -2687.2, 4.4, 16., 6),
    (-2541.4, -2677.7, 4.9, 15., 6),
    (-2534., -2672., 3.5, 12., 6),
    // Island and north end of the lagoon.
    (-2483.7, -2873.6, 6.6, 14., 7),
    (-2490.4, -2864.6, 6.9, 15., 0),
    (-2477.9, -2855.9, 7.5, 16., 0),
    (-2483.9, -2841.8, 7.6, 13., 7),
    (-2485.6, -2833.4, 4.7, 8., 10),
    (-2525.1, -2832.2, 3.8, 7., 10),
    (-2523.4, -2883.6, 4.2, 8., 8),
    (-2514.7, -2875.1, 4., 6., 10),
    // East lawn, south entrance and the two flanks of the peninsula.
    (-2444.3, -2832.8, 8.2, 16., 0),
    (-2439., -2839.5, 6.8, 15., 0),
    (-2433.5, -2787.8, 5.7, 11., 7),
    (-2429.7, -2733.8, 4.2, 8., 9),
    (-2435.9, -2663.6, 5.4, 11., 8),
    (-2418.7, -2658.2, 6.8, 14., 0),
    (-2474.6, -2642.3, 4.1, 8., 8),
    (-2511.6, -2772.9, 4., 7., 10),
    (-2524.8, -2727.5, 4.4, 8., 10),
];

// Discontinuous beds along the two inlets, the peninsula, the island
// and the small point on the eastern lawn. Leave the broad walks clear.
const BEDS: &[[f64; 4]] = &[
    [-2504., -2690.5, -2509.3, -2694.9],
    [-2512.3, -2695.7, -2523.9, -2693.0],
    [-2534.6, -2690.5, -2542.9, -2694.5],
    [-2548.1, -2698.8, -2557.3, -2707.3],
    [-2560.3, -2713., -2558.3, -2718.],
    [-2547.2, -2721.9, -2541.7, -2721.9],
    [-2535.8, -2720.7, -2530.8, -2720.0],
    [-2517.1, -2725.8, -2513.9, -2729.7],
    [-2511.9, -2734.9, -2506.7, -2753.3],
    [-2505.3, -2758.1, -2505.1, -2762.0],
    [-2505.8, -2764.9, -2515.2, -2778.8],
    [-2519.3, -2784.6, -2523.9, -2789.6],
    [-2531.6, -2795.7, -2538.1, -2797.1],
    [-2541.3, -2796.6, -2547.7, -2793.7],
    [-2565.3, -2813.1, -2559.6, -2821.0],
    [-2555.9, -2824.4, -2545.4, -2826.2],
    [-2539.7, -2826.3, -2532.1, -2827.2],
    [-2520.6, -2833.3, -2528.2, -2845.9],
    [-2485.1, -2828.1, -2472.4, -2829.4],
    [-2473.1, -2828.9, -2470.4, -2837.0],
    [-2444.6, -2762.7, -2451.2, -2761.],
    [-2452.7, -2749.2, -2449.5, -2743.3],
];

// Keep one candidate per original interval. The same broad growth field
// controls stature and survival, with shorter patches of wear along the lip.
// Sample at the interval centre so adjacent cells always agree on its tuft.
fn walk_lip(
    x: f64,
    z: f64,
    scale: f64,
    growth: f64,
    sample: impl Fn(u32) -> f64,
) -> Option<(f64, f64, f64)> {
    let patch = field(x, z, 0.32 * scale, 1898);
    // Thin individual crowns even in the more vigorous patches. Only
    // the densest patches reach the path for a continuous run.
    let cover = ((0.36 * growth + 0.64 * patch - 0.31) / 0.42).clamp(0., 1.);
    if sample(1899) >= cover {
        return None;
    }
    // Shift within this interval only. Keep the one-sided models facing
    // the walk so only their tips reach past the soil.
    let along = 0.74 * (sample(1901) - 0.5);
    let retreat = (1. - cover) * (0.05 + 0.08 * sample(1902));
    Some((along, retreat * scale, 0.62 + 0.38 * cover))
}

impl VegGround {
    pub(in crate::props) fn plant_palace(
        &self,
        x0: f64,
        z0: f64,
        t: f64,
        props: &[eo_props::Prop],
        plants: &mut Vec<Plant>,
    ) {
        let Some(lake) = &self.palace_lagoon else {
            return;
        };
        let scale = eo_data::groundscale::scale();
        if x0 + t < -2600. * scale
            || x0 >= -2410. * scale
            || z0 + t < -2890. * scale
            || z0 >= -2640. * scale
        {
            return;
        }
        let mut emit = |x: f64, z: f64, kind: Kind, wide: f32, tall: f32, tint: [f32; 3]| {
            let (x, z) = (x * scale, z * scale);
            if !(x0..x0 + t).contains(&x) || !(z0..z0 + t).contains(&z) {
                return;
            }
            if point_in_ring(&lake.polygon, x, z)
                && !lake.holes.iter().any(|h| point_in_ring(h, x, z))
            {
                return;
            }
            let tree = matches!(kind, Kind::Tree(_));
            let close = |p: [f64; 3]| (x - p[0]).hypot(z - p[2]) < 3.;
            if tree
                && (props
                    .iter()
                    .any(|p| p.model == eo_props::Model::Tree && close(p.pos))
                    || plants
                        .iter()
                        .any(|p| matches!(p.kind, Kind::Tree(_)) && close(p.pos)))
            {
                return;
            }
            let Some(site) = self.site(x, z) else { return };
            let draw = |i| hash((x * 10.) as i64, (z * 10.) as i64, i);
            plants.push(Plant {
                kind,
                pos: [x, site.y - if tree { 0.08 } else { 0.04 }, z],
                scale: [wide, tall, wide],
                yaw: TAU * draw(72),
                tint: tint.map(|c| c * (0.87 + 0.24 * draw(73) as f32)),
                grad: if tree { [0.; 2] } else { site.grad() },
                rank: draw(74) as f32,
                tip: TIP_NONE,
            });
        };
        if self.switches.coastal_trees {
            let close_trees = eo_landmarks::palace::cinematic();
            for (index, &(x, z, r, h, base)) in TREES.iter().enumerate() {
                // Detailed willows and gallery conifers occupy these same roots.
                if close_trees && (base == 10 || (2..=5).contains(&index)) {
                    continue;
                }
                // The tall evergreen against the hall rises well above
                // the entablature in the north walk reference.
                let (r, h) = if self.palace_park.is_some() && index == 0 {
                    (5.2, 21.4)
                } else {
                    (r, h)
                };
                // (`--tree-individual`) the gallery's screen as Monterey cypresses: the narrow
                // stand-ins read as cards with holes beside the hall
                let base = if base == 6 && eo_render::tree_individual::on() { 0 } else { base };
                let sp = tree_model(base, hash(x as i64, z as i64, 71));
                emit(
                    x,
                    z,
                    Kind::Tree(sp),
                    r / MODEL_CROWN_R_M[sp as usize] as f32,
                    h / model_height_m(sp) as f32,
                    TREE_LEAF_TINT[sp as usize],
                );
            }
        }
        if self.switches.ground_cover {
            beds(self.palace_park.is_some(), emit);
        }
    }

    /// Follow the drawn edge, including bends and openings in the walk.
    /// A root belongs to exactly one fine cell even if the edge crosses it.
    pub(in crate::props) fn palace_verge(&self, x0: f64, z0: f64, t: f64, plants: &mut Vec<Plant>) {
        let (Some(park), Some(lake)) = (&self.palace_park, &self.palace_lagoon) else {
            return;
        };
        let scale = eo_data::groundscale::scale();
        if x0 + t < -2604. * scale
            || x0 >= -2405. * scale
            || z0 + t < -2920. * scale
            || z0 >= -2613. * scale
        {
            return;
        }
        let inside = |a: &eo_landmarks::plaza::Area, x, z| {
            point_in_ring(&a.polygon, x, z) && !a.holes.iter().any(|h| point_in_ring(h, x, z))
        };
        let pad = 0.36 * scale;
        let street_edges = self.street.sidewalk_clip_segments_in_bbox(
            x0 - pad,
            z0 - pad,
            x0 + t + pad,
            z0 + t + pad,
        );
        let height = eo_data::groundscale::height_scale();
        // The surveyed lagoon path is in the landmark mesh, outside the
        // street clip grid. Its edges face the lawn on the left, including
        // the setback at the overlook and the opening at Baker Street.
        let mut apron = Vec::new();
        if eo_landmarks::palace::verge()
            && let Some(width) = self.palace_width
        {
            eo_landmarks::palace::verge_edges(width, |a, b| {
                if a[0].min(b[0]) < x0 + t + pad
                    && a[0].max(b[0]) >= x0 - pad
                    && a[1].min(b[1]) < z0 + t + pad
                    && a[1].max(b[1]) >= z0 - pad
                {
                    apron.push((a, b, true));
                }
            });
        }
        let grass = eo_render::cine_post::cinematic_surfaces();
        for (a, b, path) in street_edges
            .into_iter()
            .map(|(a, b)| (a, b, false))
            .chain(apron)
        {
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let len = dx.hypot(dz);
            if len < 0.06 * scale {
                continue;
            }
            let count = (len / (if path { 0.105 } else { 0.23 } * scale)).ceil() as i64;
            let (tx, tz) = (dx / len, dz / len);
            for j in 0..count {
                let u = (j as f64 + 0.5) / count as f64;
                let (px, pz) = (a[0] + u * dx, a[1] + u * dz);
                let sample =
                    move |salt| hash((px * 32.).floor() as i64, (pz * 32.).floor() as i64, salt);
                let growth = field(px, pz, 1.7 * scale, 1889);
                if sample(1890) > (if path { 0.54 } else { 0.31 }) + 0.62 * growth {
                    continue;
                }
                let lip = sample(1891) < if path { 0.88 } else { 0.77 };
                let setback = if lip {
                    if path {
                        0.003 + 0.014 * sample(1892)
                    } else {
                        0.007 + 0.033 * sample(1892)
                    }
                } else {
                    0.19 + 0.16 * sample(1892)
                } * scale;
                let (px, pz, setback, stature) = if path && grass && lip {
                    let Some((offset, retreat, stature)) = walk_lip(px, pz, scale, growth, sample)
                    else {
                        continue;
                    };
                    let shift = offset * len / count as f64;
                    (px + tx * shift, pz + tz * shift, setback + retreat, stature)
                } else {
                    (px, pz, setback, 1.)
                };
                for sign in [-1., 1.] {
                    if path && sign < 0. {
                        continue;
                    }
                    let (nx, nz) = (-tz * sign, tx * sign);
                    let (x, z) = (px + nx * setback, pz + nz * setback);
                    if !(x0..x0 + t).contains(&x)
                        || !(z0..z0 + t).contains(&z)
                        || !inside(park, x, z)
                        || inside(lake, x, z)
                        || self.is_hardscape(x, z)
                        || !path
                            && self
                                .street
                                .paved_hard_at(px - nx * 0.04 * scale, pz - nz * 0.04 * scale)
                                .is_none()
                    {
                        continue;
                    }
                    let Some(y) = self.ground_y(x, z) else {
                        continue;
                    };
                    // Measure the grade towards the soil and along the edge.
                    // Sampling across the paving would tilt blades over a lip.
                    let span = 0.11 * scale;
                    let rise = |u, v| self.ground_y(x + u * span, z + v * span).unwrap_or(y) - y;
                    let (along, out) = (rise(tx, tz), rise(nx, nz));
                    let grad =
                        [along * tx + out * nx, along * tz + out * nz].map(|d| (d / span) as f32);
                    let tone = (0.77 + 0.31 * sample(1893)) as f32;
                    let vigour = if path && grass {
                        0.76 + 0.61 * sample(1900)
                    } else if path {
                        1.25 + 0.65 * sample(1900)
                    } else {
                        1.
                    };
                    let spread = ((0.66 + 0.37 * sample(1894)) * stature * scale) as f32;
                    // The two one-sided models face +Z towards the paving.
                    let form = if lip {
                        3 + u8::from(sample(1895) < 0.5)
                    } else {
                        (3. * sample(1895)) as u8
                    };
                    plants.push(Plant {
                        kind: Kind::WornTurf(form),
                        pos: [x, y - 0.002 * height, z],
                        yaw: if lip {
                            (-nx).atan2(-nz)
                        } else {
                            TAU * sample(1896)
                        },
                        scale: [
                            spread,
                            ((0.55 + 0.54 * growth) * height * vigour * stature) as f32,
                            spread,
                        ],
                        rank: sample(1897) as f32,
                        tint: if path && grass {
                            // Shade the lip from the same local growth as its height.
                            let leaf = growth as f32;
                            [tone * (0.68 - 0.23 * leaf), tone * 0.73, tone * 0.67]
                        } else {
                            [tone, tone * 0.97, tone * 0.86]
                        },
                        grad,
                        tip: TIP_NONE,
                    });
                }
            }
        }
    }
}

fn beds(garden: bool, mut emit: impl FnMut(f64, f64, Kind, f32, f32, [f32; 3])) {
    for (i, &[ax, az, bx, bz]) in BEDS.iter().enumerate() {
        let n = ((bx - ax).hypot(bz - az) / 0.84).ceil() as i64;
        for j in 0..n {
            let draw = |salt| hash(i as i64, j, salt);
            let u = (j as f64 + 0.15 + 0.7 * draw(75)) / n as f64;
            let (x, z) = (
                ax + (bx - ax) * u + 0.38 * (draw(76) - 0.5),
                az + (bz - az) * u + 0.38 * (draw(77) - 0.5),
            );
            if garden && (-2567.0..-2520.0).contains(&x) && (-2850.0..-2815.0).contains(&z) {
                continue; // The north inlet has individual sedge fans in palace/bank.rs.
            }
            let size = 0.75 + 0.46 * draw(78) as f32;
            if draw(79) < 0.32 && x < -2460. {
                emit(
                    x,
                    z,
                    Kind::Bank(BankForm::Willow),
                    size * 0.53,
                    size * 0.42,
                    [0.81, 0.94, 0.70],
                );
            } else {
                let kind = if draw(80) < 0.45 {
                    Kind::Tuft
                } else {
                    Kind::Bank(BankForm::Rush)
                };
                emit(x, z, kind, size * 1.17, size * 0.79, [0.93, 1.03, 0.78]);
            }
        }
    }
}

#[test]
fn palace_walk_lip_has_repeatable_gaps_and_setbacks() {
    let roots = |scale: f64| {
        (0..256)
            .map(|i| {
                let (x, z) = (-2447. * scale, (-2760. + i as f64 * 0.105) * scale);
                let growth = field(x, z, 1.7 * scale, 1889);
                walk_lip(x, z, scale, growth, |salt| hash(0, i, salt))
                    .map(|(offset, retreat, stature)| (offset, retreat / scale, stature))
            })
            .collect::<Vec<_>>()
    };
    let lip = roots(1.);
    assert_eq!(lip, roots(2.));
    assert!(lip.windows(2).any(|w| w.iter().all(Option::is_none)));
    assert!(lip.iter().flatten().any(|&(_, d, _)| d == 0.));
    assert!(lip.iter().flatten().any(|&(_, d, _)| d > 0.04));
    for (offset, retreat, stature) in lip.into_iter().flatten() {
        assert!(offset.abs() < 0.5);
        assert!((0.0..=0.13).contains(&retreat));
        assert!((0.62..=1.0).contains(&stature));
    }
}

#[test]
fn trees_and_beds_stay_on_dry_ground_in_the_palace_park() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let (greens, water) = eo_landmarks::plaza::load_areas(&paths.repo_root).unwrap();
    let park = greens
        .iter()
        .find(|a| a.id == "osm-green-w69422745")
        .unwrap();
    let lagoon = water.iter().find(|a| a.id == LAGOON).unwrap();
    let mut island = 0;
    let mut check = |px, pz| {
        let [x, z] = eo_data::groundscale::plan([px, pz]);
        assert!(
            point_in_ring(&park.polygon, x, z),
            "outside the park at {px}, {pz}"
        );
        if point_in_ring(&lagoon.polygon, x, z) {
            assert!(
                lagoon.holes.iter().any(|h| point_in_ring(h, x, z)),
                "in the water at {px}, {pz}"
            );
            island += 1;
        }
    };
    for &(x, z, ..) in TREES {
        check(x, z);
    }
    beds(false, |x, z, _, _, _, _| check(x, z));
    assert!(island > 0);
}

#[test]
fn palace_garden_replaces_only_the_north_bank_beds() {
    let roots = |garden| {
        let mut roots = vec![];
        beds(garden, |x, z, _, _, _, _| roots.push((x, z)));
        roots
    };
    let mut original = roots(false);
    let garden = roots(true);
    assert!(!garden.is_empty() && garden.len() < original.len());
    original
        .retain(|&(x, z)| !((-2567.0..-2520.0).contains(&x) && (-2850.0..-2815.0).contains(&z)));
    assert_eq!(garden, original);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (`--measured-canopy`) The height map's file leaves this record's trees to it
    /// (park-trees-sf.json `surveyed_trees` is a copy of [`TREES`]): none of its
    /// trunks stands under one of these crowns.
    #[test]
    fn no_measured_tree_stands_under_a_hand_placed_crown() {
        use crate::props::lidar_trees::{CANOPY_SWITCH, canopy_from};
        let canopy = canopy_from([CANOPY_SWITCH], None).expect("the committed file");
        for &(x, z, r, ..) in TREES {
            let r = r as f64;
            let twice: Vec<_> = canopy.in_box(x - r, z - r, x + r, z + r).filter(|t| (t.x as f64 - x).hypot(t.z as f64 - z) < r).collect();
            assert!(twice.is_empty(), "({x}, {z}): {twice:?}; copy TREES into park-trees-sf.json and rebuild");
        }
    }
}
