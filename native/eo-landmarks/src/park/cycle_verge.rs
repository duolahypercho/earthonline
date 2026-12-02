//! Contact between the mapped cycling oval and its maintained lawn. Keep the
//! surveyed plan stations. At the outer centimetres the paving's rendering
//! lift runs into the actual drawn ground, with clipped grass rooted beside it.
use super::{PAVEMENT_LIFT_M, PathSite};
use crate::geometry::V3;
use crate::vegetation::{Kind, Plant, TIP_NONE, hash};

type Section = [[f64; 2]; 5];
type Height<'a> = &'a dyn Fn(f64, f64) -> f64;

pub(super) fn seated_row(row: Section, road: Height<'_>, lawn: Height<'_>) -> [V3; 7] {
    let top = |[x, z]: [f64; 2]| [x, road(x, z) + PAVEMENT_LIFT_M, z];
    let rim = |i: usize| {
        let [x, z] = row[i];
        let dx = row[2][0] - x;
        let dz = row[2][1] - z;
        // The geometric separation used by the rest of the path is numerical.
        // Feather it gently across the outer rim and slightly into the lawn so
        // there is neither a coplanar strip nor a bright tilted bevel crease.
        let t = (6.5 * PAVEMENT_LIFT_M / dx.hypot(dz).max(f64::EPSILON)).min(0.25);
        (
            [x, lawn(x, z) - 0.1 * PAVEMENT_LIFT_M, z],
            top([x + dx * t, z + dz * t]),
        )
    };
    let (left, left_top) = rim(0);
    let (right, right_top) = rim(4);
    [
        left,
        left_top,
        top(row[1]),
        top(row[2]),
        top(row[3]),
        right_top,
        right,
    ]
}

pub(super) fn blades(
    path: &PathSite,
    ground: Height<'_>,
    with_tillers: bool,
    emit: &mut impl FnMut(Plant),
) {
    for spans in path.sections().windows(2) {
        for side in [0, 4] {
            let a = spans[0][side];
            let b = spans[1][side];
            let length = (b[0] - a[0]).hypot(b[1] - a[1]);
            if length < 0.02 {
                continue;
            }
            let count = (length / 0.22).ceil() as usize;
            for index in 0..count {
                let t = (index as f64 + 0.5) / count as f64;
                let mix =
                    |s: [f64; 2], e: [f64; 2]| [s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])];
                let [x, z] = mix(a, b);
                let centre = mix(spans[0][2], spans[1][2]);
                let lateral = [centre[0] - x, centre[1] - z];
                let width = lateral[0].hypot(lateral[1]).max(f64::EPSILON);
                let inward = lateral.map(|d| d / width);
                let noise = |seed| hash((x * 16.0).floor() as i64, (z * 16.0).floor() as i64, seed);
                let growth = hash((x / 1.9).floor() as i64, (z / 1.9).floor() as i64, 6153);
                if with_tillers {
                    if noise(6161) >= 0.25 + 0.66 * growth {
                        continue;
                    }
                    let lip = noise(6170) < 0.62;
                    // Existing survey stations orient the clusters along the grass
                    // shoulder. The cut blades on its lip can overhang the stone.
                    let plan = eo_data::groundscale::scale();
                    let height = eo_data::groundscale::height_scale();
                    let setback = if lip {
                        0.008 + 0.032 * noise(6162)
                    } else {
                        0.11 + 0.18 * noise(6162)
                    } * plan;
                    let root_x = x - inward[0] * setback;
                    let root_z = z - inward[1] * setback;
                    let span = 0.10 * plan;
                    let grad = [
                        (ground(root_x + span, root_z) - ground(root_x - span, root_z)),
                        (ground(root_x, root_z + span) - ground(root_x, root_z - span)),
                    ]
                    .map(|rise| (rise / (2. * span)) as f32);
                    let tone = (0.79 + 0.30 * noise(6165)) as f32;
                    let spread = ((0.69 + 0.44 * noise(6166)) * plan) as f32;
                    emit(Plant {
                        kind: Kind::WornTurf(if lip {
                            3 + u8::from(noise(6164) < 0.5)
                        } else {
                            (3. * noise(6164)).floor().min(2.) as u8
                        }),
                        pos: [root_x, ground(root_x, root_z) - 0.001 * height, root_z],
                        yaw: if lip {
                            inward[0].atan2(inward[1])
                        } else {
                            std::f64::consts::TAU * noise(6167)
                        },
                        scale: [spread, ((0.53 + 0.55 * growth) * height) as f32, spread],
                        rank: noise(6168) as f32,
                        tint: [tone, tone, tone * 0.92],
                        grad,
                        tip: TIP_NONE,
                    });
                    continue;
                }
                if noise(6143) > 0.14 + 0.78 * growth {
                    continue;
                }
                let setback = 0.006 + 0.038 * noise(6155);
                let x = x - inward[0] * setback;
                let z = z - inward[1] * setback;
                let tone = (0.84 + 0.32 * noise(6157)) as f32;
                emit(Plant {
                    kind: Kind::CutTurf,
                    pos: [x, ground(x, z) - 0.002, z],
                    yaw: inward[0].atan2(inward[1]) + 0.70 * (noise(6147) - 0.5),
                    scale: [
                        (length / count as f64 / 0.22 * (0.75 + 0.60 * noise(6149))) as f32,
                        (0.72 + 0.68 * noise(6151)) as f32,
                        (0.8 + 0.50 * growth) as f32,
                    ],
                    rank: noise(6159) as f32,
                    tint: [tone, tone, tone * 0.94],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detailed_verge_has_clustered_roots_on_both_sides_of_the_track() {
        let path = PathSite {
            polo_track: true,
            points: vec![[0., 0.], [41., 0.]],
            width: 6.1,
        };
        let ground = |x, z| 3. + 0.02 * x + 0.03 * z;
        let mut forms = [0usize; 5];
        let mut sides = [0usize; 2];
        blades(&path, &ground, true, &mut |p| {
            let Kind::WornTurf(form) = p.kind else {
                panic!("uniform clipped strip on worn grass")
            };
            let [x, y, z] = p.pos;
            assert!(z.abs() > path.width * 0.5);
            assert!((ground(x, z) - y - 0.001 * eo_data::groundscale::height_scale()).abs() < 1e-8);
            assert!((p.grad[1] - 0.03).abs() < 1e-6);
            forms[usize::from(form)] += 1;
            sides[usize::from(z > 0.)] += 1;
        });
        assert!(forms.iter().all(|n| *n > 0) && sides.iter().all(|n| *n > 0));
    }

    #[test]
    fn both_track_edges_meet_the_rendered_lawn_and_keep_the_mapped_width() {
        let path = PathSite {
            polo_track: true,
            points: vec![[0.0, 0.0], [27.0, 0.0]],
            width: 6.1,
        };
        let lawn = |x: f64, z: f64| 12.0 + x * 0.015 + z * 0.023;
        let road = |x, z| lawn(x, z) + 0.008;
        for section in path.sections() {
            let rows = seated_row(section, &road, &lawn);
            for (edge, near) in [(0, 1), (6, 5)] {
                let [x, y, z] = rows[edge];
                assert!((z.abs() - path.width * 0.5).abs() < 1e-8);
                assert!(y < lawn(x, z));
                let [x, y, z] = rows[near];
                assert!(y > lawn(x, z) && z.abs() < path.width * 0.5);
            }
            let [x, y, z] = rows[3];
            assert_eq!(y, road(x, z) + PAVEMENT_LIFT_M);
        }
        let mut counts = [0; 2];
        blades(&path, &lawn, false, &mut |p| {
            let [x, y, z] = p.pos;
            assert!((path.width * 0.5..path.width * 0.5 + 0.05).contains(&z.abs()));
            assert!((lawn(x, z) - y - 0.002).abs() < 1e-9);
            counts[usize::from(z > 0.0)] += 1;
        });
        assert!(counts.into_iter().all(|count| count > 10));
    }
}
