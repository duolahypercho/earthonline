//! Brisbane box growth in metres, independent of the camera and rendering level.
//! PlantNET (Royal Botanic Garden Sydney), Lophostemon confertus:
//! https://plantnet.rbgsyd.nsw.gov.au/cgi-bin/NSWfl.pl?page=nswfl&lvl=sp&name=Lophostemon~confertus
//! The habit is alternate leaves crowded into false whorls near shoot tips.
//! The catalogue supplies the mature upper surface colour.
use super::*;
use std::f32::consts::TAU;

pub(in crate::survey_models::foliage) const KEY: &str = "Lophostemon confertus";

pub(in crate::survey_models::foliage) struct BoxShoot {
    pub root: V,
    pub joint: V,
    pub tip: V,
    pub normal: V,
    pub terminals: [Terminal; 4],
}

pub(in crate::survey_models::foliage) struct Terminal {
    pub root: V,
    pub tip: V,
    pub leaves: Vec<Blade>,
}

pub(in crate::survey_models::foliage) struct Blade {
    pub bud: V,
    pub base: V,
    pub axis: V,
    pub across: V,
    pub tint: V,
    pub twist: f32,
    pub bend: f32,
    pub form: Option<LeafForm>,
}

// Signed growth imbalances on the two sides of the vein. The same bud
// drives both the full outline and the two shoulders of the reduced blade.
pub(in crate::survey_models::foliage) struct LeafForm {
    pub skew: f32,
    pub sweep: f32,
    pub wave: f32,
    pub dry: f32,
}

fn radial(x: V, y: V, angle: f32) -> V {
    let (sin, cos) = angle.sin_cos();
    add(mul(x, cos), mul(y, sin))
}

// Keep a petiole and an entire blade inside the planting envelope, without
// compressing the tip or flattening the vein at the edge of the crown.
fn station(p: V) -> V {
    let mut q = inside(p);
    let r = q[0].hypot(q[2]);
    let limit = WIDTH * 0.5 - 0.225;
    if r > limit {
        q[0] *= limit / r;
        q[2] *= limit / r;
    }
    q
}

pub(in crate::survey_models::foliage) fn shoots(
    crown: &Crown,
    tree: &Growth,
    nodes: &[[i16; 5]],
    level: usize,
) -> Result<Vec<BoxShoot>> {
    sample(
        crown,
        tree,
        nodes,
        level,
        SHOOTS,
        crate::survey_models::box_growth(),
    )
}

pub(in crate::survey_models::foliage) fn sample(
    crown: &Crown,
    tree: &Growth,
    nodes: &[[i16; 5]],
    level: usize,
    limit: usize,
    growth: bool,
) -> Result<Vec<BoxShoot>> {
    ensure!(
        tree.key == KEY && crown.row == tree.row && tree.leaves.len() == crown.sprigs.len(),
        "inconsistent Brisbane box growth"
    );
    let wood = branches(nodes);
    let pigment = tree
        .rgb
        .map(|x| ((x as f32 / 255. + 0.055) / 1.055).powf(2.4));
    let mut shoots = Vec::with_capacity(limit);
    for (i, (sprig, pt)) in crown
        .sprigs
        .iter()
        .zip(&tree.leaves)
        .take(limit)
        .enumerate()
    {
        let seed = crate::arbor::instance_hash(tree.row as f64, i as f64);
        let [phase, vigour, age, reach] = variation(seed, 0);
        let centre = mul(pt.map(f32::from), 0.001);
        let outward = unit(sub(centre, [0., 6.65, 0.]));
        let direction = unit(add(unit(read(&sprig[3..])), mul(outward, 0.38)));
        let normal = unit(read(&sprig[6..]));
        let x = side(normal, direction);
        let y = cross(direction, x);
        // A shoot can reach out into light while the nearest older wood
        // bends away from it. Keep the fork and the buds on their supports.
        let joint = if growth {
            let offset = radial(x, y, TAU * phase);
            station(add(
                add(centre, mul(direction, -0.12 - 0.16 * age)),
                mul(offset, 0.035 + 0.068 * reach),
            ))
        } else {
            station(add(centre, mul(direction, -0.19)))
        };
        let tip = station(add(
            add(centre, mul(direction, 0.22 + reach * 0.225)),
            [0., 0.085 * vigour, 0.],
        ));
        let parent = if level < 2 {
            sprig[10 + level] as usize
        } else {
            0
        };
        let root = attachment(
            &wood,
            add(mul(read(sprig), 0.001), mul(direction, -0.30)),
            parent,
        );
        ensure!(
            root[1] >= 4.379 && root.iter().all(|x| x.is_finite()),
            "unattached Brisbane box branch"
        );
        let exposure =
            (0.46 + 0.053 * (centre[1] - 4.) + 0.10 * centre[0].hypot(centre[2]) + 0.17 * vigour)
                .clamp(0.57, 1.05);
        let terminals = std::array::from_fn(|k| {
            let [a, b, c, d] = variation(seed, 1 + k);
            let (start, end) = if k == 0 {
                (joint, tip)
            } else if growth {
                let split = mix(joint, tip, 0.10 + 0.23 * (k - 1) as f32 + 0.19 * a);
                let lateral = radial(x, y, phase * TAU + k as f32 * 2.3999631 + 0.95 * b);
                let leader = unit(sub(tip, joint));
                let lift = 0.36 * vigour - 0.25 * age;
                let heading = unit(add(
                    add(lateral, mul(leader, 0.21 + c)),
                    add(mul(outward, 0.31 * reach), [0., lift, 0.]),
                ));
                (
                    split,
                    station(add(split, mul(heading, 0.12 + 0.17 * d + 0.07 * vigour))),
                )
            } else {
                let split = mix(joint, tip, 0.14 + 0.21 * (k - 1) as f32 + 0.10 * a);
                let spoke = radial(x, y, phase * TAU + k as f32 * 2.3999631 + 0.6 * b);
                let heading = unit(add(
                    add(spoke, mul(direction, 0.24 + 0.67 * c)),
                    [0., 0.21 * vigour, 0.],
                ));
                (split, station(add(split, mul(heading, 0.17 + 0.14 * d))))
            };
            let f = unit(sub(end, start));
            let right = side(normal, f);
            let top = cross(f, right);
            let number = if c < 0.5 { 4 } else { 5 };
            let mut leaves = Vec::with_capacity(number);
            let fresh = ((0.43 - age) * 2.0).max(0.) * d;
            let senescent = ((age - 0.76) * 3.2).max(0.) * (1. - c);
            let shoot_colour: V = std::array::from_fn(|n| {
                let variation = [
                    1. + 0.41 * fresh + 0.84 * senescent,
                    1. + 0.31 * fresh - 0.22 * senescent,
                    1. - 0.21 * fresh - 0.38 * senescent,
                ];
                pigment[n] * variation[n] * exposure
            });
            let len = dot(sub(end, start), sub(end, start)).sqrt().max(0.001);
            for j in 0..number {
                let [v, w, t, r] = variation(seed, 8 + 6 * k + j);
                // Each node lies on the actual wood, at a different position
                // over the last few centimetres of annual growth.
                let gap = if growth {
                    (j as f32 + 0.60 * v) * (0.0042 + 0.00245 * b)
                } else {
                    (j as f32 + 0.35 * v) * 0.007
                };
                let bud = mix(end, start, (gap / len).min(0.55));
                // Crowded alternate nodes spiral around the twig.
                // The youngest blade is often still unfolding.
                let angle = if growth {
                    TAU * a + 2.3999631 * j as f32 + (w - 0.5) * 0.66
                } else {
                    TAU * (a + j as f32 / number as f32) + (w - 0.5) * 0.49
                };
                let spoke = radial(right, top, angle);
                let inclined = add(
                    spoke,
                    mul(f, 0.32 + 0.85 * t + if j == 0 { 0.28 } else { 0. }),
                );
                // Arch the outer laterals under their weight. A young leader
                // stands up; older foliage lower down hangs at mixed angles.
                let lower = ((7.9 - end[1]) / 3.0).clamp(0., 1.);
                let rim = (end[0].hypot(end[2]) / 1.35).min(1.);
                let load = lower * (0.21 + 0.36 * d) + (1. - fresh) * 0.16 * rim;
                let opening = unit([end[0], 0.45 * (end[1] - 6.55), end[2]]);
                let young = if growth && j == 0 {
                    0.25 + 0.75 * fresh
                } else {
                    0.
                };
                let direction = if growth {
                    let lift = 0.36 * young + 0.15 * fresh - 0.30 * r - load * (0.75 + 0.58 * t);
                    unit(add(
                        add(inclined, mul(opening, 0.18 + 0.36 * vigour)),
                        [0., lift, 0.],
                    ))
                } else {
                    unit(add(inclined, [0., 0.21 * fresh - 0.25 * r - load, 0.]))
                };
                let petiole = unit(add(direction, mul(f, 0.48)));
                let base = add(bud, mul(petiole, 0.020 + v * 0.005));
                let roll = (r - 0.5) * 1.40;
                let u = side([0., 1., 0.], direction);
                let mut span = radial(u, cross(direction, u), roll);
                if cross(direction, span)[1] < 0. {
                    span = mul(span, -1.);
                }
                // A shoot on the side of the crown sees open sky through
                // the side as well as overhead. Turn each blade around its
                // midrib toward that opening without changing its dimensions.
                let mut face = side(opening, direction);
                if cross(direction, face)[1] < 0. {
                    face = mul(face, -1.);
                }
                let turn =
                    (0.70 + 0.21 * b) * rim * (0.58 + 0.42 * ((9.6 - end[1]) / 2.).clamp(0., 1.));
                let turn = if growth {
                    turn * (0.52 + 0.46 * v)
                } else {
                    turn
                };
                let turned = mix(span, face, turn);
                if dot(turned, turned) > 0.001 {
                    span = unit(turned);
                }
                let size = (0.48 * v + 0.26 * vigour + 0.16 * b + 0.10 * w).sqrt();
                let size = if growth {
                    (size * (1.11 - 0.49 * young)).min(1.)
                } else {
                    size
                };
                let axis = mul(direction, 0.090 + 0.085 * size);
                let across = mul(span, 0.0125 + 0.010 * (0.68 * size + 0.32 * t));
                let form = growth.then(|| {
                    let [skew, sweep, wave, wear] = variation(seed, 40 + 6 * k + j);
                    LeafForm {
                        skew: 2. * skew - 1.,
                        sweep: 2. * sweep - 1.,
                        wave: 2. * wave - 1.,
                        dry: (senescent * (0.45 + wear) + (wear - 0.95).max(0.) * 8. * age).min(1.),
                    }
                });
                let (twist, bend) = if let Some(shape) = &form {
                    (
                        0.46 * shape.wave + 0.19 * shape.skew,
                        0.14 + 0.84 * w + 0.48 * shape.dry - 0.50 * young,
                    )
                } else {
                    ((t - 0.5) * 0.68, 0.12 + 0.48 * w + 0.16 * senescent)
                };
                leaves.push(Blade {
                    bud,
                    base,
                    axis,
                    across,
                    tint: mul(shoot_colour, 0.84 + 0.25 * r + 0.075 * w),
                    twist,
                    bend,
                    form,
                });
            }
            Terminal {
                root: start,
                tip: end,
                leaves,
            }
        });
        shoots.push(BoxShoot {
            root,
            joint,
            tip,
            normal,
            terminals,
        });
    }
    Ok(shoots)
}

// Triangular cross sections form a continuous taper around the bend.
fn wood(mesh: &mut EzMesh, bark: AtlasRect, points: &[(V, f32)], normal: V) {
    let axis = unit(sub(points[points.len() - 1].0, points[0].0));
    let side = side(normal, axis);
    let top = cross(axis, side);
    for (i, &(p, r)) in points.iter().enumerate() {
        let start = mesh.positions.len() as u32;
        if r == 0. {
            // Fine twigs converge at the actual terminal bud.
            // A single apex keeps all three faces and omits the last ring.
            vertex(mesh, p, axis, [0.47, 0.54, 0.26], 0, bark, 0.5, 1.);
            for j in 0..3u32 {
                mesh.indices
                    .extend([start - 3 + j, start - 3 + (j + 1) % 3, start]);
            }
            continue;
        }
        for j in 0..3u32 {
            let n = radial(side, top, j as f32 * TAU / 3.);
            let colour = mix(
                [0.53, 0.41, 0.31],
                [0.47, 0.54, 0.26],
                (1. - r * 180.).max(0.),
            );
            vertex(
                mesh,
                add(p, mul(n, r)),
                n,
                colour,
                0,
                bark,
                0.25 * (j + 1) as f32,
                i as f32 / (points.len() - 1) as f32,
            );
            if i > 0 {
                let a = start + j;
                let b = start + (j + 1) % 3;
                mesh.indices.extend([a - 3, b - 3, a, b - 3, b, a]);
            }
        }
    }
}

fn leaf(mesh: &mut EzMesh, b: &Blade) {
    let tile = tile(15);
    let up = unit(cross(b.axis, b.across));
    let longitudinal = unit(b.axis);
    let side = unit(b.across);
    let width = dot(b.across, b.across).sqrt();
    let aspect = width / dot(b.axis, b.axis).sqrt();
    let first = mesh.positions.len() as u32;
    let stalk = mix(b.tint, [0.093, 0.073, 0.033], 0.45);
    for (p, off) in [(b.bud, 0.), (b.base, -0.00094), (b.base, 0.00094)] {
        vertex(mesh, add(p, mul(side, off)), up, stalk, 1, tile, 0., 0.5);
    }
    mesh.indices.extend([first, first + 1, first + 2]);

    // The upper surface faces cross(axis, across). An arched midrib
    // supports a gently rolled blade with a taper to an acute tip.
    for (u, w) in [
        (0.0f32, 0.0f32),
        (0.16, -0.65),
        (0.43, -1.),
        (0.71, -0.78),
        (1., 0.),
        (0.71, 0.78),
        (0.43, 1.),
        (0.16, 0.65),
        (0.46, 0.),
    ] {
        if let Some(form) = &b.form {
            // Stagger the two shoulders and let the midrib sweep away
            // from the petiole. The margins undulate but remain entire.
            let arch = 4. * u * (1. - u);
            let u = u + arch * (0.067 * form.skew + 0.057 * form.wave * w);
            let arch = 4. * u * (1. - u);
            let w = w * (1. + 0.07 * w * form.skew + 0.13 * (0.80 - w.abs()) * form.wave);
            let sweep = 0.32 * form.sweep * u * u + 0.15 * arch * form.skew;
            let curl = b.bend * u * u * u;
            let fold = 0.31 + 0.09 * form.sweep + 0.09 * form.dry;
            let ripple = form.wave * (w.abs() - 0.84) * 0.45;
            let height = width * (0.33 * arch - curl - (fold + ripple) * w.abs() + b.twist * w * u);
            let p = add(
                add(b.base, mul(b.axis, u)),
                add(mul(b.across, w + sweep), mul(up, height)),
            );
            // Follow the rolled surface all the way to the curled tip.
            let slope = aspect * (1.32 * (2. * u - 1.) + 3. * b.bend * u * u - b.twist * w);
            let n = unit(add(
                up,
                add(
                    mul(side, (fold + ripple) * w - b.twist * u),
                    mul(longitudinal, slope),
                ),
            ));
            let dry = form.dry * (u * u * u + 0.16 * w.abs());
            let tint = [
                b.tint[0] * (1. + 1.15 * dry),
                b.tint[1] * (1. - 0.29 * dry),
                b.tint[2] * (1. - 0.44 * dry),
            ];
            vertex(
                mesh,
                p,
                n,
                mul(tint, 0.87 + 0.18 * u + 0.06 * w.abs()),
                1,
                tile,
                u,
                0.5 + 0.45 * w,
            );
            continue;
        }
        let height =
            width * (0.24 * 4. * u * (1. - u) - 0.23 * w.abs() + b.twist * w * u - b.bend * u * u);
        let p = add(
            add(b.base, mul(b.axis, u)),
            add(mul(b.across, w), mul(up, height)),
        );
        let n = unit(add(
            up,
            add(
                mul(side, 0.26 * w - b.twist * u),
                mul(longitudinal, (0.2 + 0.23 * b.bend) * u - 0.12),
            ),
        ));
        vertex(
            mesh,
            p,
            n,
            mul(b.tint, 0.86 + 0.22 * u),
            1,
            tile,
            u,
            0.5 + 0.465 * w,
        );
    }
    let ring = first + 3;
    for i in 0..8 {
        mesh.indices
            .extend([ring + 8, ring + i, ring + (i + 1) % 8]);
    }
}

pub(super) fn grow(
    crown: &Crown,
    tree: &Growth,
    mesh: &mut EzMesh,
    nodes: &[[i16; 5]],
    bark: AtlasRect,
) -> Result<()> {
    let shoots = shoots(crown, tree, nodes, 0)?;
    emit(&shoots, mesh, bark);
    Ok(())
}

fn emit(shoots: &[BoxShoot], mesh: &mut EzMesh, bark: AtlasRect) {
    for s in shoots {
        let taper = s.terminals[0].leaves[0].form.is_some();
        // Keep a slightly wider fork under the leader as it tapers to a
        // point. The tip and every bud remain on the same centreline.
        let (fork, tip) = if taper {
            (0.0045, 0.)
        } else {
            (0.0038, 0.0012)
        };
        wood(
            mesh,
            bark,
            &[(s.root, 0.0075), (s.joint, fork), (s.tip, tip)],
            s.normal,
        );
        for t in &s.terminals[1..] {
            let radii = if taper {
                let arm = sub(t.tip, t.root);
                (0.0024 + 0.003 * dot(arm, arm).sqrt(), 0.)
            } else {
                (0.0021, 0.0009)
            };
            wood(mesh, bark, &[(t.root, radii.0), (t.tip, radii.1)], s.normal);
        }
    }
    mesh.user.wood_vertex_count = mesh.positions.len() as u32;
    mesh.user.wood_triangles = mesh.triangles() as u32;
    for s in shoots {
        for terminal in &s.terminals {
            for b in &terminal.leaves {
                leaf(mesh, b);
            }
        }
    }
}

#[cfg(test)]
pub(in crate::survey_models::foliage) fn specimen() -> (Growth, Crown) {
    let records: Vec<Growth> =
        serde_json::from_reader(flate2::read::GzDecoder::new(crate::survey_models::DATA)).unwrap();
    let tree = records.into_iter().find(|g| g.key == KEY).unwrap();
    let crown = crate::survey_models::foliage::load(crate::survey_models::manifest().unwrap())
        .unwrap()
        .into_iter()
        .find(|c| c.row == tree.row)
        .unwrap();
    (tree, crown)
}

#[test]
fn box_growth_keeps_attached_living_blades_with_varied_outlines() {
    let (tree, crown) = specimen();
    let nodes = &tree.wood[0];
    let shoots = sample(&crown, &tree, nodes, 0, SHOOTS, true).unwrap();
    let mut mesh = EzMesh::default();
    emit(&shoots, &mut mesh, EzData::get().unwrap().bark);
    let wood = mesh.user.wood_vertex_count as usize;
    let blades = &mesh.positions[wood..];
    let leaves = blades.len() / 12;
    assert!(leaves > 9500);
    assert!(mesh.triangles() + 16 * (nodes.len() - 1) < 100_000);
    let mut left = 0;
    let mut right = 0;
    let mut bent = 0;
    let mut cursor = 0;
    for t in shoots.iter().flat_map(|s| &s.terminals) {
        let branch = sub(t.tip, t.root);
        for b in &t.leaves {
            let p = &blades[cursor..cursor + 12];
            let s = dot(sub(b.bud, t.root), branch) / dot(branch, branch).max(1e-12);
            let gap = sub(p[0], mix(t.root, t.tip, s.clamp(0., 1.)));
            assert!(dot(gap, gap) < 1e-10 && p[0] == b.bud && p[3] == b.base);
            assert!(
                p.iter()
                    .all(|&v| sub(v, p[0]).iter().all(|x| x.abs() < 0.255))
            );
            let up = unit(cross(b.axis, b.across));
            let offset = dot(sub(p[5], p[9]), unit(b.axis));
            left += usize::from(offset < -0.004);
            right += usize::from(offset > 0.004);
            bent += usize::from(dot(sub(p[7], p[3]), up) < -0.012);
            assert!(dot(sub(p[11], mix(p[5], p[9], 0.5)), up) > 0.001);
            for i in 0..8 {
                let a = sub(p[3 + i], p[11]);
                let b = sub(p[3 + (i + 1) % 8], p[11]);
                assert!(dot(cross(a, b), up) > 0.);
            }
            cursor += 12;
        }
    }
    assert_eq!(cursor, blades.len());
    assert!(left > leaves / 4 && right > leaves / 4 && bent > leaves / 5);
    assert!(
        blades
            .iter()
            .all(|&[x, y, z]| x.hypot(z) <= WIDTH * 0.5 && (4.30..=HEIGHT).contains(&y))
    );
    eprintln!(
        "{} blades, {} triangles with trunk allocation",
        leaves,
        mesh.triangles() + 16 * (nodes.len() - 1)
    );
}
