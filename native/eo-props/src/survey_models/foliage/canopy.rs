//! A camera-only crown. Each sampled shoot gets a tapered, bent twig.
//! A blade has one petiole, its own growth direction and a raised midrib.
//! Every blade samples the opaque leaf surface, never a picture of a branch.
use super::*;

pub(super) mod box_tree;
pub(in crate::survey_models) mod grove;
pub(in crate::survey_models) mod measured; // (`--measured-leaves`)
pub(in crate::survey_models) mod ramify; // (`--full-crowns`)

const SHOOTS: usize = 540;
const BLADE_VERTS: usize = 7;

#[derive(Clone, Copy)]
struct Twig {
    root: V,
    joint: V,
    tip: V,
    outward: V,
    normal: V,
    variant: usize,
    seed: u64,
}

// Stable tree / shoot / bud variation. Changing the order of camera draws
// or the number of blades on a neighbouring shoot cannot change this bud.
fn variation(seed: u64, bud: usize) -> [f32; 4] {
    let mut bits = seed.wrapping_add((bud as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
    bits ^= bits >> 31;
    std::array::from_fn(|i| ((bits >> (i * 16)) & 65535) as f32 / 65535.)
}

fn inside(p: V) -> V {
    let mut q = fit(p);
    q[1] = q[1].clamp(4.65, HEIGHT - 0.34);
    q
}

impl Twig {
    fn stem(&self, mesh: &mut EzMesh, bark: AtlasRect) {
        let first = mesh.positions.len() as u32;
        let axis = unit(sub(self.tip, self.root));
        let width = 0.009 + (self.tip[1] - self.root[1]).abs().min(1.) * 0.005;
        let arm = side(self.normal, axis);
        let around = cross(axis, arm);
        let rings = [(self.root, width), (self.joint, 0.0055), (self.tip, 0.0019)];
        for (j, (p, r)) in rings.into_iter().enumerate() {
            for k in 0..3 {
                let (s, c) = (std::f32::consts::TAU * k as f32 / 3.).sin_cos();
                let n = add(mul(arm, c), mul(around, s));
                vertex(
                    mesh,
                    add(p, mul(n, r)),
                    n,
                    [0.57, 0.53, 0.39],
                    0,
                    bark,
                    0.25 * (k + 1) as f32,
                    j as f32 * 0.5,
                );
                if j > 0 {
                    let a = first + (j as u32 - 1) * 3;
                    let x = a + k;
                    let y = a + (k + 1) % 3;
                    mesh.indices.extend([x, y, x + 3, y, y + 3, x + 3]);
                }
            }
        }
    }
}

// `canvas` (`--leaf-shapes`): the polygon's cell of tile 15 and how much of
// the fold it keeps. The renderer cuts the kind's leaves out of the polygon.
// Keep the street clearance rule outside the botanical surface emitter.
fn blade(
    mesh: &mut EzMesh,
    base: V,
    axis: V,
    across: V,
    tint: V,
    outline: &[u8; 9],
    twist: f32,
    canvas: Option<(AtlasRect, f32)>,
    fit_point: impl Fn(V) -> V,
) {
    let surface = canvas.map_or_else(|| tile(15), |c| c.0);
    let first = mesh.positions.len() as u32;
    let mut up = unit(cross(axis, across));
    if up[1] < 0. {
        up = mul(up, -1.);
    }
    let normal = unit(add(up, [0., 0.32, 0.]));
    let width = dot(across, across).sqrt();
    let span = unit(across);
    // The two flanks turn down from a shared vein. A longitudinal bend
    // keeps the leaf from becoming a line when seen from its side.
    for (x, wing) in [
        (0usize, 0.),
        (2, -1.),
        (5, -1.),
        (8, 0.),
        (5, 1.),
        (2, 1.),
        (4, 0.),
    ] {
        let u = x as f32 / 8.;
        let w = wing * outline[x] as f32 / 255.;
        let mut ridge = if x == 4 { 0.36 } else { -0.16 * wing.abs() };
        if let Some((_, fold)) = canvas {
            ridge *= fold;
        }
        let camber = (ridge + twist * u * w - 0.56 * u * u) * width;
        let p = add(
            add(base, mul(axis, u)),
            add(mul(across, w), mul(up, camber)),
        );
        let n = unit(add(
            normal,
            add(
                mul(span, wing * 0.34 - twist * u),
                mul(unit(axis), 0.22 * u),
            ),
        ));
        let [s, t] = if canvas.is_some() {
            crate::survey_models::leaf_shapes::place(u, w)
        } else {
            [u, 0.5 + 0.465 * w]
        };
        vertex(
            mesh,
            if x == 0 { base } else { fit_point(p) },
            n,
            mul(tint, 0.83 + u * 0.28),
            1,
            surface,
            s,
            t,
        );
    }
    for i in 0..6 {
        mesh.indices
            .extend([first + 6, first + i, first + (i + 1) % 6]);
    }
}

impl Crown {
    pub(in crate::survey_models) fn grow_individual(
        &self,
        tree: &Growth,
        mesh: &mut EzMesh,
        nodes: &[[i16; 5]],
        bark: AtlasRect,
        net: Option<&ramify::Net>,
    ) -> Result<()> {
        ensure!(
            self.row == tree.row && tree.leaves.len() == self.sprigs.len(),
            "close shoot order for {}",
            tree.key
        );
        if tree.key == box_tree::KEY && crate::survey_models::botanical_box() {
            return box_tree::grow(self, tree, mesh, nodes, bark);
        }
        if crate::survey_models::leaf_shapes::measured_for(tree.row) {
            return measured::close(self, tree, mesh, nodes, bark, net);
        }
        let supports = branches(nodes);
        // (`--leaf-shapes`) each polygon the canvas of its kind's leaves
        let shaped = crate::survey_models::leaf_shapes::enabled();
        let mut twigs = Vec::with_capacity(SHOOTS);
        // Keep the original positions and frame vectors. Bridge the short
        // terminal growth to the closest retained piece of the branch graph.
        for (i, (s, pos)) in self
            .sprigs
            .iter()
            .zip(&tree.leaves)
            .take(SHOOTS)
            .enumerate()
        {
            let seed = crate::arbor::instance_hash(self.row as f64, i as f64);
            let roll = variation(seed, 0);
            let growth = unit(read(&s[3..]));
            let normal = unit(read(&s[6..]));
            let anchor = mul(read(s), 0.001);
            let c = mul(pos.map(f32::from), 0.001);
            let outward = unit(sub(c, [0., 6.55, 0.]));
            let heading = unit(add(growth, mul(outward, 0.32)));
            let start = add(anchor, mul(heading, -0.28));
            let root = attachment(&supports, start, s[10] as usize);
            ensure!(
                root[1] >= 4.379 && root.iter().all(|x| x.is_finite()),
                "no close support {}",
                tree.key
            );
            let joint = inside(mix(root, add(c, mul(heading, -0.16)), 0.87));
            let tip = inside(add(c, mul(heading, 0.22 + roll[1] * 0.29)));
            let twig = Twig {
                root,
                joint,
                tip,
                outward,
                normal,
                variant: s[9] as usize,
                seed,
            };
            twig.stem(mesh, bark);
            twigs.push(twig);
        }
        mesh.user.wood_vertex_count = mesh.positions.len() as u32;
        mesh.user.wood_triangles = mesh.triangles() as u32;
        let pigment = tree
            .rgb
            .map(|x| ((x as f32 / 255. + 0.055) / 1.055).powf(2.4));
        let shade = |twig: Twig, vigor: f32, age: f32| {
            let sun = (0.49
                + 0.059 * (twig.tip[1] - 4.)
                + 0.116 * twig.tip[0].hypot(twig.tip[2])
                + 0.21 * vigor)
                .clamp(0.63, 1.25);
            let senescence = (0.85 - sun + age * 0.33).clamp(0., 0.65);
            let tint = [
                1. + 0.3 * senescence,
                1. - 0.13 * senescence,
                1. - 0.25 * senescence,
            ];
            std::array::from_fn(|i| pigment[i] * tint[i] * sun)
        };
        self.grow_blades(mesh, &tree.key, twigs, shaped, shade, fit)
    }

    fn grow_blades(
        &self,
        mesh: &mut EzMesh,
        key: &str,
        twigs: impl IntoIterator<Item = Twig>,
        shaped: bool,
        shade: impl Fn(Twig, f32, f32) -> V,
        fit_point: impl Fn(V) -> V + Copy,
    ) -> Result<()> {
        let group = family(key, &self.kind);
        let slim = matches!(group, 9..=14);
        for twig in twigs {
            let shapes = self
                .variants
                .get(twig.variant)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| anyhow::anyhow!("no close blades for {}", key))?;
            let f = unit(sub(twig.tip, twig.joint));
            let right = side(twig.normal, f);
            let top = cross(f, right);
            let [phase, vigor, age, count] = variation(twig.seed, 0);
            let number = (if slim { 7 } else { 5 }) + (count * 2.98) as usize;
            let shoot_color = shade(twig, vigor, age);
            for j in 0..number {
                let [a, b, c, d] = variation(twig.seed, j + 1);
                let shape = &shapes[(j + twig.variant) % shapes.len()];
                let length = read(&shape[3..]);
                let half = read(&shape[6..]);
                let ratio = (dot(half, half) / dot(length, length).max(1.)).sqrt();
                let u = (j as f32 + 0.18 + a * 0.60) / number as f32;
                let base = mix(twig.joint, twig.tip, u);
                let turn = if matches!(group, 7 | 8) {
                    std::f32::consts::PI
                } else {
                    2.3999631
                };
                let angle = phase * std::f32::consts::TAU + j as f32 * turn + (a - 0.5) * 0.42;
                let (sn, cs) = angle.sin_cos();
                let rad = add(mul(right, cs), mul(top, sn));
                let sweep = 0.15 + 0.9 * u + (b - 0.5) * 0.57;
                let down = if matches!(group, 10 | 11) { 0.85 } else { 0.18 };
                let dir = unit(add(
                    add(rad, mul(f, sweep)),
                    add(mul(twig.outward, 0.16), [0., 0.30 * c - down, 0.]),
                ));
                let roll = (d - 0.5) * 1.18;
                let lateral = side(add([0., 1., 0.], mul(twig.normal, 0.54)), dir);
                let wing = add(
                    mul(lateral, roll.cos()),
                    mul(cross(dir, lateral), roll.sin()),
                );
                let size = (0.212 + 0.072 * vigor + 0.076 * b)
                    * (1.03 - 0.19 * u)
                    * (if slim { 1.19 } else { 1. });
                let aspect = if slim {
                    ratio.clamp(0.115, 0.21)
                } else {
                    ratio.clamp(0.215, 0.46)
                };
                let color = mul(shoot_color, 0.75 + 0.31 * a + u * 0.15);
                if shaped {
                    // The whole hexagon, as wide and as long as its kind's
                    // leaves need. Its number is the bud's own. The first
                    // stands where the plain blade stood; the kind's others
                    // at the same node turn to the twig's other side.
                    use crate::survey_models::leaf_shapes;
                    let own = (b * 65535.).round() as u32 & 15;
                    let r = (c * 13.37 + d * 7.77).fract();
                    for k in 0..leaf_shapes::at_node(group, r) {
                        let kf = k as f32;
                        let (dir, wing, c) = if k == 0 {
                            (dir, wing, c)
                        } else {
                            let angle = angle + kf * 3.6;
                            let (sn, cs) = angle.sin_cos();
                            let rad = add(mul(right, cs), mul(top, sn));
                            let c = (c + 0.37 * kf).fract();
                            let dir = unit(add(
                                add(rad, mul(f, sweep + 0.1 * kf)),
                                add(mul(twig.outward, 0.16), [0., 0.30 * c - down, 0.]),
                            ));
                            let roll = ((d + 0.61 * kf).fract() - 0.5) * 1.18;
                            let lateral = side(add([0., 1., 0.], mul(twig.normal, 0.54)), dir);
                            let wing = add(
                                mul(lateral, roll.cos()),
                                mul(cross(dir, lateral), roll.sin()),
                            );
                            (dir, wing, c)
                        };
                        let own = (own + 5 * k as u32) & 15;
                        let (cell, aspect, scale, fold) = leaf_shapes::canvas(group, own as u8);
                        let size = size
                            * scale
                            * if k == 0 {
                                1.
                            } else {
                                0.82 + 0.12 * (b * 7. + kf).fract()
                            };
                        blade(
                            mesh,
                            base,
                            mul(dir, size),
                            mul(wing, size * aspect),
                            color,
                            &[255; 9],
                            (c - 0.5) * 0.83,
                            Some((cell, fold)),
                            fit_point,
                        );
                    }
                    continue;
                }
                blade(
                    mesh,
                    base,
                    mul(dir, size),
                    mul(wing, size * aspect),
                    color,
                    &self.outline,
                    (c - 0.5) * 0.83,
                    None,
                    fit_point,
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn botanical_box_keeps_the_terminal_whorls_attached_and_within_budget() {
        use crate::survey_models::{DATA, manifest};
        let data: Vec<Growth> =
            serde_json::from_reader(flate2::read::GzDecoder::new(DATA)).unwrap();
        let tree = data.iter().find(|t| t.key == box_tree::KEY).unwrap();
        let records = crate::survey_models::foliage::load(manifest().unwrap()).unwrap();
        let crown = records.iter().find(|c| c.row == tree.row).unwrap();
        let nodes = &tree.wood[0];
        let shoots = box_tree::shoots(crown, tree, nodes, 0).unwrap();
        let mut m = EzMesh::default();
        box_tree::grow(crown, tree, &mut m, nodes, EzData::get().unwrap().bark).unwrap();
        let wood = m.user.wood_vertex_count as usize;
        let mut cursor = wood;
        let mut counts = [0usize; 2];
        let length = |v| dot(v, v).sqrt();
        let on_segment = |p, a, b| {
            let ab = sub(b, a);
            let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)).clamp(0., 1.);
            length(sub(p, mix(a, b, t))) < 0.00001
        };
        let supports = branches(nodes);
        assert_eq!(shoots.len(), SHOOTS);
        for shoot in &shoots {
            assert!(
                supports
                    .iter()
                    .any(|s| on_segment(shoot.root, s.a, add(s.a, s.delta)))
            );
            for t in &shoot.terminals {
                assert!(on_segment(t.root, shoot.joint, shoot.tip));
                assert!((4..=5).contains(&t.leaves.len()));
                counts[t.leaves.len() - 4] += 1;
                for b in &t.leaves {
                    assert!(on_segment(b.bud, t.root, t.tip));
                    assert!(length(sub(t.tip, b.bud)) < 0.031);
                    assert!((0.01999..=0.02501).contains(&length(sub(b.base, b.bud))));
                    assert!((0.08999..=0.17501).contains(&length(b.axis)));
                    assert!((0.02499..=0.04501).contains(&(2. * length(b.across))));
                    let p = &m.positions[cursor..cursor + 12];
                    assert_eq!(p[0], b.bud);
                    assert_eq!(p[3], b.base);
                    assert!(length(sub(mix(p[1], p[2], 0.5), p[3])) < 0.00001);
                    let up = unit(cross(b.axis, b.across));
                    assert!(up[1] >= 0.);
                    assert!(dot(sub(p[11], mix(p[5], p[9], 0.5)), up) > 0.001);
                    for i in 0..8 {
                        let edge0 = sub(p[3 + i], p[11]);
                        let edge1 = sub(p[3 + (i + 1) % 8], p[11]);
                        assert!(dot(cross(edge0, edge1), up) > 0.);
                    }
                    cursor += 12;
                }
            }
        }
        assert!(counts.iter().all(|n| *n > 0));
        assert_eq!(m.positions.len(), cursor);
        assert!(m.indices.iter().all(|&i| (i as usize) < cursor));
        assert!(m.normals.iter().all(|n| (length(*n) - 1.).abs() < 0.002));
        for &[x, y, z] in &m.positions[wood..] {
            assert!(x.hypot(z) <= WIDTH * 0.5 && (4.3..=HEIGHT).contains(&y));
        }
        let leaves = (cursor - wood) / 12;
        assert_eq!(m.triangles() - m.user.wood_triangles as usize, leaves * 9);
        // The base stem uses at most eight sides per branch.
        assert!(m.triangles() + 16 * (nodes.len() - 1) < 110_000);
        eprintln!(
            "Brisbane box: {leaves} blades, {} triangles above the branch graph",
            m.triangles()
        );
    }

    #[test]
    fn close_leaf_geometry_follows_each_stem_and_has_no_cluster_quads() {
        let mut peak = 0;
        let mut totals = [0usize; 3];
        let mut rows = 0;
        for tree in crate::survey_models::close_meshes().unwrap() {
            let (row, m) = tree.unwrap();
            let n = m.positions.len();
            let wood = m.user.wood_vertex_count as usize;
            let leaves = (n - wood) / BLADE_VERTS;
            assert_eq!(n - wood, leaves * BLADE_VERTS);
            assert_eq!(m.user.leaf_triangles as usize, leaves * 6);
            assert!((2500..=5000).contains(&leaves), "{row} {leaves}");
            assert!(m.triangles() < 38000);
            assert!(m.indices.iter().all(|i| (*i as usize) < n));
            assert!(m.part[..wood].iter().all(|&x| x == 0));
            assert!(m.part[wood..].iter().all(|&x| x == 1));
            for k in wood..n {
                let [x, y, z] = m.positions[k];
                assert!(x.hypot(z) <= WIDTH * 0.5 + 0.001 && (4.299..=10.001).contains(&y));
                let uv = m.uvs[k];
                assert!(uv[0] > 0.75 && uv[1] < 0.25, "spray on close tree {row}");
                assert!((dot(m.normals[k], m.normals[k]) - 1.).abs() < 0.002);
            }
            let mut stem = wood - SHOOTS * 9;
            let centre = |k| {
                mul(
                    add(add(m.positions[k], m.positions[k + 1]), m.positions[k + 2]),
                    1. / 3.,
                )
            };
            let mut curved = 0;
            for leaf in m.positions[wood..].chunks_exact(BLADE_VERTS) {
                while stem < wood {
                    let p = centre(stem + 3);
                    let delta = sub(centre(stem + 6), p);
                    let t =
                        (dot(sub(leaf[0], p), delta) / dot(delta, delta).max(1e-12)).clamp(0., 1.);
                    let off = sub(leaf[0], add(p, mul(delta, t)));
                    if dot(off, off) < 1e-8 {
                        break;
                    }
                    stem += 9;
                }
                assert!(stem < wood, "detached blade {row}");
                let normal = unit(cross(sub(leaf[3], leaf[0]), sub(leaf[4], leaf[2])));
                if dot(sub(leaf[6], leaf[0]), normal).abs() > 0.001 {
                    curved += 1;
                }
            }
            assert!(curved * 10 > leaves * 9, "flat leaves {row}");
            peak = peak.max(m.triangles());
            totals[0] += leaves;
            totals[1] += m.triangles();
            totals[2] += n * 32 + m.indices.len() * 4;
            rows += 1;
        }
        assert_eq!(rows, crate::survey_models::model_count().unwrap());
        eprintln!(
            "{rows} forms, {} folded leaves, {} triangles total, {peak} peak, {} GPU bytes",
            totals[0], totals[1], totals[2]
        );
    }
}
