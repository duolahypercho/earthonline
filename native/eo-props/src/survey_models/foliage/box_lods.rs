//! Brisbane box silhouettes and shadow casters. The growth records are
//! ordered by progressive farthest-point sampling. Taking a shorter prefix
//! keeps the crown's extremities and the same twigs in every mesh.
use super::canopy::box_tree::{self, Blade, BoxShoot};
use super::*;

const KEEP: [usize; 3] = [540, 270, 96];
const ARMS: [usize; 3] = [4, 2, 1];

// Use a tapered strip along the centreline of the twig. Each side shoot
// starts at a real node of that line, and each reduced blade at its own bud.
fn twig(mesh: &mut EzMesh, shoot: &BoxShoot, arms: usize, bark: AtlasRect) {
    let n = mesh.positions.len() as u32;
    let axis = unit(sub(shoot.tip, shoot.root));
    let tangent = side(shoot.normal, axis);
    let upright = unit(cross(axis, tangent));
    let mut ring = |p: V, r: f32, v: f32| {
        for sign in [-1., 1.] {
            vertex(
                mesh,
                add(p, mul(tangent, sign * r)),
                unit(add(upright, mul(tangent, sign))),
                [0.53, 0.41, 0.31],
                0,
                bark,
                0.5 + sign * 0.25,
                v,
            );
        }
    };
    ring(shoot.root, 0.011, 0.);
    ring(shoot.joint, 0.005, 0.65);
    vertex(
        mesh,
        shoot.tip,
        upright,
        [0.64, 0.59, 0.42],
        0,
        bark,
        0.5,
        1.,
    );
    mesh.indices
        .extend([n, n + 2, n + 1, n + 1, n + 2, n + 3, n + 2, n + 4, n + 3]);
    for arm in &shoot.terminals[1..arms] {
        let first = mesh.positions.len() as u32;
        let direction = unit(sub(arm.tip, arm.root));
        let transverse = side(shoot.normal, direction);
        let surface = unit(cross(direction, transverse));
        for sign in [-1., 1.] {
            vertex(
                mesh,
                add(arm.root, mul(transverse, 0.0035 * sign)),
                surface,
                [0.53, 0.41, 0.31],
                0,
                bark,
                0.5 + 0.25 * sign,
                0.,
            );
        }
        vertex(mesh, arm.tip, surface, [0.47, 0.54, 0.26], 0, bark, 0.5, 1.);
        mesh.indices.extend([first, first + 2, first + 1]);
    }
}

// Retain the axis and roll of each sampled blade. Share the lost area
// between span and length, favouring span to avoid an inflated silhouette.
// A diamond occupies half its bounding rectangle versus roughly three
// quarters for the source blade. Include the petiole in its long diagonal.
fn folded(mesh: &mut EzMesh, blade: &Blade, area: f32, length: f32) {
    let start = blade.bud;
    let axis = add(sub(blade.base, start), mul(blade.axis, length));
    // The new diagonal already includes the length multiplier. Scale
    // half-width by the desired area divided by that actual stretch.
    let width = area * dot(blade.axis, blade.axis).sqrt() / dot(axis, axis).sqrt().max(1e-6);
    let mut span = mul(blade.across, width);
    let mut normal = unit(cross(axis, span));
    if normal[1] < 0. {
        normal = mul(normal, -1.);
        span = mul(span, -1.);
    }
    if let Some(form) = &blade.form {
        let radius = dot(span, span).sqrt();
        let tip = add(
            add(start, axis),
            add(
                mul(span, 0.32 * form.sweep),
                mul(normal, -blade.bend * radius),
            ),
        );
        let edge = unit(span);
        let first = mesh.positions.len() as u32;
        let tile = tile(15);
        vertex(mesh, start, normal, blade.tint, 1, tile, 0., 0.5);
        let tip_normal = unit(add(
            sub(normal, mul(edge, blade.twist)),
            mul(unit(axis), 0.37 * blade.bend),
        ));
        vertex(mesh, fit(tip), tip_normal, blade.tint, 1, tile, 1., 0.5);
        for sign in [1., -1.] {
            // Preserve the source blade's curl and staggered shoulders.
            // Project both wings below the new diagonal so the fold survives.
            let u = 0.51 + 0.067 * form.skew + sign * 0.088 * form.wave;
            let w = sign + 0.17 * form.skew;
            let fold = 0.39 + 0.12 * form.sweep - sign * blade.twist * u;
            let p = add(
                mix(start, tip, u),
                sub(mul(span, w), mul(normal, fold * radius)),
            );
            let n = unit(add(normal, mul(edge, sign * fold)));
            vertex(mesh, fit(p), n, blade.tint, 1, tile, u, 0.5 + 0.46 * sign);
        }
        mesh.indices
            .extend([first, first + 1, first + 2, first, first + 3, first + 1]);
        return;
    }
    let shoulder = add(
        add(start, mul(axis, 0.55)),
        mul(normal, -0.41 * dot(span, span).sqrt()),
    );
    let edge = mul(unit(span), 0.39);
    let first = mesh.positions.len() as u32;
    for (p, n, u, v) in [
        (start, normal, 0., 0.5),
        (fit(add(start, axis)), normal, 1., 0.5),
        (
            fit(add(shoulder, span)),
            unit(add(normal, edge)),
            0.55,
            0.96,
        ),
        (
            fit(sub(shoulder, span)),
            unit(sub(normal, edge)),
            0.55,
            0.04,
        ),
    ] {
        vertex(mesh, p, n, blade.tint, 1, tile(15), u, v);
    }
    mesh.indices
        .extend([first, first + 1, first + 2, first, first + 3, first + 1]);
}

pub(super) fn grow(
    crown: &Crown,
    tree: &Growth,
    mesh: &mut EzMesh,
    level: usize,
    nodes: &[[i16; 5]],
) -> Result<()> {
    grow_for(
        crown,
        tree,
        mesh,
        level,
        nodes,
        crate::survey_models::box_growth(),
    )
}

fn grow_for(
    crown: &Crown,
    tree: &Growth,
    mesh: &mut EzMesh,
    level: usize,
    nodes: &[[i16; 5]],
    growth: bool,
) -> Result<()> {
    let bark = EzData::get()?.bark;
    // The source stations are already ordered by spread. Avoid building
    // thousands of unused blades and projecting every discarded attachment.
    let limit = if growth { KEEP[level] } else { KEEP[0] };
    let shoots = box_tree::sample(crown, tree, nodes, level, limit, growth)?;
    let keep = KEEP[level].min(shoots.len());
    let arms = ARMS[level];
    ensure!(keep > 0, "empty Brisbane box canopy");
    for shoot in &shoots[..keep] {
        twig(mesh, shoot, arms, bark);
    }
    mesh.user.wood_vertex_count = mesh.positions.len() as u32;
    mesh.user.wood_triangles = mesh.triangles() as u32;

    // A terminal keeps three leaves on the leader and two or three on
    // laterals. Their order is stable when the shadow cascade changes.
    let leaves = [10, 5, 3][level];
    let count: usize = shoots
        .iter()
        .flat_map(|s| &s.terminals)
        .map(|t| t.leaves.len())
        .sum();
    let count = if growth && level > 0 {
        // Estimate the full blade area from the density of the kept sample.
        count * KEEP[0].min(tree.leaves.len()) / keep
    } else {
        count
    };
    let ratio = count as f32 / (keep * leaves) as f32;
    let area = 1.5 * ratio;
    let length = area.powf(0.38);
    for shoot in &shoots[..keep] {
        for (j, arm) in shoot.terminals[..arms].iter().enumerate() {
            let n = if j == 0 || j == 2 { 3 } else { 2 };
            ensure!(arm.leaves.len() >= n, "incomplete Brisbane box terminal");
            for i in 0..n {
                let index = if growth { i } else { i * arm.leaves.len() / n };
                let leaf = &arm.leaves[index];
                folded(mesh, leaf, area, length);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_growth_preserves_coverage_and_anchors_across_reductions() {
        let (tree, crown) = box_tree::specimen();
        let mut first_buds = std::collections::HashSet::new();
        let mut areas = [0.; 3];
        for level in 0..3 {
            let mut mesh = EzMesh::default();
            let nodes = &tree.wood[level];
            grow_for(&crown, &tree, &mut mesh, level, nodes, true).unwrap();
            let leaves = &mesh.positions[mesh.user.wood_vertex_count as usize..];
            assert_eq!(leaves.len(), KEEP[level] * [10, 5, 3][level] * 4);
            for leaf in leaves.chunks_exact(4) {
                let [a, b, c, d] = <[V; 4]>::try_from(leaf).unwrap();
                let key = a.map(f32::to_bits);
                if level == 0 {
                    first_buds.insert(key);
                } else {
                    assert!(first_buds.contains(&key), "bud shifted at level {level}");
                }
                let limit = [0.510, 0.765, 1.275][level];
                assert!(
                    leaf.iter()
                        .all(|&p| sub(p, a).iter().all(|x| x.abs() <= limit))
                );
                let left = cross(sub(b, a), sub(c, a));
                let right = cross(sub(d, a), sub(b, a));
                let fold = cross(left, right);
                assert!(dot(fold, fold) > 0.);
                areas[level] += 0.5 * (dot(left, left).sqrt() + dot(right, right).sqrt());
            }
            assert!(
                mesh.triangles() + (nodes.len() - 1) * [16, 8, 6][level]
                    <= [15600, 4000, 1000][level]
            );
        }
        for area in &areas[1..] {
            assert!(
                (0.8..1.2).contains(&(area / areas[0])),
                "coverage imbalance {areas:?}"
            );
        }
    }

    #[test]
    fn botanical_box_reduced_meshes_keep_buds_fold_and_coverage() {
        let records: Vec<Growth> =
            serde_json::from_reader(flate2::read::GzDecoder::new(crate::survey_models::DATA))
                .unwrap();
        let g = records.iter().find(|g| g.key == box_tree::KEY).unwrap();
        let crown = load(manifest().unwrap())
            .unwrap()
            .into_iter()
            .find(|c| c.row == g.row)
            .unwrap();
        let mut areas = [0.; 3];
        let mut near_buds = Vec::new();
        for level in 0..3 {
            let nodes = &g.wood[level];
            let mut m = EzMesh::default();
            grow(&crown, g, &mut m, level, nodes).unwrap();
            let first = m.user.wood_vertex_count as usize;
            let shots = box_tree::shoots(&crown, g, nodes, level).unwrap();
            let wood = m.user.wood_triangles as usize;
            assert!(
                m.triangles() + (nodes.len() - 1) * [16, 8, 6][level] <= [15600, 4000, 1000][level]
            );
            assert!(m.indices[..wood * 3].iter().all(|&i| (i as usize) < first));
            assert!(
                m.indices[wood * 3..]
                    .iter()
                    .all(|&i| (first..m.positions.len()).contains(&(i as usize)))
            );
            let mut leaf = first;
            for shot in &shots[..KEEP[level]] {
                for arm in &shot.terminals[..ARMS[level]] {
                    let mut matched = 0;
                    while leaf < m.positions.len()
                        && arm.leaves.iter().any(|b| b.bud == m.positions[leaf])
                    {
                        let [a, b, c, d] =
                            <[V; 4]>::try_from(&m.positions[leaf..leaf + 4]).unwrap();
                        // Each position is stored relative to the bud in the prop buffer.
                        let limit = [0.510, 0.765, 1.275][level];
                        for p in [b, c, d] {
                            assert!(
                                sub(p, a).iter().all(|x| x.abs() <= limit),
                                "blade outside packed range at {level} {leaf}"
                            );
                        }
                        let n = cross(sub(b, a), sub(c, a));
                        let o = cross(sub(d, a), sub(b, a));
                        let bend = cross(n, o);
                        assert!(dot(bend, bend) > 0., "flat blade at {level} {leaf}");
                        areas[level] += (dot(n, n).sqrt() + dot(o, o).sqrt()) * 0.5;
                        assert!(
                            m.uvs[leaf..leaf + 4]
                                .iter()
                                .all(|&[u, v]| u > 0.75 && v < 0.25)
                        );
                        if level == 0 {
                            near_buds.push(a);
                        } else {
                            assert!(near_buds.contains(&a), "bud shifted at level {level}");
                        }
                        matched += 1;
                        leaf += 4;
                    }
                    assert!((2..=3).contains(&matched));
                }
            }
            assert_eq!(leaf, m.positions.len());
            for &p in &m.positions[first..] {
                assert!(p[0].hypot(p[2]) <= 3.001 && (4.299..=10.001).contains(&p[1]));
            }
        }
        for area in &areas[1..] {
            assert!(
                (0.8..1.2).contains(&(area / areas[0])),
                "unbalanced leaf areas {areas:?}"
            );
        }
    }
}
