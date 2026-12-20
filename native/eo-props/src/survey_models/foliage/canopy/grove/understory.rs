//! Native understory blades, folded along their midribs. Source color
//! comes from crown4. No meadow atlas, borrowed species or hidden core.
use super::*;
pub(super) fn plain() -> AtlasRect {
    AtlasRect {
        u0: 0.,
        v0: 0.,
        u1: 1.,
        v1: 1.,
    }
}
fn norm3(p: V) -> V {
    let l = dot(p, p).sqrt().max(1e-6);
    p.map(|v| v / l)
}
// Keep the same tapered tube. The ovate shoots need only a single
// intermediate ring between the stem joint and the terminal tip.
pub(super) fn stem_rings(
    mesh: &mut EzMesh,
    stem: Twig,
    bark: AtlasRect,
    ovate_blades: bool,
) -> usize {
    let anchor = mesh.positions.len();
    stem.stem(mesh, bark);
    let tip: [V; 3] = std::array::from_fn(|i| mesh.positions[anchor + 6 + i]);
    mesh.indices.truncate(mesh.indices.len() - 18);
    mesh.positions.truncate(anchor + 6);
    mesh.normals.truncate(anchor + 6);
    mesh.uvs.truncate(anchor + 6);
    mesh.part.truncate(anchor + 6);
    mesh.colors.truncate(anchor + 6);
    let segments = if ovate_blades { 2 } else { 3 };
    for k in 1..=segments {
        let t = k as f32 / segments as f32;
        let a = mesh.positions.len() as u32 - 3;
        for i in 0..3 {
            let j = anchor + 3 + i;
            let p = mix(mesh.positions[j], tip[i], t);
            let normal = mesh.normals[j];
            vertex(
                mesh,
                p,
                normal,
                [1.; 3],
                0,
                bark,
                0.25 * (i + 1) as f32,
                0.5 + 0.5 * t,
            );
            let (x, y) = (a + i as u32, a + (i as u32 + 1) % 3);
            mesh.indices.extend([x, y, x + 3, y, y + 3, x + 3]);
        }
    }
    anchor + 3
}

fn frame(shoot: &Shoot, height_m: f64, j: usize) -> (V, V, V, f32) {
    let [a, b, c, d] = variation(shoot.stem.seed, j + 1);
    let n = norm3(add(
        shoot.stem.outward,
        [2.2 * (a - 0.5), 2.2 * (b - 0.5) + 0.2, 2.2 * (c - 0.5)],
    ));
    let len = height_m.min(grove::UNDERSTORY.height_m[1]) as f32 * 0.06 * (0.75 + 0.5 * d);
    let spin = variation(shoot.stem.seed, j + 23)[1] * std::f32::consts::TAU;
    let any = if n[1].abs() < 0.9 {
        [0., 1., 0.]
    } else {
        [1., 0., 0.]
    };
    let t0 = norm3(cross(n, any));
    let t1 = cross(n, t0);
    let (ss, cs) = spin.sin_cos();
    let axis = add(mul(t0, cs), mul(t1, ss));
    let wing = sub(mul(t1, cs), mul(t0, ss));
    (axis, wing, n, len)
}

pub(super) fn leaves(
    shoot: &Shoot,
    mesh: &mut EzMesh,
    anchors: &mut Vec<Attachment>,
) -> Result<()> {
    for j in 0..12 {
        let support = shoot.anchor + j;
        let base = mesh.positions[support];
        let (axis, wing, n, len) = frame(shoot, mesh.user.height_m, j);
        let wid = len * 0.50;
        let points = [(-0.5, 0.), (0., -0.5), (0.5, 0.), (0., 0.5)];
        let raw =
            points.map(|(f, g)| std::array::from_fn(|k| axis[k] * f * len + wing[k] * g * wid));
        let offsets: [V; 4] = std::array::from_fn(|i| {
            let fold = if i % 2 == 1 {
                mul(n, -0.125 * wid)
            } else {
                [0.; 3]
            };
            add(sub(raw[i], raw[0]), fold)
        });
        let first = mesh.positions.len() as u32;
        for (i, (f, g)) in points.into_iter().enumerate() {
            let norm = if i == 1 {
                unit(cross(offsets[1], offsets[2]))
            } else if i == 3 {
                unit(cross(offsets[2], offsets[3]))
            } else {
                n
            };
            vertex(
                mesh,
                offsets[i],
                norm,
                shoot.tint,
                1,
                plain(),
                0.5 + g,
                0.5 + f,
            );
        }
        fit::attach(&mut mesh.positions[first as usize..], base, shoot.lobe)?;
        anchors.push(Attachment {
            root: first,
            support: support as u32,
        });
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }
    Ok(())
}

pub(super) fn ovate(
    shoot: &Shoot,
    mesh: &mut EzMesh,
    anchors: &mut Vec<Attachment>,
) -> Result<()> {
    // Preserve the bud seeds at the stem joint and tip. Rotate the two
    // middle attachments on the new ring so one side is not always bare.
    let a = (shoot.stem.seed % 3) as usize;
    let b = (a + 1) % 3;
    let buds = [
        (0, 0),
        (1, 1),
        (2, 2),
        (3 + a, 3 + a),
        (3 + b, 6 + b),
        (6, 9),
        (7, 10),
        (8, 11),
    ];
    for (index, j) in buds {
        let support = shoot.anchor + index;
        let base = mesh.positions[support];
        let (axis, wing, n, len) = frame(shoot, mesh.user.height_m, j);
        let [p, q, r, s] = variation(shoot.stem.seed, j + 40);
        let proximal = 0.18 + 0.10 * p;
        let distal = 0.62 + 0.12 * q;
        let taper = 0.37 + 0.06 * r;
        let fold = 0.16 + 0.18 * s;
        let skew = 0.04 * (variation(shoot.stem.seed, j + 60)[0] - 0.5);
        // Projected area before lobe clipping is 3/8 length squared.
        // Eight blades thus match twelve diamonds of area 1/4 each
        // at the same length. Each shoot still has 48 blade vertices.
        let area = 0.5 * distal + (1. - proximal) * taper;
        let width = len * (0.375 / area);
        let points: [(f32, f32); 6] = [
            (0., 0.),
            (proximal - skew, -0.5),
            (distal - skew, -taper),
            (1., 0.),
            (distal + skew, taper),
            (proximal + skew, 0.5),
        ];
        let first = mesh.positions.len() as u32;
        for (along, side) in points {
            // Both halves meet along the midrib, whose normal bisects
            // the two flanks. UV.y also follows the actual shoulder.
            let across = sub(mul(wing, side), mul(n, fold * side.abs()));
            let offset = add(mul(axis, along * len), mul(across, width));
            let normal = if side == 0. {
                n
            } else {
                unit(add(n, mul(wing, fold * side.signum())))
            };
            vertex(mesh, offset, normal, shoot.tint, 1, plain(), 0.5 + side, along);
        }
        fit::attach(&mut mesh.positions[first as usize..], base, shoot.lobe)?;
        anchors.push(Attachment {
            root: first,
            support: support as u32,
        });
        mesh.indices
            .extend([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5].map(|i| first + i));
    }
    Ok(())
}
