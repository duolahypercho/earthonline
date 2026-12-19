// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See UPSTREAM.json for upstream files, changes and licence details.

//! Native affine skinning adapted from NaniteAssemblyTransform.ush at
//! 3eff67728f3af055923319b71972e86b39cc77bd. The caller supplies uncompressed
//! Earth pose deltas. Transforms retain the packed part's nonuniform scale.

use super::Packed;
use anyhow::{Context, Result, ensure};

type Rows = [[f32; 4]; 3];

/// Poses one part in tree-local metres. Both palette snapshots use this same operation.
/// The packed transforms already include the translation from the part to its parent.
pub fn skin(assembly: &Packed, index: usize, palette: &[Rows]) -> Result<Rows> {
    let part = assembly
        .local(index)
        .context("missing assembly transform")?
        .map(|r| r.map(|v| v as f32));
    let weights = assembly
        .influences(index)
        .context("invalid assembly bone header")?;
    ensure!(finite(&part), "invalid part transform");
    if weights.is_empty() {
        return Ok(part);
    }
    let mut joint = [[0.0f32; 4]; 3];
    for w in &weights {
        let pose = palette
            .get(w.joint as usize)
            .context("assembly joint outside palette")?;
        ensure!(finite(pose), "nonfinite joint transform");
        let weight = if weights.len() == 1 {
            1.0
        } else {
            f32::from(w.weight) / 255.0
        };
        for (row, src) in joint.iter_mut().zip(pose) {
            for (d, s) in row.iter_mut().zip(src) {
                *d += weight * *s;
            }
        }
    }
    compose(part, joint)
}

fn finite(m: &Rows) -> bool {
    m.iter().flatten().all(|v| v.is_finite())
}

fn compose(part: Rows, joint: Rows) -> Result<Rows> {
    // NaniteAssemblyTransform.ush uses row vectors and Z-up. Here vectors are
    // columns in Earth Y-up, so compose in reverse order and visit axes X,Z,Y.
    let mut m: Rows = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let v = joint[i][0] * part[0][j] + joint[i][2] * part[2][j] + joint[i][1] * part[1][j];
            if j == 3 { v + joint[i][3] } else { v }
        })
    });
    let dot =
        |m: &Rows, a: usize, b: usize| m[0][a] * m[0][b] + m[2][a] * m[2][b] + m[1][a] * m[1][b];
    // Remove shear after the blend, preserving part scale and the sign of the frame.
    for (axis, onto) in [(2, 0), (1, 0), (1, 2)] {
        let len2 = dot(&m, onto, onto);
        ensure!(len2.is_finite() && len2 > 0.0, "singular assembly frame");
        let scale = dot(&m, axis, onto) / len2;
        for row in &mut m {
            row[axis] -= scale * row[onto];
        }
    }
    let last = dot(&m, 1, 1);
    ensure!(
        finite(&m) && last.is_finite() && last > 0.0,
        "unrepresentable assembly frame"
    );
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::super::{Influence, Node, Part, encode};
    use super::*;
    use glam::Vec3;

    const LOCAL: Rows = [[2., 0., 0., 0.75], [0., 0.5, 0., 1.5], [0., 0., 3., -1.]];
    const BIND: Rows = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
    const TURN: Rows = [[0., 0., 1., 2.], [0., 1., 0., 0.], [-1., 0., 0., 1.]];

    fn hierarchy(influences: &[Influence]) -> Packed {
        let p = Part {
            id: 1,
            source_id: 774,
            material_remap: &[44],
        };
        let n = Node {
            id: 14,
            part_id: 1,
            local: LOCAL.map(|v| v.map(f64::from)),
            influences,
        };
        encode(&[p], &[n], 2).unwrap()
    }

    #[test]
    fn rest_single_and_blended_parts_retain_offsets_and_orthogonal_axes() -> Result<()> {
        let rigid = hierarchy(&[]);
        assert!(rigid.attachment_words().is_empty());
        assert_eq!(skin(&rigid, 0, &[])?, LOCAL);
        assert!(skin(&rigid, 1, &[]).is_err());
        let single = hierarchy(&[Influence {
            joint: 1,
            weight: 255,
        }]);
        let rows = skin(&single, 0, &[BIND, TURN])?;
        assert_eq!(
            rows,
            [[0., 0., 3., 1.], [0., 0.5, 0., 1.5], [-2., 0., 0., 0.25]]
        );
        let pair = hierarchy(&[
            Influence {
                joint: 0,
                weight: 170,
            },
            Influence {
                joint: 1,
                weight: 85,
            },
        ]);
        let blended = skin(&pair, 0, &[BIND, TURN])?;
        let [x, y, z] = [0, 1, 2].map(|i| Vec3::from_array(blended.map(|r| r[i])));
        assert!(x.cross(y).dot(z) > 0.);
        assert!(x.dot(z).abs() < 1e-5 && y.dot(z).abs() < 1e-5 && y.dot(x).abs() < 1e-5);
        assert!(x.distance(Vec3::new(4. / 3., 0., -2. / 3.)) < 1e-6);
        assert!((blended[0][3] - 5. / 6.).abs() < 1e-6);
        assert!((blended[2][3] + 7. / 12.).abs() < 1e-6);
        // The second axis removed is Y in Earth space. A shear in +Y
        // on the local Z axis must survive the projection onto X.
        let mut shear = BIND;
        shear[1][2] = 0.125;
        let posed = skin(&single, 0, &[BIND, shear])?;
        assert_eq!(posed[1][2], 0.375);
        assert!(posed[2][1] < 0.);
        Ok(())
    }

    #[test]
    fn validation_rejects_missing_or_invalid_poses_before_a_draw() {
        let single = hierarchy(&[Influence {
            joint: 1,
            weight: 255,
        }]);
        assert!(skin(&single, 0, &[BIND]).is_err());
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad = BIND;
            bad[2][3] = v;
            assert!(skin(&single, 0, &[BIND, bad]).is_err());
        }
        let pair = hierarchy(&[
            Influence {
                joint: 0,
                weight: 170,
            },
            Influence {
                joint: 1,
                weight: 85,
            },
        ]);
        let mut opposite = BIND;
        opposite[1][1] = -2.;
        assert!(skin(&pair, 0, &[BIND, opposite]).is_err());
    }
}
