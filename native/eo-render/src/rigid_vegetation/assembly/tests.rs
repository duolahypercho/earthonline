// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See UPSTREAM.json for upstream files, changes and licence details.

use super::*;

const IDENTITY: LocalTransform = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
const PART: Part<'static> = Part {
    id: 35,
    source_id: 3,
    material_remap: &[8, 2],
};
const NODE: Node<'static> = Node {
    id: 99,
    part_id: 35,
    local: IDENTITY,
    influences: &[],
};
const fn w(joint: u32, weight: u8) -> Influence {
    Influence { joint, weight }
}

#[test]
fn local_metres_round_trip_with_rotation_and_nonuniform_scale() {
    let input = Node {
        local: [
            [0.252, -0.576, 0.744, 2.75],
            [0.56, 0.72, 0., -0.14],
            [-0.336, 0.768, 0.558, 4.08],
        ],
        ..NODE
    };
    let p = encode(&[PART], &[input], 0).unwrap();
    assert_eq!(
        p.packed_transforms_cm(),
        &[[
            [0.252, 0.744, -0.576, 275.],
            [-0.336, 0.558, 0.768, 408.],
            [0.56, 0., 0.72, -14.]
        ]]
    );
    let local = p.local(0).unwrap();
    let xyz = local.map(|[x, y, z, t]| 0.017 * x - 0.035 * y + 0.076 * z + t);
    for (got, want) in xyz.into_iter().zip([2.830988, -0.15568, 4.089816]) {
        assert!((got - want).abs() < 1e-7);
    }
    let decoded = Node { local, ..input };
    let q = encode(&[PART], &[decoded], 0).unwrap();
    assert_eq!(q.packed_transforms_cm(), p.packed_transforms_cm());
    assert_eq!(p.local(1), None);
    assert!(p.attachment_words().is_empty());
    assert_eq!(p.influences(0), Some(vec![]));
}

#[test]
fn stable_ids_materials_and_mixed_rig_follow_grouped_parts() {
    let parts = [
        PART,
        Part { id: 7, ..PART },
        Part {
            id: 0,
            source_id: 89,
            material_remap: &[5],
        },
    ];
    let nodes = [
        Node {
            id: 10,
            part_id: 0,
            influences: &[w(17, 255)],
            ..NODE
        },
        Node {
            influences: &[w(23, 128), w(3, 80), w(0xff_ffff, 47)],
            ..NODE
        },
        Node {
            id: 12,
            part_id: 0,
            ..NODE
        },
        Node {
            id: 41,
            influences: &[w(2, 155), w(3, 100)],
            ..NODE
        },
    ];
    let packed = encode(&parts, &nodes, 1 << 24).unwrap();
    assert_eq!(packed.ids(), [99, 41, 10, 12]);
    assert_eq!(
        packed.batches(),
        &[
            Batch {
                part_id: 35,
                source_id: 3,
                material_remap: vec![8, 2],
                instances: 0..2
            },
            Batch {
                part_id: 0,
                source_id: 89,
                material_remap: vec![5],
                instances: 2..4
            },
        ]
    );
    assert_eq!(
        packed.attachment_words(),
        &[
            0x0300_0000,
            0x0200_0003,
            0x0100_0011,
            0,
            0x1780,
            0x350,
            0xffff_ff2f,
            0x29b,
            0x364
        ]
    );
    for (slot, source) in [1, 3, 0, 2].into_iter().enumerate() {
        assert_eq!(packed.influences(slot).unwrap(), nodes[source].influences);
    }
    assert_eq!(packed.influences(4), None);
}

#[test]
fn reject_invalid_affine_transforms_without_clamping() {
    for (row, col, value) in [
        (0, 0, -1.),
        (1, 1, 0.),
        (1, 1, 1e-12),
        (1, 0, 0.2),
        (0, 1, f64::NAN),
        (2, 3, f64::INFINITY),
        (1, 3, f64::from(f32::MAX)),
        (2, 2, 1e60),
    ] {
        let mut bad = NODE;
        bad.local[row][col] = value;
        assert_eq!(
            encode(&[PART], &[bad], 0).unwrap_err(),
            EncodeError::InvalidTransform(99)
        );
    }
}

#[test]
fn reject_invalid_mappings_and_joint_weights() {
    assert!(encode(&[], &[NODE], 0).is_err());
    assert!(encode(&[PART, PART], &[NODE], 0).is_err());
    assert!(encode(&[PART], &[NODE, NODE], 0).is_err());
    for material_remap in [&[][..], &[u32::MAX]] {
        let bad = Part {
            material_remap,
            ..PART
        };
        assert_eq!(
            encode(&[bad], &[NODE], 0).unwrap_err(),
            EncodeError::InvalidMaterial(35)
        );
    }
    for bad in [
        &[w(8, 255)][..],
        &[w(0, 0)],
        &[w(0, 40), w(0, 215)],
        &[w(2, 128), w(3, 128)],
        &[w(4, 254)],
    ] {
        let node = Node {
            influences: bad,
            ..NODE
        };
        assert_eq!(
            encode(&[PART], &[node], 8).unwrap_err(),
            EncodeError::InvalidInfluences(99)
        );
    }
    let too_many: Vec<_> = (0..17).map(|j| w(j, 15)).collect();
    let node = Node {
        influences: &too_many,
        ..NODE
    };
    assert!(encode(&[PART], &[node], 17).is_err());
    let too_high = Node {
        influences: &[w(1 << 24, 255)],
        ..NODE
    };
    assert!(encode(&[PART], &[too_high], 1 + (1 << 24)).is_err());
}

#[test]
fn final_hierarchy_index_and_last_payload_are_addressable() {
    let weights: Vec<_> = (0..16)
        .map(|i| w(i, if i == 15 { 15 } else { 16 }))
        .collect();
    let mut nodes: Vec<_> = (0..MAX_INSTANCES as u32)
        .map(|id| Node {
            id,
            influences: &weights,
            ..NODE
        })
        .collect();
    let packed = encode(&[PART], &nodes, 16).unwrap();
    assert_eq!(packed.influences(MAX_INSTANCES - 1).unwrap(), weights);
    assert_eq!(packed.attachment_words().len(), MAX_INSTANCES * 17);
    nodes.push(Node {
        id: MAX_INSTANCES as u32,
        ..NODE
    });
    assert_eq!(
        encode(&[PART], &nodes, 16).unwrap_err(),
        EncodeError::TooManyInstances
    );
}
