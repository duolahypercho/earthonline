// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See UPSTREAM.json for upstream files, changes and licence details.

//! Offline preparation of rigid foliage instances. One call encodes one hierarchy.
//!
//! Adapted from EncodeAssemblyData and AddAssemblyParts at Unreal Engine revision
//! 3eff67728f3af055923319b71972e86b39cc77bd. The caller owns prototype geometry,
//! material registrations, skeleton, bind matrices, wind limits and all GPU work.
//! Only local bind transforms and already quantized joint weights are accepted.
//! A bone-relative transform must be resolved against its bind pose first.

pub mod skin;
pub mod voxel;
pub mod wind;

use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// The last 16-bit hierarchy index is reserved.
pub const MAX_INSTANCES: usize = 65_535;
pub const MAX_INFLUENCES: usize = 16;
const JOINT_LIMIT: u32 = 1 << 24;
const OFFSET_LIMIT: usize = 1 << 20;
const AXIS: [usize; 3] = [0, 2, 1];

/// Three affine rows applied to a column vector [x, y, z, 1] in tree-local Y-up
/// metres. The first three columns carry a proper rotation times positive XYZ
/// scales. Non-uniform scales are supported. Null axes, shear and reflections
/// are rejected. Normals require the normalized inverse transpose.
pub type LocalTransform = [[f64; 4]; 3];

/// One registered mesh. Local material indices address the remap in slot order.
#[derive(Clone, Copy, Debug)]
pub struct Part<'a> {
    pub id: u32,
    /// Stable source ID, e.g. the blade chosen to represent this prototype.
    pub source_id: u32,
    pub material_remap: &'a [u32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Influence {
    /// Index into the supplied, final skeleton palette.
    pub joint: u32,
    /// Positive normalized weight. All weights for a node must sum to 255.
    pub weight: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Node<'a> {
    pub id: u32,
    pub part_id: u32,
    pub local: LocalTransform,
    /// Empty for rigid, unanimated parts. Quantization order is preserved.
    pub influences: &'a [Influence],
}

/// One nonempty range of instances. Ranges follow the supplied part order.
/// Nodes within each range keep their relative order in the input.
#[derive(Debug, PartialEq, Eq)]
pub struct Batch {
    pub part_id: u32,
    pub source_id: u32,
    pub material_remap: Vec<u32>,
    pub instances: Range<usize>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum EncodeError {
    TooManyInstances,
    InvalidPart(u32),
    InvalidMaterial(u32),
    InvalidNode(u32),
    MissingPart(u32),
    InvalidTransform(u32),
    InvalidInfluences(u32),
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "foliage assembly encoding failed with {self:?}")
    }
}
impl std::error::Error for EncodeError {}

/// The only serialized arrays are the transforms and attachment words.
/// Ranges and stable IDs are kept separately so no source ID is renumbered.
#[derive(Debug, Default)]
pub struct Packed {
    transforms: Vec<[[f32; 4]; 3]>,
    attachments: Vec<u32>,
    ids: Vec<u32>,
    batches: Vec<Batch>,
}

impl Packed {
    pub fn batches(&self) -> &[Batch] {
        &self.batches
    }
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Wire payload. Axis order is X,Z,Y and translation uses centimetres.
    /// Each matrix is 48 bytes. Serialize components in little-endian order.
    pub fn packed_transforms_cm(&self) -> &[[[f32; 4]; 3]] {
        &self.transforms
    }

    /// Empty for a static hierarchy, otherwise one header per instance
    /// followed by the multi-joint payload. Serialize as little-endian u32s.
    pub fn attachment_words(&self) -> &[u32] {
        &self.attachments
    }

    /// Reconstruct a tree-local transform in Y-up metres.
    pub fn local(&self, index: usize) -> Option<LocalTransform> {
        let matrix = self.transforms.get(index)?;
        Some(AXIS.map(|r| {
            let row = matrix[r].map(f64::from);
            [row[0], row[2], row[1], row[3] / 100.]
        }))
    }

    /// Inspect one attachment without assigning rigid parts a joint.
    pub fn influences(&self, index: usize) -> Option<Vec<Influence>> {
        self.ids.get(index)?;
        if self.attachments.is_empty() {
            return Some(vec![]);
        }
        let h = self.attachments[index];
        Some(match h >> 24 {
            0 => vec![],
            1 => vec![Influence {
                joint: h & 0xff_ffff,
                weight: 255,
            }],
            n => {
                let first = self.ids.len() + (h & 0xf_ffff) as usize;
                self.attachments[first..first + n as usize]
                    .iter()
                    .map(|word| Influence {
                        joint: word >> 8,
                        weight: *word as u8,
                    })
                    .collect()
            }
        })
    }
}

fn valid_basis(m: LocalTransform) -> bool {
    if !m.iter().flatten().all(|v| v.is_finite()) {
        return false;
    }
    let mut axes = [0, 1, 2].map(|col| m.map(|row| row[col]));
    for axis in &mut axes {
        let size = axis[0].hypot(axis[1]).hypot(axis[2]);
        if size <= 1e-8 || !size.is_finite() {
            return false;
        }
        for v in axis {
            *v /= size;
        }
    }
    // Round-off in rotations from f32 input quaternions needs a tolerance.
    // Normalize first, so a large axis cannot conceal a nearly collapsed one.
    let [x, y, z] = axes;
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    [dot(x, y), dot(y, z), dot(z, x)]
        .into_iter()
        .all(|d| d.abs() < 5e-6)
        && dot(cross, z) > 0.
}

fn pack_transform(node: &Node<'_>) -> Result<[[f32; 4]; 3], EncodeError> {
    let rows = AXIS.map(|r| {
        let [x, y, z, t] = node.local[r];
        [x as f32, z as f32, y as f32, (100. * t) as f32]
    });
    // Reject both invalid input and overflow or collapse on the f32 wire.
    if !valid_basis(node.local) || !valid_basis(rows.map(|row| row.map(f64::from))) {
        return Err(EncodeError::InvalidTransform(node.id));
    }
    Ok(rows)
}

fn append_weights(
    node: &Node<'_>,
    joint_count: u32,
    words: &mut Vec<u32>,
    n: usize,
    slot: usize,
) -> Result<(), EncodeError> {
    let weights = node.influences;
    if weights.is_empty() {
        return Ok(());
    }
    if weights.len() > MAX_INFLUENCES
        || weights.iter().enumerate().any(|(i, a)| {
            a.weight == 0
                || a.joint >= joint_count
                || a.joint >= JOINT_LIMIT
                || weights[..i].iter().any(|b| b.joint == a.joint)
        })
        || weights.iter().map(|a| u32::from(a.weight)).sum::<u32>() != 255
    {
        return Err(EncodeError::InvalidInfluences(node.id));
    }
    let index = words.len() - n;
    let payload = if weights.len() == 1 {
        weights[0].joint
    } else {
        if index + weights.len() > OFFSET_LIMIT {
            return Err(EncodeError::InvalidInfluences(node.id));
        }
        words.extend(weights.iter().map(|a| (a.joint << 8) | u32::from(a.weight)));
        index as u32
    };
    // The caller appends headers in the same order as the transform array.
    words[slot] = payload | ((weights.len() as u32) << 24);
    Ok(())
}

/// Encode one hierarchy after material slot resolution. Offsets into the
/// attachment payload count u32s after the complete header array. No
/// quantization, implicit joint remap, or scene registration occurs here.
pub fn encode(
    parts: &[Part<'_>],
    nodes: &[Node<'_>],
    joint_count: u32,
) -> Result<Packed, EncodeError> {
    if nodes.len() > MAX_INSTANCES {
        return Err(EncodeError::TooManyInstances);
    }
    let mut slots = HashMap::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        if part.id == u32::MAX || part.source_id == u32::MAX || slots.insert(part.id, i).is_some() {
            return Err(EncodeError::InvalidPart(part.id));
        }
        // Material remaps have signed 32-bit indices upstream. Reject the
        // missing-material sentinel before it could become an unsigned ID.
        if part.material_remap.is_empty()
            || part.material_remap.iter().any(|&m| m > i32::MAX as u32)
        {
            return Err(EncodeError::InvalidMaterial(part.id));
        }
    }
    let mut buckets = vec![Vec::new(); parts.len()];
    let mut ids = HashSet::with_capacity(nodes.len());
    let mut animated = false;
    for node in nodes {
        if node.id == u32::MAX || !ids.insert(node.id) {
            return Err(EncodeError::InvalidNode(node.id));
        }
        let slot = slots
            .get(&node.part_id)
            .ok_or(EncodeError::MissingPart(node.part_id))?;
        buckets[*slot].push(node);
        animated |= !node.influences.is_empty();
    }
    let mut packed = Packed {
        transforms: Vec::with_capacity(nodes.len()),
        ids: Vec::with_capacity(nodes.len()),
        attachments: if animated {
            vec![0; nodes.len()]
        } else {
            vec![]
        },
        batches: Vec::with_capacity(parts.len().min(nodes.len())),
    };
    for (part, instances) in parts.iter().zip(buckets) {
        if instances.is_empty() {
            continue;
        }
        let start = packed.ids.len();
        for node in instances {
            packed.transforms.push(pack_transform(node)?);
            append_weights(
                node,
                joint_count,
                &mut packed.attachments,
                nodes.len(),
                packed.ids.len(),
            )?;
            packed.ids.push(node.id);
        }
        packed.batches.push(Batch {
            part_id: part.id,
            source_id: part.source_id,
            material_remap: part.material_remap.to_vec(),
            instances: start..packed.ids.len(),
        });
    }
    Ok(packed)
}

#[cfg(test)]
mod tests;
