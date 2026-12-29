// SPDX-License-Identifier: Apache-2.0
//! Source-bound live knee palette for authored MetaHuman bodies.
//! The first 55 transforms always belong to the motion system. Each leg
//! contributes four additional matrices, evaluated in actor-space metres.
//! Encoding and source extraction run offline. Live evaluation is allocation-free.
mod curve;
mod storage;
#[cfg(test)]
mod tests;

use anyhow::{Result, ensure};
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

pub const FIRST: u8 = 55;
pub const EXTRA: usize = 8;
const THIGHS: [usize; 2] = [47, 51];
const ROWS: usize = 55 * 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KneeWeight {
    pub joints: [u8; 4],
    pub weights: [u8; 4],
}

#[derive(Debug, PartialEq)]
pub struct Knees {
    data: Data,
    weights: Vec<Option<KneeWeight>>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Data {
    dna: [u8; 32],
    body: [u8; 32],
    bind: [u8; 32],
    legs: [Leg; 2],
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Leg {
    // Rest axes of the three driver joints, in actor coordinates.
    drivers: [[f32; 4]; 3],
    knee: [f32; 3],
    curve: Curve,
    // Order must match the weight lanes. The calf twist uses no pose response.
    helpers: [Helper; 4],
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Helper {
    pivot: [f32; 3],
    orientation: [f32; 4],
    response: [Response; 5],
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Curve {
    pub samples: [[f32; 4]; 6],
    pub inverse: [[f32; 6]; 6],
    pub radius: f32,
    pub threshold: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Response {
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl Response {
    pub const IDENTITY: Self = Self {
        translation: [0.; 3],
        rotation: [0., 0., 0., 1.],
        scale: [0.; 3],
    };
}

#[derive(Clone, Copy)]
struct Pose {
    rotation: Quat,
    translation: Vec3,
}

impl Pose {
    fn read(rows: &[[f32; 4]]) -> Result<Self> {
        let columns = |i: usize| Vec3::new(rows[0][i], rows[1][i], rows[2][i]);
        let matrix = Mat3::from_cols(columns(0), columns(1), columns(2));
        let translation = columns(3);
        ensure!(
            matrix.is_finite()
                && translation.is_finite()
                && translation.abs().max_element() < 32.
                && (matrix.transpose() * matrix).abs_diff_eq(Mat3::IDENTITY, 0.001)
                && (matrix.determinant() - 1.).abs() < 0.001,
            "invalid canonical knee transform"
        );
        Ok(Self {
            rotation: Quat::from_mat3(&matrix).normalize(),
            translation,
        })
    }

    fn point(self, p: Vec3) -> Vec3 {
        self.rotation * p + self.translation
    }
}

fn relative(parent: Pose, child: Pose, rest: Quat) -> Quat {
    let q = (rest.conjugate() * parent.rotation.conjugate() * child.rotation * rest).normalize();
    if q.w < 0. { -q } else { q }
}

fn axial(q: Quat) -> Result<Quat> {
    let twist = Quat::from_xyzw(q.x, 0., 0., q.w);
    ensure!(
        twist.length_squared() > 1e-10,
        "undefined knee axial rotation"
    );
    Ok(twist.normalize())
}

fn around(basis: Quat, q: Quat) -> Quat {
    (basis * q * basis.conjugate()).normalize()
}

impl Helper {
    /// Rotate the rest offset in the parent's corrective frame and apply
    /// the authored local response about the child's own rest pivot.
    fn rows(
        &self,
        anchor: Vec3,
        live: Vec3,
        parent: Quat,
        parent_basis: Quat,
        weights: [f32; 5],
    ) -> Result<[[f32; 4]; 3]> {
        let basis = Quat::from_array(self.orientation);
        let pivot = Vec3::from_array(self.pivot);
        let mut shift = Vec3::ZERO;
        let mut rotation = Quat::IDENTITY;
        let mut scale = Vec3::ONE;
        for (response, value) in self.response.iter().zip(weights) {
            shift += Vec3::from_array(response.translation) * value;
            scale += Vec3::from_array(response.scale) * value;
            if value != 0. {
                let delta = Quat::IDENTITY.lerp(Quat::from_array(response.rotation), value);
                rotation = delta * rotation;
            }
        }
        ensure!(
            rotation.length_squared() > 1e-8
                && scale.min_element() > 0.05
                && scale.max_element() < 3.,
            "invalid corrective response"
        );
        let orientation = parent * basis;
        let matrix = Mat3::from_quat((orientation * rotation.normalize()).normalize())
            * Mat3::from_diagonal(scale)
            * Mat3::from_quat(basis.conjugate());
        let translation =
            live + parent * (pivot - anchor) + (parent * parent_basis) * shift - matrix * pivot;
        ensure!(
            matrix.is_finite() && translation.is_finite(),
            "invalid helper matrix"
        );
        let columns = matrix.to_cols_array_2d();
        Ok(std::array::from_fn(|i| {
            [columns[0][i], columns[1][i], columns[2][i], translation[i]]
        }))
    }
}

impl Leg {
    fn evaluate(
        &self,
        pelvis: Pose,
        [thigh_pose, calf_pose, foot_pose]: [Pose; 3],
    ) -> Result<[[f32; 4]; 12]> {
        let [upper, calf, foot] = self.drivers.map(Quat::from_array);
        let q = relative(thigh_pose, calf_pose, calf);
        let swing = q * axial(q)?.conjugate();
        let root = thigh_pose.rotation * around(calf, Quat::IDENTITY.slerp(swing, 0.5));
        let thigh_twist = axial(relative(pelvis, thigh_pose, upper))?.conjugate();
        let foot_twist = axial(relative(calf_pose, foot_pose, foot))?;
        let top = thigh_pose.rotation * around(upper, Quat::IDENTITY.slerp(thigh_twist, 0.5));
        let lower = calf_pose.rotation
            * around(
                Quat::from_array(self.helpers[1].orientation),
                Quat::IDENTITY.slerp(foot_twist, 0.5),
            );
        let weights = self.curve.weights(q);
        let knee = Vec3::from_array(self.knee);
        let current = calf_pose.point(knee);
        let mut result = [[0.; 4]; 12];
        for (i, parent) in [top, lower, root, root].into_iter().enumerate() {
            let helper = &self.helpers[i];
            let pivot = Vec3::from_array(helper.pivot);
            let (anchor, live) = match i {
                0 => (pivot, thigh_pose.point(pivot)),
                1 => (pivot, calf_pose.point(pivot)),
                _ => (knee, current),
            };
            result[i * 3..i * 3 + 3].copy_from_slice(&helper.rows(
                anchor,
                live,
                parent,
                if i == 0 { upper } else { calf },
                weights,
            )?);
        }
        Ok(result)
    }
}

impl Knees {
    /// Original body.eom row order. Only rows with a replacement lose their
    /// old hinge radius. Apply before tracing reduced and ray-only vertices.
    pub fn weights(&self) -> &[Option<KneeWeight>] {
        &self.weights
    }

    /// The caller can compare this to its verified authored-rest record.
    pub fn source_sha256(&self) -> [u8; 32] {
        self.data.dna
    }

    /// Input is the first 165 rows of the *live* actor-space skin palette,
    /// with optional padding. Return exactly the rows for slots 55–62,
    /// left then right, each upper twist, lower twist, front and back knee.
    /// Never write the result to an ordinary 55-slot or baked palette.
    pub fn evaluate(&self, rows: &[[f32; 4]]) -> Result<[[f32; 4]; EXTRA * 3]> {
        ensure!(rows.len() >= ROWS, "incomplete canonical pose");
        // Read just the pelvis and the three drivers per leg. Unrelated
        // arm, hand and face rows never enter the solve.
        let driver = |joint: usize| Pose::read(&rows[joint * 3..joint * 3 + 3]);
        let pelvis = driver(0)?;
        let mut output = [[0.; 4]; EXTRA * 3];
        for (i, &thigh) in THIGHS.iter().enumerate() {
            let leg = &self.data.legs[i];
            let poses = [driver(thigh)?, driver(thigh + 1)?, driver(thigh + 2)?];
            output[i * 12..i * 12 + 12].copy_from_slice(&leg.evaluate(pelvis, poses)?);
        }
        Ok(output)
    }
}
