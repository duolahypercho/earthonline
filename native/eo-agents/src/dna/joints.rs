// SPDX-License-Identifier: Apache-2.0
//! Joint attribute deltas in source space. The live 55-joint retargeter
//! owns locomotion, so these local offsets never drive world translation.
use super::reader::{Layers, Reader, check, cutoffs};
use anyhow::{Result, ensure};
use glam::{EulerRot, Quat};

pub(super) struct Joints {
    columns: Vec<Vec<Term>>,
    rotations: Vec<Rotation>,
    splits: Vec<Split>,
    degrees: bool,
}

struct Term {
    row: u16,
    levels: u16,
    factor: f32,
}

struct Rotation {
    row: usize,
    levels: usize,
    terms: Vec<(u16, Quat)>,
}

struct Split {
    input: [u16; 4],
    axis: usize,
    swing: Vec<(u16, f32)>,
    twist: Vec<(u16, f32)>,
}

pub(super) fn xyz(angles: [f32; 3], degrees: bool) -> Quat {
    let [x, y, z] = if degrees {
        angles.map(f32::to_radians)
    } else {
        angles
    };
    Quat::from_euler(EulerRot::ZYX, z, y, x)
}

fn write_rotation(out: &mut [f32], offset: usize, q: Quat, degrees: bool) {
    let (z, y, x) = q.normalize().to_euler(EulerRot::ZYX);
    let angles = if degrees {
        [x, y, z].map(f32::to_degrees)
    } else {
        [x, y, z]
    };
    out[offset..offset + 3].copy_from_slice(&angles);
}

impl Split {
    fn read(layers: &Layers<'_>, raw: usize, joints: usize) -> Result<Vec<Self>> {
        let mut result: Vec<Self> = Vec::new();
        if let Some(mut r) = layers.optional(b"twsw")? {
            for swing in [false, true] {
                for _ in 0..r.count(4096)? {
                    let weights = r.numbers()?;
                    let dest = r.ids()?;
                    let controls = r.ids()?;
                    let axis = r.u16()? as usize;
                    check(&controls, raw)?;
                    check(&dest, joints)?;
                    ensure!(
                        dest.len() == weights.len() && controls.len() == 4 && axis < 3,
                        "invalid twist setup"
                    );
                    let input = [controls[0], controls[1], controls[2], controls[3]];
                    let i = result
                        .iter()
                        .position(|k| k.input == input && k.axis == axis)
                        .unwrap_or_else(|| {
                            result.push(Self {
                                input,
                                axis,
                                swing: vec![],
                                twist: vec![],
                            });
                            result.len() - 1
                        });
                    if swing {
                        &mut result[i].swing
                    } else {
                        &mut result[i].twist
                    }
                    .extend(dest.into_iter().zip(weights));
                }
            }
            r.end()?;
        }
        Ok(result)
    }

    fn apply(&self, controls: &[f32], rows: &mut [f32], degrees: bool) {
        let source = self.input.map(|i| controls[i as usize]);
        let mut twist = [0., 0., 0., source[3]];
        twist[self.axis] = source[self.axis];
        let q = Quat::from_array(twist);
        let mut axial = if q.length_squared() == 0. {
            Quat::IDENTITY
        } else {
            q.normalize()
        };
        if !self.swing.is_empty() {
            axial = axial.conjugate();
            let swing = (Quat::from_array(source) * axial).conjugate();
            for &(j, w) in &self.swing {
                let delta = axial * swing.slerp(Quat::IDENTITY, w);
                write_rotation(rows, 9 * j as usize + 3, delta, degrees);
            }
        }
        for &(j, w) in &self.twist {
            write_rotation(
                rows,
                9 * j as usize + 3,
                axial.slerp(Quat::IDENTITY, w),
                degrees,
            );
        }
    }
}

impl Joints {
    pub fn read(
        r: &mut Reader<'_>,
        layers: &Layers<'_>,
        raw: usize,
        inputs: usize,
        joints: usize,
        lods: usize,
        degrees: bool,
    ) -> Result<Self> {
        let mut quaternion = vec![false; joints];
        if let Some(mut md) = layers.optional(b"jbmd")? {
            let n = md.count(u16::MAX.into())?;
            ensure!(n == joints || n == 0, "wrong joint metadata count");
            for q in quaternion.iter_mut().take(n) {
                let repr = [md.u16()?, md.u16()?, md.u16()?];
                ensure!(
                    matches!(repr, [0, 0 | 1, 0]),
                    "unexpected joint representation"
                );
                *q = repr[1] == 1;
            }
            md.end()?;
        }
        let rows = r.u16()? as usize;
        let _source_columns = r.u16()?;
        ensure!(rows == joints * 9, "joint attribute count");
        let mut used = vec![false; rows];
        let mut columns: Vec<Vec<Term>> = (0..inputs).map(|_| Vec::new()).collect();
        let mut rotations = Vec::new();
        for _ in 0..r.count(8192)? {
            let limits = r.ids()?;
            let drivers = r.ids()?;
            let output = r.ids()?;
            let matrix = r.numbers()?;
            check(&r.ids()?, joints)?;
            cutoffs(&limits, lods, output.len())?;
            check(&drivers, inputs)?;
            check(&output, rows)?;
            let width = drivers.len();
            ensure!(
                width.checked_mul(output.len()) == Some(matrix.len()),
                "invalid joint matrix"
            );
            let mut rot = Vec::<(usize, [Option<usize>; 3])>::new();
            for (index, &row) in output.iter().enumerate() {
                let dst = row as usize;
                ensure!(!used[dst], "joint row assigned twice");
                used[dst] = true;
                let levels = limits.partition_point(|&n| usize::from(n) > index);
                if quaternion[dst / 9] && (3..6).contains(&(dst % 9)) {
                    let base = dst - dst % 9 + 3;
                    if rot.last().is_none_or(|v| v.0 != base) {
                        rot.push((base, [None; 3]));
                    }
                    let v = rot.last_mut().unwrap();
                    v.1[dst % 9 - 3] = Some(index);
                    continue;
                }
                for (c, &driver) in drivers.iter().enumerate() {
                    let factor = matrix[index * width + c];
                    if factor != 0. {
                        columns[driver as usize].push(Term {
                            row,
                            levels: levels as u16,
                            factor,
                        });
                    }
                }
            }
            for (row, offsets) in rot {
                let mut terms = Vec::new();
                for (col, &input) in drivers.iter().enumerate() {
                    let angles = offsets.map(|o| o.map_or(0., |i| matrix[i * width + col]));
                    if angles != [0.; 3] {
                        terms.push((input, xyz(angles, degrees)));
                    }
                }
                let first = offsets.into_iter().flatten().min().unwrap();
                let levels = limits.partition_point(|&n| usize::from(n) > first);
                rotations.push(Rotation { row, terms, levels });
            }
        }
        for col in &mut columns {
            col.sort_by_key(|term| std::cmp::Reverse(term.levels));
        }
        let splits = Split::read(layers, raw, joints)?;
        Ok(Self {
            columns,
            rotations,
            splits,
            degrees,
        })
    }

    /// Only this exact combination of authored axial and swing splits can
    /// use the compact knee path. Preserve the handedness of the source.
    pub(super) fn knee_splits(&self, inputs: [usize; 3], targets: [usize; 3]) -> Result<()> {
        for (i, (&input, &target)) in inputs.iter().zip(&targets).enumerate() {
            let mut matched = 0;
            for split in &self.splits {
                for (swing, list) in [(false, &split.twist), (true, &split.swing)] {
                    for &(j, weight) in list {
                        if j as usize == target {
                            ensure!(
                                split.axis == 0
                                    && weight == 0.5
                                    && swing == (i == 1)
                                    && split.input.iter().map(|&k| k as usize).eq(input..input + 4)
                                    && split.swing.is_empty() == (i == 2),
                                "unsupported knee split"
                            );
                            matched += 1;
                        }
                    }
                }
            }
            ensure!(matched == 1, "missing or duplicate knee split");
        }
        Ok(())
    }

    /// Extract the five authored columns of one corrective joint. Keep
    /// quaternion terms in source order, including the identity gaps.
    pub(super) fn knee_response(
        &self,
        joint: usize,
        channels: [u16; 5],
    ) -> Result<[super::knee::Response; 5]> {
        let mut out = [super::knee::Response::IDENTITY; 5];
        for (index, col) in self.columns.iter().enumerate() {
            for term in col {
                let row = term.row as usize;
                if term.levels == 0 || row / 9 != joint {
                    continue;
                }
                let input = channels
                    .iter()
                    .position(|&v| v as usize == index)
                    .ok_or_else(|| anyhow::anyhow!("unexpected knee response driver"))?;
                match row % 9 {
                    k @ 0..=2 => out[input].translation[k] = term.factor * 0.01,
                    k @ 6..=8 => out[input].scale[k - 6] = term.factor,
                    _ => anyhow::bail!("expected quaternion knee rotation"),
                }
            }
        }
        let mut next = 0;
        for rot in self
            .rotations
            .iter()
            .filter(|r| r.levels > 0 && r.row / 9 == joint)
        {
            for &(id, q) in &rot.terms {
                let input = channels
                    .iter()
                    .position(|&v| v == id)
                    .ok_or_else(|| anyhow::anyhow!("unexpected knee rotation driver"))?;
                ensure!(input >= next, "wrong knee response order");
                out[input].rotation = q.to_array();
                next = input + 1;
            }
        }
        ensure!(
            out.iter().any(|r| *r != super::knee::Response::IDENTITY)
                && self
                    .splits
                    .iter()
                    .flat_map(|s| s.swing.iter().chain(&s.twist))
                    .all(|&(id, _)| id as usize != joint),
            "missing or overwritten knee response"
        );
        Ok(out)
    }

    pub fn apply(&self, lod: usize, controls: &[f32], rows: &mut [f32]) {
        rows.fill(0.);
        // Columns of zero-valued controls cost one branch. Each remaining
        // column is ordered so the inactive LOD tail can be skipped.
        for (col, &value) in self.columns.iter().zip(controls) {
            if value == 0. {
                continue;
            }
            for term in col {
                if term.levels as usize <= lod {
                    break;
                }
                rows[term.row as usize] += term.factor * value;
            }
        }
        for rot in &self.rotations {
            if lod >= rot.levels {
                continue;
            }
            let mut q = Quat::IDENTITY;
            for &(i, contribution) in &rot.terms {
                let weight = controls[i as usize];
                if weight != 0. {
                    let delta = Quat::IDENTITY.lerp(contribution, weight);
                    q = delta * q;
                }
            }
            write_rotation(rows, rot.row, q, self.degrees);
        }
        for split in &self.splits {
            split.apply(controls, rows, self.degrees);
        }
    }
}
