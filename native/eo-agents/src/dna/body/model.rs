// SPDX-License-Identifier: Apache-2.0
use super::{BodyModel, GLOBAL, JOINT_MODES, RAW, SHA256, SHAPES, solve, tape};
use crate::dna::{
    Definition, Mesh,
    reader::{Layers, check},
};
use anyhow::{Context, Result, ensure};
use glam::{DQuat, DVec3, EulerRot, Vec3};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Metadata {
    body_to_combined: Vec<Vec<usize>>,
    contours: Vec<tape::Contour>,
    joint_estimator: Estimator,
    part_weights: PartWeights,
    solve_hierarchy: Vec<(Vec<String>, Vec<String>)>,
}

#[derive(Deserialize)]
struct PartWeights {
    gluteus: Vec<(usize, f64)>,
}

#[derive(Deserialize)]
struct Estimator {
    #[serde(rename = "jjR")]
    source: Vec<usize>,
    #[serde(rename = "jjC")]
    destination: Vec<usize>,
    #[serde(rename = "jjV")]
    weight: Vec<f32>,
    #[serde(rename = "jvR")]
    vertex: Vec<usize>,
    #[serde(rename = "jvC")]
    joint: Vec<usize>,
    #[serde(rename = "jvV")]
    influence: Vec<f32>,
}

pub(super) struct Helpers {
    pub(super) dependent: Vec<(usize, Vec<(usize, f32)>)>,
    pub(super) surface: Vec<(usize, usize)>,
}

impl Helpers {
    fn read(e: Estimator, nj: usize, nv: usize) -> Result<Self> {
        ensure!(
            e.source.len() == e.destination.len()
                && e.source.len() == e.weight.len()
                && e.vertex.len() == e.joint.len()
                && e.vertex.len() == e.influence.len(),
            "invalid joint estimator"
        );
        ensure!(
            e.source
                .iter()
                .chain(&e.destination)
                .chain(&e.joint)
                .all(|&j| j < nj)
                && e.vertex.iter().all(|&i| i < nv),
            "invalid helper index"
        );
        let mut dependencies = vec![vec![]; nj];
        for ((src, dst), w) in e.source.into_iter().zip(e.destination).zip(e.weight) {
            if src != dst {
                dependencies[dst].push((src, w));
            }
        }
        let dependent = dependencies
            .into_iter()
            .enumerate()
            .filter(|(_, terms)| !terms.is_empty())
            .collect();
        // A unit vertex coefficient is a surface anchor. Smaller weights
        // belong to the template estimator, beyond the helper attachments.
        let surface = e
            .vertex
            .into_iter()
            .zip(e.joint)
            .zip(e.influence)
            .filter_map(|(pair, w)| (w == 1.).then_some(pair))
            .collect();
        Ok(Self { dependent, surface })
    }

    pub(super) fn update(&self, positions: &[Vec3], joints: &mut [Vec3]) {
        let original = joints.to_vec();
        for (i, terms) in &self.dependent {
            joints[*i] = terms.iter().map(|&(j, w)| original[j] * w).sum();
        }
        for &(v, j) in &self.surface {
            joints[j] = positions[v];
        }
    }
}

impl BodyModel {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == 65_123_071
                && Sha256::digest(bytes)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    == SHA256,
            "expected verified MetaHuman 5.9 body_model.dna"
        );
        let layers = Layers::open(bytes)?;
        let (definition, desc) = Definition::read_body(&layers)?;
        ensure!(
            definition.version == 4
                && definition.degrees
                && definition.levels == 1
                && definition.raw.len() == RAW
                && definition.gui.len() == RAW + GLOBAL
                && definition.shapes.len() == SHAPES
                && definition.joints.len() == 342
                && definition.meshes.len() == 1,
            "unsupported body model layout"
        );
        let json = desc
            .iter()
            .find(|(k, _)| *k == "pca_model")
            .context("missing body metadata")?
            .1;
        let mut metadata: Metadata = serde_json::from_str(json)?;
        let mut geometry = layers.get(b"geom")?;
        ensure!(geometry.count(1)? == 1, "expected a single combined mesh");
        let mesh = Mesh::read(geometry.section()?, 0, &definition)?;
        geometry.end()?;
        let nv = mesh.positions.len();
        ensure!(
            nv == 54_412
                && metadata.body_to_combined.len() == 4
                && metadata.body_to_combined[0].len() == 30_455
                && metadata.body_to_combined.iter().flatten().all(|&i| i < nv),
            "inconsistent body topology"
        );
        tape::validate(&mut metadata.contours, &mesh)?;
        let topology = tape::Topology::new(&mesh)?;
        let geometry =
            super::measures::Geometry::new(&mesh, &definition, &metadata.part_weights.gluteus)?;
        let helpers = Helpers::read(metadata.joint_estimator, definition.joints.len(), nv)?;
        let (local, stages) = solve::layout(
            &definition.raw,
            &metadata.contours,
            metadata.solve_hierarchy,
        )?;
        let mut behavior = layers.get(b"bhvr")?;
        ensure!(behavior.u16()? == 0, "unexpected body correctives");
        let inputs = behavior.ids()?;
        let outputs = behavior.ids()?;
        let low = behavior.numbers()?;
        let high = behavior.numbers()?;
        let slopes = behavior.numbers()?;
        let bias = behavior.numbers()?;
        let n = inputs.len();
        ensure!(
            n == RAW * (GLOBAL + 1)
                && [
                    outputs.len(),
                    low.len(),
                    high.len(),
                    slopes.len(),
                    bias.len()
                ] == [n; 5]
                && bias.iter().all(|&x| x == 0.),
            "invalid body control map"
        );
        check(&inputs, RAW + GLOBAL)?;
        check(&outputs, RAW)?;
        let mut global = vec![[0.; GLOBAL]; RAW];
        for i in 0..n {
            let input = inputs[i] as usize;
            let output = outputs[i] as usize;
            if input < RAW {
                ensure!(
                    input == output && slopes[i] == 1.,
                    "invalid direct identity control"
                );
            } else {
                global[output][input - RAW] += f64::from(slopes[i]);
            }
        }
        // Fat and Muscularity have no explicit bounds. Derive the editor's
        // range from its single-mode Â±5 sweep and 1.5 expansion.
        for c in &mut metadata.contours {
            if c.min.is_none() || c.max.is_none() {
                let extent = (0..GLOBAL)
                    .map(|k| {
                        let score: f64 = c
                            .weights
                            .iter()
                            .zip(&global)
                            .map(|(w, row)| w * row[k])
                            .sum();
                        score.abs()
                    })
                    .fold(0., f64::max)
                    * 7.5;
                ensure!(extent > 0., "missing body measurement range");
                c.min = Some(-extent);
                c.max = Some(extent);
            }
        }
        ensure!(
            behavior.ids()?.is_empty()
                && behavior.ids()?.is_empty()
                && behavior.numbers()?.is_empty()
                && behavior.u16()? as usize == definition.joints.len() * 9
                && behavior.u16()? as usize == JOINT_MODES
                && behavior.count(1)? == 1,
            "invalid body joint matrix"
        );
        let levels = behavior.ids()?;
        let cols = behavior.ids()?;
        let rows = behavior.ids()?;
        let values = behavior.numbers()?;
        ensure!(
            levels == [rows.len() as u16]
                && cols.len() == JOINT_MODES
                && values.len() == rows.len() * cols.len()
                && cols
                    .iter()
                    .enumerate()
                    .all(|(i, &c)| c as usize == SHAPES + i)
                && rows
                    .iter()
                    .all(|&r| r % 9 < 3 && (r as usize) < definition.joints.len() * 9)
                && behavior.ids()?.is_empty(),
            "unsupported joint response"
        );
        let mut joint_modes = vec![[DVec3::ZERO; JOINT_MODES]; definition.joints.len()];
        for (&row, weights) in rows.iter().zip(values.chunks_exact(JOINT_MODES)) {
            let r = row as usize;
            for (d, &w) in joint_modes[r / 9].iter_mut().zip(weights) {
                d[r % 9] += f64::from(w);
            }
        }
        let channel_levels = behavior.ids()?;
        let controls = behavior.ids()?;
        let channels = behavior.ids()?;
        ensure!(
            channel_levels == [SHAPES as u16]
                && controls.len() == SHAPES
                && channels.len() == SHAPES
                && behavior.ids()?.is_empty()
                && behavior.ids()?.is_empty()
                && behavior.ids()?.is_empty()
                && behavior.numbers()?.is_empty()
                && behavior.numbers()?.is_empty()
                && behavior.numbers()?.is_empty()
                && behavior.numbers()?.is_empty(),
            "invalid identity channels"
        );
        behavior.end()?;
        check(&controls, SHAPES)?;
        check(&channels, SHAPES)?;
        let mut channel_map = vec![None; SHAPES];
        for (&channel, &raw) in channels.iter().zip(&controls) {
            ensure!(
                channel_map[channel as usize]
                    .replace(raw as usize)
                    .is_none(),
                "duplicate shape channel"
            );
        }

        // Local translations and their derivatives follow the same parent
        // frames. Identity controls do not rotate joints.
        let (joint_base, axes) = rest_frames(&definition);
        for (i, &parent) in definition.parents.iter().enumerate() {
            let p = parent as usize;
            if i != p {
                for k in 0..JOINT_MODES {
                    joint_modes[i][k] = joint_modes[p][k] + axes[p] * joint_modes[i][k];
                }
            }
        }

        let mut basis = vec![Vec::new(); nv];
        for (channel, offsets) in mesh.targets() {
            let raw = channel_map[channel as usize].context("missing identity control")?;
            for &(v, delta) in offsets {
                basis[v as usize].push((raw, delta));
            }
        }
        for (i, terms) in basis.iter_mut().enumerate() {
            let mut modes = [DVec3::ZERO; JOINT_MODES];
            for &(joint, weight) in mesh.weights(i).context("missing body weights")? {
                for (out, &d) in modes.iter_mut().zip(&joint_modes[joint as usize]) {
                    *out += d * f64::from(weight);
                }
            }
            for (k, delta) in modes.into_iter().enumerate() {
                if delta != DVec3::ZERO {
                    terms.push((SHAPES + k, delta.as_vec3()));
                }
            }
        }
        Ok(Self {
            definition,
            mesh,
            body_indices: metadata.body_to_combined,
            contours: metadata.contours,
            topology,
            geometry,
            stages,
            local,
            global,
            joint_base,
            joint_modes,
            helpers,
            basis,
        })
    }
}

pub(super) fn rest_frames(definition: &Definition) -> (Vec<DVec3>, Vec<DQuat>) {
    let mut positions = vec![DVec3::ZERO; definition.joints.len()];
    let mut axes = vec![DQuat::IDENTITY; definition.joints.len()];
    for (i, &parent) in definition.parents.iter().enumerate() {
        let p = parent as usize;
        let [x, y, z] = definition.rotations[i].map(|a| f64::from(a).to_radians());
        let rotation = DQuat::from_euler(EulerRot::ZYX, z, y, x);
        let offset = DVec3::from_array(definition.translations[i].map(f64::from));
        positions[i] = positions[p] + axes[p] * offset;
        axes[i] = axes[p] * rotation;
    }
    (positions, axes)
}
