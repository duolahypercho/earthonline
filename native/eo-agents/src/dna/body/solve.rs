// SPDX-License-Identifier: Apache-2.0
//! Fit in symmetric local and correlated global coordinates. The measurement
//! Jacobian has at most 30 rows. Eliminate the much larger control vector
//! before factorization and remeasure after every update.
use super::{
    BodyFit, BodyModel, GLOBAL, RAW, SHAPES,
    measures::{GLUTE, VOLUME},
    tape::{Contour, Kind},
};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Measurement {
    Tape(usize),
    Projection,
    Volume,
}

impl Measurement {
    fn name(self, model: &BodyModel) -> &str {
        match self {
            Self::Tape(k) => &model.contours[k].name,
            Self::Projection => GLUTE,
            Self::Volume => VOLUME,
        }
    }

    fn weight(self, model: &BodyModel) -> f64 {
        match self {
            Self::Tape(k) if model.contours[k].kind == Kind::Semantic => 400.,
            _ => 1.,
        }
    }
}

pub(super) struct Stage {
    measurements: Vec<usize>,
    active: Vec<usize>,
}

pub(super) fn layout(
    raw: &[String],
    contours: &[Contour],
    hierarchy: Vec<(Vec<String>, Vec<String>)>,
) -> Result<(Vec<usize>, Vec<Stage>)> {
    let mut keys = BTreeMap::new();
    let mut regions = BTreeMap::<String, Vec<usize>>::new();
    let mut local = Vec::with_capacity(RAW);
    for name in raw {
        let paired = name.replace("_r_", "_l_");
        let next = keys.len();
        let index = *keys.entry(paired.clone()).or_insert(next);
        local.push(index);
        let region = paired
            .strip_prefix("local_")
            .and_then(|s| s.rsplit_once('_'))
            .context("unknown body control")?
            .0;
        regions.entry(region.to_owned()).or_default().push(index);
    }
    // The source repeats joint_lowerarm_r in one stage. Canonicalizing
    // region names keys both arms to one column, including this case.
    let mut stages = Vec::new();
    for (names, parts) in hierarchy {
        let mut active = Vec::new();
        for part in parts {
            if part == "global" {
                active.extend(keys.len()..keys.len() + GLOBAL);
            } else {
                let region = part
                    .strip_suffix("_r")
                    .map_or(part.clone(), |s| format!("{s}_l"));
                active.extend(regions.get(&region).context("unknown body region")?);
            }
        }
        active.sort_unstable();
        active.dedup();
        let measurements = names
            .iter()
            .map(|name| {
                let name = if name == "Bust" { "Chest" } else { name };
                contours
                    .iter()
                    .position(|c| c.name == name)
                    .context("unknown contour in body hierarchy")
            })
            .collect::<Result<_>>()?;
        stages.push(Stage {
            measurements,
            active,
        });
    }
    Ok((local, stages))
}

/// In-place solution of a positive definite lower triangle.
fn cholesky(matrix: &mut [f64], rhs: &mut [f64]) -> Result<()> {
    let n = rhs.len();
    for i in 0..n {
        for j in 0..=i {
            let mut s = matrix[i * n + j];
            for k in 0..j {
                s -= matrix[i * n + k] * matrix[j * n + k];
            }
            matrix[i * n + j] = if i == j {
                ensure!(s > 0. && s.is_finite(), "singular body fit");
                s.sqrt()
            } else {
                s / matrix[j * n + j]
            };
        }
        for j in 0..i {
            rhs[i] -= matrix[i * n + j] * rhs[j];
        }
        rhs[i] /= matrix[i * n + i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            rhs[i] -= matrix[j * n + i] * rhs[j];
        }
        rhs[i] /= matrix[i * n + i];
    }
    Ok(())
}

impl BodyModel {
    fn locals(&self) -> usize {
        self.local.iter().max().copied().unwrap_or(0) + 1
    }

    fn penalty(&self) -> Vec<f64> {
        let locals = self.locals();
        let mut penalty = vec![0.; locals + GLOBAL];
        for &j in &self.local {
            penalty[j] += 0.001;
        }
        penalty[locals..].fill(0.0001);
        penalty
    }

    fn controls(&self, prior: &[f64], x: &[f64]) -> Vec<f64> {
        let global = &x[self.locals()..];
        self.local
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let g: f64 = self.global[i].iter().zip(global).map(|(a, b)| a * b).sum();
                prior[i] + x[c] + g
            })
            .collect()
    }

    fn gradient(&self, fit: &BodyFit, normals: &[Vec3], c: &Contour, row: &mut [f64]) {
        let mut raw = [0.; RAW];
        if c.kind == Kind::Semantic {
            raw.copy_from_slice(&c.weights);
        } else {
            let sample = self.topology.sample(c, &fit.positions, normals);
            for segment in sample.windows(2) {
                let a = segment[0];
                let b = segment[1];
                let unit = if c.kind == Kind::Axis {
                    DVec3::Y
                } else {
                    (b.position(&fit.positions) - a.position(&fit.positions)).normalize_or_zero()
                };
                for (contact, sign) in [(a, -1.), (b, 1.)] {
                    for (i, w) in contact.ids.into_iter().zip(contact.weights) {
                        if w == 0. {
                            continue;
                        }
                        for &(j, delta) in &self.basis[i] {
                            raw[j] += sign * w * unit.dot(delta.as_dvec3());
                        }
                    }
                }
            }
        }
        let locals = self.locals();
        for (i, derivative) in raw.into_iter().enumerate() {
            row[self.local[i]] += derivative;
            for (j, &v) in self.global[i].iter().enumerate() {
                row[locals + j] += derivative * v;
            }
        }
    }

    fn step(
        &self,
        fit: &BodyFit,
        x: &mut [f64],
        penalty: &[f64],
        active: &[usize],
        targets: &[(Measurement, f64)],
        damping: f64,
    ) -> Result<()> {
        let n = targets.len();
        let mut jacobian = vec![vec![0.; x.len()]; n];
        let mut covariance = vec![0.; n * n];
        let mut residual = Vec::with_capacity(n);
        let normals = self.topology.normals(&fit.positions);
        // A small proximal term stabilizes changes of tape contact. The
        // prior restores unobserved modes towards their starting values.
        let inverse: Vec<_> = penalty.iter().map(|p| 1. / (p + damping)).collect();
        let bias: Vec<_> = x
            .iter()
            .zip(penalty)
            .zip(&inverse)
            .map(|((&v, p), inv)| -v * p * inv)
            .collect();
        for (i, &(k, target)) in targets.iter().enumerate() {
            match k {
                Measurement::Tape(index) => {
                    self.gradient(fit, &normals, &self.contours[index], &mut jacobian[i])
                }
                Measurement::Projection | Measurement::Volume => {
                    let raw = if k == Measurement::Projection {
                        self.projection_gradient(fit)
                    } else {
                        self.volume_gradient(fit)
                    };
                    for (r, d) in raw.into_iter().enumerate() {
                        jacobian[i][self.local[r]] += d;
                    }
                }
            }
            let mut r = target - fit.values[k.name(self)];
            for &col in active {
                r -= jacobian[i][col] * bias[col];
            }
            residual.push(r);
            for j in 0..=i {
                let mut value = 0.;
                for &col in active {
                    value += jacobian[i][col] * jacobian[j][col] * inverse[col];
                }
                covariance[i * n + j] = value;
            }
            // A 0.01 change in semantic score is comparable to 0.2 cm.
            covariance[i * n + i] += 1. / k.weight(self);
        }
        cholesky(&mut covariance, &mut residual)?;
        for &col in active {
            let update: f64 = jacobian
                .iter()
                .zip(&residual)
                .map(|(row, r)| row[col] * r)
                .sum();
            x[col] += bias[col] + inverse[col] * update;
        }
        Ok(())
    }

    pub(super) fn solve(&self, prior: &[f64], targets: &[(&str, f64)]) -> Result<BodyFit> {
        let mut pins = BTreeMap::new();
        let mut derived = BTreeMap::new();
        for &(name, value) in targets {
            if matches!(name, GLUTE | VOLUME) {
                let k = if name == GLUTE {
                    Measurement::Projection
                } else {
                    Measurement::Volume
                };
                ensure!(
                    derived.insert(k, value).is_none(),
                    "duplicate measurement {name}"
                );
                continue;
            }
            let k = self.contour(name)?;
            let c = &self.contours[k];
            ensure!(
                c.min.is_some_and(|lo| value >= lo) && c.max.is_some_and(|hi| value <= hi),
                "invalid target for {name}"
            );
            ensure!(
                pins.insert(k, value).is_none(),
                "duplicate measurement {name}"
            );
        }
        let mut fit = self.evaluate(prior)?;
        if pins.is_empty() && derived.is_empty() {
            return Ok(fit);
        }
        let locals = self.locals();
        let mut x = vec![0.; locals + GLOBAL];
        let penalty = self.penalty();
        let mut rows = Vec::new();
        for stage in &self.stages {
            let start = rows.len();
            for &k in &stage.measurements {
                if let Some(&value) = pins.get(&k) {
                    rows.push((Measurement::Tape(k), value));
                }
            }
            if rows.len() == start {
                continue;
            }
            for _ in 0..2 {
                self.step(&fit, &mut x, &penalty, &stage.active, &rows, 0.01)?;
                fit = self.evaluate(&self.controls(prior, &x))?;
            }
        }
        // Shoulder Height is diagnostic in the source hierarchy. Allow it
        // as a simultaneous constraint during the coupled refinement.
        let rows: Vec<_> = pins
            .into_iter()
            .map(|(k, v)| (Measurement::Tape(k), v))
            .collect();
        let active: Vec<_> = (0..x.len()).collect();
        if !rows.is_empty() {
            fit = self.refine(fit, prior, &rows, &active, &penalty, x)?;
        }
        if derived.is_empty() {
            return Ok(fit);
        }
        self.fit_derived(fit, rows, derived)
    }

    fn fit_derived(
        &self,
        mut fit: BodyFit,
        mut rows: Vec<(Measurement, f64)>,
        derived: BTreeMap<Measurement, f64>,
    ) -> Result<BodyFit> {
        let measured = self.measurements(&fit)?;
        let volume = derived.contains_key(&Measurement::Volume);
        let hold_hips = rows.iter().any(|(k, _)| k.name(self) == "Hip");
        for (&k, &target) in &derived {
            let name = k.name(self);
            let (low, high) = measured.limits(name)?;
            ensure!(
                (low..=high).contains(&target),
                "unsupported {name} edit, expected {low:.3} to {high:.3}"
            );
            rows.push((k, target));
        }
        // A projection edit changes only the gluteus modes. An explicit
        // Hip pin also admits the neighbouring pelvis modes so the tape can
        // stay fixed without forcing high-frequency variation in the glute.
        // Distribute volume edits across the trunk and upper limbs, keeping
        // the lower-body silhouette, hands, feet, head and pivots stable.
        let mut active = Vec::new();
        for (i, name) in self.definition.raw[..SHAPES].iter().enumerate() {
            if (derived.contains_key(&Measurement::Projection)
                && name.starts_with("local_gluteus_"))
                || (hold_hips && name.starts_with("local_pelvis_"))
                || (volume
                    && ![
                        "local_head_",
                        "local_neck_",
                        "local_hand_",
                        "local_foot_",
                        "local_groin_",
                        "local_thigh_",
                        "local_pelvis_",
                        "local_gluteus_",
                    ]
                    .iter()
                    .any(|prefix| name.starts_with(prefix)))
            {
                active.push(self.local[i]);
            }
        }
        active.sort_unstable();
        active.dedup();
        self.record_derived(&mut fit, &rows)?;
        let prior = fit.raw.clone();
        let size = self.locals() + GLOBAL;
        let penalty = self.penalty();
        let fit = self.refine(fit, &prior, &rows, &active, &penalty, vec![0.; size])?;
        for &(k, target) in &rows {
            let name = k.name(self);
            let tolerance = if k.weight(self) > 1. { 0.02 } else { 0.25 };
            ensure!(
                (fit.values[name] - target).abs() <= tolerance,
                "derived edit would move {name} outside tolerance"
            );
        }
        Ok(fit)
    }

    fn record_derived(&self, fit: &mut BodyFit, rows: &[(Measurement, f64)]) -> Result<()> {
        if rows
            .iter()
            .any(|&(k, _)| !matches!(k, Measurement::Tape(_)))
        {
            let measured = self.measurements(fit)?;
            for &(k, _) in rows {
                match k {
                    Measurement::Projection => {
                        fit.values
                            .insert(GLUTE.into(), measured.mean_projection_cm());
                    }
                    Measurement::Volume => {
                        fit.values.insert(VOLUME.into(), measured.volume_litres);
                    }
                    Measurement::Tape(_) => {}
                }
            }
        }
        Ok(())
    }

    fn refine(
        &self,
        mut fit: BodyFit,
        prior: &[f64],
        rows: &[(Measurement, f64)],
        active: &[usize],
        penalty: &[f64],
        mut x: Vec<f64>,
    ) -> Result<BodyFit> {
        let objective = |fit: &BodyFit, x: &[f64]| {
            let mut value: f64 = penalty.iter().zip(x).map(|(p, v)| p * v * v).sum();
            for &(k, target) in rows {
                let delta = target - fit.values[k.name(self)];
                value += delta * delta * k.weight(self);
            }
            value
        };
        let mut best = objective(&fit, &x);
        for _ in 0..8 {
            let mut candidate = x.clone();
            self.step(&fit, &mut candidate, penalty, active, rows, 0.01)?;
            let mut improved = false;
            for _ in 0..4 {
                let mut next = self.evaluate(&self.controls(prior, &candidate))?;
                self.record_derived(&mut next, rows)?;
                let score = objective(&next, &candidate);
                if score < best {
                    best = score;
                    x = candidate;
                    fit = next;
                    improved = true;
                    break;
                }
                for (value, &old) in candidate.iter_mut().zip(&x) {
                    *value = (*value + old) * 0.5;
                }
            }
            if !improved {
                break;
            }
        }
        Ok(fit)
    }

    /// Project an authored LOD0 body in its original DNA coordinates.
    /// This estimates identity controls and retains a measurable residual;
    /// the omitted head is inferred only from the identity basis.
    pub fn project(&self, positions: &[Vec3]) -> Result<BodyFit> {
        self.project_observations(positions, None)
    }

    /// Include the source bind centres to constrain the missing head and
    /// neck where body positions alone give an underdetermined projection.
    pub fn project_model(&self, source: &super::super::Model) -> Result<BodyFit> {
        let d = source.rig().definition();
        ensure!(
            source.level() == 0
                && source.meshes().len() == 1
                && d.degrees
                && d.joints == self.definition.joints
                && d.parents == self.definition.parents,
            "expected the matching full-resolution body rig"
        );
        let (joints, _) = super::model::rest_frames(d);
        self.project_observations(&source.meshes()[0].positions, Some(&joints))
    }

    fn project_observations(
        &self,
        positions: &[Vec3],
        joints: Option<&[DVec3]>,
    ) -> Result<BodyFit> {
        let indices = &self.body_indices[0];
        ensure!(
            positions.len() == indices.len() && positions.iter().all(|p| p.is_finite()),
            "expected a finite LOD0 body in DNA order"
        );
        let n = self.locals();
        let mut matrix = vec![0.; n * n];
        let mut rhs = vec![0.; n];
        let mut column = vec![DVec3::ZERO; n];
        let mut used = Vec::new();
        let heel = self.contours[0].vertices[0];
        let floor = self.mesh.positions[heel].y;
        // Differentiate the heel alignment too. Only the modes that move
        // this landmark add an entry to the sparse per-vertex row.
        let mut floor_terms = vec![0.; n];
        for &(i, d) in &self.basis[heel] {
            floor_terms[self.local[i]] += f64::from(d.y);
        }
        let floor_terms: Vec<_> = floor_terms
            .into_iter()
            .enumerate()
            .filter(|&(_, v)| v != 0.)
            .collect();
        let mut observe = |delta: DVec3, terms: &[(usize, Vec3)]| {
            used.clear();
            for &(j, dy) in &floor_terms {
                column[j].y = -dy;
                used.push(j);
            }
            for &(i, d) in terms {
                let j = self.local[i];
                if column[j] == DVec3::ZERO {
                    used.push(j);
                }
                column[j] += d.as_dvec3();
            }
            used.sort_unstable();
            used.dedup();
            for (k, &a) in used.iter().enumerate() {
                rhs[a] += column[a].dot(delta);
                for &b in &used[..=k] {
                    matrix[a * n + b] += column[a].dot(column[b]);
                }
            }
            for &j in &used {
                column[j] = DVec3::ZERO;
            }
        };
        for (&v, &p) in indices.iter().zip(positions) {
            observe(
                (p - self.mesh.positions[v] + Vec3::Y * floor).as_dvec3(),
                &self.basis[v],
            );
        }
        if let Some(joints) = joints {
            let mut helper = vec![false; joints.len()];
            for &(j, _) in &self.helpers.dependent {
                helper[j] = true;
            }
            for &(v, j) in &self.helpers.surface {
                helper[j] = true;
                observe(
                    joints[j] - self.mesh.positions[v].as_dvec3() + DVec3::Y * f64::from(floor),
                    &self.basis[v],
                );
            }
            let mut terms = Vec::new();
            for (j, &p) in joints.iter().enumerate().skip(1) {
                if helper[j] {
                    continue;
                }
                terms.clear();
                for (i, d) in self.joint_modes[j].iter().enumerate() {
                    if *d != DVec3::ZERO {
                        terms.push((super::SHAPES + i, d.as_vec3()));
                    }
                }
                observe(p - self.joint_base[j] + DVec3::Y * f64::from(floor), &terms);
            }
        }
        for i in 0..n {
            // The unseen head leaves null modes. This tiny ridge makes the
            // normal equations positive definite without smoothing the scan.
            matrix[i * n + i] += 1e-7;
        }
        cholesky(&mut matrix, &mut rhs)?;
        let raw: Vec<_> = self.local.iter().map(|&j| rhs[j]).collect();
        self.evaluate(&raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_coupled_rows() -> Result<()> {
        let mut matrix = [4., 0., 0., 2., 5., 0., 2., 1., 2.];
        let mut rhs = [5., -1.5, 4.];
        cholesky(&mut matrix, &mut rhs)?;
        for (actual, expected) in rhs.into_iter().zip([1., -1., 1.5]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert!(cholesky(&mut [0.], &mut [1.]).is_err());
        Ok(())
    }
}
