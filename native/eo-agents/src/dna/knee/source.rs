// SPDX-License-Identifier: Apache-2.0
use super::{Data, FIRST, Helper, JOINTS, KneeWeight, Knees, Leg, Response, THIGHS, storage};
use crate::dna::{Definition, Mesh, Model, body::BodyFit, joints::xyz};
use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec2, Vec3};
use std::collections::{BTreeMap, BTreeSet};

fn frames(d: &Definition) -> Result<([Vec3; JOINTS], [Quat; JOINTS])> {
    ensure!(
        d.joints.len() == JOINTS
            && d.degrees
            && d.axes == [0, 2, 4]
            && d.raw.len() == 176
            && d.shapes.is_empty(),
        "expected a full authored body rig"
    );
    let mut centres = [Vec3::ZERO; JOINTS];
    let mut axes = [Quat::IDENTITY; JOINTS];
    for (i, &parent) in d.parents.iter().enumerate() {
        let p = parent as usize;
        centres[i] = centres[p] + axes[p] * (Vec3::from_array(d.translations[i]) * 0.01);
        axes[i] = (axes[p] * xyz(d.rotations[i], true)).normalize();
        ensure!(
            centres[i].is_finite() && axes[i].is_normalized(),
            "bad rest frame"
        );
    }
    Ok((centres, axes))
}

/// Match original EOM corner identity before applying a fit. The visible
/// mesh omits covered source regions. Only its positions and normals may
/// change with the calibrated body solve.
fn correspondence(mesh: &Mesh, body: &storage::Body<'_>) -> Result<Vec<usize>> {
    let cell = |uv: Vec2| (uv * 10_000.).floor().as_ivec2().to_array();
    let mut grid = BTreeMap::<[i32; 2], Vec<(usize, Vec2)>>::new();
    for (i, c) in mesh.corners.iter().enumerate() {
        let [u, v] = mesh.texcoords[c.uv as usize];
        let uv = Vec2::new(u - 1., 1. - v);
        grid.entry(cell(uv)).or_default().push((i, uv));
    }
    let mut mapped = Vec::with_capacity(body.count);
    let mut used = BTreeSet::new();
    for row in body.rows() {
        let p = storage::point(row);
        let uv = storage::uv(row);
        let [x, y] = cell(uv);
        let mut found = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(candidates) = grid.get(&[x + dx, y + dy]) {
                    for &(corner, q) in candidates {
                        let id = mesh.corners[corner].position as usize;
                        if q.distance(uv) <= 3.6e-5
                            && (mesh.positions[id] * 0.01).distance(p) < 1e-6
                        {
                            ensure!(found.replace(corner).is_none(), "ambiguous source corner");
                        }
                    }
                }
            }
        }
        let corner = found.context("body vertex does not match source DNA")?;
        ensure!(used.insert(corner), "duplicate packed corner");
        mapped.push(corner as u32);
    }
    let mut triangles = BTreeSet::new();
    for &[a, b, c, d] in &mesh.polygons {
        for mut t in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
            t.sort_unstable();
            triangles.insert(t);
        }
    }
    for face in body.faces() {
        let mut t = face.map(|i| mapped[i]);
        t.sort_unstable();
        ensure!(triangles.remove(&t), "body face does not match source DNA");
    }
    Ok(mapped
        .into_iter()
        .map(|c| mesh.corners[c as usize].position as usize)
        .collect())
}

struct LegSource {
    leg: Leg,
    // Source joints grouped in authored order. Each row keeps at most
    // four replacement lanes, with the original parents in the taper.
    sources: [[usize; 8]; 2],
    knee: [usize; 2],
}

impl LegSource {
    fn read(
        model: &Model,
        side: usize,
        rest: &[Vec3; JOINTS],
        axes: &[Quat; JOINTS],
        original: &[Vec3; 55],
        centres: &[Vec3],
        fitted: &[Vec3; 55],
    ) -> Result<Self> {
        let rig = model.rig();
        let d = rig.definition();
        let suffix = ["l", "r"][side];
        let joint = |label: &str| -> Result<usize> {
            let name = format!("{label}_{suffix}");
            let mut matches = d.joints.iter().enumerate().filter(|(_, q)| *q == &name);
            let id = matches.next().context("missing leg joint")?.0;
            ensure!(matches.next().is_none(), "duplicate leg joint");
            Ok(id)
        };
        let thigh = joint("thigh")?;
        let calf = joint("calf")?;
        let foot = joint("foot")?;
        let root = joint("calf_correctiveRoot")?;
        let top = joint("thigh_twist_02")?;
        let lower = joint("calf_twist_02")?;
        let helpers = [
            joint("thigh_twistCor_02")?,
            lower,
            joint("calf_knee")?,
            joint("calf_kneeBack")?,
        ];
        let parents = [top, calf, root, root];
        let slot = THIGHS[side];
        let drivers = [thigh, calf, foot];
        for (i, &j) in drivers.iter().enumerate() {
            ensure!(
                rest[j].distance(original[slot + i]) < 0.0001
                    && centres[j].distance(fitted[slot + i]) < 0.0001,
                "leg bind does not match fitted centres"
            );
        }
        ensure!(
            d.joints[d.parents[thigh] as usize] == "pelvis"
                && d.parents[calf] as usize == thigh
                && d.parents[foot] as usize == calf
                && d.parents[root] as usize == calf
                && d.parents[top] as usize == thigh
                && helpers
                    .iter()
                    .zip(parents)
                    .all(|(&j, p)| d.parents[j] as usize == p)
                && rest[root].distance(rest[calf]) < 1e-5
                && rest[top].distance(rest[helpers[0]]) < 1e-5
                && centres[root].distance(centres[calf]) < 0.0001
                && centres[top].distance(centres[helpers[0]]) < 0.0001
                && (axes[calf].dot(axes[root])).abs() > 0.99999
                && (axes[thigh].dot(axes[top])).abs() > 0.99999,
            "unexpected knee hierarchy or rest pivots"
        );
        let driver = |joint| {
            rig.def
                .drivers
                .iter()
                .find(|&&(j, _)| j == joint)
                .map(|&(_, i)| i)
                .context("missing leg quaternion")
        };
        let inputs = [driver(thigh)?, driver(calf)?, driver(foot)?];
        rig.joints.knee_splits(inputs, [top, root, lower])?;
        let (curve, channels) = rig.network.calf(inputs[1])?;
        let child = |i: usize| -> Result<Helper> {
            let id = helpers[i];
            let response = if i == 1 {
                [Response::IDENTITY; 5]
            } else {
                rig.joints.knee_response(id, channels)?
            };
            Ok(Helper {
                pivot: centres[id].to_array(),
                orientation: axes[id].to_array(),
                response,
            })
        };
        let leg = Leg {
            drivers: drivers.map(|id| axes[id].to_array()),
            knee: fitted[slot + 1].to_array(),
            curve,
            helpers: [child(0)?, child(1)?, child(2)?, child(3)?],
        };
        let sources = [
            [
                joint("thigh_twistCor_01")?,
                helpers[0],
                joint("thigh_out")?,
                joint("thigh_in")?,
                joint("thigh_bck_lwr")?,
                joint("thigh_fwd_lwr")?,
                joint("thigh_bck")?,
                joint("thigh_fwd")?,
            ],
            [
                joint("calf_twist_01")?,
                lower,
                joint("calf_twistCor_02")?,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
            ],
        ];
        Ok(Self {
            leg,
            sources,
            knee: [helpers[2], helpers[3]],
        })
    }

    fn groups(&self, influences: &[(u16, f32)]) -> Result<[f32; 4]> {
        let mut result = [0.; 4];
        for &(joint, w) in influences {
            let j = joint as usize;
            if self.sources[0].contains(&j) {
                result[0] += w;
            } else if self.sources[1].contains(&j) {
                result[1] += w;
            } else if j == self.knee[0] {
                result[2] += w;
            } else if j == self.knee[1] {
                result[3] += w;
            }
        }
        let mass = result.iter().sum::<f32>();
        ensure!(
            (0.93..=1.01).contains(&mass),
            "incomplete knee skin coverage"
        );
        Ok(result.map(|x| x / mass))
    }
}

/// Merge only the smallest redundant lanes, using the original branch first.
/// Largest remainders keep the final byte sum at exactly 255.
fn pack(mut shares: [f32; 6], side: usize) -> Option<KneeWeight> {
    let joint = FIRST + 4 * side as u8;
    let parent = THIGHS[side] as u8;
    let ids = [joint, joint + 1, joint + 2, joint + 3, parent, parent + 1];
    let mut lanes = [0; 6];
    let mut n = 0;
    for (i, &v) in shares.iter().enumerate() {
        if v > 0. {
            lanes[n] = i;
            n += 1;
        }
    }
    while n > 4 {
        let smallest = (0..n)
            .min_by(|&a, &b| shares[lanes[a]].total_cmp(&shares[lanes[b]]))
            .unwrap();
        let src = lanes[smallest];
        let preferred = [4, 5, 3, 2, 0, 1][src];
        let dst = if shares[preferred] > 0. {
            preferred
        } else {
            *lanes[..n]
                .iter()
                .max_by(|&a, &b| shares[*a].total_cmp(&shares[*b]))
                .unwrap()
        };
        shares[dst] += shares[src];
        shares[src] = 0.;
        n -= 1;
        lanes.copy_within(smallest + 1..=n, smallest);
    }
    let mut bytes = [0u8; 6];
    let mut rem = [0.; 6];
    for i in 0..6 {
        let f = shares[i] * 255.;
        bytes[i] = f.floor() as u8;
        rem[i] = f - f.floor();
    }
    let mut total = bytes.iter().map(|&b| b as usize).sum::<usize>();
    while total < 255 {
        let i = (0..6).min_by(|&a, &b| rem[b].total_cmp(&rem[a])).unwrap();
        bytes[i] += 1;
        rem[i] = -1.;
        total += 1;
    }
    if bytes[..4].iter().all(|&x| x == 0) {
        return None;
    }
    let mut packed = KneeWeight {
        joints: [0; 4],
        weights: [0; 4],
    };
    let mut k = 0;
    for i in 0..6 {
        if bytes[i] > 0 {
            packed.joints[k] = ids[i];
            packed.weights[k] = bytes[i];
            k += 1;
        }
    }
    Some(packed)
}

impl Knees {
    /// Add the calibrated identity delta to the original authored centres.
    /// The template fits are in cm. Return metres in source definition order,
    /// including the joints that have no slot in the shared 55-joint skeleton.
    pub fn centres(source: &Model, before: &BodyFit, after: &BodyFit) -> Result<Vec<Vec3>> {
        let (rest, _) = frames(source.rig().definition())?;
        ensure!(
            source.level() == 0
                && before.joints.len() == JOINTS
                && after.joints.len() == JOINTS
                && [before, after]
                    .iter()
                    .all(|fit| fit.positions.len() == 54_412
                        && fit.raw.len() == 429
                        && fit.raw.iter().all(|x| x.is_finite())
                        && fit.positions.iter().all(|p| p.is_finite())
                        && fit.joints.iter().all(|p| p.is_finite())),
            "incomplete body fit"
        );
        let centres = rest
            .into_iter()
            .zip(&before.joints)
            .zip(&after.joints)
            .map(|((p, &a), &b)| p + (b - a) * 0.01)
            .collect::<Vec<_>>();
        ensure!(
            centres
                .iter()
                .all(|p| p.is_finite() && p.abs().max_element() < 3.),
            "invalid fitted centres"
        );
        Ok(centres)
    }

    /// Supply the registered r05 source DNA and original actor body/bind,
    /// then the final v2 body/bind. A changed physique requires the complete
    /// fitted centres from the same calibration pass as the visible geometry.
    pub fn author(
        dna: &[u8],
        original_body: &[u8],
        original_bind: &[Vec3; 55],
        fitted_body: &[u8],
        fitted_bind: &[Vec3; 55],
        fitted_centres: Option<&[Vec3]>,
    ) -> Result<Self> {
        let original = storage::Body::read(original_body)?;
        let fitted = storage::Body::read(fitted_body)?;
        ensure!(
            original.count == fitted.count
                && original.faces().eq(fitted.faces())
                && original
                    .rows()
                    .zip(fitted.rows())
                    .all(|(a, b)| a[24..] == b[24..]),
            "changed body chart, skin or topology"
        );
        let model = Model::read(dna, 0)?;
        ensure!(model.meshes().len() == 1, "expected one source body mesh");
        let mesh = &model.meshes()[0];
        let mapping = correspondence(mesh, &original)?;
        let (rest, axes) = frames(model.rig().definition())?;
        let centres = match fitted_centres {
            Some(points) => points,
            None => {
                ensure!(
                    original_body == fitted_body && original_bind[47..] == fitted_bind[47..],
                    "a changed body needs complete fitted centres"
                );
                &rest
            }
        };
        ensure!(
            centres.len() == JOINTS
                && centres
                    .iter()
                    .chain(original_bind)
                    .chain(fitted_bind)
                    .all(|p| p.is_finite() && p.abs().max_element() < 3.),
            "invalid authored bind"
        );
        let legs = [0, 1].map(|side| {
            LegSource::read(
                &model,
                side,
                &rest,
                &axes,
                original_bind,
                centres,
                fitted_bind,
            )
        });
        let [left, right] = legs;
        let legs = [left?, right?];
        let mut weights = vec![None; fitted.count];
        let mut seen = BTreeMap::new();
        for (i, row) in fitted.rows().enumerate() {
            let id = mapping[i];
            let p = storage::point(row);
            let active = if let Some((side, parent, fade)) = storage::support(row, fitted_bind) {
                let mut w = [0.; 6];
                let groups =
                    legs[side].groups(mesh.weights(id).context("missing source weights")?)?;
                for k in 0..4 {
                    w[k] = groups[k] * fade;
                }
                for k in 0..2 {
                    w[4 + k] = parent[k] * (1. - fade);
                }
                pack(w, side)
            } else {
                None
            };
            if let Some((prev, other)) = seen.insert(id, (p, active)) {
                ensure!(
                    prev == p && other == active,
                    "inconsistent fitted body seam"
                );
            }
            weights[i] = active;
        }
        let data = Data {
            dna: storage::hash(dna),
            body: storage::hash(fitted_body),
            bind: storage::bind_hash(fitted_bind),
            legs: legs.map(|l| l.leg),
        };
        let result = Self { data, weights };
        result.validate(&fitted, fitted_bind)?;
        Ok(result)
    }
}
