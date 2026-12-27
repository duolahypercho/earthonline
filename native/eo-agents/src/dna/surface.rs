// SPDX-License-Identifier: Apache-2.0
//! CPU deformation of one authored level. Input geometry and evaluated
//! positions are in DNA space (cm). Renderers consume the game's cooked
//! assets, never a second avatar renderer.
use super::{
    Definition, Instance, Rig,
    joints::xyz,
    reader::{Layers, Reader, check},
};
use anyhow::{Context, Result, ensure};
use glam::{Affine3A, Mat3A, Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Corner {
    pub position: u32,
    pub uv: u32,
    pub normal: u32,
}

struct Target {
    channel: u16,
    offsets: Vec<(u32, Vec3)>,
}

struct Weights {
    ends: Vec<usize>,
    terms: Vec<(u16, f32)>,
}

impl Weights {
    fn at(&self, position: usize) -> &[(u16, f32)] {
        &self.terms[self.ends[position]..self.ends[position + 1]]
    }

    fn read(r: &mut Reader<'_>, positions: usize, joints: usize) -> Result<Self> {
        let max = r.u16()? as usize;
        ensure!(
            (1..=128).contains(&max) && r.count(1 << 20)? == positions,
            "skin weight count"
        );
        let mut ends = Vec::with_capacity(positions + 1);
        let mut terms = Vec::new();
        ends.push(0);
        for _ in 0..positions {
            let w = r.numbers()?;
            let ids = r.ids()?;
            ensure!(w.len() == ids.len() && w.len() <= max, "skin weight list");
            check(&ids, joints)?;
            let sum: f32 = w.iter().sum();
            ensure!(
                (sum - 1.).abs() < 1e-3 && w.iter().all(|x| *x >= 0.),
                "invalid skin weights"
            );
            terms.extend(ids.into_iter().zip(w).map(|(i, v)| (i, v / sum)));
            ends.push(terms.len());
        }
        Ok(Self { ends, terms })
    }
}

pub struct Mesh {
    pub index: u16,
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub texcoords: Vec<[f32; 2]>,
    pub corners: Vec<Corner>,
    /// Each polygon's original corner indices. A triangle has equal last two indices.
    pub polygons: Vec<[u32; 4]>,
    pub triangles: Vec<[u32; 3]>,
    weights: Weights,
    targets: Vec<Target>,
}

impl Mesh {
    pub(super) fn read(mut r: Reader<'_>, index: u16, d: &Definition) -> Result<Self> {
        let positions: Vec<_> = r.points()?.into_iter().map(Vec3::from_array).collect();
        let u = r.numbers()?;
        let v = r.numbers()?;
        ensure!(
            !u.is_empty() && u.len() == v.len(),
            "mismatched texture coordinates"
        );
        let texcoords: Vec<_> = u.into_iter().zip(v).map(|(u, v)| [u, v]).collect();
        let normals: Vec<_> = r.points()?.into_iter().map(Vec3::from_array).collect();
        let pv = r.indices(positions.len())?;
        let uv = r.indices(texcoords.len())?;
        let nv = r.indices(normals.len())?;
        ensure!(
            !pv.is_empty() && pv.len() == uv.len() && uv.len() == nv.len(),
            "inconsistent corner streams"
        );
        let corners = (0..pv.len())
            .map(|i| Corner {
                position: pv[i],
                uv: uv[i],
                normal: nv[i],
            })
            .collect();
        let mut polygons = Vec::new();
        let mut triangles = Vec::new();
        for _ in 0..r.count(1 << 20)? {
            let n = r.count(4)?;
            ensure!(n >= 3, "degenerate DNA polygon");
            let mut ids = [0; 4];
            for id in &mut ids[..n] {
                *id = r.u32()?;
                ensure!((*id as usize) < pv.len(), "polygon corner out of range");
            }
            triangles.push([ids[0], ids[1], ids[2]]);
            if n == 4 {
                triangles.push([ids[0], ids[2], ids[3]]);
            } else {
                ids[3] = ids[2];
            }
            polygons.push(ids);
        }
        ensure!(!triangles.is_empty(), "empty surface");
        let weights = Weights::read(&mut r, positions.len(), d.joints.len())?;
        let mut targets = Vec::new();
        for _ in 0..r.count(u16::MAX.into())? {
            let deltas = r.points()?;
            let ids = r.indices(positions.len())?;
            let channel = r.u16()?;
            ensure!(
                deltas.len() == ids.len() && (channel as usize) < d.shapes.len(),
                "shape target"
            );
            let offsets = ids
                .into_iter()
                .zip(deltas.into_iter().map(Vec3::from_array))
                .collect();
            targets.push(Target { channel, offsets });
        }
        r.end()?;
        Ok(Self {
            index,
            name: d.meshes[index as usize].clone(),
            positions,
            normals,
            texcoords,
            corners,
            polygons,
            triangles,
            weights,
            targets,
        })
    }

    pub(super) fn targets(&self) -> impl Iterator<Item = (u16, &[(u32, Vec3)])> {
        self.targets
            .iter()
            .map(|t| (t.channel, t.offsets.as_slice()))
    }

    pub fn weights(&self, position: usize) -> Option<&[(u16, f32)]> {
        (position < self.positions.len()).then(|| self.weights.at(position))
    }
}

pub struct Model {
    rig: Rig,
    level: usize,
    meshes: Vec<Mesh>,
    inverse_bind: Vec<Affine3A>,
}

impl Model {
    pub fn read(bytes: &[u8], level: usize) -> Result<Self> {
        let rig = Rig::read(bytes)?;
        let d = rig.definition();
        let layers = Layers::open(bytes)?;
        let mut source = layers.get(b"geom")?;
        let count = source.count(u16::MAX.into())?;
        ensure!(
            count == d.meshes.len() && level < d.levels && !d.active_meshes(level).is_empty(),
            "missing geometry level"
        );
        let mut sections = Vec::with_capacity(count);
        for _ in 0..count {
            sections.push(source.section()?);
        }
        source.end()?;
        let mut meshes = Vec::new();
        let mut loaded = vec![false; count];
        for &index in d.active_meshes(level) {
            let i = index as usize;
            ensure!(!loaded[i], "duplicate mesh in level");
            loaded[i] = true;
            meshes.push(
                Mesh::read(sections[i], index, d)
                    .with_context(|| format!("reading {}", d.meshes[i]))?,
            );
        }
        let mut rest = vec![Affine3A::IDENTITY; d.joints.len()];
        for (j, &parent) in d.parents.iter().enumerate() {
            let local = Affine3A::from_rotation_translation(
                xyz(d.rotations[j], d.degrees),
                d.translations[j].into(),
            );
            rest[j] = if parent as usize == j {
                local
            } else {
                rest[parent as usize] * local
            };
        }
        let inverse_bind = rest.into_iter().map(|m| m.inverse()).collect();
        Ok(Self {
            rig,
            level,
            meshes,
            inverse_bind,
        })
    }

    pub fn rig(&self) -> &Rig {
        &self.rig
    }
    pub fn meshes(&self) -> &[Mesh] {
        &self.meshes
    }
    pub fn level(&self) -> usize {
        self.level
    }
    pub fn skin(&self) -> Skin<'_> {
        let n = self.rig.def.joints.len();
        Skin {
            model: self,
            instance: self.rig.instance(),
            driver: vec![Quat::IDENTITY; n],
            globals: vec![Affine3A::IDENTITY; n],
            palette: vec![Affine3A::IDENTITY; n],
            normals: vec![Mat3A::IDENTITY; n],
            ready: false,
        }
    }
}

#[derive(Default)]
pub struct Surface {
    /// One value per position. All UV splits share the same point.
    pub positions: Vec<Vec3>,
    /// One normal per corner. A position can have several shading normals.
    pub normals: Vec<Vec3>,
}

pub struct Skin<'a> {
    model: &'a Model,
    instance: Instance<'a>,
    driver: Vec<Quat>,
    globals: Vec<Affine3A>,
    palette: Vec<Affine3A>,
    normals: Vec<Mat3A>,
    ready: bool,
}

impl Skin<'_> {
    /// Update the hierarchy once. Meshes in this level share the palette.
    pub fn pose(&mut self, raw: &[f32]) -> Result<()> {
        self.ready = false;
        let d = self.model.rig.definition();
        let out = self.instance.evaluate(self.model.level, raw)?;
        for &(joint, start) in &d.drivers {
            self.driver[joint] = Quat::from_slice(&raw[start..start + 4]).normalize();
        }
        for (i, row) in out.joints.chunks_exact(9).enumerate() {
            let t = Vec3::from_array(d.translations[i]) + Vec3::from_slice(row);
            let rotation = xyz(d.rotations[i], d.degrees)
                * self.driver[i]
                * xyz([row[3], row[4], row[5]], d.degrees);
            let scale = Vec3::ONE + Vec3::from_slice(&row[6..]);
            ensure!(scale.abs().min_element() > 1e-6, "singular DNA joint scale");
            let local = Affine3A::from_scale_rotation_translation(scale, rotation.normalize(), t);
            let parent = d.parents[i] as usize;
            let global = if i == parent {
                local
            } else {
                self.globals[parent] * local
            };
            let transform = global * self.model.inverse_bind[i];
            ensure!(transform.is_finite(), "non-finite skin transform");
            self.globals[i] = global;
            self.palette[i] = transform;
            self.normals[i] = transform.matrix3.inverse().transpose();
        }
        self.ready = true;
        Ok(())
    }

    pub fn animated_maps(&self) -> Option<&[f32]> {
        self.ready.then_some(&self.instance.maps)
    }

    pub fn deform(&self, index: usize, surface: &mut Surface) -> Result<()> {
        ensure!(self.ready, "evaluate a pose first");
        let mesh = self.model.meshes.get(index).context("unknown mesh slot")?;
        surface.positions.clone_from(&mesh.positions);
        for target in &mesh.targets {
            let weight = self.instance.shapes[target.channel as usize];
            if weight == 0. {
                continue;
            }
            for &(i, dp) in &target.offsets {
                surface.positions[i as usize] += dp * weight;
            }
        }
        for (i, p) in surface.positions.iter_mut().enumerate() {
            let mut sum = Vec3::ZERO;
            for &(joint, w) in mesh.weights.at(i) {
                sum += self.palette[joint as usize].transform_point3(*p) * w;
            }
            *p = sum;
        }
        surface.normals.clear();
        surface.normals.reserve(mesh.corners.len());
        for c in &mesh.corners {
            let n = mesh.normals[c.normal as usize];
            let mut out = Vec3::ZERO;
            for &(joint, w) in mesh.weights.at(c.position as usize) {
                out += self.normals[joint as usize].mul_vec3(n) * w;
            }
            surface
                .normals
                .push(out.try_normalize().context("invalid posed normal")?);
        }
        ensure!(
            surface.positions.iter().all(|p| p.is_finite()),
            "non-finite posed surface"
        );
        Ok(())
    }
}
